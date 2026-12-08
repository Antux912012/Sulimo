#include "sulimo_storage_c.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/io_uring.h>
#include <linux/magic.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <glib-unix.h>

#ifndef RWF_HIPRI
#define RWF_HIPRI 0x00000001
#endif

#ifndef STATX_DIOALIGN
#define STATX_DIOALIGN 0x00002000U
#endif

#ifndef FS_NOCOW_FL
#define FS_NOCOW_FL 0x00800000
#endif

#ifndef FS_NOCOMP_FL
#define FS_NOCOMP_FL 0x00000400
#endif

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif

#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif

#ifndef __NR_pidfd_open
#define __NR_pidfd_open 434
#endif

#define SULIMO_FALLBACK_Q_CAP 64U

typedef struct SulimoFallbackCqe {
    uint64_t user_data;
    int32_t  res;
} SulimoFallbackCqe;

struct SulimoIoRing {
    int ring_fd;
    bool use_fallback;
    void *sq_ring_ptr;
    size_t sq_ring_size;
    void *cq_ring_ptr;
    size_t cq_ring_size;
    struct io_uring_sqe *sqes;
    size_t sqes_size;
    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_array;
    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    struct io_uring_cqe *cqes;
    uint32_t entries;

    /* Synchronous fallback queue for preadv2 completions */
    SulimoFallbackCqe fb_q[SULIMO_FALLBACK_Q_CAP];
    uint32_t fb_head;
    uint32_t fb_tail;
};

/* =========================================================================
 * 1. Memory & Arena Helpers
 * ========================================================================= */

void *sulimo_c_alloc_aligned(size_t align, size_t size) {
    if (size == 0) {
        return NULL;
    }
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if ((align & (align - 1)) != 0) {
        size_t p = sizeof(void *);
        while (p < align && p <= (SIZE_MAX / 2)) {
            p <<= 1;
        }
        align = p;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, size) != 0) {
        return NULL;
    }
    return ptr;
}

void sulimo_c_free_aligned(void *ptr) {
    free(ptr);
}

void *sulimo_c_mmap_anon(size_t size, bool huge_hint, int *out_errno) {
    if (size == 0) {
        if (out_errno) {
            *out_errno = EINVAL;
        }
        return NULL;
    }

    void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        if (out_errno) {
            *out_errno = errno;
        }
        return NULL;
    }

    if (huge_hint) {
#ifdef MADV_HUGEPAGE
        (void)madvise(ptr, size, MADV_HUGEPAGE);
#endif
    }

    if (out_errno) {
        *out_errno = 0;
    }
    return ptr;
}

void *sulimo_c_mmap_file(int fd, uint64_t offset, size_t size, bool writable, int *out_errno) {
    if (fd < 0 || size == 0) {
        if (out_errno) {
            *out_errno = EINVAL;
        }
        return NULL;
    }

    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    int flags = writable ? MAP_SHARED : MAP_PRIVATE;
    void *ptr = mmap(NULL, size, prot, flags, fd, (off_t)offset);
    if (ptr == MAP_FAILED) {
        if (out_errno) {
            *out_errno = errno;
        }
        return NULL;
    }

    if (out_errno) {
        *out_errno = 0;
    }
    return ptr;
}

int sulimo_c_munmap(void *addr, size_t size) {
    if (!addr || size == 0) {
        return 0;
    }
    if (munmap(addr, size) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_mlock(const void *addr, size_t size) {
    if (!addr || size == 0) {
        return -EINVAL;
    }
    if (mlock(addr, size) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_munlock(const void *addr, size_t size) {
    if (!addr || size == 0) {
        return 0;
    }
    if (munlock(addr, size) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_madvise_dontneed(void *addr, size_t size) {
    if (!addr || size == 0) {
        return 0;
    }
    if (madvise(addr, size, MADV_DONTNEED) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_madvise_sequential(void *addr, size_t size) {
    if (!addr || size == 0) {
        return 0;
    }
    if (madvise(addr, size, MADV_SEQUENTIAL) != 0) {
        return -errno;
    }
    return 0;
}

uint64_t sulimo_c_get_rss_bytes(void) {
    FILE *fp = fopen("/proc/self/statm", "r");
    if (!fp) {
        return 0;
    }
    unsigned long size_pages = 0;
    unsigned long rss_pages = 0;
    int matched = fscanf(fp, "%lu %lu", &size_pages, &rss_pages);
    fclose(fp);
    if (matched != 2) {
        return 0;
    }
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        page_size = 4096;
    }
    return (uint64_t)rss_pages * (uint64_t)page_size;
}

uint64_t sulimo_c_get_avail_ram_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp) != NULL) {
            unsigned long kb = 0;
            if (sscanf(line, "MemAvailable: %lu kB", &kb) == 1) {
                fclose(fp);
                return (uint64_t)kb * 1024ULL;
            }
        }
        fclose(fp);
    }

    long avail_pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (avail_pages > 0 && page_size > 0) {
        return (uint64_t)avail_pages * (uint64_t)page_size;
    }
    return 0;
}

/* =========================================================================
 * 2. Raw Linux io_uring + seccomp Fallback (preadv2 + posix_fadvise)
 * ========================================================================= */

static _Atomic bool g_hipri_unsupported = false;

static ssize_t sulimo_fallback_preadv2(int fd, void *buf, size_t len, uint64_t offset) {
    size_t total = 0;
    uint8_t *dst = (uint8_t *)buf;

    while (total < len) {
        struct iovec iov = {
            .iov_base = dst + total,
            .iov_len = len - total
        };
        int flags = __atomic_load_n(&g_hipri_unsupported, __ATOMIC_RELAXED) ? 0 : RWF_HIPRI;
        ssize_t n = preadv2(fd, &iov, 1, (off_t)(offset + total), flags);
        if (n < 0 && flags != 0 && (errno == EOPNOTSUPP || errno == EINVAL || errno == ENOSYS)) {
            if (errno == EOPNOTSUPP || errno == ENOSYS) {
                __atomic_store_n(&g_hipri_unsupported, true, __ATOMIC_RELAXED);
            }
            n = preadv2(fd, &iov, 1, (off_t)(offset + total), 0);
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }

    if (total > 0) {
        (void)posix_fadvise(fd, (off_t)offset, (off_t)total, POSIX_FADV_DONTNEED);
    }
    return (ssize_t)total;
}

SulimoIoRing *sulimo_c_uring_create(uint32_t entries) {
    if (entries == 0) {
        entries = 32;
    }

    SulimoIoRing *ring = (SulimoIoRing *)calloc(1, sizeof(SulimoIoRing));
    if (!ring) {
        return NULL;
    }
    ring->ring_fd = -1;
    ring->entries = entries;

    struct io_uring_params params;
    memset(&params, 0, sizeof(params));

    long fd = syscall(__NR_io_uring_setup, entries, &params);
    if (fd < 0) {
        /* Transparent fallback on seccomp EPERM / ENOSYS / EINVAL */
        ring->use_fallback = true;
        return ring;
    }

    ring->ring_fd = (int)fd;
    ring->sq_ring_size = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    ring->cq_ring_size = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);

    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        if (ring->cq_ring_size > ring->sq_ring_size) {
            ring->sq_ring_size = ring->cq_ring_size;
        }
        ring->cq_ring_size = ring->sq_ring_size;
    }

    ring->sq_ring_ptr = mmap(
        NULL,
        ring->sq_ring_size,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        ring->ring_fd,
        (off_t)IORING_OFF_SQ_RING
    );
    if (ring->sq_ring_ptr == MAP_FAILED) {
        ring->sq_ring_ptr = NULL;
        sulimo_c_uring_destroy(ring);
        SulimoIoRing *fb = (SulimoIoRing *)calloc(1, sizeof(SulimoIoRing));
        if (fb) {
            fb->ring_fd = -1;
            fb->use_fallback = true;
            fb->entries = entries;
        }
        return fb;
    }

    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        ring->cq_ring_ptr = ring->sq_ring_ptr;
    } else {
        ring->cq_ring_ptr = mmap(
            NULL,
            ring->cq_ring_size,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            ring->ring_fd,
            (off_t)IORING_OFF_CQ_RING
        );
        if (ring->cq_ring_ptr == MAP_FAILED) {
            ring->cq_ring_ptr = NULL;
            sulimo_c_uring_destroy(ring);
            SulimoIoRing *fb = (SulimoIoRing *)calloc(1, sizeof(SulimoIoRing));
            if (fb) {
                fb->ring_fd = -1;
                fb->use_fallback = true;
                fb->entries = entries;
            }
            return fb;
        }
    }

    ring->sqes_size = params.sq_entries * sizeof(struct io_uring_sqe);
    ring->sqes = (struct io_uring_sqe *)mmap(
        NULL,
        ring->sqes_size,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        ring->ring_fd,
        (off_t)IORING_OFF_SQES
    );
    if (ring->sqes == MAP_FAILED) {
        ring->sqes = NULL;
        sulimo_c_uring_destroy(ring);
        SulimoIoRing *fb = (SulimoIoRing *)calloc(1, sizeof(SulimoIoRing));
        if (fb) {
            fb->ring_fd = -1;
            fb->use_fallback = true;
            fb->entries = entries;
        }
        return fb;
    }

    uint8_t *sq_base = (uint8_t *)ring->sq_ring_ptr;
    uint8_t *cq_base = (uint8_t *)ring->cq_ring_ptr;

    ring->sq_head = (uint32_t *)(sq_base + params.sq_off.head);
    ring->sq_tail = (uint32_t *)(sq_base + params.sq_off.tail);
    ring->sq_ring_mask = (uint32_t *)(sq_base + params.sq_off.ring_mask);
    ring->sq_array = (uint32_t *)(sq_base + params.sq_off.array);

    ring->cq_head = (uint32_t *)(cq_base + params.cq_off.head);
    ring->cq_tail = (uint32_t *)(cq_base + params.cq_off.tail);
    ring->cq_ring_mask = (uint32_t *)(cq_base + params.cq_off.ring_mask);
    ring->cqes = (struct io_uring_cqe *)(cq_base + params.cq_off.cqes);

    return ring;
}

static void sulimo_uring_release_rings(SulimoIoRing *ring) {
    if (!ring) {
        return;
    }
    if (ring->sqes && ring->sqes_size > 0) {
        munmap(ring->sqes, ring->sqes_size);
        ring->sqes = NULL;
        ring->sqes_size = 0;
    }
    if (ring->cq_ring_ptr && ring->cq_ring_ptr != ring->sq_ring_ptr && ring->cq_ring_size > 0) {
        munmap(ring->cq_ring_ptr, ring->cq_ring_size);
    }
    ring->cq_ring_ptr = NULL;
    ring->cq_ring_size = 0;
    if (ring->sq_ring_ptr && ring->sq_ring_size > 0) {
        munmap(ring->sq_ring_ptr, ring->sq_ring_size);
        ring->sq_ring_ptr = NULL;
        ring->sq_ring_size = 0;
    }
    if (ring->ring_fd >= 0) {
        close(ring->ring_fd);
        ring->ring_fd = -1;
    }
    ring->sq_head = NULL;
    ring->sq_tail = NULL;
    ring->sq_ring_mask = NULL;
    ring->sq_array = NULL;
    ring->cq_head = NULL;
    ring->cq_tail = NULL;
    ring->cq_ring_mask = NULL;
    ring->cqes = NULL;
}

void sulimo_c_uring_destroy(SulimoIoRing *ring) {
    if (!ring) {
        return;
    }
    sulimo_uring_release_rings(ring);
    free(ring);
}

bool sulimo_c_uring_is_fallback(const SulimoIoRing *ring) {
    return !ring || ring->use_fallback;
}

int sulimo_c_uring_submit_read(
    SulimoIoRing *ring,
    int fd,
    void *buf,
    size_t len,
    uint64_t offset,
    uint64_t user_data
) {
    if (!ring || fd < 0 || !buf || len > (size_t)INT32_MAX) {
        return -EINVAL;
    }

    if (ring->use_fallback) {
        if ((ring->fb_tail - ring->fb_head) >= SULIMO_FALLBACK_Q_CAP) {
            return -EAGAIN;
        }
        ssize_t n = sulimo_fallback_preadv2(fd, buf, len, offset);
        uint32_t slot = ring->fb_tail % SULIMO_FALLBACK_Q_CAP;
        ring->fb_q[slot].user_data = user_data;
        ring->fb_q[slot].res = (int32_t)n;
        ring->fb_tail++;
        return 0;
    }

    uint32_t tail = __atomic_load_n(ring->sq_tail, __ATOMIC_RELAXED);
    uint32_t head = __atomic_load_n(ring->sq_head, __ATOMIC_ACQUIRE);
    uint32_t mask = *ring->sq_ring_mask;
    if ((tail - head) > mask) {
        return -EAGAIN;
    }

    uint32_t idx = tail & mask;
    struct io_uring_sqe *sqe = &ring->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = fd;
    sqe->off = offset;
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = (uint32_t)len;
    sqe->user_data = user_data;

    ring->sq_array[idx] = idx;
    __atomic_store_n(ring->sq_tail, tail + 1, __ATOMIC_RELEASE);

    long ret = syscall(__NR_io_uring_enter, ring->ring_fd, 1U, 0U, 0U, NULL, 0);
    if (ret < 0) {
        if (errno == EPERM || errno == ENOSYS) {
            sulimo_uring_release_rings(ring);
            ring->use_fallback = true;
            if ((ring->fb_tail - ring->fb_head) >= SULIMO_FALLBACK_Q_CAP) {
                return -EAGAIN;
            }
            ssize_t n = sulimo_fallback_preadv2(fd, buf, len, offset);
            uint32_t slot = ring->fb_tail % SULIMO_FALLBACK_Q_CAP;
            ring->fb_q[slot].user_data = user_data;
            ring->fb_q[slot].res = (int32_t)n;
            ring->fb_tail++;
            return 0;
        }
        return -errno;
    }

    return 0;
}

int sulimo_c_uring_wait_cqe(SulimoIoRing *ring, uint64_t *out_user_data, int32_t *out_res) {
    if (!ring) {
        return -EINVAL;
    }

    if (ring->use_fallback) {
        if (ring->fb_head == ring->fb_tail) {
            return -EAGAIN;
        }
        uint32_t slot = ring->fb_head % SULIMO_FALLBACK_Q_CAP;
        if (out_user_data) {
            *out_user_data = ring->fb_q[slot].user_data;
        }
        if (out_res) {
            *out_res = ring->fb_q[slot].res;
        }
        ring->fb_head++;
        return 0;
    }

    for (;;) {
        uint32_t head = __atomic_load_n(ring->cq_head, __ATOMIC_RELAXED);
        uint32_t tail = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
        if (head != tail) {
            struct io_uring_cqe *cqe = &ring->cqes[head & *ring->cq_ring_mask];
            if (out_user_data) {
                *out_user_data = cqe->user_data;
            }
            if (out_res) {
                *out_res = cqe->res;
            }
            __atomic_store_n(ring->cq_head, head + 1, __ATOMIC_RELEASE);
            return 0;
        }

        long ret = syscall(
            __NR_io_uring_enter,
            ring->ring_fd,
            0U,
            1U,
            IORING_ENTER_GETEVENTS,
            NULL,
            0
        );
        if (ret < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
    }
}

int sulimo_c_uring_read(SulimoIoRing *ring, int fd, void *buf, size_t len, uint64_t offset) {
    if (fd < 0 || !buf) {
        return -EINVAL;
    }
    if (!ring || ring->use_fallback) {
        ssize_t n = sulimo_fallback_preadv2(fd, buf, len, offset);
        return (int)n;
    }

    int sub = sulimo_c_uring_submit_read(ring, fd, buf, len, offset, 1ULL);
    if (sub < 0) {
        return sub;
    }

    uint64_t udata = 0;
    int32_t res = 0;
    int w = sulimo_c_uring_wait_cqe(ring, &udata, &res);
    if (w < 0) {
        return w;
    }
    return res;
}

/* =========================================================================
 * 3. Filesystem & Direct I/O Helpers
 * ========================================================================= */

int sulimo_c_open_direct(const char *path, int flags, uint32_t mode) {
    if (!path) {
        return -EINVAL;
    }
    int fd = open(path, flags | O_DIRECT | O_CLOEXEC, (mode_t)mode);
    if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTSUP || errno == EPERM)) {
        /* Fallback for filesystems/portals that reject O_DIRECT (e.g. tmpfs, FUSE doc-portal) */
        fd = open(path, (flags & ~O_DIRECT) | O_CLOEXEC, (mode_t)mode);
    }
    if (fd < 0) {
        return -errno;
    }
    return fd;
}

int sulimo_c_open_buffered(const char *path, int flags, uint32_t mode) {
    if (!path) {
        return -EINVAL;
    }
    int fd = open(path, (flags & ~O_DIRECT) | O_CLOEXEC, (mode_t)mode);
    if (fd < 0) {
        return -errno;
    }
    return fd;
}

int sulimo_c_close(int fd) {
    if (fd < 0) {
        return 0;
    }
    if (close(fd) != 0) {
        return -errno;
    }
    return 0;
}

uint64_t sulimo_c_file_size(int fd) {
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 0) {
        return 0;
    }
    return (uint64_t)st.st_size;
}

SulimoFsType sulimo_c_statfs_type(const char *path) {
    if (!path) {
        return SULIMO_FS_UNKNOWN;
    }
    struct statfs sfs;
    if (statfs(path, &sfs) != 0) {
        return SULIMO_FS_UNKNOWN;
    }
    if ((uint64_t)sfs.f_type == EXT4_SUPER_MAGIC) {
        return SULIMO_FS_EXT4;
    }
    if ((uint64_t)sfs.f_type == BTRFS_SUPER_MAGIC) {
        return SULIMO_FS_BTRFS;
    }
    return SULIMO_FS_OTHER;
}

uint32_t sulimo_c_statx_dio_align(int fd, const char *path) {
    struct statx stx;
    memset(&stx, 0, sizeof(stx));

    int rc = -1;
    if (fd >= 0) {
        rc = statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx);
    } else if (path) {
        rc = statx(AT_FDCWD, path, 0, STATX_DIOALIGN, &stx);
    }

    if (rc == 0 && (stx.stx_mask & STATX_DIOALIGN)) {
        uint32_t align = stx.stx_dio_mem_align;
        if (stx.stx_dio_offset_align > align) {
            align = stx.stx_dio_offset_align;
        }
        if (align > 0) {
            return align;
        }
    }
    return 4096U;
}

int sulimo_c_fallocate_contiguous(int fd, uint64_t offset, uint64_t len) {
    if (fd < 0 || len == 0) {
        return -EINVAL;
    }
    if (fallocate(fd, 0, (off_t)offset, (off_t)len) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_fiemap_extent_count(int fd, uint64_t offset, uint64_t len, uint32_t *out_extents) {
    if (fd < 0 || !out_extents) {
        return -EINVAL;
    }

    union {
        struct fiemap fm;
        uint8_t raw[sizeof(struct fiemap) + 64U * sizeof(struct fiemap_extent)];
    } u;
    memset(&u, 0, sizeof(u));

    u.fm.fm_start = offset;
    u.fm.fm_length = len;
    u.fm.fm_flags = FIEMAP_FLAG_SYNC;
    u.fm.fm_extent_count = 64U;

    if (ioctl(fd, FS_IOC_FIEMAP, &u.fm) < 0) {
        return -errno;
    }

    *out_extents = u.fm.fm_mapped_extents;
    return 0;
}

int sulimo_c_ficlonerange(int src_fd, uint64_t src_off, int dst_fd, uint64_t dst_off, uint64_t len) {
    if (src_fd < 0 || dst_fd < 0) {
        return -EINVAL;
    }
    struct file_clone_range range;
    memset(&range, 0, sizeof(range));
    range.src_fd = src_fd;
    range.src_offset = src_off;
    range.src_length = len;
    range.dest_offset = dst_off;

    if (ioctl(dst_fd, FICLONERANGE, &range) < 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_set_btrfs_nocow(int fd) {
    if (fd < 0) {
        return -EINVAL;
    }
    int flags = 0;
    if (ioctl(fd, FS_IOC_GETFLAGS, &flags) < 0) {
        return -errno;
    }
    flags |= (FS_NOCOW_FL | FS_NOCOMP_FL);
    if (ioctl(fd, FS_IOC_SETFLAGS, &flags) < 0) {
        return -errno;
    }
    return 0;
}

ssize_t sulimo_c_pread_exact(int fd, void *buf, size_t len, uint64_t offset) {
    size_t total = 0;
    uint8_t *dst = (uint8_t *)buf;
    while (total < len) {
        ssize_t n = pread(fd, dst + total, len - total, (off_t)(offset + total));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }
    return (ssize_t)total;
}

ssize_t sulimo_c_pwrite_exact(int fd, const void *buf, size_t len, uint64_t offset) {
    size_t total = 0;
    const uint8_t *src = (const uint8_t *)buf;
    while (total < len) {
        ssize_t n = pwrite(fd, src + total, len - total, (off_t)(offset + total));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        total += (size_t)n;
    }
    return (ssize_t)total;
}

/* =========================================================================
 * 4. NVMe Thermal Guard Reader
 * ========================================================================= */

int32_t sulimo_c_read_nvme_temp_mc(void) {
    glob_t g;
    memset(&g, 0, sizeof(g));
    int rc = glob("/sys/class/nvme/nvme*/hwmon*/temp*_input", GLOB_NOSORT, NULL, &g);
    if (rc != 0) {
        globfree(&g);
        return -1;
    }

    int32_t max_temp = -1;
    for (size_t i = 0; i < g.gl_pathc; i++) {
        FILE *fp = fopen(g.gl_pathv[i], "r");
        if (!fp) {
            continue;
        }
        long val = 0;
        if (fscanf(fp, "%ld", &val) == 1 && val > max_temp) {
            max_temp = (int32_t)val;
        }
        fclose(fp);
    }

    globfree(&g);
    return max_temp;
}

/* =========================================================================
 * 5. Lock-Free SPSC Shared Memory, Atomics, eventfd, pidfd_open
 * ========================================================================= */

int sulimo_c_shm_open(const char *name, int oflag, uint32_t mode) {
    if (!name) {
        return -EINVAL;
    }
    int fd = shm_open(name, oflag, (mode_t)mode);
    if (fd < 0) {
        return -errno;
    }
    return fd;
}

int sulimo_c_shm_create_excl(const char *name, uint32_t mode) {
    if (!name) {
        return -EINVAL;
    }
    int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, (mode_t)mode);
    if (fd < 0) {
        return -errno;
    }
    return fd;
}

int sulimo_c_shm_unlink(const char *name) {
    if (!name) {
        return -EINVAL;
    }
    if (shm_unlink(name) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_ftruncate(int fd, uint64_t size) {
    if (fd < 0) {
        return -EINVAL;
    }
    if (ftruncate(fd, (off_t)size) != 0) {
        return -errno;
    }
    return 0;
}

uint64_t sulimo_c_atomic_load_u64_acquire(const uint64_t *ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

void sulimo_c_atomic_store_u64_release(uint64_t *ptr, uint64_t val) {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

uint32_t sulimo_c_atomic_load_u32_acquire(const uint32_t *ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

void sulimo_c_atomic_store_u32_release(uint32_t *ptr, uint32_t val) {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

uint64_t sulimo_c_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

int sulimo_c_eventfd_create(uint32_t initval) {
    int efd = eventfd(initval, EFD_NONBLOCK | EFD_CLOEXEC);
    if (efd < 0) {
        return -errno;
    }
    return efd;
}

int sulimo_c_eventfd_notify(int efd) {
    if (efd < 0) {
        return -EINVAL;
    }
    uint64_t val = 1ULL;
    ssize_t n = write(efd, &val, sizeof(val));
    if (n < 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_eventfd_drain(int efd) {
    if (efd < 0) {
        return -EINVAL;
    }
    uint64_t val = 0;
    ssize_t n = read(efd, &val, sizeof(val));
    if (n < 0) {
        if (errno == EAGAIN) {
            return 0;
        }
        return -errno;
    }
    return 0;
}

int sulimo_c_pidfd_open(int pid) {
    if (pid <= 0) {
        return -EINVAL;
    }
    long fd = syscall(__NR_pidfd_open, pid, 0U);
    if (fd < 0) {
        return -errno;
    }
    return (int)fd;
}

int sulimo_c_kill_sigkill(int pid) {
    if (pid <= 0) {
        return -EINVAL;
    }
    if (kill((pid_t)pid, SIGKILL) != 0) {
        return -errno;
    }
    return 0;
}

int sulimo_c_waitpid_nohang(int pid, int *status_out) {
    if (pid <= 0) {
        return -EINVAL;
    }
    int st = 0;
    pid_t rc;
    do {
        rc = waitpid((pid_t)pid, &st, WNOHANG);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        return -errno;
    }
    if (status_out) {
        *status_out = st;
    }
    return (int)rc;
}

typedef struct SulimoFdWatchData {
    SulimoFdReadyFunc cb;
    gpointer user_data;
    GDestroyNotify notify;
} SulimoFdWatchData;

static gboolean sulimo_fd_watch_trampoline(int fd, GIOCondition cond, gpointer data) {
    SulimoFdWatchData *wd = (SulimoFdWatchData *)data;
    return wd->cb(fd, cond, wd->user_data);
}

static void sulimo_fd_watch_destroy(gpointer data) {
    SulimoFdWatchData *wd = (SulimoFdWatchData *)data;
    if (wd->notify) {
        wd->notify(wd->user_data);
    }
    g_free(wd);
}

GSource *sulimo_c_fd_source_attach(
    GMainContext *ctx,
    int fd,
    GIOCondition condition,
    SulimoFdReadyFunc cb,
    gpointer user_data,
    GDestroyNotify notify
) {
    if (fd < 0 || !cb) {
        return NULL;
    }
    GSource *src = g_unix_fd_source_new(fd, condition);
    SulimoFdWatchData *wd = g_new0(SulimoFdWatchData, 1);
    wd->cb = cb;
    wd->user_data = user_data;
    wd->notify = notify;
    g_source_set_callback(src, G_SOURCE_FUNC(sulimo_fd_watch_trampoline), wd, sulimo_fd_watch_destroy);
    g_source_attach(src, ctx);
    return src;
}
