#ifndef SULIMO_STORAGE_C_H
#define SULIMO_STORAGE_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include <glib.h>

#include "sulimo-abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SulimoIoRing SulimoIoRing;

/* Memory & Arena helpers */
void *sulimo_c_alloc_aligned(size_t align, size_t size);
void sulimo_c_free_aligned(void *ptr);
void *sulimo_c_mmap_anon(size_t size, bool huge_hint, int *out_errno);
void *sulimo_c_mmap_file(int fd, uint64_t offset, size_t size, bool writable, int *out_errno);
int sulimo_c_munmap(void *addr, size_t size);
int sulimo_c_mlock(const void *addr, size_t size);
int sulimo_c_munlock(const void *addr, size_t size);
int sulimo_c_madvise_dontneed(void *addr, size_t size);
int sulimo_c_madvise_sequential(void *addr, size_t size);
uint64_t sulimo_c_get_rss_bytes(void);
uint64_t sulimo_c_get_avail_ram_bytes(void);

/* Raw Linux io_uring with transparent seccomp fallback to preadv2 + fadvise */
SulimoIoRing *sulimo_c_uring_create(uint32_t entries);
void sulimo_c_uring_destroy(SulimoIoRing *ring);
bool sulimo_c_uring_is_fallback(const SulimoIoRing *ring);
int sulimo_c_uring_read(SulimoIoRing *ring, int fd, void *buf, size_t len, uint64_t offset);
int sulimo_c_uring_submit_read(
    SulimoIoRing *ring,
    int fd,
    void *buf,
    size_t len,
    uint64_t offset,
    uint64_t user_data
);
int sulimo_c_uring_wait_cqe(SulimoIoRing *ring, uint64_t *out_user_data, int32_t *out_res);

/* Filesystem & Direct I/O helpers */
int sulimo_c_open_direct(const char *path, int flags, uint32_t mode);
int sulimo_c_open_buffered(const char *path, int flags, uint32_t mode);
int sulimo_c_close(int fd);
uint64_t sulimo_c_file_size(int fd);
SulimoFsType sulimo_c_statfs_type(const char *path);
uint32_t sulimo_c_statx_dio_align(int fd, const char *path);
int sulimo_c_fallocate_contiguous(int fd, uint64_t offset, uint64_t len);
int sulimo_c_fiemap_extent_count(int fd, uint64_t offset, uint64_t len, uint32_t *out_extents);
int sulimo_c_ficlonerange(int src_fd, uint64_t src_off, int dst_fd, uint64_t dst_off, uint64_t len);
int sulimo_c_set_btrfs_nocow(int fd);
ssize_t sulimo_c_pread_exact(int fd, void *buf, size_t len, uint64_t offset);
ssize_t sulimo_c_pwrite_exact(int fd, const void *buf, size_t len, uint64_t offset);

/* NVMe Thermal Guard */
int32_t sulimo_c_read_nvme_temp_mc(void);

/* SPSC Shared Memory, Atomics, eventfd, pidfd_open */
int sulimo_c_shm_open(const char *name, int oflag, uint32_t mode);
int sulimo_c_shm_create_excl(const char *name, uint32_t mode);
int sulimo_c_shm_unlink(const char *name);
int sulimo_c_ftruncate(int fd, uint64_t size);
uint64_t sulimo_c_atomic_load_u64_acquire(const uint64_t *ptr);
void sulimo_c_atomic_store_u64_release(uint64_t *ptr, uint64_t val);
uint32_t sulimo_c_atomic_load_u32_acquire(const uint32_t *ptr);
void sulimo_c_atomic_store_u32_release(uint32_t *ptr, uint32_t val);
uint64_t sulimo_c_monotonic_ns(void);
int sulimo_c_eventfd_create(uint32_t initval);
int sulimo_c_eventfd_notify(int efd);
int sulimo_c_eventfd_drain(int efd);
int sulimo_c_pidfd_open(int pid);
int sulimo_c_kill_sigkill(int pid);
int sulimo_c_waitpid_nohang(int pid, int *status_out);

typedef gboolean (*SulimoFdReadyFunc)(int fd, GIOCondition cond, gpointer user_data);
GSource *sulimo_c_fd_source_attach(
    GMainContext *ctx,
    int fd,
    GIOCondition condition,
    SulimoFdReadyFunc cb,
    gpointer user_data,
    GDestroyNotify notify
);

#ifdef __cplusplus
}
#endif

#endif /* SULIMO_STORAGE_C_H */
