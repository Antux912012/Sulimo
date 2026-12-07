#include "sulimo-abi.h"

#include <cpuid.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <linux/fs.h>
#include <linux/magic.h>
#include <linux/stat.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

#ifndef STATX_DIOALIGN
#define STATX_DIOALIGN 0x00002000U
#endif

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif

#ifndef __NR_statx
#define __NR_statx 332
#endif

/* -------------------------------------------------------------------------
 * CPUID & Microarchitecture Detection (Intel 4th - 14th+ Gen)
 * ------------------------------------------------------------------------- */

static inline uint64_t read_xcr0(void) {
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}

static SulimoIntelGen classify_intel_model(uint32_t family, uint32_t model, uint32_t stepping) {
    if (family != 6U) {
        return SULIMO_GEN_UNKNOWN;
    }

    switch (model) {
        /* 4th Gen Haswell & 5th Gen Broadwell */
        case 0x3C: /* Haswell-S */
        case 0x3F: /* Haswell-EP */
        case 0x45: /* Haswell-ULT */
        case 0x46: /* Haswell-GT3e */
        case 0x3D: /* Broadwell */
        case 0x47: /* Broadwell-GT3e */
        case 0x4F: /* Broadwell-EP */
        case 0x56: /* Broadwell-DE */
            return SULIMO_GEN_HASWELL_BROADWELL;

        /* 6th Gen Skylake & 7th Gen Kaby Lake (some 8th/9th share 0x8E/0x9E) */
        case 0x4E: /* Skylake-U/Y */
        case 0x5E: /* Skylake-S/H */
        case 0x55: /* Skylake-SP / Cascade Lake */
            return SULIMO_GEN_SKYLAKE_KABY;

        case 0x8E: /* Kaby Lake-U/Y (step 9), Whiskey/Amber/Comet Lake-U (step >= 10) */
        case 0x9E: /* Kaby Lake-S/H (step 9), Coffee Lake-S/H (step >= 10) */
            return (stepping >= 10U) ? SULIMO_GEN_COFFEE_WHISKEY : SULIMO_GEN_SKYLAKE_KABY;

        /* 8th/9th/10th Gen Coffee Lake / Comet Lake */
        case 0xA5: /* Comet Lake-S/H */
        case 0xA6: /* Comet Lake-U */
            return SULIMO_GEN_COFFEE_WHISKEY;

        /* 10th/11th Gen Ice Lake / Tiger Lake / Rocket Lake */
        case 0x6A: /* Ice Lake-SP */
        case 0x6C: /* Ice Lake-D */
        case 0x7D: /* Ice Lake-Y */
        case 0x7E: /* Ice Lake-U */
        case 0x8C: /* Tiger Lake-U */
        case 0x8D: /* Tiger Lake-H */
        case 0xA7: /* Rocket Lake-S */
            return SULIMO_GEN_ICE_TIGER;

        /* 12th+ Gen Alder Lake / Raptor Lake / Meteor Lake / Arrow Lake */
        case 0x97: /* Alder Lake-S */
        case 0x9A: /* Alder Lake-P */
        case 0xBE: /* Alder Lake-N */
        case 0xB7: /* Raptor Lake-S */
        case 0xBA: /* Raptor Lake-P */
        case 0xBF: /* Raptor Lake-S refresh */
        case 0xAA: /* Meteor Lake-P/H */
        case 0xAC: /* Meteor Lake */
        case 0xB5: /* Arrow Lake-U */
        case 0xBD: /* Lunar Lake */
        case 0xC5: /* Arrow Lake-H */
        case 0xC6: /* Arrow Lake-S */
            return SULIMO_GEN_ALDER_RAPTOR;

        default:
            return (model >= 0x97U) ? SULIMO_GEN_ALDER_RAPTOR : SULIMO_GEN_UNKNOWN;
    }
}

static void detect_cpuid_features(SulimoHwProfile *prof) {
    uint32_t max_leaf = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, max_leaf, ebx, ecx, edx);

    /* "GenuineIntel": ebx='Genu', edx='ineI', ecx='ntel' */
    bool is_intel = (ebx == 0x756e6547U && edx == 0x49656e69U && ecx == 0x6c65746eU);

    if (max_leaf < 1U) {
        return;
    }

    uint32_t eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    __cpuid(1, eax1, ebx1, ecx1, edx1);

    uint32_t stepping    = eax1 & 0xFU;
    uint32_t base_model  = (eax1 >> 4) & 0xFU;
    uint32_t base_family = (eax1 >> 8) & 0xFU;
    uint32_t ext_model   = (eax1 >> 16) & 0xFU;
    uint32_t ext_family  = (eax1 >> 20) & 0xFFU;

    uint32_t family = (base_family == 0xFU) ? (base_family + ext_family) : base_family;
    uint32_t model  = (base_family == 0x6U || base_family == 0xFU)
                      ? ((ext_model << 4) | base_model)
                      : base_model;

    if (is_intel) {
        prof->intel_gen = classify_intel_model(family, model, stepping);
    }

    bool has_osxsave = (ecx1 & (1U << 27)) != 0;
    bool ymm_os_enabled = false;
    if (has_osxsave) {
        uint64_t xcr0 = read_xcr0();
        ymm_os_enabled = (xcr0 & 0x6ULL) == 0x6ULL;
    }

    uint32_t simd = SULIMO_SIMD_NONE;
    if (ymm_os_enabled) {
        if (ecx1 & (1U << 12)) {
            simd |= SULIMO_SIMD_FMA3;
        }
        if (ecx1 & (1U << 29)) {
            simd |= SULIMO_SIMD_F16C;
        }
    }

    if (max_leaf >= 7U) {
        uint32_t eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
        __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);

        if (ebx7 & (1U << 8)) {
            simd |= SULIMO_SIMD_BMI2;
        }
        if (ymm_os_enabled && (ebx7 & (1U << 5))) {
            simd |= SULIMO_SIMD_AVX2;
        }

        if (eax7 >= 1U && ymm_os_enabled) {
            uint32_t eax7_1 = 0, ebx7_1 = 0, ecx7_1 = 0, edx7_1 = 0;
            __cpuid_count(7, 1, eax7_1, ebx7_1, ecx7_1, edx7_1);
            if (eax7_1 & (1U << 4)) {
                simd |= SULIMO_SIMD_AVX_VNNI;
            }
        }
    }

    prof->simd_flags = simd;
    prof->igpu_vulkan_eligible = is_intel && (prof->intel_gen >= SULIMO_GEN_ICE_TIGER);
}

/* -------------------------------------------------------------------------
 * Asymmetric Core Split (P-Core / E-Core CPU Mask Parsing)
 * ------------------------------------------------------------------------- */

static bool parse_cpulist_file(const char *path, uint64_t *mask, uint32_t *out_count) {
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return false;
    }

    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);

    if (n == 0) {
        return false;
    }
    buf[n] = '\0';

    memset(mask, 0, sizeof(uint64_t) * SULIMO_MAX_CPU_WORDS);
    uint32_t count = 0;

    char *p = buf;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r') {
            p++;
        }
        if (*p == '\0') {
            break;
        }

        char *end = NULL;
        unsigned long start = strtoul(p, &end, 10);
        if (end == p) {
            break;
        }
        unsigned long stop = start;
        if (*end == '-') {
            p = end + 1;
            stop = strtoul(p, &end, 10);
            if (end == p) {
                stop = start;
            }
        }
        p = end;

        for (unsigned long cpu = start; cpu <= stop; cpu++) {
            uint32_t word = (uint32_t)(cpu / 64UL);
            uint32_t bit  = (uint32_t)(cpu % 64UL);
            if (word < SULIMO_MAX_CPU_WORDS) {
                uint64_t bit_mask = (1ULL << bit);
                if ((mask[word] & bit_mask) == 0) {
                    mask[word] |= bit_mask;
                    count++;
                }
            }
        }
    }

    *out_count = count;
    return count > 0;
}

static void detect_cpu_topology(SulimoHwProfile *prof) {
    bool has_p = parse_cpulist_file("/sys/devices/cpu_core/cpus", prof->p_core_mask, &prof->p_core_count);
    bool has_e = parse_cpulist_file("/sys/devices/cpu_atom/cpus", prof->e_core_mask, &prof->e_core_count);

    if (!has_p) {
        if (!parse_cpulist_file("/sys/devices/system/cpu/online", prof->p_core_mask, &prof->p_core_count)) {
            long online = sysconf(_SC_NPROCESSORS_ONLN);
            if (online < 1) {
                online = 1;
            }
            uint32_t cap = (uint32_t)online;
            if (cap > SULIMO_MAX_CPU_WORDS * 64U) {
                cap = SULIMO_MAX_CPU_WORDS * 64U;
            }
            for (uint32_t c = 0; c < cap; c++) {
                prof->p_core_mask[c / 64U] |= (1ULL << (c % 64U));
            }
            prof->p_core_count = cap;
        }
        if (!has_e) {
            memset(prof->e_core_mask, 0, sizeof(prof->e_core_mask));
            prof->e_core_count = 0;
        }
    }
}

/* -------------------------------------------------------------------------
 * DRAM Bandwidth Probe (15 ms AVX2 Stream on 64 MB) & SMBIOS Type 17
 * ------------------------------------------------------------------------- */

__attribute__((target("avx2")))
static uint64_t dram_stream_avx2(const uint8_t *buf, size_t size_bytes) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();

    const size_t step = 128;
    for (size_t off = 0; off + step <= size_bytes; off += step) {
        const __m256i *p = (const __m256i *)(buf + off);
        acc0 = _mm256_xor_si256(acc0, _mm256_load_si256(p + 0));
        acc1 = _mm256_xor_si256(acc1, _mm256_load_si256(p + 1));
        acc2 = _mm256_xor_si256(acc2, _mm256_load_si256(p + 2));
        acc3 = _mm256_xor_si256(acc3, _mm256_load_si256(p + 3));
    }

    acc0 = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, acc0);
    return lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3];
}

static uint64_t dram_stream_scalar(const uint8_t *buf, size_t size_bytes) {
    const volatile uint64_t *p = (const volatile uint64_t *)buf;
    size_t n = size_bytes / sizeof(uint64_t);
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i += 4) {
        acc ^= p[i] ^ p[i + 1] ^ p[i + 2] ^ p[i + 3];
    }
    return acc;
}

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    const uint8_t     *buf;
    size_t             size_bytes;
    bool               use_avx2;
    uint64_t           target_ns;
    pthread_barrier_t *barrier;
    uint64_t           bytes_read;
} DramProbeWorkerArgs;

static void *dram_probe_worker(void *arg) {
    DramProbeWorkerArgs *w = (DramProbeWorkerArgs *)arg;

    /* Fault in every 4 KB page in this thread's slice before timing */
    volatile uint8_t *touch = (volatile uint8_t *)(uintptr_t)w->buf;
    for (size_t off = 0; off < w->size_bytes; off += 4096U) {
        touch[off] = (uint8_t)(off >> 12);
    }

    pthread_barrier_wait(w->barrier);

    uint64_t t0 = monotonic_ns();
    uint64_t t1 = t0;
    uint64_t total_bytes = 0;
    volatile uint64_t sink = 0;

    do {
        if (w->use_avx2) {
            sink ^= dram_stream_avx2(w->buf, w->size_bytes);
        } else {
            sink ^= dram_stream_scalar(w->buf, w->size_bytes);
        }
        total_bytes += w->size_bytes;
        t1 = monotonic_ns();
    } while ((t1 - t0) < w->target_ns);
    (void)sink;

    w->bytes_read = total_bytes;
    return NULL;
}

double sulimo_dram_probe_15ms(void) {
    const size_t buf_bytes = 128ULL * 1024ULL * 1024ULL;
    void *mem = mmap(NULL, buf_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        return 0.0;
    }

    uint32_t max_leaf = 0, b0 = 0, c0 = 0, d0 = 0;
    __cpuid(0, max_leaf, b0, c0, d0);
    bool use_avx2 = false;
    if (max_leaf >= 7U) {
        uint32_t a1 = 0, b1 = 0, c1 = 0, d1 = 0;
        __cpuid(1, a1, b1, c1, d1);
        if ((c1 & (1U << 27)) && ((read_xcr0() & 0x6ULL) == 0x6ULL)) {
            uint32_t eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
            __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
            use_avx2 = (ebx7 & (1U << 5)) != 0;
        }
    }

    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t n_threads = (n_onln > 0) ? (uint32_t)n_onln : 1U;
    if (n_threads > 8U) {
        n_threads = 8U;
    }

    const uint64_t target_ns = 15000000ULL; /* 15 ms */
    uint64_t total_bytes = 0;
    uint64_t t0 = 0;
    uint64_t t1 = 0;

    if (n_threads == 1U) {
        volatile uint8_t *touch = (volatile uint8_t *)mem;
        for (size_t off = 0; off < buf_bytes; off += 4096U) {
            touch[off] = (uint8_t)(off >> 12);
        }
        volatile uint64_t sink = 0;
        t0 = monotonic_ns();
        do {
            if (use_avx2) {
                sink ^= dram_stream_avx2((const uint8_t *)mem, buf_bytes);
            } else {
                sink ^= dram_stream_scalar((const uint8_t *)mem, buf_bytes);
            }
            total_bytes += buf_bytes;
            t1 = monotonic_ns();
        } while ((t1 - t0) < target_ns);
        (void)sink;
    } else {
        pthread_t threads[8];
        DramProbeWorkerArgs args[8];
        pthread_barrier_t barrier;
        if (pthread_barrier_init(&barrier, NULL, n_threads + 1U) != 0) {
            munmap(mem, buf_bytes);
            return 0.0;
        }

        size_t chunk_bytes = (buf_bytes / n_threads) & ~((size_t)4095U);
        const uint8_t *base = (const uint8_t *)mem;
        uint32_t spawned = 0;
        for (uint32_t i = 0; i < n_threads; i++) {
            args[i].buf = base + (size_t)i * chunk_bytes;
            args[i].size_bytes = chunk_bytes;
            args[i].use_avx2 = use_avx2;
            args[i].target_ns = target_ns;
            args[i].barrier = &barrier;
            args[i].bytes_read = 0;
            if (pthread_create(&threads[i], NULL, dram_probe_worker, &args[i]) != 0) {
                break;
            }
            spawned++;
        }

        if (spawned == n_threads) {
            pthread_barrier_wait(&barrier);
            t0 = monotonic_ns();
            for (uint32_t i = 0; i < spawned; i++) {
                pthread_join(threads[i], NULL);
                total_bytes += args[i].bytes_read;
            }
            t1 = monotonic_ns();
        } else {
            /* Fallback if thread creation partially failed */
            for (uint32_t i = 0; i < spawned; i++) {
                pthread_cancel(threads[i]);
                pthread_join(threads[i], NULL);
            }
            pthread_barrier_destroy(&barrier);
            munmap(mem, buf_bytes);
            return 0.0;
        }
        pthread_barrier_destroy(&barrier);
    }

    munmap(mem, buf_bytes);

    uint64_t elapsed_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
    /* bytes / ns == GB/s */
    return (double)total_bytes / (double)elapsed_ns;
}

static bool probe_smbios_type17(SulimoHwProfile *prof) {
    DIR *dir = opendir("/sys/firmware/dmi/entries");
    if (dir == NULL) {
        return false;
    }

    uint32_t populated = 0;
    bool has_sodimm = false;
    bool has_udimm = false;
    bool has_ddr5 = false;
    uint32_t max_speed_mts = 0;

    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (strncmp(ent->d_name, "17-", 3) != 0) {
            continue;
        }

        char raw_path[300];
        snprintf(raw_path, sizeof(raw_path), "/sys/firmware/dmi/entries/%s/raw", ent->d_name);
        int fd = open(raw_path, O_RDONLY);
        if (fd < 0) {
            closedir(dir);
            return false; /* Permission denied (0400) or unavailable */
        }

        uint8_t buf[256];
        ssize_t rd = read(fd, buf, sizeof(buf));
        close(fd);
        if (rd < 0x1B || buf[0] != 17) {
            continue;
        }

        uint16_t size_mb = (uint16_t)buf[0x0C] | ((uint16_t)buf[0x0D] << 8);
        if (size_mb == 0) {
            continue; /* Empty DIMM slot */
        }

        populated++;
        uint8_t form_factor = buf[0x0E];
        uint8_t mem_type    = buf[0x12];
        uint16_t speed      = (uint16_t)buf[0x15] | ((uint16_t)buf[0x16] << 8);

        if (form_factor == 0x0D) {
            has_sodimm = true;
        } else if (form_factor == 0x09) {
            has_udimm = true;
        }
        if (mem_type == 0x22) {
            has_ddr5 = true;
        }
        if (speed != 0xFFFFU && speed > max_speed_mts) {
            max_speed_mts = speed;
        }
    }
    closedir(dir);

    if (populated == 0) {
        return false;
    }

    prof->dram_probe_used = false;
    if (has_ddr5 && populated >= 2) {
        prof->dram_type = SULIMO_DRAM_DDR5_DUAL;
    } else if (has_sodimm) {
        prof->dram_type = (populated >= 2) ? SULIMO_DRAM_SODIMM_DUAL : SULIMO_DRAM_SODIMM_SINGLE;
    } else if (has_udimm || populated > 0) {
        prof->dram_type = (populated >= 2) ? SULIMO_DRAM_UDIMM_DUAL : SULIMO_DRAM_UDIMM_SINGLE;
    }

    if (max_speed_mts > 0) {
        uint32_t channels = (populated >= 2) ? 2U : 1U;
        prof->dram_bandwidth_gbps = ((double)max_speed_mts * 8.0 * (double)channels) / 1000.0;
    }
    return true;
}

static void detect_dram_topology(SulimoHwProfile *prof) {
    if (!probe_smbios_type17(prof)) {
        prof->dram_probe_used = true;
        double gbps = sulimo_dram_probe_15ms();
        prof->dram_bandwidth_gbps = gbps;

        if (gbps >= 55.0) {
            prof->dram_type = (prof->intel_gen >= SULIMO_GEN_ALDER_RAPTOR)
                              ? SULIMO_DRAM_DDR5_DUAL
                              : SULIMO_DRAM_UDIMM_DUAL;
        } else if (gbps >= 28.0) {
            prof->dram_type = SULIMO_DRAM_UDIMM_DUAL;
        } else if (gbps >= 8.0) {
            prof->dram_type = SULIMO_DRAM_SODIMM_SINGLE;
        } else {
            prof->dram_type = SULIMO_DRAM_UNKNOWN;
        }
    }

    /* Bandwidth-Capped Threading */
    uint32_t p_threads = (prof->p_core_count > 0) ? prof->p_core_count : 1U;
    bool single_channel = (prof->dram_type == SULIMO_DRAM_SODIMM_SINGLE ||
                           prof->dram_type == SULIMO_DRAM_UDIMM_SINGLE ||
                           (prof->dram_bandwidth_gbps > 0.0 && prof->dram_bandwidth_gbps < 26.0));
    if (single_channel && p_threads > 4U) {
        prof->recommended_compute_threads = 4U;
    } else {
        prof->recommended_compute_threads = p_threads;
    }
}

/* -------------------------------------------------------------------------
 * Storage, io_uring, NVMe & RAPL Sensors
 * ------------------------------------------------------------------------- */

static void detect_storage_and_sensors(const char *probe_path, SulimoHwProfile *prof) {
    const char *path = (probe_path != NULL && probe_path[0] != '\0') ? probe_path : ".";

    struct statfs sfs;
    if (statfs(path, &sfs) == 0) {
        if ((unsigned long)sfs.f_type == EXT4_SUPER_MAGIC) {
            prof->fs_type = SULIMO_FS_EXT4;
        } else if ((unsigned long)sfs.f_type == BTRFS_SUPER_MAGIC) {
            prof->fs_type = SULIMO_FS_BTRFS;
        } else {
            prof->fs_type = SULIMO_FS_OTHER;
        }
    } else {
        prof->fs_type = SULIMO_FS_UNKNOWN;
    }

    struct statx stx;
    memset(&stx, 0, sizeof(stx));
    if (syscall(__NR_statx, AT_FDCWD, path, AT_STATX_SYNC_AS_STAT, STATX_DIOALIGN, &stx) == 0) {
        if ((stx.stx_mask & STATX_DIOALIGN) != 0 && stx.stx_dio_offset_align > 0) {
            prof->dio_align_bytes = stx.stx_dio_offset_align;
        }
    }
    if (prof->dio_align_bytes == 0 &&
        (prof->fs_type == SULIMO_FS_EXT4 || prof->fs_type == SULIMO_FS_BTRFS)) {
        prof->dio_align_bytes = 4096U;
    }

    prof->fiemap_available = (prof->fs_type == SULIMO_FS_EXT4 || prof->fs_type == SULIMO_FS_BTRFS);
    prof->ficlonerange_available = (prof->fs_type == SULIMO_FS_BTRFS);

    /* Probe io_uring_setup (detects seccomp EPERM/ENOSYS in containers/Flatpak) */
    uint32_t uring_params[32];
    memset(uring_params, 0, sizeof(uring_params));
    long ring_fd = syscall(__NR_io_uring_setup, 2U, uring_params);
    if (ring_fd >= 0) {
        close((int)ring_fd);
        prof->io_uring_available = true;
    } else {
        prof->io_uring_available = false;
    }

    /* NVMe temperature (/sys/class/nvme/nvmeX/hwmonY/temp1_input) */
    prof->nvme_temp_mc = -1;
    DIR *nvme_dir = opendir("/sys/class/nvme");
    if (nvme_dir != NULL) {
        struct dirent *nv_ent;
        while ((nv_ent = readdir(nvme_dir)) != NULL && prof->nvme_temp_mc < 0) {
            if (strncmp(nv_ent->d_name, "nvme", 4) != 0) {
                continue;
            }
            char hwmon_base[320];
            snprintf(hwmon_base, sizeof(hwmon_base), "/sys/class/nvme/%s", nv_ent->d_name);
            DIR *sub = opendir(hwmon_base);
            if (sub == NULL) {
                continue;
            }
            struct dirent *hw_ent;
            while ((hw_ent = readdir(sub)) != NULL) {
                if (strncmp(hw_ent->d_name, "hwmon", 5) != 0) {
                    continue;
                }
                char temp_path[640];
                int written = snprintf(temp_path, sizeof(temp_path), "%s/%s/temp1_input",
                                       hwmon_base, hw_ent->d_name);
                if (written < 0 || (size_t)written >= sizeof(temp_path)) {
                    continue;
                }
                FILE *tf = fopen(temp_path, "r");
                if (tf != NULL) {
                    int val = -1;
                    if (fscanf(tf, "%d", &val) == 1 && val >= 0) {
                        prof->nvme_temp_mc = val;
                    }
                    fclose(tf);
                    if (prof->nvme_temp_mc >= 0) {
                        break;
                    }
                }
            }
            closedir(sub);
        }
        closedir(nvme_dir);
    }

    /* Intel RAPL power (graceful fallback to 0 on 0400 permission denied) */
    prof->rapl_power_uw = 0;
    const char *rapl_path = "/sys/class/powercap/intel-rapl:0/energy_uj";
    FILE *rf = fopen(rapl_path, "r");
    if (rf != NULL) {
        unsigned long long e1 = 0, e2 = 0;
        if (fscanf(rf, "%llu", &e1) == 1) {
            fclose(rf);
            struct timespec req = { .tv_sec = 0, .tv_nsec = 1000000L }; /* 1 ms */
            nanosleep(&req, NULL);
            rf = fopen(rapl_path, "r");
            if (rf != NULL) {
                if (fscanf(rf, "%llu", &e2) == 1 && e2 >= e1) {
                    prof->rapl_power_uw = (uint64_t)((e2 - e1) * 1000ULL);
                }
                fclose(rf);
            }
        } else {
            fclose(rf);
        }
    }
}

/* -------------------------------------------------------------------------
 * Public HAL API
 * ------------------------------------------------------------------------- */

int sulimo_hal_probe(const char *probe_path, SulimoHwProfile *out_profile) {
    if (out_profile == NULL) {
        return -EINVAL;
    }

    memset(out_profile, 0, sizeof(*out_profile));
    out_profile->abi_version = SULIMO_ABI_VERSION;
    out_profile->nvme_temp_mc = -1;

    detect_cpuid_features(out_profile);
    detect_cpu_topology(out_profile);
    detect_dram_topology(out_profile);
    detect_storage_and_sensors(probe_path, out_profile);

    return 0;
}

int sulimo_pin_thread_mask(const uint64_t *cpu_mask, size_t mask_words) {
    if (cpu_mask == NULL || mask_words == 0) {
        return -EINVAL;
    }

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    size_t words = (mask_words < SULIMO_MAX_CPU_WORDS) ? mask_words : SULIMO_MAX_CPU_WORDS;
    for (size_t w = 0; w < words; w++) {
        uint64_t m = cpu_mask[w];
        while (m != 0) {
            int bit = __builtin_ctzll(m);
            int cpu = (int)(w * 64U + (size_t)bit);
            if (cpu < CPU_SETSIZE) {
                CPU_SET(cpu, &cpuset);
            }
            m &= (m - 1ULL);
        }
    }

    if (CPU_COUNT(&cpuset) == 0) {
        return -EINVAL;
    }

    if (sched_setaffinity(0, sizeof(cpuset), &cpuset) != 0) {
        return -errno;
    }
    return 0;
}
