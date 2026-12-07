#include "sulimo-abi.h"

#include <cpuid.h>
#include <immintrin.h>
#include <linux/futex.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* -------------------------------------------------------------------------
 * Quantization Block Definitions (GGML-compatible + Anti-4K Stride)
 * ------------------------------------------------------------------------- */

#define QK_K 256U
#define QK8_0 32U

typedef struct __attribute__((packed)) {
    uint16_t d;          /* fp16 super-block scale */
    uint16_t dmin;       /* fp16 super-block min */
    uint8_t  scales[12]; /* 6-bit packed scales & mins for 8 sub-blocks */
    uint8_t  qs[128];    /* 256 4-bit weights (low/high nibbles) */
} SulimoBlockQ4K;

typedef struct __attribute__((packed)) {
    uint16_t d;          /* fp16 block scale */
    int8_t   qs[32];     /* 32 int8 weights */
} SulimoBlockQ8_0;

_Static_assert(sizeof(SulimoBlockQ4K) == 144, "SulimoBlockQ4K must be 144 bytes");
_Static_assert(sizeof(SulimoBlockQ8_0) == 34, "SulimoBlockQ8_0 must be 34 bytes");

/* -------------------------------------------------------------------------
 * Runtime CPUID Feature Cache (Never execute illegal ISA on Haswell)
 * ------------------------------------------------------------------------- */

static atomic_int g_isa_level = ATOMIC_VAR_INIT(0);
/* 1 = scalar, 2 = avx2+fma, 3 = avx2+fma+avxvnni */

static int detect_isa_level(void) {
    int cached = atomic_load_explicit(&g_isa_level, memory_order_relaxed);
    if (cached != 0) {
        return cached;
    }

    uint32_t max_leaf = 0, b0 = 0, c0 = 0, d0 = 0;
    __cpuid(0, max_leaf, b0, c0, d0);

    int level = 1;
    if (max_leaf >= 7U) {
        uint32_t a1 = 0, b1 = 0, c1 = 0, d1 = 0;
        __cpuid(1, a1, b1, c1, d1);

        bool osxsave = (c1 & (1U << 27)) != 0;
        bool fma = (c1 & (1U << 12)) != 0;
        bool ymm_ok = false;
        if (osxsave) {
            uint32_t lo = 0, hi = 0;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            ymm_ok = (lo & 0x6U) == 0x6U;
        }

        if (ymm_ok && fma) {
            uint32_t a7 = 0, b7 = 0, c7 = 0, d7 = 0;
            __cpuid_count(7, 0, a7, b7, c7, d7);
            if (b7 & (1U << 5)) {
                level = 2; /* AVX2 + FMA */
                if (a7 >= 1U) {
                    uint32_t a7_1 = 0, b7_1 = 0, c7_1 = 0, d7_1 = 0;
                    __cpuid_count(7, 1, a7_1, b7_1, c7_1, d7_1);
                    if (a7_1 & (1U << 4)) {
                        level = 3; /* AVX-VNNI */
                    }
                }
            }
        }
    }

    atomic_store_explicit(&g_isa_level, level, memory_order_relaxed);
    return level;
}

/* -------------------------------------------------------------------------
 * Portable FP16 <-> FP32 & Q4_K Scale Unpacking Helpers
 * ------------------------------------------------------------------------- */

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;

    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 127U - 14U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFU;

    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;
        }
        uint32_t full_mant = mant | 0x00800000U;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t sub = full_mant >> shift;
        uint32_t rem = full_mant & ((1U << shift) - 1U);
        uint32_t half = 1U << (shift - 1U);
        if (rem > half || (rem == half && (sub & 1U))) {
            sub++;
        }
        return (uint16_t)(sign | sub);
    }
    if (exp >= 31) {
        if ((x & 0x7FFFFFFFU) > 0x7F800000U) {
            return (uint16_t)(sign | 0x7E00U); /* NaN */
        }
        return (uint16_t)(sign | 0x7C00U); /* Inf */
    }
    uint32_t res = sign | ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (res & 1U))) {
        res++;
    }
    return (uint16_t)res;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63U;
        *m = q[j + 4] & 63U;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum_avx2(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

/* -------------------------------------------------------------------------
 * Row Dequantization & Activation Quantization Helpers
 * ------------------------------------------------------------------------- */

void sulimo_dequant_q4_k_row(const void * restrict src, float * restrict dst, uint32_t cols) {
    const SulimoBlockQ4K *blocks = (const SulimoBlockQ4K *)src;
    uint32_t nb = cols / QK_K;

    for (uint32_t b = 0; b < nb; b++) {
        const float d = fp16_to_fp32(blocks[b].d);
        const float dmin = fp16_to_fp32(blocks[b].dmin);
        const uint8_t *q = blocks[b].qs;
        float *out = dst + (size_t)b * QK_K;

        for (int j = 0; j < 4; j++) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * j, blocks[b].scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, blocks[b].scales, &sc1, &m1);

            const float d0 = d * (float)sc0;
            const float min0 = dmin * (float)m0;
            const float d1 = d * (float)sc1;
            const float min1 = dmin * (float)m1;

            const uint8_t *qj = q + j * 32;
            for (int l = 0; l < 32; l++) {
                out[j * 64 + l]      = d0 * (float)(qj[l] & 0x0FU) - min0;
                out[j * 64 + 32 + l] = d1 * (float)(qj[l] >> 4) - min1;
            }
        }
    }
}

void sulimo_quantize_q8_0_row(const float * restrict src, int8_t * restrict dst_q,
                              float * restrict dst_scales, uint32_t cols) {
    if (src == NULL || dst_q == NULL || dst_scales == NULL || cols < QK8_0) {
        return;
    }
    uint32_t nb = cols / QK8_0;
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = src + (size_t)b * QK8_0;
        int8_t *qb = dst_q + (size_t)b * QK8_0;

        float amax = 0.0f;
        for (uint32_t i = 0; i < QK8_0; i++) {
            float av = fabsf(xb[i]);
            if (av > amax) {
                amax = av;
            }
        }
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_scale = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_scales[b] = scale;

        for (uint32_t i = 0; i < QK8_0; i++) {
            int32_t v = (int32_t)lrintf(xb[i] * inv_scale);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
}

void sulimo_quantize_q8_0_row_imatrix(const float * restrict src, int8_t * restrict dst_q,
                                      float * restrict dst_scales, uint32_t cols,
                                      const float * restrict imatrix_weights) {
    if (imatrix_weights == NULL) {
        sulimo_quantize_q8_0_row(src, dst_q, dst_scales, cols);
        return;
    }
    if (src == NULL || dst_q == NULL || dst_scales == NULL || cols < QK8_0) {
        return;
    }
    uint32_t nb = cols / QK8_0;
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = src + (size_t)b * QK8_0;
        const float *wb = imatrix_weights + (size_t)b * QK8_0;
        int8_t *qb = dst_q + (size_t)b * QK8_0;

        float amax = 0.0f;
        for (uint32_t i = 0; i < QK8_0; i++) {
            float av = fabsf(xb[i]);
            if (av > amax) {
                amax = av;
            }
        }
        if (amax <= 0.0f) {
            dst_scales[b] = 0.0f;
            memset(qb, 0, QK8_0);
            continue;
        }

        float scale = amax / 127.0f;
        for (int iter = 0; iter < 2; iter++) {
            float inv_scale = 1.0f / scale;
            double sum_wqx = 0.0;
            double sum_wqq = 0.0;
            for (uint32_t i = 0; i < QK8_0; i++) {
                int32_t q = (int32_t)lrintf(xb[i] * inv_scale);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qb[i] = (int8_t)q;
                double w = (wb[i] > 1e-8f) ? (double)wb[i] : 1e-8;
                sum_wqx += w * (double)q * (double)xb[i];
                sum_wqq += w * (double)q * (double)q;
            }
            if (sum_wqq > 0.0 && sum_wqx > 0.0) {
                scale = (float)(sum_wqx / sum_wqq);
            }
        }
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst_scales[b] = scale;
        for (uint32_t i = 0; i < QK8_0; i++) {
            int32_t q = (int32_t)lrintf(xb[i] * inv_scale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qb[i] = (int8_t)q;
        }
    }
}

void sulimo_quantize_q4_k_row(const float *src, uint8_t *dst, uint32_t k,
                              const float *imatrix_weights) {
    if (src == NULL || dst == NULL || k < QK_K) {
        return;
    }

    SulimoBlockQ4K *blocks = (SulimoBlockQ4K *)dst;
    const uint32_t nb = k / QK_K;

    for (uint32_t b = 0; b < nb; b++) {
        const float *xb_base = src + (size_t)b * QK_K;
        const float *wb_base = (imatrix_weights != NULL)
                               ? (imatrix_weights + (size_t)b * QK_K)
                               : NULL;
        SulimoBlockQ4K *blk = &blocks[b];

        float sub_scales[8];
        float sub_mins[8];
        uint8_t sc6[8];
        uint8_t m6[8];

        float max_scale = 0.0f;
        float max_min = 0.0f;

        for (int j = 0; j < 8; j++) {
            const float *xb = xb_base + j * 32;
            const float *wb = (wb_base != NULL) ? (wb_base + j * 32) : NULL;

            float min_val = 0.0f;
            float max_val = xb[0];
            for (int l = 0; l < 32; l++) {
                if (xb[l] < min_val) min_val = xb[l];
                if (xb[l] > max_val) max_val = xb[l];
            }

            float scale = (max_val - min_val) / 15.0f;
            float min_v = min_val; /* <= 0.0f */

            if (wb != NULL && scale > 0.0f) {
                for (int iter = 0; iter < 2; iter++) {
                    float inv_scale = 1.0f / scale;
                    double W = 0.0, Sq = 0.0, Sqq = 0.0, Sx = 0.0, Sqx = 0.0;
                    for (int l = 0; l < 32; l++) {
                        int32_t q = (int32_t)lrintf((xb[l] - min_v) * inv_scale);
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                        double w = (wb[l] > 1e-8f) ? (double)wb[l] : 1e-8;
                        double qd = (double)q;
                        double xd = (double)xb[l];
                        W   += w;
                        Sq  += w * qd;
                        Sqq += w * qd * qd;
                        Sx  += w * xd;
                        Sqx += w * qd * xd;
                    }
                    double denom = W * Sqq - Sq * Sq;
                    if (denom > 1e-12) {
                        double new_scale = (W * Sqx - Sq * Sx) / denom;
                        double new_min   = (Sqq * Sx - Sq * Sqx) / denom;
                        if (new_min > 0.0) {
                            new_min = 0.0;
                            if (Sqq > 0.0) {
                                new_scale = Sqx / Sqq;
                            }
                        }
                        if (new_scale > 0.0) {
                            scale = (float)new_scale;
                            min_v = (float)new_min;
                        }
                    }
                }
            }

            float neg_min = (min_v < 0.0f) ? -min_v : 0.0f;
            sub_scales[j] = (scale > 0.0f) ? scale : 0.0f;
            sub_mins[j] = neg_min;
            if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
            if (sub_mins[j] > max_min) max_min = sub_mins[j];
        }

        float d = (max_scale > 0.0f) ? (max_scale / 63.0f) : 0.0f;
        float dmin = (max_min > 0.0f) ? (max_min / 63.0f) : 0.0f;
        blk->d = fp32_to_fp16(d);
        blk->dmin = fp32_to_fp16(dmin);

        float d_f = fp16_to_fp32(blk->d);
        float dmin_f = fp16_to_fp32(blk->dmin);
        float inv_d = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
        float inv_dmin = (dmin_f > 0.0f) ? (1.0f / dmin_f) : 0.0f;

        for (int j = 0; j < 8; j++) {
            int32_t s = (int32_t)lrintf(sub_scales[j] * inv_d);
            int32_t m = (int32_t)lrintf(sub_mins[j] * inv_dmin);
            if (s < 0) s = 0;
            if (s > 63) s = 63;
            if (m < 0) m = 0;
            if (m > 63) m = 63;
            sc6[j] = (uint8_t)s;
            m6[j] = (uint8_t)m;
        }

        for (int j = 0; j < 4; j++) {
            blk->scales[j]     = sc6[j] & 63U;
            blk->scales[j + 4] = m6[j]  & 63U;
        }
        for (int j = 4; j < 8; j++) {
            blk->scales[j - 4] |= (uint8_t)((sc6[j] >> 4) << 6);
            blk->scales[j]     |= (uint8_t)((m6[j]  >> 4) << 6);
            blk->scales[j + 4]  = (uint8_t)((sc6[j] & 0x0FU) | ((m6[j] & 0x0FU) << 4));
        }

        for (int j = 0; j < 4; j++) {
            const float *xb0 = xb_base + j * 64;
            const float *xb1 = xb0 + 32;
            const float d0 = d_f * (float)sc6[2 * j];
            const float min0 = dmin_f * (float)m6[2 * j];
            const float d1 = d_f * (float)sc6[2 * j + 1];
            const float min1 = dmin_f * (float)m6[2 * j + 1];
            const float inv_d0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            const float inv_d1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;

            uint8_t *qj = blk->qs + j * 32;
            for (int l = 0; l < 32; l++) {
                int32_t q0 = (inv_d0 > 0.0f) ? (int32_t)lrintf((xb0[l] + min0) * inv_d0) : 0;
                int32_t q1 = (inv_d1 > 0.0f) ? (int32_t)lrintf((xb1[l] + min1) * inv_d1) : 0;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                qj[l] = (uint8_t)((uint32_t)q0 | ((uint32_t)q1 << 4));
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Hybrid Spin-Wait (_mm_pause() 200 us before futex)
 * ------------------------------------------------------------------------- */

void sulimo_hybrid_spin_wait(atomic_uint *flag, uint32_t expected) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (;;) {
        if (atomic_load_explicit(flag, memory_order_acquire) != expected) {
            return;
        }
        for (int i = 0; i < 64; i++) {
            _mm_pause();
        }
        if (atomic_load_explicit(flag, memory_order_acquire) != expected) {
            return;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        uint64_t elapsed_ns = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL +
                              (uint64_t)(t1.tv_nsec - t0.tv_nsec);
        if (elapsed_ns >= 200000ULL) { /* 200 us */
            syscall(SYS_futex, (uint32_t *)flag, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
        }
    }
}

/* -------------------------------------------------------------------------
 * 1. Q4_K Anti-4K-Aliasing + L1d 32 KB Tile-Blocking GEMV
 * ------------------------------------------------------------------------- */

#define L1D_TILE_BLOCKS 16U /* 16 * 256 = 4096 floats = 16 KB (fits in 32 KB L1d) */

__attribute__((target("avx2,fma")))
static inline float q4k_block_dot_avx2(const SulimoBlockQ4K *blk, const float *x) {
    const float d = fp16_to_fp32(blk->d);
    const float dmin = fp16_to_fp32(blk->dmin);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    __m256 acc_pos = _mm256_setzero_ps();
    float sum_min = 0.0f;

    for (int j = 0; j < 4; j++) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        get_scale_min_k4(2 * j, blk->scales, &sc0, &m0);
        get_scale_min_k4(2 * j + 1, blk->scales, &sc1, &m1);

        const __m256 v_d0 = _mm256_set1_ps(d * (float)sc0);
        const __m256 v_d1 = _mm256_set1_ps(d * (float)sc1);
        const float min0 = dmin * (float)m0;
        const float min1 = dmin * (float)m1;

        const uint8_t *qj = blk->qs + j * 32;
        const float *xj0 = x + j * 64;
        const float *xj1 = xj0 + 32;

        /* Load 32 bytes -> 32 low nibbles and 32 high nibbles */
        __m256i bytes = _mm256_loadu_si256((const __m256i *)qj);
        __m256i q_lo = _mm256_and_si256(bytes, mask_lo);
        __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask_lo);

        __m256 xsum0 = _mm256_setzero_ps();
        __m256 xsum1 = _mm256_setzero_ps();
        __m256 qx0 = _mm256_setzero_ps();
        __m256 qx1 = _mm256_setzero_ps();

        /* Process 4 x 8 floats for low nibbles & high nibbles */
        for (int k = 0; k < 4; k++) {
            __m128i lo_128 = (k < 2) ? _mm256_castsi256_si128(q_lo)
                                     : _mm256_extracti128_si256(q_lo, 1);
            __m128i hi_128 = (k < 2) ? _mm256_castsi256_si128(q_hi)
                                     : _mm256_extracti128_si256(q_hi, 1);
            if ((k & 1) != 0) {
                lo_128 = _mm_srli_si128(lo_128, 8);
                hi_128 = _mm_srli_si128(hi_128, 8);
            }

            __m256 fq0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_128));
            __m256 fq1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_128));

            __m256 vx0 = _mm256_loadu_ps(xj0 + k * 8);
            __m256 vx1 = _mm256_loadu_ps(xj1 + k * 8);

            qx0 = _mm256_fmadd_ps(fq0, vx0, qx0);
            qx1 = _mm256_fmadd_ps(fq1, vx1, qx1);
            xsum0 = _mm256_add_ps(xsum0, vx0);
            xsum1 = _mm256_add_ps(xsum1, vx1);
        }

        acc_pos = _mm256_fmadd_ps(v_d0, qx0, acc_pos);
        acc_pos = _mm256_fmadd_ps(v_d1, qx1, acc_pos);
        sum_min += min0 * hsum_avx2(xsum0) + min1 * hsum_avx2(xsum1);
    }

    return hsum_avx2(acc_pos) - sum_min;
}

__attribute__((target("avx2,fma")))
static void gemv_q4_k_anti4k_avx2(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    const uint32_t n_blocks = cols / QK_K;
    const size_t row_stride = (stride_bytes >= n_blocks * sizeof(SulimoBlockQ4K))
                              ? (size_t)stride_bytes
                              : (size_t)n_blocks * sizeof(SulimoBlockQ4K);
    const uint8_t *w_base = (const uint8_t *)weights;

    memset(y, 0, sizeof(float) * rows);

    /* L1d 32 KB Tile-Blocking over cols, 4-row micro-tiling */
    for (uint32_t b_start = 0; b_start < n_blocks; b_start += L1D_TILE_BLOCKS) {
        uint32_t b_end = b_start + L1D_TILE_BLOCKS;
        if (b_end > n_blocks) {
            b_end = n_blocks;
        }

        uint32_t r = 0;
        for (; r + 4 <= rows; r += 4) {
            const SulimoBlockQ4K *row0 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 0) * row_stride);
            const SulimoBlockQ4K *row1 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 1) * row_stride);
            const SulimoBlockQ4K *row2 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 2) * row_stride);
            const SulimoBlockQ4K *row3 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 3) * row_stride);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t b = b_start; b < b_end; b++) {
                if (b + 2 < b_end) {
                    _mm_prefetch((const char *)(row0 + b + 2), _MM_HINT_NTA);
                    _mm_prefetch((const char *)(row1 + b + 2), _MM_HINT_NTA);
                    _mm_prefetch((const char *)(row2 + b + 2), _MM_HINT_NTA);
                    _mm_prefetch((const char *)(row3 + b + 2), _MM_HINT_NTA);
                }
                const float *xb = x + (size_t)b * QK_K;
                s0 += q4k_block_dot_avx2(&row0[b], xb);
                s1 += q4k_block_dot_avx2(&row1[b], xb);
                s2 += q4k_block_dot_avx2(&row2[b], xb);
                s3 += q4k_block_dot_avx2(&row3[b], xb);
            }
            y[r + 0] += s0;
            y[r + 1] += s1;
            y[r + 2] += s2;
            y[r + 3] += s3;
        }

        for (; r < rows; r++) {
            const SulimoBlockQ4K *row = (const SulimoBlockQ4K *)(w_base + (size_t)r * row_stride);
            float s = 0.0f;
            for (uint32_t b = b_start; b < b_end; b++) {
                if (b + 2 < b_end) {
                    _mm_prefetch((const char *)(row + b + 2), _MM_HINT_NTA);
                }
                s += q4k_block_dot_avx2(&row[b], x + (size_t)b * QK_K);
            }
            y[r] += s;
        }
    }
}

static void gemv_q4_k_anti4k_scalar(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    const uint32_t n_blocks = cols / QK_K;
    const size_t row_stride = (stride_bytes >= n_blocks * sizeof(SulimoBlockQ4K))
                              ? (size_t)stride_bytes
                              : (size_t)n_blocks * sizeof(SulimoBlockQ4K);
    const uint8_t *w_base = (const uint8_t *)weights;

    for (uint32_t r = 0; r < rows; r++) {
        const SulimoBlockQ4K *blocks = (const SulimoBlockQ4K *)(w_base + (size_t)r * row_stride);
        float row_sum = 0.0f;
        for (uint32_t b = 0; b < n_blocks; b++) {
            const float d = fp16_to_fp32(blocks[b].d);
            const float dmin = fp16_to_fp32(blocks[b].dmin);
            const float *xb = x + (size_t)b * QK_K;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * j, blocks[b].scales, &sc0, &m0);
                get_scale_min_k4(2 * j + 1, blocks[b].scales, &sc1, &m1);
                const float d0 = d * (float)sc0, min0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                const uint8_t *qj = blocks[b].qs + j * 32;
                for (int l = 0; l < 32; l++) {
                    row_sum += (d0 * (float)(qj[l] & 0x0FU) - min0) * xb[j * 64 + l];
                    row_sum += (d1 * (float)(qj[l] >> 4) - min1) * xb[j * 64 + 32 + l];
                }
            }
        }
        y[r] = row_sum;
    }
}

void sulimo_gemv_q4_k_anti4k(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    if (weights == NULL || x == NULL || y == NULL || rows == 0 || cols == 0) {
        return;
    }
    if (detect_isa_level() >= 2) {
        gemv_q4_k_anti4k_avx2(weights, x, y, rows, cols, stride_bytes);
    } else {
        gemv_q4_k_anti4k_scalar(weights, x, y, rows, cols, stride_bytes);
    }
}

/* -------------------------------------------------------------------------
 * 2. Q4_K AVX-VNNI GEMV (_mm256_dpbusd_avx_epi32) + AVX2 Fallback
 * ------------------------------------------------------------------------- */

__attribute__((target("avx2,fma,avxvnni")))
static void gemv_vnni_q4_k_impl(
    const void * restrict weights,
    const int8_t * restrict x_q8,
    const float * restrict x_scales,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    const uint32_t n_blocks = cols / QK_K;
    const size_t row_stride = (stride_bytes >= n_blocks * sizeof(SulimoBlockQ4K))
                              ? (size_t)stride_bytes
                              : (size_t)n_blocks * sizeof(SulimoBlockQ4K);
    const uint8_t *w_base = (const uint8_t *)weights;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);

    uint32_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const SulimoBlockQ4K *b0 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 0) * row_stride);
        const SulimoBlockQ4K *b1 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 1) * row_stride);
        const SulimoBlockQ4K *b2 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 2) * row_stride);
        const SulimoBlockQ4K *b3 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 3) * row_stride);

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (uint32_t b = 0; b < n_blocks; b++) {
            if (b + 2 < n_blocks) {
                _mm_prefetch((const char *)(b0 + b + 2), _MM_HINT_NTA);
                _mm_prefetch((const char *)(b1 + b + 2), _MM_HINT_NTA);
                _mm_prefetch((const char *)(b2 + b + 2), _MM_HINT_NTA);
                _mm_prefetch((const char *)(b3 + b + 2), _MM_HINT_NTA);
            }

            const float d_arr[4] = {
                fp16_to_fp32(b0[b].d),
                fp16_to_fp32(b1[b].d),
                fp16_to_fp32(b2[b].d),
                fp16_to_fp32(b3[b].d)
            };
            const float dmin_arr[4] = {
                fp16_to_fp32(b0[b].dmin),
                fp16_to_fp32(b1[b].dmin),
                fp16_to_fp32(b2[b].dmin),
                fp16_to_fp32(b3[b].dmin)
            };

            const int8_t *xb = x_q8 + (size_t)b * QK_K;
            const float *xs = x_scales + (size_t)b * 8U;
            const SulimoBlockQ4K *blk_ptrs[4] = { &b0[b], &b1[b], &b2[b], &b3[b] };
            __m256 *accs[4] = { &acc0, &acc1, &acc2, &acc3 };

            for (int j = 0; j < 4; j++) {
                const float xs0 = xs[2 * j];
                const float xs1 = xs[2 * j + 1];

                __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xb + j * 64));
                __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xb + j * 64 + 32));
                __m256i sumx0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones_u8, vx0);
                __m256i sumx1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones_u8, vx1);
                __m256 f_xs_sumx0 = _mm256_mul_ps(_mm256_set1_ps(xs0), _mm256_cvtepi32_ps(sumx0));
                __m256 f_xs_sumx1 = _mm256_mul_ps(_mm256_set1_ps(xs1), _mm256_cvtepi32_ps(sumx1));

                for (int k = 0; k < 4; k++) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * j, blk_ptrs[k]->scales, &sc0, &m0);
                    get_scale_min_k4(2 * j + 1, blk_ptrs[k]->scales, &sc1, &m1);

                    const uint8_t *qj = blk_ptrs[k]->qs + j * 32;
                    __m256i bytes = _mm256_loadu_si256((const __m256i *)qj);
                    __m256i q_lo = _mm256_and_si256(bytes, mask_lo);
                    __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask_lo);

                    __m256i dot0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q_lo, vx0);
                    __m256i dot1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q_hi, vx1);

                    __m256 a = *accs[k];
                    a = _mm256_fmadd_ps(_mm256_set1_ps(xs0 * d_arr[k] * (float)sc0),
                                        _mm256_cvtepi32_ps(dot0), a);
                    a = _mm256_fnmadd_ps(_mm256_set1_ps(dmin_arr[k] * (float)m0),
                                         f_xs_sumx0, a);
                    a = _mm256_fmadd_ps(_mm256_set1_ps(xs1 * d_arr[k] * (float)sc1),
                                        _mm256_cvtepi32_ps(dot1), a);
                    a = _mm256_fnmadd_ps(_mm256_set1_ps(dmin_arr[k] * (float)m1),
                                         f_xs_sumx1, a);
                    *accs[k] = a;
                }
            }
        }

        y[r + 0] = hsum_avx2(acc0);
        y[r + 1] = hsum_avx2(acc1);
        y[r + 2] = hsum_avx2(acc2);
        y[r + 3] = hsum_avx2(acc3);
    }

    for (; r < rows; r++) {
        const SulimoBlockQ4K *blocks = (const SulimoBlockQ4K *)(w_base + (size_t)r * row_stride);
        __m256 acc = _mm256_setzero_ps();

        for (uint32_t b = 0; b < n_blocks; b++) {
            if (b + 2 < n_blocks) {
                _mm_prefetch((const char *)(blocks + b + 2), _MM_HINT_NTA);
            }
            const float d = fp16_to_fp32(blocks[b].d);
            const float dmin = fp16_to_fp32(blocks[b].dmin);
            const int8_t *xb = x_q8 + (size_t)b * QK_K;
            const float *xs = x_scales + (size_t)b * 8U;

            for (int j = 0; j < 4; j++) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * j, blocks[b].scales, &sc0, &m0);
                get_scale_min_k4(2 * j + 1, blocks[b].scales, &sc1, &m1);

                const uint8_t *qj = blocks[b].qs + j * 32;
                __m256i bytes = _mm256_loadu_si256((const __m256i *)qj);
                __m256i q_lo = _mm256_and_si256(bytes, mask_lo);
                __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask_lo);

                __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xb + j * 64));
                __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xb + j * 64 + 32));

                __m256i dot0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q_lo, vx0);
                __m256i dot1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q_hi, vx1);
                __m256i sumx0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones_u8, vx0);
                __m256i sumx1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones_u8, vx1);

                const float xs0 = xs[2 * j];
                const float xs1 = xs[2 * j + 1];
                acc = _mm256_fmadd_ps(_mm256_set1_ps(xs0 * d * (float)sc0),
                                      _mm256_cvtepi32_ps(dot0), acc);
                acc = _mm256_fnmadd_ps(_mm256_set1_ps(xs0 * dmin * (float)m0),
                                       _mm256_cvtepi32_ps(sumx0), acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(xs1 * d * (float)sc1),
                                      _mm256_cvtepi32_ps(dot1), acc);
                acc = _mm256_fnmadd_ps(_mm256_set1_ps(xs1 * dmin * (float)m1),
                                       _mm256_cvtepi32_ps(sumx1), acc);
            }
        }
        y[r] = hsum_avx2(acc);
    }
}

__attribute__((target("avx2,fma")))
static void gemv_vnni_q4_k_avx2_fallback(
    const void * restrict weights,
    const int8_t * restrict x_q8,
    const float * restrict x_scales,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    const uint32_t n_blocks = cols / QK_K;
    const size_t row_stride = (stride_bytes >= n_blocks * sizeof(SulimoBlockQ4K))
                              ? (size_t)stride_bytes
                              : (size_t)n_blocks * sizeof(SulimoBlockQ4K);
    const uint8_t *w_base = (const uint8_t *)weights;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones_16 = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(1);

    uint32_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const SulimoBlockQ4K *b0 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 0) * row_stride);
        const SulimoBlockQ4K *b1 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 1) * row_stride);
        const SulimoBlockQ4K *b2 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 2) * row_stride);
        const SulimoBlockQ4K *b3 = (const SulimoBlockQ4K *)(w_base + (size_t)(r + 3) * row_stride);

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (uint32_t b = 0; b < n_blocks; b++) {
            if (b + 2 < n_blocks) {
                _mm_prefetch((const char *)(b0 + b + 2), _MM_HINT_NTA);
                _mm_prefetch((const char *)(b1 + b + 2), _MM_HINT_NTA);
                _mm_prefetch((const char *)(b2 + b + 2), _MM_HINT_NTA);
                _mm_prefetch((const char *)(b3 + b + 2), _MM_HINT_NTA);
            }

            const float d_arr[4] = {
                fp16_to_fp32(b0[b].d),
                fp16_to_fp32(b1[b].d),
                fp16_to_fp32(b2[b].d),
                fp16_to_fp32(b3[b].d)
            };
            const float dmin_arr[4] = {
                fp16_to_fp32(b0[b].dmin),
                fp16_to_fp32(b1[b].dmin),
                fp16_to_fp32(b2[b].dmin),
                fp16_to_fp32(b3[b].dmin)
            };

            const int8_t *xb = x_q8 + (size_t)b * QK_K;
            const float *xs = x_scales + (size_t)b * 8U;
            const SulimoBlockQ4K *blk_ptrs[4] = { &b0[b], &b1[b], &b2[b], &b3[b] };
            __m256 *accs[4] = { &acc0, &acc1, &acc2, &acc3 };

            for (int j = 0; j < 4; j++) {
                const float xs0 = xs[2 * j];
                const float xs1 = xs[2 * j + 1];

                __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xb + j * 64));
                __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xb + j * 64 + 32));
                __m256i sumx0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx0), ones_16);
                __m256i sumx1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx1), ones_16);
                __m256 f_xs_sumx0 = _mm256_mul_ps(_mm256_set1_ps(xs0), _mm256_cvtepi32_ps(sumx0));
                __m256 f_xs_sumx1 = _mm256_mul_ps(_mm256_set1_ps(xs1), _mm256_cvtepi32_ps(sumx1));

                for (int k = 0; k < 4; k++) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * j, blk_ptrs[k]->scales, &sc0, &m0);
                    get_scale_min_k4(2 * j + 1, blk_ptrs[k]->scales, &sc1, &m1);

                    const uint8_t *qj = blk_ptrs[k]->qs + j * 32;
                    __m256i bytes = _mm256_loadu_si256((const __m256i *)qj);
                    __m256i q_lo = _mm256_and_si256(bytes, mask_lo);
                    __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask_lo);

                    __m256i dot0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vx0), ones_16);
                    __m256i dot1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, vx1), ones_16);

                    __m256 a = *accs[k];
                    a = _mm256_fmadd_ps(_mm256_set1_ps(xs0 * d_arr[k] * (float)sc0),
                                        _mm256_cvtepi32_ps(dot0), a);
                    a = _mm256_fnmadd_ps(_mm256_set1_ps(dmin_arr[k] * (float)m0),
                                         f_xs_sumx0, a);
                    a = _mm256_fmadd_ps(_mm256_set1_ps(xs1 * d_arr[k] * (float)sc1),
                                        _mm256_cvtepi32_ps(dot1), a);
                    a = _mm256_fnmadd_ps(_mm256_set1_ps(dmin_arr[k] * (float)m1),
                                         f_xs_sumx1, a);
                    *accs[k] = a;
                }
            }
        }

        y[r + 0] = hsum_avx2(acc0);
        y[r + 1] = hsum_avx2(acc1);
        y[r + 2] = hsum_avx2(acc2);
        y[r + 3] = hsum_avx2(acc3);
    }

    for (; r < rows; r++) {
        const SulimoBlockQ4K *blocks = (const SulimoBlockQ4K *)(w_base + (size_t)r * row_stride);
        __m256 acc = _mm256_setzero_ps();

        for (uint32_t b = 0; b < n_blocks; b++) {
            if (b + 2 < n_blocks) {
                _mm_prefetch((const char *)(blocks + b + 2), _MM_HINT_NTA);
            }
            const float d = fp16_to_fp32(blocks[b].d);
            const float dmin = fp16_to_fp32(blocks[b].dmin);
            const int8_t *xb = x_q8 + (size_t)b * QK_K;
            const float *xs = x_scales + (size_t)b * 8U;

            for (int j = 0; j < 4; j++) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * j, blocks[b].scales, &sc0, &m0);
                get_scale_min_k4(2 * j + 1, blocks[b].scales, &sc1, &m1);

                const uint8_t *qj = blocks[b].qs + j * 32;
                __m256i bytes = _mm256_loadu_si256((const __m256i *)qj);
                __m256i q_lo = _mm256_and_si256(bytes, mask_lo);
                __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask_lo);

                __m256i vx0 = _mm256_loadu_si256((const __m256i *)(xb + j * 64));
                __m256i vx1 = _mm256_loadu_si256((const __m256i *)(xb + j * 64 + 32));

                __m256i dot0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vx0), ones_16);
                __m256i dot1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, vx1), ones_16);
                __m256i sumx0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx0), ones_16);
                __m256i sumx1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx1), ones_16);

                const float xs0 = xs[2 * j];
                const float xs1 = xs[2 * j + 1];
                acc = _mm256_fmadd_ps(_mm256_set1_ps(xs0 * d * (float)sc0),
                                      _mm256_cvtepi32_ps(dot0), acc);
                acc = _mm256_fnmadd_ps(_mm256_set1_ps(xs0 * dmin * (float)m0),
                                       _mm256_cvtepi32_ps(sumx0), acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(xs1 * d * (float)sc1),
                                      _mm256_cvtepi32_ps(dot1), acc);
                acc = _mm256_fnmadd_ps(_mm256_set1_ps(xs1 * dmin * (float)m1),
                                       _mm256_cvtepi32_ps(sumx1), acc);
            }
        }
        y[r] = hsum_avx2(acc);
    }
}

static void gemv_vnni_q4_k_scalar(
    const void * restrict weights,
    const int8_t * restrict x_q8,
    const float * restrict x_scales,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    const uint32_t n_blocks = cols / QK_K;
    const size_t row_stride = (stride_bytes >= n_blocks * sizeof(SulimoBlockQ4K))
                              ? (size_t)stride_bytes
                              : (size_t)n_blocks * sizeof(SulimoBlockQ4K);
    const uint8_t *w_base = (const uint8_t *)weights;

    for (uint32_t r = 0; r < rows; r++) {
        const SulimoBlockQ4K *blocks = (const SulimoBlockQ4K *)(w_base + (size_t)r * row_stride);
        float row_sum = 0.0f;
        for (uint32_t b = 0; b < n_blocks; b++) {
            const float d = fp16_to_fp32(blocks[b].d);
            const float dmin = fp16_to_fp32(blocks[b].dmin);
            const int8_t *xb = x_q8 + (size_t)b * QK_K;
            const float *xs = x_scales + (size_t)b * 8U;
            for (int j = 0; j < 4; j++) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * j, blocks[b].scales, &sc0, &m0);
                get_scale_min_k4(2 * j + 1, blocks[b].scales, &sc1, &m1);
                const uint8_t *qj = blocks[b].qs + j * 32;
                int32_t idot0 = 0, idot1 = 0, isum0 = 0, isum1 = 0;
                for (int l = 0; l < 32; l++) {
                    int32_t xv0 = xb[j * 64 + l];
                    int32_t xv1 = xb[j * 64 + 32 + l];
                    idot0 += (int32_t)(qj[l] & 0x0FU) * xv0;
                    idot1 += (int32_t)(qj[l] >> 4) * xv1;
                    isum0 += xv0;
                    isum1 += xv1;
                }
                row_sum += xs[2 * j]     * (d * (float)sc0 * (float)idot0 - dmin * (float)m0 * (float)isum0);
                row_sum += xs[2 * j + 1] * (d * (float)sc1 * (float)idot1 - dmin * (float)m1 * (float)isum1);
            }
        }
        y[r] = row_sum;
    }
}

void sulimo_gemv_vnni_q4_k(
    const void * restrict weights,
    const int8_t * restrict x_q8,
    const float * restrict x_scales,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
) {
    if (weights == NULL || x_q8 == NULL || x_scales == NULL || y == NULL || rows == 0 || cols == 0) {
        return;
    }
    int isa = detect_isa_level();
    if (isa >= 3) {
        gemv_vnni_q4_k_impl(weights, x_q8, x_scales, y, rows, cols, stride_bytes);
    } else if (isa >= 2) {
        gemv_vnni_q4_k_avx2_fallback(weights, x_q8, x_scales, y, rows, cols, stride_bytes);
    } else {
        gemv_vnni_q4_k_scalar(weights, x_q8, x_scales, y, rows, cols, stride_bytes);
    }
}

/* -------------------------------------------------------------------------
 * 3. Vectorized AVX2+FMA Q8_0 GEMV
 * ------------------------------------------------------------------------- */

__attribute__((target("avx2,fma")))
static void gemv_q8_0_avx2(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t n_blocks = cols / QK8_0;
    const SulimoBlockQ8_0 *w_blocks = (const SulimoBlockQ8_0 *)weights;

    for (uint32_t r = 0; r < rows; r++) {
        const SulimoBlockQ8_0 *row = w_blocks + (size_t)r * n_blocks;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (uint32_t b = 0; b < n_blocks; b++) {
            if (b + 4 < n_blocks) {
                _mm_prefetch((const char *)(row + b + 4), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32(row[b].d));
            const int8_t *qs = row[b].qs;
            const float *xb = x + (size_t)b * QK8_0;

            __m128i q0 = _mm_loadl_epi64((const __m128i *)(qs + 0));
            __m128i q1 = _mm_loadl_epi64((const __m128i *)(qs + 8));
            __m128i q2 = _mm_loadl_epi64((const __m128i *)(qs + 16));
            __m128i q3 = _mm_loadl_epi64((const __m128i *)(qs + 24));

            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3));

            __m256 x0 = _mm256_loadu_ps(xb + 0);
            __m256 x1 = _mm256_loadu_ps(xb + 8);
            __m256 x2 = _mm256_loadu_ps(xb + 16);
            __m256 x3 = _mm256_loadu_ps(xb + 24);

            acc0 = _mm256_fmadd_ps(vd, _mm256_mul_ps(f0, x0), acc0);
            acc1 = _mm256_fmadd_ps(vd, _mm256_mul_ps(f1, x1), acc1);
            acc2 = _mm256_fmadd_ps(vd, _mm256_mul_ps(f2, x2), acc2);
            acc3 = _mm256_fmadd_ps(vd, _mm256_mul_ps(f3, x3), acc3);
        }

        __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        y[r] = hsum_avx2(sum);
    }
}

static void gemv_q8_0_scalar(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t n_blocks = cols / QK8_0;
    const SulimoBlockQ8_0 *w_blocks = (const SulimoBlockQ8_0 *)weights;

    for (uint32_t r = 0; r < rows; r++) {
        const SulimoBlockQ8_0 *row = w_blocks + (size_t)r * n_blocks;
        float sum = 0.0f;
        for (uint32_t b = 0; b < n_blocks; b++) {
            float d = fp16_to_fp32(row[b].d);
            const float *xb = x + (size_t)b * QK8_0;
            float bsum = 0.0f;
            for (uint32_t i = 0; i < QK8_0; i++) {
                bsum += (float)row[b].qs[i] * xb[i];
            }
            sum += d * bsum;
        }
        y[r] = sum;
    }
}

void sulimo_gemv_q8_0(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    if (weights == NULL || x == NULL || y == NULL || rows == 0 || cols == 0) {
        return;
    }
    if (detect_isa_level() >= 2) {
        gemv_q8_0_avx2(weights, x, y, rows, cols);
    } else {
        gemv_q8_0_scalar(weights, x, y, rows, cols);
    }
}

/* -------------------------------------------------------------------------
 * 4. C11 SIMD Elementwise & Normalization Ops (RMSNorm, RoPE, SiLU*Mul, Softmax)
 * ------------------------------------------------------------------------- */

__attribute__((target("avx2,fma")))
static inline __m256 avx2_exp_ps_general(__m256 x) {
    const __m256 min_x = _mm256_set1_ps(-88.0f);
    const __m256 max_x = _mm256_set1_ps(88.0f);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);

    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(xc, log2e),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 t = _mm256_fnmadd_ps(fx, ln2_hi, xc);
    t = _mm256_fnmadd_ps(fx, ln2_lo, t);

    const __m256 c5 = _mm256_set1_ps(1.9875691500E-4f);
    const __m256 c4 = _mm256_set1_ps(1.3981999507E-3f);
    const __m256 c3 = _mm256_set1_ps(8.3334519073E-3f);
    const __m256 c2 = _mm256_set1_ps(4.1665795894E-2f);
    const __m256 c1 = _mm256_set1_ps(1.6666665459E-1f);
    const __m256 c0 = _mm256_set1_ps(5.0000001201E-1f);
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 y = _mm256_fmadd_ps(c5, t, c4);
    y = _mm256_fmadd_ps(y, t, c3);
    y = _mm256_fmadd_ps(y, t, c2);
    y = _mm256_fmadd_ps(y, t, c1);
    y = _mm256_fmadd_ps(y, t, c0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(t, t), _mm256_add_ps(t, one));

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);

    __m256 res = _mm256_mul_ps(y, pow2n);
    __m256 valid = _mm256_cmp_ps(x, min_x, _CMP_GT_OQ);
    return _mm256_and_ps(res, valid);
}

__attribute__((target("avx2,fma")))
static void rmsnorm_f32_avx2(float *dst, const float *x, const float *weight, uint32_t n, float eps) {
    __m256 v_sum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        v_sum = _mm256_fmadd_ps(vx, vx, v_sum);
    }
    float sum_sq = hsum_avx2(v_sum);
    for (; i < n; i++) {
        sum_sq += x[i] * x[i];
    }

    const float inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps);
    const __m256 v_inv_rms = _mm256_set1_ps(inv_rms);

    i = 0;
    if (weight != NULL) {
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(weight + i);
            __m256 res = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv_rms), vw);
            _mm256_storeu_ps(dst + i, res);
        }
        for (; i < n; i++) {
            dst[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(vx, v_inv_rms));
        }
        for (; i < n; i++) {
            dst[i] = x[i] * inv_rms;
        }
    }
}

static void rmsnorm_f32_scalar(float *dst, const float *x, const float *weight, uint32_t n, float eps) {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        sum_sq += x[i] * x[i];
    }
    const float inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps);
    if (weight != NULL) {
        for (uint32_t i = 0; i < n; i++) {
            dst[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            dst[i] = x[i] * inv_rms;
        }
    }
}

void sulimo_rmsnorm_f32(float *dst, const float *x, const float *weight, uint32_t n, float eps) {
    if (dst == NULL || x == NULL || n == 0) {
        return;
    }
    if (detect_isa_level() >= 2) {
        rmsnorm_f32_avx2(dst, x, weight, n, eps);
    } else {
        rmsnorm_f32_scalar(dst, x, weight, n, eps);
    }
}

__attribute__((target("avx2,fma")))
static void rope_apply_heads_avx2(
    float *data,
    uint32_t n_heads,
    uint32_t head_dim,
    const float *cos2_tab,
    const float *sin2_tab
) {
    const uint32_t half_dim = head_dim >> 1;
    const __m256 sign_mask = _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f);

    for (uint32_t h = 0; h < n_heads; h++) {
        float *head = data + (size_t)h * head_dim;
        uint32_t p = 0;
        for (; p + 4 <= half_dim; p += 4) {
            uint32_t idx = p << 1;
            __m256 v = _mm256_loadu_ps(head + idx);
            __m256 v_swap = _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
            __m256 v_swap_signed = _mm256_xor_ps(v_swap, sign_mask);
            __m256 vc = _mm256_loadu_ps(cos2_tab + idx);
            __m256 vs = _mm256_loadu_ps(sin2_tab + idx);
            __m256 res = _mm256_fmadd_ps(v_swap_signed, vs, _mm256_mul_ps(v, vc));
            _mm256_storeu_ps(head + idx, res);
        }
        for (; p < half_dim; p++) {
            uint32_t idx = p << 1;
            float c = cos2_tab[idx];
            float s = sin2_tab[idx];
            float x0 = head[idx];
            float x1 = head[idx + 1U];
            head[idx]      = x0 * c - x1 * s;
            head[idx + 1U] = x0 * s + x1 * c;
        }
    }
}

void sulimo_rope_f32(
    float *q,
    float *k,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    float freq_base
) {
    if (head_dim < 2U || freq_base <= 0.0f) {
        return;
    }
    const uint32_t half_dim = head_dim >> 1;
    const bool use_avx2 = (detect_isa_level() >= 2);
    const float inv_head_dim = -2.0f / (float)head_dim;
    const float fpos = (float)pos;

    if (half_dim <= 256U) {
        float cos2_tab[512];
        float sin2_tab[512];
        for (uint32_t p = 0; p < half_dim; p++) {
            float inv_freq = powf(freq_base, (float)p * inv_head_dim);
            float theta = fpos * inv_freq;
            float c = cosf(theta);
            float s = sinf(theta);
            cos2_tab[2 * p]     = c;
            cos2_tab[2 * p + 1] = c;
            sin2_tab[2 * p]     = s;
            sin2_tab[2 * p + 1] = s;
        }
        if (use_avx2) {
            if (q != NULL && n_heads > 0) {
                rope_apply_heads_avx2(q, n_heads, head_dim, cos2_tab, sin2_tab);
            }
            if (k != NULL && n_kv_heads > 0) {
                rope_apply_heads_avx2(k, n_kv_heads, head_dim, cos2_tab, sin2_tab);
            }
        } else {
            if (q != NULL && n_heads > 0) {
                for (uint32_t h = 0; h < n_heads; h++) {
                    float *head = q + (size_t)h * head_dim;
                    for (uint32_t p = 0; p < half_dim; p++) {
                        uint32_t idx = p << 1;
                        float c = cos2_tab[idx], s = sin2_tab[idx];
                        float x0 = head[idx], x1 = head[idx + 1U];
                        head[idx]      = x0 * c - x1 * s;
                        head[idx + 1U] = x0 * s + x1 * c;
                    }
                }
            }
            if (k != NULL && n_kv_heads > 0) {
                for (uint32_t h = 0; h < n_kv_heads; h++) {
                    float *head = k + (size_t)h * head_dim;
                    for (uint32_t p = 0; p < half_dim; p++) {
                        uint32_t idx = p << 1;
                        float c = cos2_tab[idx], s = sin2_tab[idx];
                        float x0 = head[idx], x1 = head[idx + 1U];
                        head[idx]      = x0 * c - x1 * s;
                        head[idx + 1U] = x0 * s + x1 * c;
                    }
                }
            }
        }
    } else {
        for (uint32_t p = 0; p < half_dim; p++) {
            float inv_freq = powf(freq_base, (float)p * inv_head_dim);
            float theta = fpos * inv_freq;
            float c = cosf(theta);
            float s = sinf(theta);
            uint32_t idx = p << 1;
            if (q != NULL) {
                for (uint32_t h = 0; h < n_heads; h++) {
                    float *head = q + (size_t)h * head_dim;
                    float x0 = head[idx], x1 = head[idx + 1U];
                    head[idx]      = x0 * c - x1 * s;
                    head[idx + 1U] = x0 * s + x1 * c;
                }
            }
            if (k != NULL) {
                for (uint32_t h = 0; h < n_kv_heads; h++) {
                    float *head = k + (size_t)h * head_dim;
                    float x0 = head[idx], x1 = head[idx + 1U];
                    head[idx]      = x0 * c - x1 * s;
                    head[idx + 1U] = x0 * s + x1 * c;
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void silu_mul_f32_avx2(float *dst, const float *gate, const float *up, uint32_t n) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one  = _mm256_set1_ps(1.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vu = _mm256_loadu_ps(up + i);
        __m256 neg_g = _mm256_sub_ps(zero, vg);
        __m256 denom = _mm256_add_ps(one, avx2_exp_ps_general(neg_g));
        __m256 silu  = _mm256_div_ps(vg, denom);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(silu, vu));
    }
    for (; i < n; i++) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        dst[i] = silu * up[i];
    }
}

static void silu_mul_f32_scalar(float *dst, const float *gate, const float *up, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        dst[i] = silu * up[i];
    }
}

void sulimo_silu_mul_f32(float *dst, const float *gate, const float *up, uint32_t n) {
    if (dst == NULL || gate == NULL || up == NULL || n == 0) {
        return;
    }
    if (detect_isa_level() >= 2) {
        silu_mul_f32_avx2(dst, gate, up, n);
    } else {
        silu_mul_f32_scalar(dst, gate, up, n);
    }
}

__attribute__((target("avx2,fma")))
static void softmax_f32_avx2(float *x, uint32_t n) {
    __m256 v_max = _mm256_set1_ps(-INFINITY);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        v_max = _mm256_max_ps(v_max, _mm256_loadu_ps(x + i));
    }
    __m128 hi = _mm256_extractf128_ps(v_max, 1);
    __m128 lo = _mm256_castps256_ps128(v_max);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128 m1 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, _MM_SHUFFLE(2, 3, 0, 1)));
    float max_val = _mm_cvtss_f32(m1);
    for (; i < n; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    __m256 v_max_b = _mm256_set1_ps(max_val);
    __m256 v_sum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = avx2_exp_ps_general(_mm256_sub_ps(_mm256_loadu_ps(x + i), v_max_b));
        _mm256_storeu_ps(x + i, e);
        v_sum = _mm256_add_ps(v_sum, e);
    }
    float sum = hsum_avx2(v_sum);
    for (; i < n; i++) {
        float z = x[i] - max_val;
        float e = (z > -88.0f) ? expf(z) : 0.0f;
        x[i] = e;
        sum += e;
    }

    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        __m256 v_inv_sum = _mm256_set1_ps(inv_sum);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), v_inv_sum));
        }
        for (; i < n; i++) {
            x[i] *= inv_sum;
        }
    }
}

static void softmax_f32_scalar(float *x, uint32_t n) {
    float max_val = x[0];
    for (uint32_t i = 1; i < n; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float z = x[i] - max_val;
        float e = (z > -88.0f) ? expf(z) : 0.0f;
        x[i] = e;
        sum += e;
    }
    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (uint32_t i = 0; i < n; i++) {
            x[i] *= inv_sum;
        }
    }
}

void sulimo_softmax_f32(float *x, uint32_t n) {
    if (x == NULL || n == 0) {
        return;
    }
    if (detect_isa_level() >= 2) {
        softmax_f32_avx2(x, n);
    } else {
        softmax_f32_scalar(x, n);
    }
}
