#define _GNU_SOURCE
#include "sulimo-abi.h"

#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define QK_K 256U
#define QK8_0 32U

/* -------------------------------------------------------------------------
 * GGML Quantization Block Layouts & Helpers
 * ------------------------------------------------------------------------- */

typedef struct __attribute__((packed)) {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} SulimoBlockQ6K;

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t   qs[32];
} SulimoBlockQ8_0_Infer;

_Static_assert(sizeof(SulimoBlockQ6K) == 210, "SulimoBlockQ6K must be 210 bytes");
_Static_assert(sizeof(SulimoBlockQ8_0_Infer) == 34, "SulimoBlockQ8_0 must be 34 bytes");

/* External helpers from sulimo_kernels_cpu.c */
extern void sulimo_dequant_q4_k_row(const void * restrict src, float * restrict dst, uint32_t cols);

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1FU;
    uint32_t mant = (uint32_t)(h & 0x03FFU);
    uint32_t f32_bits;

    if (exp == 0U) {
        if (mant == 0U) {
            f32_bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            f32_bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        f32_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        f32_bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }

    float out;
    memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

static void dequant_q6_k_row(const void * restrict src, float * restrict dst, uint32_t cols) {
    const uint32_t nb = cols / QK_K;
    const SulimoBlockQ6K *blocks = (const SulimoBlockQ6K *)src;

    for (uint32_t b = 0; b < nb; b++) {
        const float d = fp16_to_f32(blocks[b].d);
        const uint8_t *ql = blocks[b].ql;
        const uint8_t *qh = blocks[b].qh;
        const int8_t  *sc = blocks[b].scales;
        float *y = dst + (size_t)b * QK_K;

        for (uint32_t n = 0; n < 2; n++) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
            y  += 128;
        }
    }
}

static void dequant_q8_0_row(const void * restrict src, float * restrict dst, uint32_t cols) {
    const uint32_t nb = cols / QK8_0;
    const SulimoBlockQ8_0_Infer *blocks = (const SulimoBlockQ8_0_Infer *)src;
    for (uint32_t b = 0; b < nb; b++) {
        const float d = fp16_to_f32(blocks[b].d);
        float *y = dst + (size_t)b * QK8_0;
        for (uint32_t i = 0; i < QK8_0; i++) {
            y[i] = d * (float)blocks[b].qs[i];
        }
    }
}

static void dequant_f16_row(const void * restrict src, float * restrict dst, uint32_t cols) {
    const uint16_t *h = (const uint16_t *)src;
    for (uint32_t i = 0; i < cols; i++) {
        dst[i] = fp16_to_f32(h[i]);
    }
}

static size_t row_byte_size(uint32_t ggml_type, uint32_t cols, uint32_t anti4k_pad) {
    switch (ggml_type) {
        case 0:  return (size_t)cols * sizeof(float);
        case 1:  return (size_t)cols * sizeof(uint16_t);
        case 8:  return (size_t)(cols / QK8_0) * sizeof(SulimoBlockQ8_0_Infer);
        case 12: {
            size_t base = (size_t)(cols / QK_K) * 144U;
            return (cols >= QK_K && anti4k_pad > 0U) ? (base + anti4k_pad) : base;
        }
        case 14: return (size_t)(cols / QK_K) * sizeof(SulimoBlockQ6K);
        default: return 0;
    }
}

static void dequant_row_to_f32(const void *src, uint32_t ggml_type, float *dst, uint32_t cols) {
    switch (ggml_type) {
        case 0:
            memcpy(dst, src, (size_t)cols * sizeof(float));
            break;
        case 1:
            dequant_f16_row(src, dst, cols);
            break;
        case 8:
            dequant_q8_0_row(src, dst, cols);
            break;
        case 12:
            sulimo_dequant_q4_k_row(src, dst, cols);
            break;
        case 14:
            dequant_q6_k_row(src, dst, cols);
            break;
        default:
            memset(dst, 0, (size_t)cols * sizeof(float));
            break;
    }
}

__attribute__((target("avx2,fma")))
static void gemv_q6_k_avx2(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t nb = cols / QK_K;
    const size_t row_bytes = (size_t)nb * sizeof(SulimoBlockQ6K);
    const uint8_t *w_base = (const uint8_t *)weights;
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);
    const __m256i mask_2b = _mm256_set1_epi32(0x03);
    const __m256i bias32  = _mm256_set1_epi32(32);

    for (uint32_t r = 0; r < rows; r++) {
        const SulimoBlockQ6K *blocks = (const SulimoBlockQ6K *)(w_base + (size_t)r * row_bytes);
        __m256 acc = _mm256_setzero_ps();

        for (uint32_t b = 0; b < nb; b++) {
            const float d = fp16_to_f32(blocks[b].d);
            const uint8_t *ql = blocks[b].ql;
            const uint8_t *qh = blocks[b].qh;
            const int8_t  *sc = blocks[b].scales;
            const float   *xb = x + (size_t)b * QK_K;
            __m256 bsum = _mm256_setzero_ps();

            for (uint32_t n = 0; n < 2; n++) {
                for (int l = 0; l < 32; l += 8) {
                    const int is = l / 16;
                    __m256i ql0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l)));
                    __m256i ql1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ql + l + 32)));
                    __m256i qhv = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qh + l)));

                    __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi32(_mm256_and_si256(qhv, mask_2b), 4)), bias32);
                    __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qhv, 2), mask_2b), 4)), bias32);
                    __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qhv, 4), mask_2b), 4)), bias32);
                    __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql1, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qhv, 6), mask_2b), 4)), bias32);

                    __m256 s1 = _mm256_set1_ps((float)sc[is + 0]);
                    __m256 s2 = _mm256_set1_ps((float)sc[is + 2]);
                    __m256 s3 = _mm256_set1_ps((float)sc[is + 4]);
                    __m256 s4 = _mm256_set1_ps((float)sc[is + 6]);

                    bsum = _mm256_fmadd_ps(_mm256_mul_ps(s1, _mm256_cvtepi32_ps(q1)), _mm256_loadu_ps(xb + l), bsum);
                    bsum = _mm256_fmadd_ps(_mm256_mul_ps(s2, _mm256_cvtepi32_ps(q2)), _mm256_loadu_ps(xb + l + 32), bsum);
                    bsum = _mm256_fmadd_ps(_mm256_mul_ps(s3, _mm256_cvtepi32_ps(q3)), _mm256_loadu_ps(xb + l + 64), bsum);
                    bsum = _mm256_fmadd_ps(_mm256_mul_ps(s4, _mm256_cvtepi32_ps(q4)), _mm256_loadu_ps(xb + l + 96), bsum);
                }
                ql += 64;
                qh += 32;
                sc += 8;
                xb += 128;
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
        }

        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sum4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(sum4);
        __m128 sum2 = _mm_add_ps(sum4, shuf);
        __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
        __m128 sum1 = _mm_add_ss(sum2, shuf2);
        y[r] = _mm_cvtss_f32(sum1);
    }
}

static void gemv_q6_k_slice(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t nb = cols / QK_K;
    const size_t row_bytes = (size_t)nb * sizeof(SulimoBlockQ6K);
    const uint8_t *w_base = (const uint8_t *)weights;

    for (uint32_t r = 0; r < rows; r++) {
        const SulimoBlockQ6K *blocks = (const SulimoBlockQ6K *)(w_base + (size_t)r * row_bytes);
        float sum = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            const float d = fp16_to_f32(blocks[b].d);
            const uint8_t *ql = blocks[b].ql;
            const uint8_t *qh = blocks[b].qh;
            const int8_t  *sc = blocks[b].scales;
            const float   *xb = x + (size_t)b * QK_K;

            for (uint32_t n = 0; n < 2; n++) {
                float psum = 0.0f;
                for (int l = 0; l < 16; l++) {
                    const int8_t q1 = (int8_t)((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                    const int8_t q2 = (int8_t)((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                    const int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                    const int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                    psum += (float)sc[0] * (float)q1 * xb[l +  0]
                          + (float)sc[2] * (float)q2 * xb[l + 32]
                          + (float)sc[4] * (float)q3 * xb[l + 64]
                          + (float)sc[6] * (float)q4 * xb[l + 96];
                }
                for (int l = 16; l < 32; l++) {
                    const int8_t q1 = (int8_t)((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                    const int8_t q2 = (int8_t)((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                    const int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                    const int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                    psum += (float)sc[1] * (float)q1 * xb[l +  0]
                          + (float)sc[3] * (float)q2 * xb[l + 32]
                          + (float)sc[5] * (float)q3 * xb[l + 64]
                          + (float)sc[7] * (float)q4 * xb[l + 96];
                }
                sum += d * psum;
                ql += 64;
                qh += 32;
                sc += 8;
                xb += 128;
            }
        }
        y[r] = sum;
    }
}

static void gemv_f32_slice(const float *w, const float *x, float *y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; r++) {
        const float *row = w + (size_t)r * cols;
        float sum = 0.0f;
        for (uint32_t c = 0; c < cols; c++) {
            sum += row[c] * x[c];
        }
        y[r] = sum;
    }
}

static void gemv_f16_slice(const uint16_t *w, const float *x, float *y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t *row = w + (size_t)r * cols;
        float sum = 0.0f;
        for (uint32_t c = 0; c < cols; c++) {
            sum += fp16_to_f32(row[c]) * x[c];
        }
        y[r] = sum;
    }
}

static void gemv_dispatch_slice(
    const void *w,
    uint32_t ggml_type,
    const float *x,
    float *y,
    uint32_t rows,
    uint32_t cols,
    uint32_t anti4k_pad
) {
    if (rows == 0 || cols == 0 || w == NULL) {
        return;
    }
    switch (ggml_type) {
        case 0:
            gemv_f32_slice((const float *)w, x, y, rows, cols);
            break;
        case 1:
            gemv_f16_slice((const uint16_t *)w, x, y, rows, cols);
            break;
        case 8:
            sulimo_gemv_q8_0(w, x, y, rows, cols);
            break;
        case 12: {
            uint32_t stride = (cols >= QK_K && anti4k_pad > 0U)
                ? (uint32_t)((cols / QK_K) * 144U + anti4k_pad)
                : 0U;
            sulimo_gemv_q4_k_anti4k(w, x, y, rows, cols, stride);
            break;
        }
        case 14:
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                gemv_q6_k_avx2(w, x, y, rows, cols);
            } else {
                gemv_q6_k_slice(w, x, y, rows, cols);
            }
            break;
        default:
            memset(y, 0, sizeof(float) * rows);
            break;
    }
}

/* -------------------------------------------------------------------------
 * NeoX Split-Half RoPE (LFM2 / Qwen2 / GPT-NeoX)
 * ------------------------------------------------------------------------- */

void sulimo_rope_neox_f32(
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
    const float inv_head_dim = -2.0f / (float)head_dim;
    const float fpos = (float)pos;

    float cos_tab[512];
    float sin_tab[512];
    if (half_dim > 512U) {
        return;
    }
    for (uint32_t p = 0; p < half_dim; p++) {
        float inv_freq = powf(freq_base, (float)p * inv_head_dim);
        float theta = fpos * inv_freq;
        cos_tab[p] = cosf(theta);
        sin_tab[p] = sinf(theta);
    }

    if (q != NULL) {
        for (uint32_t h = 0; h < n_heads; h++) {
            float *head = q + (size_t)h * head_dim;
            for (uint32_t p = 0; p < half_dim; p++) {
                float x0 = head[p];
                float x1 = head[p + half_dim];
                float c = cos_tab[p];
                float s = sin_tab[p];
                head[p]            = x0 * c - x1 * s;
                head[p + half_dim] = x0 * s + x1 * c;
            }
        }
    }
    if (k != NULL) {
        for (uint32_t h = 0; h < n_kv_heads; h++) {
            float *head = k + (size_t)h * head_dim;
            for (uint32_t p = 0; p < half_dim; p++) {
                float x0 = head[p];
                float x1 = head[p + half_dim];
                float c = cos_tab[p];
                float s = sin_tab[p];
                head[p]            = x0 * c - x1 * s;
                head[p + half_dim] = x0 * s + x1 * c;
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Multi-Threaded GEMV Worker Pool
 * ------------------------------------------------------------------------- */

#define MAX_INFER_THREADS 16U

typedef struct {
    const void *w;
    uint32_t    ggml_type;
    const float *x;
    float      *y;
    uint32_t    rows;
    uint32_t    cols;
} GemvJob;

struct SulimoInferCtx {
    SulimoInferConfig cfg;
    SulimoInferLayerDesc *layers;

    /* Global mmap for token_embd, output_norm, output_proj */
    int     mmap_fd;
    size_t  mmap_size;
    const uint8_t *mmap_base;

    /* Per-layer pinned pointers + optional AirLLM streaming callback */
    const uint8_t **layer_ptrs;
    uint64_t       *layer_span_offsets;
    SulimoAcquireLayerFn acquire_fn;
    void           *acquire_user_data;

    /* State buffers */
    float *k_cache;    /* [n_layers][max_seq_len * kv_dim] (only allocated for attn layers) */
    float *v_cache;
    float **layer_k_cache;
    float **layer_v_cache;
    float **conv_state; /* [n_layers][(l_cache - 1) * n_embd] (only for shortconv layers) */

    /* Activation scratch buffers */
    float *x;
    float *xb;
    float *xb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *bcx;
    float *hb;
    float *hb2;
    float *norm_tmp;
    float *exp_scores;
    float *exp_acc;

    /* Worker pool */
    uint32_t        n_threads;
    pthread_t       threads[MAX_INFER_THREADS];
    pthread_mutex_t pool_mtx;
    pthread_cond_t  pool_cv;
    pthread_cond_t  done_cv;
    uint64_t        job_gen;
    uint32_t        active_workers;
    bool            shutdown;
    GemvJob         cur_job;
};

typedef struct {
    SulimoInferCtx *ctx;
    uint32_t        tid;
} WorkerArg;

static void run_gemv_worker_slice(SulimoInferCtx *ctx, uint32_t tid) {
    const GemvJob *j = &ctx->cur_job;
    uint32_t n_thr = ctx->n_threads;
    uint32_t chunk = (j->rows + n_thr - 1U) / n_thr;
    uint32_t r0 = tid * chunk;
    if (r0 >= j->rows) {
        return;
    }
    uint32_t r1 = r0 + chunk;
    if (r1 > j->rows) {
        r1 = j->rows;
    }
    uint32_t count = r1 - r0;
    size_t rbytes = row_byte_size(j->ggml_type, j->cols, ctx->cfg.anti4k_pad_bytes);
    const uint8_t *w_slice = (const uint8_t *)j->w + (size_t)r0 * rbytes;
    gemv_dispatch_slice(w_slice, j->ggml_type, j->x, j->y + r0, count, j->cols, ctx->cfg.anti4k_pad_bytes);
}

static void *infer_worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    SulimoInferCtx *ctx = wa->ctx;
    uint32_t tid = wa->tid;
    free(wa);

    if (ctx->cfg.hw_profile.p_core_mask[0] != 0ULL) {
        sulimo_pin_thread_mask(ctx->cfg.hw_profile.p_core_mask, 16);
    }

    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&ctx->pool_mtx);
        while (!ctx->shutdown && ctx->job_gen == seen_gen) {
            pthread_cond_wait(&ctx->pool_cv, &ctx->pool_mtx);
        }
        if (ctx->shutdown) {
            pthread_mutex_unlock(&ctx->pool_mtx);
            break;
        }
        seen_gen = ctx->job_gen;
        pthread_mutex_unlock(&ctx->pool_mtx);

        run_gemv_worker_slice(ctx, tid);

        pthread_mutex_lock(&ctx->pool_mtx);
        if (ctx->active_workers > 0U) {
            ctx->active_workers--;
        }
        if (ctx->active_workers == 0U) {
            pthread_cond_signal(&ctx->done_cv);
        }
        pthread_mutex_unlock(&ctx->pool_mtx);
    }
    return NULL;
}

static void parallel_gemv(
    SulimoInferCtx *ctx,
    const void *w,
    uint32_t ggml_type,
    const float *x,
    float *y,
    uint32_t rows,
    uint32_t cols
) {
    if (w == NULL || rows == 0 || cols == 0) {
        return;
    }
    if (ctx->n_threads <= 1U || rows < 32U) {
        gemv_dispatch_slice(w, ggml_type, x, y, rows, cols, ctx->cfg.anti4k_pad_bytes);
        return;
    }

    pthread_mutex_lock(&ctx->pool_mtx);
    ctx->cur_job.w = w;
    ctx->cur_job.ggml_type = ggml_type;
    ctx->cur_job.x = x;
    ctx->cur_job.y = y;
    ctx->cur_job.rows = rows;
    ctx->cur_job.cols = cols;
    ctx->active_workers = ctx->n_threads - 1U;
    ctx->job_gen++;
    pthread_cond_broadcast(&ctx->pool_cv);
    pthread_mutex_unlock(&ctx->pool_mtx);

    /* Main thread executes slice 0 */
    run_gemv_worker_slice(ctx, 0U);

    pthread_mutex_lock(&ctx->pool_mtx);
    while (ctx->active_workers > 0U) {
        pthread_cond_wait(&ctx->done_cv, &ctx->pool_mtx);
    }
    pthread_mutex_unlock(&ctx->pool_mtx);
}

/* -------------------------------------------------------------------------
 * Tensor Pointer Resolution
 * ------------------------------------------------------------------------- */

static const void *resolve_global_tensor(SulimoInferCtx *ctx, const SulimoInferTensor *t) {
    if (t->size_bytes == 0 || ctx->mmap_base == NULL) {
        return NULL;
    }
    if (t->offset + t->size_bytes > ctx->mmap_size) {
        return NULL;
    }
    return ctx->mmap_base + t->offset;
}

static const void *resolve_layer_tensor(
    SulimoInferCtx *ctx,
    uint32_t layer_idx,
    const uint8_t *layer_base,
    uint64_t span_off,
    const SulimoInferTensor *t
) {
    if (t->size_bytes == 0) {
        return NULL;
    }
    if (layer_base != NULL && t->offset >= span_off) {
        return layer_base + (t->offset - span_off);
    }
    return resolve_global_tensor(ctx, t);
}

static const float *get_norm_f32(
    SulimoInferCtx *ctx,
    const void *ptr,
    const SulimoInferTensor *t
) {
    if (ptr == NULL || t->size_bytes == 0) {
        return NULL;
    }
    if (t->ggml_type == 0U) {
        return (const float *)ptr;
    }
    uint32_t n = t->cols;
    if (n > ctx->cfg.n_embd) {
        n = ctx->cfg.n_embd;
    }
    dequant_row_to_f32(ptr, t->ggml_type, ctx->norm_tmp, n);
    return ctx->norm_tmp;
}

/* -------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */

SulimoInferCtx *sulimo_infer_create(
    const SulimoInferConfig *cfg,
    const SulimoInferLayerDesc *layers,
    const char *gguf_path
) {
    if (cfg == NULL || layers == NULL || gguf_path == NULL || cfg->n_layers == 0) {
        return NULL;
    }

    SulimoInferCtx *ctx = (SulimoInferCtx *)calloc(1, sizeof(SulimoInferCtx));
    if (ctx == NULL) {
        return NULL;
    }
    ctx->cfg = *cfg;
    if (ctx->cfg.rms_eps <= 0.0f) {
        ctx->cfg.rms_eps = 1e-5f;
    }
    if (ctx->cfg.rope_freq_base <= 0.0f) {
        ctx->cfg.rope_freq_base = 10000.0f;
    }
    if (ctx->cfg.shortconv_l_cache == 0U) {
        ctx->cfg.shortconv_l_cache = 3U;
    }
    if (ctx->cfg.max_seq_len == 0U) {
        ctx->cfg.max_seq_len = 2048U;
    }

    ctx->mmap_fd = open(gguf_path, O_RDONLY);
    if (ctx->mmap_fd < 0) {
        free(ctx);
        return NULL;
    }
    struct stat st;
    if (fstat(ctx->mmap_fd, &st) != 0 || st.st_size <= 0) {
        close(ctx->mmap_fd);
        free(ctx);
        return NULL;
    }
    ctx->mmap_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, ctx->mmap_size, PROT_READ, MAP_PRIVATE, ctx->mmap_fd, 0);
    if (mapped == MAP_FAILED) {
        close(ctx->mmap_fd);
        free(ctx);
        return NULL;
    }
    ctx->mmap_base = (const uint8_t *)mapped;

    uint32_t nl = cfg->n_layers;
    ctx->layers = (SulimoInferLayerDesc *)calloc(nl, sizeof(SulimoInferLayerDesc));
    ctx->layer_ptrs = (const uint8_t **)calloc(nl, sizeof(const uint8_t *));
    ctx->layer_span_offsets = (uint64_t *)calloc(nl, sizeof(uint64_t));
    ctx->layer_k_cache = (float **)calloc(nl, sizeof(float *));
    ctx->layer_v_cache = (float **)calloc(nl, sizeof(float *));
    ctx->conv_state = (float **)calloc(nl, sizeof(float *));

    if (!ctx->layers || !ctx->layer_ptrs || !ctx->layer_span_offsets ||
        !ctx->layer_k_cache || !ctx->layer_v_cache || !ctx->conv_state) {
        sulimo_infer_destroy(ctx);
        return NULL;
    }
    memcpy(ctx->layers, layers, nl * sizeof(SulimoInferLayerDesc));

    uint32_t embd = cfg->n_embd;
    uint32_t q_dim = cfg->n_head * cfg->head_dim;
    uint32_t ff_max = cfg->n_ff;
    if (cfg->n_ff_exp > ff_max) {
        ff_max = cfg->n_ff_exp;
    }
    if (ff_max == 0U) {
        ff_max = embd * 4U;
    }

    ctx->x        = (float *)calloc(embd, sizeof(float));
    ctx->xb       = (float *)calloc(embd, sizeof(float));
    ctx->xb2      = (float *)calloc(embd, sizeof(float));
    ctx->q        = (float *)calloc(q_dim > embd ? q_dim : embd, sizeof(float));
    ctx->k        = (float *)calloc(q_dim > embd ? q_dim : embd, sizeof(float));
    ctx->v        = (float *)calloc(q_dim > embd ? q_dim : embd, sizeof(float));
    ctx->att      = (float *)calloc((size_t)cfg->n_head * ctx->cfg.max_seq_len, sizeof(float));
    ctx->bcx      = (float *)calloc((size_t)embd * 3U, sizeof(float));
    ctx->hb       = (float *)calloc(ff_max, sizeof(float));
    ctx->hb2      = (float *)calloc(ff_max, sizeof(float));
    ctx->norm_tmp = (float *)calloc(embd, sizeof(float));
    ctx->exp_scores = (float *)calloc(cfg->n_experts > 0 ? cfg->n_experts : 1U, sizeof(float));
    ctx->exp_acc  = (float *)calloc(embd, sizeof(float));

    for (uint32_t l = 0; l < nl; l++) {
        if (layers[l].has_shortconv) {
            size_t state_elems = (size_t)(ctx->cfg.shortconv_l_cache > 1U ? ctx->cfg.shortconv_l_cache - 1U : 2U) * embd;
            ctx->conv_state[l] = (float *)calloc(state_elems, sizeof(float));
        } else {
            uint32_t kv_h = layers[l].n_kv_head > 0U ? layers[l].n_kv_head : cfg->n_kv_head;
            size_t kv_dim = (size_t)kv_h * cfg->head_dim;
            size_t cache_elems = (size_t)ctx->cfg.max_seq_len * kv_dim;
            ctx->layer_k_cache[l] = (float *)calloc(cache_elems, sizeof(float));
            ctx->layer_v_cache[l] = (float *)calloc(cache_elems, sizeof(float));
        }
    }

    uint32_t nt = cfg->n_threads;
    if (nt == 0U) {
        nt = cfg->hw_profile.recommended_compute_threads;
    }
    if (nt == 0U) {
        nt = 4U;
    }
    if (nt > MAX_INFER_THREADS) {
        nt = MAX_INFER_THREADS;
    }
    ctx->n_threads = nt;

    pthread_mutex_init(&ctx->pool_mtx, NULL);
    pthread_cond_init(&ctx->pool_cv, NULL);
    pthread_cond_init(&ctx->done_cv, NULL);

    for (uint32_t t = 1; t < nt; t++) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        wa->ctx = ctx;
        wa->tid = t;
        if (pthread_create(&ctx->threads[t], NULL, infer_worker_main, wa) != 0) {
            free(wa);
            ctx->n_threads = t;
            break;
        }
    }

    return ctx;
}

void sulimo_infer_destroy(SulimoInferCtx *ctx) {
    if (ctx == NULL) {
        return;
    }

    if (ctx->n_threads > 1U) {
        pthread_mutex_lock(&ctx->pool_mtx);
        ctx->shutdown = true;
        pthread_cond_broadcast(&ctx->pool_cv);
        pthread_mutex_unlock(&ctx->pool_mtx);

        for (uint32_t t = 1; t < ctx->n_threads; t++) {
            pthread_join(ctx->threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&ctx->pool_mtx);
    pthread_cond_destroy(&ctx->pool_cv);
    pthread_cond_destroy(&ctx->done_cv);

    if (ctx->layers != NULL) {
        for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
            free(ctx->layer_k_cache[l]);
            free(ctx->layer_v_cache[l]);
            free(ctx->conv_state[l]);
        }
    }
    free(ctx->layer_k_cache);
    free(ctx->layer_v_cache);
    free(ctx->conv_state);
    free(ctx->layers);
    free(ctx->layer_ptrs);
    free(ctx->layer_span_offsets);

    free(ctx->x);
    free(ctx->xb);
    free(ctx->xb2);
    free(ctx->q);
    free(ctx->k);
    free(ctx->v);
    free(ctx->att);
    free(ctx->bcx);
    free(ctx->hb);
    free(ctx->hb2);
    free(ctx->norm_tmp);
    free(ctx->exp_scores);
    free(ctx->exp_acc);

    if (ctx->mmap_base != NULL) {
        munmap((void *)ctx->mmap_base, ctx->mmap_size);
    }
    if (ctx->mmap_fd >= 0) {
        close(ctx->mmap_fd);
    }
    free(ctx);
}

void sulimo_infer_reset(SulimoInferCtx *ctx) {
    if (ctx == NULL) {
        return;
    }
    uint32_t embd = ctx->cfg.n_embd;
    uint32_t l_hist = ctx->cfg.shortconv_l_cache > 1U ? ctx->cfg.shortconv_l_cache - 1U : 2U;
    for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
        if (ctx->conv_state[l] != NULL) {
            memset(ctx->conv_state[l], 0, (size_t)l_hist * embd * sizeof(float));
        }
    }
}

void sulimo_infer_set_layer_ptr(
    SulimoInferCtx *ctx,
    uint32_t layer_idx,
    const void *base_ptr,
    uint64_t span_file_offset
) {
    if (ctx == NULL || layer_idx >= ctx->cfg.n_layers) {
        return;
    }
    ctx->layer_ptrs[layer_idx] = (const uint8_t *)base_ptr;
    ctx->layer_span_offsets[layer_idx] = span_file_offset;
}

void sulimo_infer_set_layer_callback(
    SulimoInferCtx *ctx,
    SulimoAcquireLayerFn acquire_fn,
    void *user_data
) {
    if (ctx == NULL) {
        return;
    }
    ctx->acquire_fn = acquire_fn;
    ctx->acquire_user_data = user_data;
}

/* -------------------------------------------------------------------------
 * Forward Pass (1 token at position `pos`)
 * ------------------------------------------------------------------------- */

int sulimo_infer_eval_token(
    SulimoInferCtx *ctx,
    int32_t token_id,
    uint32_t pos,
    bool compute_logits,
    float *out_logits
) {
    if (ctx == NULL || pos >= ctx->cfg.max_seq_len) {
        return -1;
    }
    if (token_id < 0 || (uint32_t)token_id >= ctx->cfg.vocab_size) {
        token_id = 0;
    }

    const uint32_t embd = ctx->cfg.n_embd;
    const uint32_t head_dim = ctx->cfg.head_dim;
    const uint32_t n_head = ctx->cfg.n_head;
    const float eps = ctx->cfg.rms_eps;

    /* 1. Token embedding lookup */
    const uint8_t *emb_base = (const uint8_t *)resolve_global_tensor(ctx, &ctx->cfg.token_embd);
    if (emb_base == NULL) {
        return -2;
    }
    size_t emb_row_bytes = row_byte_size(ctx->cfg.token_embd.ggml_type, embd, ctx->cfg.anti4k_pad_bytes);
    dequant_row_to_f32(
        emb_base + (size_t)token_id * emb_row_bytes,
        ctx->cfg.token_embd.ggml_type,
        ctx->x,
        embd
    );

    /* 2. Transformer / Hybrid ShortConv Layers */
    for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
        const SulimoInferLayerDesc *ld = &ctx->layers[l];
        const uint8_t *lbase = ctx->layer_ptrs[l];
        uint64_t lspan = ld->span_file_offset;
        if (lbase != NULL) {
            lspan = ctx->layer_span_offsets[l];
        } else if (ctx->acquire_fn != NULL) {
            size_t got_bytes = 0;
            lbase = (const uint8_t *)ctx->acquire_fn(l, &got_bytes, ctx->acquire_user_data);
        }

        const void *anorm_ptr = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_norm);
        const float *anorm_w = get_norm_f32(ctx, anorm_ptr, &ld->attn_norm);
        sulimo_rmsnorm_f32(ctx->xb, ctx->x, anorm_w, embd, eps);

        if (ld->has_shortconv) {
            /* LFM2 ShortConv Block */
            const void *in_w   = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->shortconv_in);
            const void *conv_w = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->shortconv_conv);
            const void *out_w  = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->shortconv_out);

            parallel_gemv(ctx, in_w, ld->shortconv_in.ggml_type, ctx->xb, ctx->bcx, 3U * embd, embd);

            const float *B    = ctx->bcx;
            const float *C    = ctx->bcx + embd;
            const float *x_in = ctx->bcx + 2U * embd;
            const float *cw   = (const float *)conv_w; /* shape [3, embd] -> stride 3 per channel */
            const uint32_t l_cache = ctx->cfg.shortconv_l_cache;
            float *state = ctx->conv_state[l];

            if (l_cache == 3U && state != NULL && cw != NULL) {
                float *s0 = state;
                float *s1 = state + embd;
                for (uint32_t d = 0; d < embd; d++) {
                    float bx = B[d] * x_in[d];
                    const float *wd = cw + (size_t)d * 3U;
                    float conv_out = wd[0] * s0[d] + wd[1] * s1[d] + wd[2] * bx;
                    s0[d] = s1[d];
                    s1[d] = bx;
                    ctx->xb[d] = C[d] * conv_out;
                }
            }

            parallel_gemv(ctx, out_w, ld->shortconv_out.ggml_type, ctx->xb, ctx->xb2, embd, embd);
            for (uint32_t d = 0; d < embd; d++) {
                ctx->x[d] += ctx->xb2[d];
            }
        } else {
            /* GQA Attention Block */
            const uint32_t kv_h = ld->n_kv_head > 0U ? ld->n_kv_head : ctx->cfg.n_kv_head;
            const uint32_t q_dim = n_head * head_dim;
            const uint32_t kv_dim = kv_h * head_dim;

            const void *wq = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_q);
            const void *wk = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_k);
            const void *wv = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_v);
            const void *wo = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_output);

            parallel_gemv(ctx, wq, ld->attn_q.ggml_type, ctx->xb, ctx->q, q_dim, embd);
            parallel_gemv(ctx, wk, ld->attn_k.ggml_type, ctx->xb, ctx->k, kv_dim, embd);
            parallel_gemv(ctx, wv, ld->attn_v.ggml_type, ctx->xb, ctx->v, kv_dim, embd);

            if (ld->attn_q_bias.size_bytes > 0) {
                const float *qb = (const float *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_q_bias);
                if (qb) {
                    for (uint32_t i = 0; i < q_dim; i++) ctx->q[i] += qb[i];
                }
            }
            if (ld->attn_k_bias.size_bytes > 0) {
                const float *kb = (const float *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_k_bias);
                if (kb) {
                    for (uint32_t i = 0; i < kv_dim; i++) ctx->k[i] += kb[i];
                }
            }
            if (ld->attn_v_bias.size_bytes > 0) {
                const float *vb = (const float *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_v_bias);
                if (vb) {
                    for (uint32_t i = 0; i < kv_dim; i++) ctx->v[i] += vb[i];
                }
            }

            if (ld->attn_q_norm.size_bytes > 0) {
                const float *qn = (const float *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_q_norm);
                for (uint32_t h = 0; h < n_head; h++) {
                    float *qh = ctx->q + (size_t)h * head_dim;
                    sulimo_rmsnorm_f32(qh, qh, qn, head_dim, eps);
                }
            }
            if (ld->attn_k_norm.size_bytes > 0) {
                const float *kn = (const float *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->attn_k_norm);
                for (uint32_t h = 0; h < kv_h; h++) {
                    float *kh = ctx->k + (size_t)h * head_dim;
                    sulimo_rmsnorm_f32(kh, kh, kn, head_dim, eps);
                }
            }

            if (ctx->cfg.rope_neox) {
                sulimo_rope_neox_f32(ctx->q, ctx->k, n_head, kv_h, head_dim, pos, ctx->cfg.rope_freq_base);
            } else {
                sulimo_rope_f32(ctx->q, ctx->k, n_head, kv_h, head_dim, pos, ctx->cfg.rope_freq_base);
            }

            float *kc = ctx->layer_k_cache[l];
            float *vc = ctx->layer_v_cache[l];
            memcpy(kc + (size_t)pos * kv_dim, ctx->k, (size_t)kv_dim * sizeof(float));
            memcpy(vc + (size_t)pos * kv_dim, ctx->v, (size_t)kv_dim * sizeof(float));

            const uint32_t kv_mul = n_head / kv_h;
            const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

            for (uint32_t h = 0; h < n_head; h++) {
                const float *qh = ctx->q + (size_t)h * head_dim;
                float *att_h = ctx->att + (size_t)h * ctx->cfg.max_seq_len;
                const uint32_t kvh = h / kv_mul;

                for (uint32_t t = 0; t <= pos; t++) {
                    const float *kt = kc + (size_t)t * kv_dim + (size_t)kvh * head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; d++) {
                        dot += qh[d] * kt[d];
                    }
                    att_h[t] = dot * inv_sqrt_d;
                }

                sulimo_softmax_f32(att_h, pos + 1U);

                float *out_h = ctx->xb + (size_t)h * head_dim;
                memset(out_h, 0, sizeof(float) * head_dim);
                for (uint32_t t = 0; t <= pos; t++) {
                    const float a = att_h[t];
                    const float *vt = vc + (size_t)t * kv_dim + (size_t)kvh * head_dim;
                    for (uint32_t d = 0; d < head_dim; d++) {
                        out_h[d] += a * vt[d];
                    }
                }
            }

            parallel_gemv(ctx, wo, ld->attn_output.ggml_type, ctx->xb, ctx->xb2, embd, q_dim);
            for (uint32_t d = 0; d < embd; d++) {
                ctx->x[d] += ctx->xb2[d];
            }
        }

        /* FFN / MoE Block */
        const void *fnorm_ptr = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_norm);
        const float *fnorm_w = get_norm_f32(ctx, fnorm_ptr, &ld->ffn_norm);
        sulimo_rmsnorm_f32(ctx->xb, ctx->x, fnorm_w, embd, eps);

        if (ld->is_moe && ld->ffn_gate_inp.size_bytes > 0) {
            const uint32_t n_exp = ctx->cfg.n_experts;
            const uint32_t n_used = ctx->cfg.n_experts_used > 0U ? ctx->cfg.n_experts_used : 4U;
            const uint32_t n_ff_e = ctx->cfg.n_ff_exp;

            const void *ginp_w = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_gate_inp);
            const float *ebias = (ld->exp_probs_b.size_bytes > 0)
                ? (const float *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->exp_probs_b)
                : NULL;

            parallel_gemv(ctx, ginp_w, ld->ffn_gate_inp.ggml_type, ctx->xb, ctx->exp_scores, n_exp, embd);

            /* Sigmoid gating + optional routing bias */
            float sel_scores[16];
            int32_t sel_idx[16];
            uint32_t k_sel = n_used < 16U ? n_used : 16U;

            for (uint32_t e = 0; e < n_exp; e++) {
                ctx->exp_scores[e] = 1.0f / (1.0f + expf(-ctx->exp_scores[e]));
            }

            for (uint32_t k = 0; k < k_sel; k++) {
                float best_val = -1e30f;
                int32_t best_e = 0;
                for (uint32_t e = 0; e < n_exp; e++) {
                    bool already = false;
                    for (uint32_t j = 0; j < k; j++) {
                        if (sel_idx[j] == (int32_t)e) {
                            already = true;
                            break;
                        }
                    }
                    if (already) continue;
                    float v = ctx->exp_scores[e] + (ebias ? ebias[e] : 0.0f);
                    if (v > best_val) {
                        best_val = v;
                        best_e = (int32_t)e;
                    }
                }
                sel_idx[k] = best_e;
                sel_scores[k] = ctx->exp_scores[best_e];
            }

            float w_sum = 0.0f;
            for (uint32_t k = 0; k < k_sel; k++) w_sum += sel_scores[k];
            if (w_sum > 0.0f) {
                for (uint32_t k = 0; k < k_sel; k++) sel_scores[k] /= w_sum;
            }

            const uint8_t *ge_base = (const uint8_t *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_gate_exps);
            const uint8_t *ue_base = (const uint8_t *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_up_exps);
            const uint8_t *de_base = (const uint8_t *)resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_down_exps);

            size_t ge_stride = (size_t)n_ff_e * row_byte_size(ld->ffn_gate_exps.ggml_type, embd, ctx->cfg.anti4k_pad_bytes);
            size_t ue_stride = (size_t)n_ff_e * row_byte_size(ld->ffn_up_exps.ggml_type, embd, ctx->cfg.anti4k_pad_bytes);
            size_t de_stride = (size_t)embd * row_byte_size(ld->ffn_down_exps.ggml_type, n_ff_e, ctx->cfg.anti4k_pad_bytes);

            memset(ctx->exp_acc, 0, sizeof(float) * embd);
            for (uint32_t k = 0; k < k_sel; k++) {
                uint32_t e = (uint32_t)sel_idx[k];
                parallel_gemv(ctx, ge_base + e * ge_stride, ld->ffn_gate_exps.ggml_type, ctx->xb, ctx->hb, n_ff_e, embd);
                parallel_gemv(ctx, ue_base + e * ue_stride, ld->ffn_up_exps.ggml_type, ctx->xb, ctx->hb2, n_ff_e, embd);
                sulimo_silu_mul_f32(ctx->hb, ctx->hb, ctx->hb2, n_ff_e);
                parallel_gemv(ctx, de_base + e * de_stride, ld->ffn_down_exps.ggml_type, ctx->hb, ctx->xb2, embd, n_ff_e);
                float wt = sel_scores[k];
                for (uint32_t d = 0; d < embd; d++) {
                    ctx->exp_acc[d] += wt * ctx->xb2[d];
                }
            }
            for (uint32_t d = 0; d < embd; d++) {
                ctx->x[d] += ctx->exp_acc[d];
            }
        } else {
            const uint32_t n_ff = ld->ffn_gate.rows > 0U ? ld->ffn_gate.rows : ctx->cfg.n_ff;
            const void *w_gate = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_gate);
            const void *w_up   = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_up);
            const void *w_down = resolve_layer_tensor(ctx, l, lbase, lspan, &ld->ffn_down);

            parallel_gemv(ctx, w_gate, ld->ffn_gate.ggml_type, ctx->xb, ctx->hb, n_ff, embd);
            parallel_gemv(ctx, w_up,   ld->ffn_up.ggml_type,   ctx->xb, ctx->hb2, n_ff, embd);
            sulimo_silu_mul_f32(ctx->hb, ctx->hb, ctx->hb2, n_ff);
            parallel_gemv(ctx, w_down, ld->ffn_down.ggml_type, ctx->hb, ctx->xb2, embd, n_ff);
            for (uint32_t d = 0; d < embd; d++) {
                ctx->x[d] += ctx->xb2[d];
            }
        }
    }

    if (!compute_logits || out_logits == NULL) {
        return 0;
    }

    /* 3. Final RMSNorm & LM Head Logits */
    const void *onorm_ptr = resolve_global_tensor(ctx, &ctx->cfg.output_norm);
    const float *onorm_w = get_norm_f32(ctx, onorm_ptr, &ctx->cfg.output_norm);
    sulimo_rmsnorm_f32(ctx->x, ctx->x, onorm_w, embd, eps);

    const SulimoInferTensor *out_t = (ctx->cfg.output_proj.size_bytes > 0)
        ? &ctx->cfg.output_proj
        : &ctx->cfg.token_embd;
    const void *out_w = resolve_global_tensor(ctx, out_t);
    if (out_w == NULL) {
        return -3;
    }
    parallel_gemv(ctx, out_w, out_t->ggml_type, ctx->x, out_logits, ctx->cfg.vocab_size, embd);
    return 0;
}
