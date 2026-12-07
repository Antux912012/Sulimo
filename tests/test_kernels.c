#include "sulimo-abi.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void sulimo_dequant_q4_k_row(const void * restrict src, float * restrict dst, uint32_t cols);
void sulimo_quantize_q8_0_row(const float * restrict src, int8_t * restrict dst_q,
                              float * restrict dst_scales, uint32_t cols);

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
} TestBlockQ4K;

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t   qs[32];
} TestBlockQ8_0;

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = (exp == 0U) ? sign : (sign | ((exp + 112U) << 23) | (mant << 13));
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void test_hal(void) {
    SulimoHwProfile prof;
    assert(sulimo_hal_probe(".", &prof) == 0);
    assert(prof.abi_version == SULIMO_ABI_VERSION);
    assert(prof.p_core_count >= 1);
    assert(prof.recommended_compute_threads >= 1);
    assert(prof.dram_bandwidth_gbps > 0.0);

    int pin_rc = sulimo_pin_thread_mask(prof.p_core_mask, SULIMO_MAX_CPU_WORDS);
    assert(pin_rc == 0);

    printf("[HAL] gen=%d simd=0x%x dram=%d bw=%.2f GB/s p=%u e=%u rec_threads=%u dio=%u uring=%d\n",
           (int)prof.intel_gen, prof.simd_flags, (int)prof.dram_type,
           prof.dram_bandwidth_gbps, prof.p_core_count, prof.e_core_count,
           prof.recommended_compute_threads, prof.dio_align_bytes,
           (int)prof.io_uring_available);
}

static void test_gemv_q8_0(void) {
    const uint32_t rows = 8;
    const uint32_t cols = 512; /* 16 blocks */
    const uint32_t nb = cols / 32;

    TestBlockQ8_0 *w = calloc(rows * nb, sizeof(TestBlockQ8_0));
    float *x = calloc(cols, sizeof(float));
    float *y = calloc(rows, sizeof(float));
    assert(w && x && y);

    for (uint32_t c = 0; c < cols; c++) {
        x[c] = sinf((float)c * 0.031f);
    }

    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            TestBlockQ8_0 *blk = &w[r * nb + b];
            blk->d = f32_to_f16(0.05f * (float)((r % 3) + 1));
            for (uint32_t i = 0; i < 32; i++) {
                blk->qs[i] = (int8_t)(((int)(r * 7 + b * 13 + i * 3) % 127) - 63);
            }
        }
    }

    sulimo_gemv_q8_0(w, x, y, rows, cols);

    for (uint32_t r = 0; r < rows; r++) {
        double ref = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const TestBlockQ8_0 *blk = &w[r * nb + b];
            float d = f16_to_f32(blk->d);
            for (uint32_t i = 0; i < 32; i++) {
                ref += (double)d * (double)blk->qs[i] * (double)x[b * 32 + i];
            }
        }
        double err = fabs((double)y[r] - ref) / (fabs(ref) + 1e-6);
        assert(err < 1e-3);
    }

    free(w);
    free(x);
    free(y);
}

static void test_gemv_q4_k(void) {
    const uint32_t rows = 6;
    const uint32_t cols = 512; /* 2 super-blocks */
    const uint32_t nb = cols / 256;
    const uint32_t stride_bytes = (uint32_t)(nb * sizeof(TestBlockQ4K) + SULIMO_ANTI_4K_PAD_BYTES);

    uint8_t *w = calloc(rows, stride_bytes);
    float *x = calloc(cols, sizeof(float));
    float *deq = calloc(cols, sizeof(float));
    float *y = calloc(rows, sizeof(float));
    float *y_vnni = calloc(rows, sizeof(float));
    int8_t *x_q8 = calloc(cols, sizeof(int8_t));
    float *x_scales = calloc(cols / 32, sizeof(float));
    assert(w && x && deq && y && y_vnni && x_q8 && x_scales);

    for (uint32_t c = 0; c < cols; c++) {
        x[c] = cosf((float)c * 0.017f) * 1.5f;
    }
    sulimo_quantize_q8_0_row(x, x_q8, x_scales, cols);

    for (uint32_t r = 0; r < rows; r++) {
        TestBlockQ4K *row = (TestBlockQ4K *)(w + (size_t)r * stride_bytes);
        for (uint32_t b = 0; b < nb; b++) {
            row[b].d = f32_to_f16(0.02f * (float)(r + 1));
            row[b].dmin = f32_to_f16(0.01f * (float)(b + 1));
            for (int k = 0; k < 12; k++) {
                row[b].scales[k] = (uint8_t)((r * 5 + b * 3 + k * 7) & 0x3F);
            }
            for (int k = 0; k < 128; k++) {
                row[b].qs[k] = (uint8_t)(((r + k * 5) & 0x0F) | (((b + k * 3) & 0x0F) << 4));
            }
        }
    }

    sulimo_gemv_q4_k_anti4k(w, x, y, rows, cols, stride_bytes);
    sulimo_gemv_vnni_q4_k(w, x_q8, x_scales, y_vnni, rows, cols, stride_bytes);

    for (uint32_t r = 0; r < rows; r++) {
        sulimo_dequant_q4_k_row(w + (size_t)r * stride_bytes, deq, cols);
        double ref = 0.0;
        double ref_q8 = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            ref += (double)deq[c] * (double)x[c];
            ref_q8 += (double)deq[c] * (double)x_q8[c] * (double)x_scales[c / 32];
        }
        double err = fabs((double)y[r] - ref) / (fabs(ref) + 1e-6);
        double err_vnni = fabs((double)y_vnni[r] - ref_q8) / (fabs(ref_q8) + 1e-6);
        assert(err < 1e-3);
        assert(err_vnni < 1e-3);
    }

    free(w);
    free(x);
    free(deq);
    free(y);
    free(y_vnni);
    free(x_q8);
    free(x_scales);
}

static void test_sampler(void) {
    const uint32_t vocab = 152000;
    float *logits = calloc(vocab, sizeof(float));
    assert(logits);

    for (uint32_t i = 0; i < vocab; i++) {
        logits[i] = -5.0f + 0.00001f * (float)(i % 1000);
    }
    logits[42] = 10.0f;
    logits[99] = 9.5f;

    /* Grammar bitmask allowing only token 99 */
    uint32_t mask_words = (vocab + 31U) / 32U;
    uint32_t *gmask = calloc(mask_words, sizeof(uint32_t));
    assert(gmask);
    gmask[99 / 32U] |= (1U << (99 % 32U));

    SulimoSamplerParams params = {
        .temperature = 0.7f,
        .top_p = 0.9f,
        .min_p = 0.05f,
        .repeat_penalty = 1.2f,
        .top_k = 40,
        .vocab_size = vocab,
        .seed = 0x123456789ABCDEF0ULL,
        .grammar_bitmask = gmask,
        .grammar_words = mask_words,
        .reserved = 0
    };

    int32_t recent[2] = {42, 7};
    int32_t tok = sulimo_sample_logits(logits, &params, recent, 2);
    assert(tok == 99);

    /* Benchmark 152k vocabulary sampling without grammar mask */
    for (uint32_t i = 0; i < vocab; i++) {
        logits[i] = sinf((float)i * 0.1f) * 3.0f;
    }
    params.grammar_bitmask = NULL;
    params.grammar_words = 0;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int32_t tok2 = sulimo_sample_logits(logits, &params, recent, 2);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    assert(tok2 >= 0 && (uint32_t)tok2 < vocab);
    printf("[Sampler] 152k vocab sampled token=%d in %.3f ms\n", tok2, ms);

    free(gmask);
    free(logits);
}

static void test_elementwise_and_quant(void) {
    /* 1. RMSNorm */
    {
        const uint32_t n = 67; /* non-multiple of 8 to test tail */
        float x[67], w[67], dst[67];
        double sum_sq = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            x[i] = sinf((float)i * 0.13f) * 2.0f;
            w[i] = 0.5f + 0.01f * (float)i;
            sum_sq += (double)x[i] * (double)x[i];
        }
        const float eps = 1e-5f;
        sulimo_rmsnorm_f32(dst, x, w, n, eps);
        double inv_rms = 1.0 / sqrt(sum_sq / (double)n + (double)eps);
        for (uint32_t i = 0; i < n; i++) {
            double ref = (double)x[i] * inv_rms * (double)w[i];
            assert(fabs((double)dst[i] - ref) < 1e-5);
        }
    }

    /* 2. RoPE */
    {
        const uint32_t n_heads = 2;
        const uint32_t n_kv = 1;
        const uint32_t hd = 16;
        const uint32_t pos = 5;
        const float base = 10000.0f;
        float q[32], k[16], q_orig[32];
        for (uint32_t i = 0; i < n_heads * hd; i++) {
            q[i] = cosf((float)i * 0.2f);
            q_orig[i] = q[i];
        }
        for (uint32_t i = 0; i < n_kv * hd; i++) {
            k[i] = sinf((float)i * 0.3f);
        }
        sulimo_rope_f32(q, k, n_heads, n_kv, hd, pos, base);
        for (uint32_t h = 0; h < n_heads; h++) {
            for (uint32_t p = 0; p < hd / 2; p++) {
                float theta = (float)pos * powf(base, -2.0f * (float)p / (float)hd);
                float c = cosf(theta), s = sinf(theta);
                uint32_t idx = h * hd + 2 * p;
                float r0 = q_orig[idx] * c - q_orig[idx + 1] * s;
                float r1 = q_orig[idx] * s + q_orig[idx + 1] * c;
                assert(fabsf(q[idx] - r0) < 1e-5f);
                assert(fabsf(q[idx + 1] - r1) < 1e-5f);
            }
        }
    }

    /* 3. SiLU * Mul */
    {
        const uint32_t n = 37;
        float gate[37], up[37], dst[37];
        for (uint32_t i = 0; i < n; i++) {
            gate[i] = -6.0f + 0.35f * (float)i;
            up[i] = cosf((float)i * 0.1f);
        }
        sulimo_silu_mul_f32(dst, gate, up, n);
        for (uint32_t i = 0; i < n; i++) {
            double ref = ((double)gate[i] / (1.0 + exp(-(double)gate[i]))) * (double)up[i];
            assert(fabs((double)dst[i] - ref) < 1e-4);
        }
    }

    /* 4. Softmax */
    {
        const uint32_t n = 19;
        float x[19];
        for (uint32_t i = 0; i < n; i++) {
            x[i] = -2.0f + 0.25f * (float)i;
        }
        sulimo_softmax_f32(x, n);
        double sum = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            assert(x[i] >= 0.0f && x[i] <= 1.0f);
            sum += (double)x[i];
        }
        assert(fabs(sum - 1.0) < 1e-5);
    }

    /* 5. Q4_K Quantize (with & without imatrix_weights) + Dequant roundtrip */
    {
        const uint32_t cols = 256;
        float src[256], imat[256], deq[256];
        uint8_t q4k[144];
        for (uint32_t i = 0; i < cols; i++) {
            src[i] = sinf((float)i * 0.07f) * 0.5f;
            imat[i] = 1.0f + (float)(i % 8) * 0.5f;
        }
        sulimo_quantize_q4_k_row(src, q4k, cols, NULL);
        sulimo_dequant_q4_k_row(q4k, deq, cols);
        double mse_no_imat = 0.0;
        for (uint32_t i = 0; i < cols; i++) {
            double diff = (double)deq[i] - (double)src[i];
            mse_no_imat += diff * diff;
        }
        assert((mse_no_imat / cols) < 0.01);

        sulimo_quantize_q4_k_row(src, q4k, cols, imat);
        sulimo_dequant_q4_k_row(q4k, deq, cols);
        double mse_imat = 0.0;
        for (uint32_t i = 0; i < cols; i++) {
            double diff = (double)deq[i] - (double)src[i];
            mse_imat += diff * diff;
        }
        assert((mse_imat / cols) < 0.01);
    }

    /* 6. Q8_0 Quantize with imatrix_weights */
    {
        const uint32_t cols = 64;
        float src[64], imat[64], scales[2];
        int8_t qs[64];
        for (uint32_t i = 0; i < cols; i++) {
            src[i] = cosf((float)i * 0.11f);
            imat[i] = 1.0f + 0.1f * (float)i;
        }
        sulimo_quantize_q8_0_row_imatrix(src, qs, scales, cols, imat);
        for (uint32_t i = 0; i < cols; i++) {
            float recon = (float)qs[i] * scales[i / 32];
            assert(fabsf(recon - src[i]) < 0.02f);
        }
    }
}

int main(void) {
    test_hal();
    test_gemv_q8_0();
    test_gemv_q4_k();
    test_sampler();
    test_elementwise_and_quant();
    printf("test_kernels PASSED\n");
    return 0;
}
