#include "sulimo-abi.h"

#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t id;
    float    prob;
} SulimoTokenCand;

static _Thread_local SulimoTokenCand *tl_cands = NULL;
static _Thread_local uint32_t         tl_cands_cap = 0;

static _Thread_local int32_t         *tl_rep_ht = NULL;
static _Thread_local uint32_t         tl_rep_ht_cap = 0;

static bool cpu_supports_avx2_fma(void) {
    uint32_t max_leaf = 0, b0 = 0, c0 = 0, d0 = 0;
    __cpuid(0, max_leaf, b0, c0, d0);
    if (max_leaf < 7U) {
        return false;
    }
    uint32_t a1 = 0, b1 = 0, c1 = 0, d1 = 0;
    __cpuid(1, a1, b1, c1, d1);
    if ((c1 & (1U << 27)) == 0 || (c1 & (1U << 12)) == 0) {
        return false;
    }
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0x6U) != 0x6U) {
        return false;
    }
    uint32_t a7 = 0, b7 = 0, c7 = 0, d7 = 0;
    __cpuid_count(7, 0, a7, b7, c7, d7);
    return (b7 & (1U << 5)) != 0;
}

/* -------------------------------------------------------------------------
 * Vectorized AVX2+FMA Softmax
 * ------------------------------------------------------------------------- */

__attribute__((target("avx2,fma")))
static inline __m256 avx2_exp_ps(__m256 x) {
    const __m256 min_x = _mm256_set1_ps(-88.0f);
    const __m256 max_x = _mm256_set1_ps(0.0f);
    x = _mm256_max_ps(x, min_x);
    x = _mm256_min_ps(x, max_x);

    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 t = _mm256_fnmadd_ps(fx, ln2_hi, x);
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
    /* Zero out underflowed lanes where input was <= -88.0f */
    __m256 valid = _mm256_cmp_ps(x, min_x, _CMP_GT_OQ);
    return _mm256_and_ps(res, valid);
}

__attribute__((target("avx2,fma")))
static float softmax_avx2(float * restrict logits, uint32_t n, float inv_temp) {
    __m256 v_inv_temp = _mm256_set1_ps(inv_temp);
    __m256 v_max = _mm256_set1_ps(-INFINITY);

    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(logits + i), v_inv_temp);
        _mm256_storeu_ps(logits + i, v);
        v_max = _mm256_max_ps(v_max, v);
    }

    __m128 hi = _mm256_extractf128_ps(v_max, 1);
    __m128 lo = _mm256_castps256_ps128(v_max);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128 m1 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, _MM_SHUFFLE(2, 3, 0, 1)));
    float max_val = _mm_cvtss_f32(m1);

    for (; i < n; i++) {
        float v = logits[i] * inv_temp;
        logits[i] = v;
        if (v > max_val) {
            max_val = v;
        }
    }

    __m256 v_max_b = _mm256_set1_ps(max_val);
    __m256 v_sum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_sub_ps(_mm256_loadu_ps(logits + i), v_max_b);
        __m256 e = avx2_exp_ps(v);
        _mm256_storeu_ps(logits + i, e);
        v_sum = _mm256_add_ps(v_sum, e);
    }

    __m128 shi = _mm256_extractf128_ps(v_sum, 1);
    __m128 slo = _mm256_castps256_ps128(v_sum);
    __m128 s = _mm_add_ps(slo, shi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);

    for (; i < n; i++) {
        float z = logits[i] - max_val;
        float e = (z > -88.0f) ? expf(z) : 0.0f;
        logits[i] = e;
        sum += e;
    }

    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        __m256 v_inv_sum = _mm256_set1_ps(inv_sum);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(logits + i), v_inv_sum);
            _mm256_storeu_ps(logits + i, p);
        }
        for (; i < n; i++) {
            logits[i] *= inv_sum;
        }
    }
    return sum;
}

static float softmax_scalar(float * restrict logits, uint32_t n, float inv_temp) {
    float max_val = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        float v = logits[i] * inv_temp;
        logits[i] = v;
        if (v > max_val) {
            max_val = v;
        }
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float z = logits[i] - max_val;
        float e = (z > -88.0f) ? expf(z) : 0.0f;
        logits[i] = e;
        sum += e;
    }
    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (uint32_t i = 0; i < n; i++) {
            logits[i] *= inv_sum;
        }
    }
    return sum;
}

/* -------------------------------------------------------------------------
 * Partial Quickselect (Top-K) & Comparator
 * ------------------------------------------------------------------------- */

static inline void swap_cand(SulimoTokenCand *a, SulimoTokenCand *b) {
    SulimoTokenCand tmp = *a;
    *a = *b;
    *b = tmp;
}

static void quickselect_top_k(SulimoTokenCand *arr, uint32_t n, uint32_t k) {
    if (k == 0 || k >= n) {
        return;
    }
    uint32_t left = 0;
    uint32_t right = n - 1U;
    uint32_t target = k - 1U;

    while (left < right) {
        uint32_t mid = left + ((right - left) >> 1);
        float pivot = arr[mid].prob;
        uint32_t i = left;
        uint32_t j = right;
        while (i <= j) {
            while (arr[i].prob > pivot) i++;
            while (arr[j].prob < pivot) j--;
            if (i <= j) {
                swap_cand(&arr[i], &arr[j]);
                i++;
                if (j == 0) break;
                j--;
            }
        }
        if (target <= j) {
            right = j;
        } else if (target >= i) {
            left = i;
        } else {
            break;
        }
    }
}

static int cmp_cand_desc(const void *pa, const void *pb) {
    const SulimoTokenCand *a = (const SulimoTokenCand *)pa;
    const SulimoTokenCand *b = (const SulimoTokenCand *)pb;
    if (a->prob > b->prob) return -1;
    if (a->prob < b->prob) return 1;
    return (a->id < b->id) ? -1 : (a->id > b->id);
}

static inline uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0ULL) {
        x = 0x9E3779B97F4A7C15ULL;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* -------------------------------------------------------------------------
 * Public Sampler API
 * ------------------------------------------------------------------------- */

int32_t sulimo_sample_logits(
    float * restrict logits,
    const SulimoSamplerParams *params,
    const int32_t *recent_tokens,
    uint32_t recent_count
) {
    if (logits == NULL || params == NULL || params->vocab_size == 0) {
        return -1;
    }

    const uint32_t vocab_size = params->vocab_size;

    /* 1. Repetition Penalty (O(recent) open-addressed hash table deduplication) */
    if (recent_tokens != NULL && recent_count > 0 &&
        params->repeat_penalty > 0.0f && params->repeat_penalty != 1.0f) {
        const float pen = params->repeat_penalty;
        int32_t stack_ht[1024];
        int32_t *ht = stack_ht;
        uint32_t ht_cap = 1024U;

        if (recent_count > 512U) {
            uint32_t needed = 1024U;
            while (needed < recent_count * 2U && needed < (1U << 30)) {
                needed <<= 1;
            }
            if (needed > tl_rep_ht_cap) {
                int32_t *grown = (int32_t *)realloc(tl_rep_ht, sizeof(int32_t) * needed);
                if (grown != NULL) {
                    tl_rep_ht = grown;
                    tl_rep_ht_cap = needed;
                }
            }
            if (tl_rep_ht != NULL && tl_rep_ht_cap >= needed) {
                ht = tl_rep_ht;
                ht_cap = needed;
            }
        }

        if (ht != stack_ht || recent_count <= 512U) {
            memset(ht, 0xFF, sizeof(int32_t) * ht_cap);
            const uint32_t mask = ht_cap - 1U;
            for (uint32_t i = 0; i < recent_count; i++) {
                int32_t tok = recent_tokens[i];
                if (tok < 0 || (uint32_t)tok >= vocab_size) {
                    continue;
                }
                uint32_t idx = ((uint32_t)tok * 2654435761U) & mask;
                bool seen = false;
                while (ht[idx] != -1) {
                    if (ht[idx] == tok) {
                        seen = true;
                        break;
                    }
                    idx = (idx + 1U) & mask;
                }
                if (seen) {
                    continue;
                }
                ht[idx] = tok;
                if (logits[tok] > 0.0f) {
                    logits[tok] /= pen;
                } else {
                    logits[tok] *= pen;
                }
            }
        } else {
            /* Fallback if realloc failed for huge recent_count */
            for (uint32_t i = 0; i < recent_count; i++) {
                int32_t tok = recent_tokens[i];
                if (tok < 0 || (uint32_t)tok >= vocab_size) {
                    continue;
                }
                bool seen = false;
                for (uint32_t j = 0; j < i; j++) {
                    if (recent_tokens[j] == tok) {
                        seen = true;
                        break;
                    }
                }
                if (seen) {
                    continue;
                }
                if (logits[tok] > 0.0f) {
                    logits[tok] /= pen;
                } else {
                    logits[tok] *= pen;
                }
            }
        }
    }

    /* 2. 64-bit / 32-bit Grammar Bitmask Masking */
    if (params->grammar_bitmask != NULL && params->grammar_words > 0) {
        const uint32_t *mask32 = params->grammar_bitmask;
        const uint32_t mask_words = params->grammar_words;
        for (uint32_t t = 0; t < vocab_size; t++) {
            uint32_t w = t >> 5;
            uint32_t b = t & 31U;
            if (w >= mask_words || ((mask32[w] >> b) & 1U) == 0U) {
                logits[t] = -INFINITY;
            }
        }
    }

    /* 3. Greedy decoding (temperature <= 0) */
    if (params->temperature <= 0.0f) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < vocab_size; i++) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return (int32_t)best_id;
    }

    /* 4. Vectorized AVX2 Softmax */
    const float inv_temp = 1.0f / params->temperature;
    if (cpu_supports_avx2_fma()) {
        softmax_avx2(logits, vocab_size, inv_temp);
    } else {
        softmax_scalar(logits, vocab_size, inv_temp);
    }

    /* Find max_prob for Min-P */
    float max_prob = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        if (logits[i] > max_prob) {
            max_prob = logits[i];
        }
    }
    const float min_p_thresh = (params->min_p > 0.0f) ? (params->min_p * max_prob) : 0.0f;

    /* 5. Collect surviving candidates using thread_local scratch buffer */
    if (vocab_size > tl_cands_cap) {
        SulimoTokenCand *grown = (SulimoTokenCand *)realloc(
            tl_cands, sizeof(SulimoTokenCand) * vocab_size
        );
        if (grown == NULL) {
            /* Fallback to argmax on OOM */
            uint32_t best_id = 0;
            float best_val = logits[0];
            for (uint32_t i = 1; i < vocab_size; i++) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            }
            return (int32_t)best_id;
        }
        tl_cands = grown;
        tl_cands_cap = vocab_size;
    }
    SulimoTokenCand *cands = tl_cands;

    uint32_t n_cands = 0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        float p = logits[i];
        if (p > 0.0f && p >= min_p_thresh) {
            cands[n_cands].id = i;
            cands[n_cands].prob = p;
            n_cands++;
        }
    }

    if (n_cands == 0) {
        return 0;
    }

    /* 6. Partial Quickselect Top-K (only sort when Top-P nucleus filtering is active) */
    uint32_t active_n = n_cands;
    if (params->top_k > 0 && (uint32_t)params->top_k < active_n) {
        active_n = (uint32_t)params->top_k;
        quickselect_top_k(cands, n_cands, active_n);
    }

    /* 7. Top-P (Nucleus) Filtering */
    if (params->top_p > 0.0f && params->top_p < 1.0f) {
        qsort(cands, active_n, sizeof(SulimoTokenCand), cmp_cand_desc);
        float cum = 0.0f;
        uint32_t cutoff = active_n;
        for (uint32_t i = 0; i < active_n; i++) {
            cum += cands[i].prob;
            if (cum >= params->top_p) {
                cutoff = i + 1U;
                break;
            }
        }
        active_n = (cutoff > 0U) ? cutoff : 1U;
    }

    /* 8. Deterministic PRNG Sampling (xorshift64*) */
    double total_prob = 0.0;
    for (uint32_t i = 0; i < active_n; i++) {
        total_prob += (double)cands[i].prob;
    }

    uint64_t rng_state = params->seed;
    uint64_t r = xorshift64star(&rng_state);
    double u = ((double)(r >> 11) * (1.0 / 9007199254740992.0)) * total_prob;

    double accum = 0.0;
    int32_t selected = (int32_t)cands[active_n - 1U].id;
    for (uint32_t i = 0; i < active_n; i++) {
        accum += (double)cands[i].prob;
        if (accum >= u) {
            selected = (int32_t)cands[i].id;
            break;
        }
    }

    return selected;
}
