#ifndef SULIMO_ABI_H
#define SULIMO_ABI_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Sulimo-Valinor Single Source of Truth ABI Contract
 * Version: 0.1.0 (0x00010000)
 * ========================================================================= */

#define SULIMO_ABI_VERSION        0x00010000U
#define SULIMO_SPSC_MAGIC         0x53554C49U /* "SULI" */
#define SULIMO_MAX_CPU_WORDS      16U         /* 16 * 64 = 1024 logical CPUs */
#define SULIMO_ANTI_4K_PAD_BYTES  64U         /* Anti-4K-aliasing row stride pad */

/* -------------------------------------------------------------------------
 * 1. Hardware & DDR4 Topology (HAL)
 * ------------------------------------------------------------------------- */

typedef enum SulimoIntelGen {
    SULIMO_GEN_UNKNOWN = 0,
    SULIMO_GEN_HASWELL_BROADWELL = 1,
    SULIMO_GEN_SKYLAKE_KABY = 2,
    SULIMO_GEN_COFFEE_WHISKEY = 3,
    SULIMO_GEN_ICE_TIGER = 4,
    SULIMO_GEN_ALDER_RAPTOR = 5
} SulimoIntelGen;

typedef enum SulimoSimdFlags {
    SULIMO_SIMD_NONE     = 0U,
    SULIMO_SIMD_AVX2     = (1U << 0),
    SULIMO_SIMD_FMA3     = (1U << 1),
    SULIMO_SIMD_BMI2     = (1U << 2),
    SULIMO_SIMD_AVX_VNNI = (1U << 3),
    SULIMO_SIMD_F16C     = (1U << 4)
} SulimoSimdFlags;

typedef enum SulimoDramType {
    SULIMO_DRAM_UNKNOWN = 0,
    SULIMO_DRAM_UDIMM_DUAL = 1,
    SULIMO_DRAM_UDIMM_SINGLE = 2,
    SULIMO_DRAM_SODIMM_DUAL = 3,
    SULIMO_DRAM_SODIMM_SINGLE = 4,
    SULIMO_DRAM_DDR5_DUAL = 5
} SulimoDramType;

typedef enum SulimoFsType {
    SULIMO_FS_UNKNOWN = 0,
    SULIMO_FS_EXT4 = 1,
    SULIMO_FS_BTRFS = 2,
    SULIMO_FS_OTHER = 3
} SulimoFsType;

typedef struct SulimoHwProfile {
    uint32_t       abi_version;
    SulimoIntelGen intel_gen;
    uint32_t       simd_flags;
    SulimoDramType dram_type;
    bool           dram_probe_used;
    bool           io_uring_available;
    bool           fiemap_available;
    bool           ficlonerange_available;
    bool           igpu_vulkan_eligible;
    uint8_t        _pad0[3];
    double         dram_bandwidth_gbps;
    uint32_t       recommended_compute_threads;
    uint32_t       p_core_count;
    uint32_t       e_core_count;
    uint32_t       dio_align_bytes;
    SulimoFsType   fs_type;
    int32_t        nvme_temp_mc;      /* Millidegrees Celsius; <0 if unavailable */
    uint64_t       rapl_power_uw;     /* Microwatts; 0 if unavailable */
    uint64_t       p_core_mask[SULIMO_MAX_CPU_WORDS];
    uint64_t       e_core_mask[SULIMO_MAX_CPU_WORDS];
} SulimoHwProfile;

/* -------------------------------------------------------------------------
 * 2. Quantization & Tensor Descriptors
 * ------------------------------------------------------------------------- */

typedef enum SulimoQuantType {
    SULIMO_QUANT_Q4_K_M = 0,
    SULIMO_QUANT_Q5_K_M = 1,
    SULIMO_QUANT_Q8_0 = 2,
    SULIMO_QUANT_IQ4_XS = 3,
    SULIMO_QUANT_F16 = 4,
    SULIMO_QUANT_F32 = 5,
    SULIMO_QUANT_COLIBRI_NIBBLE_SPLIT_Q4 = 6
} SulimoQuantType;

typedef enum SulimoTensorFlags {
    SULIMO_TENSOR_FLAG_NONE          = 0U,
    SULIMO_TENSOR_FLAG_PINNED        = (1U << 0),
    SULIMO_TENSOR_FLAG_MOE_EXPERT    = (1U << 1),
    SULIMO_TENSOR_FLAG_ANTI_4K_PADDED = (1U << 2)
} SulimoTensorFlags;

typedef struct SulimoTensorDesc {
    uint64_t        offset;
    uint64_t        size_bytes;
    uint64_t        ne[4];
    uint64_t        nb[4];
    SulimoQuantType quant_type;
    uint32_t        flags;
    int32_t         layer_idx;
    int32_t         expert_idx;
} SulimoTensorDesc;

/* -------------------------------------------------------------------------
 * 3. Vulkan Push Constants (16-byte aligned GLSL push_constant layouts)
 * ------------------------------------------------------------------------- */

typedef struct SulimoVkMatmulPush {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t quant_type;
    uint32_t stride_a;
    uint32_t stride_b;
    uint32_t flags;
    uint32_t reserved;
} __attribute__((aligned(16))) SulimoVkMatmulPush;

typedef struct SulimoVkNormPush {
    uint32_t n_cols;
    uint32_t n_rows;
    uint32_t stride;
    uint32_t flags;
    float    eps;
    uint32_t reserved[3];
} __attribute__((aligned(16))) SulimoVkNormPush;

typedef struct SulimoVkRopePush {
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    uint32_t flags;
    float    freq_base;
    float    freq_scale;
    uint32_t reserved[2];
} __attribute__((aligned(16))) SulimoVkRopePush;

typedef struct SulimoVkAttnPush {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    uint32_t kv_len;
    uint32_t flags;
    uint32_t reserved0;
    uint32_t reserved1;
    float    scale;
    uint32_t pad[3];
} __attribute__((aligned(16))) SulimoVkAttnPush;

/* -------------------------------------------------------------------------
 * 4. Sampler Config & Performance Telemetry
 * ------------------------------------------------------------------------- */

typedef struct SulimoSamplerParams {
    float           temperature;
    float           top_p;
    float           min_p;
    float           repeat_penalty;
    int32_t         top_k;
    uint32_t        vocab_size;
    uint64_t        seed;
    const uint32_t *grammar_bitmask;
    uint32_t        grammar_words;
    uint32_t        reserved;
} SulimoSamplerParams;

typedef struct SulimoPerfStats {
    double   ttft_ms;
    double   tok_per_sec;
    double   rss_mb;
    double   nvme_temp_c;
    double   rapl_watts;
    uint32_t pinned_layers;
    uint32_t total_layers;
    uint32_t active_moe_experts;
    uint32_t total_moe_experts;
} SulimoPerfStats;

/* -------------------------------------------------------------------------
 * 5. Lock-Free SPSC Ring Buffer Header (64-byte cache-line padded)
 * ------------------------------------------------------------------------- */

typedef enum SulimoSpscStatus {
    SULIMO_SPSC_STATUS_INIT     = 0U,
    SULIMO_SPSC_STATUS_RUNNING  = (1U << 0),
    SULIMO_SPSC_STATUS_ERROR    = (1U << 1),
    SULIMO_SPSC_STATUS_SHUTDOWN = (1U << 2)
} SulimoSpscStatus;

typedef struct SulimoSpscHeader {
    /* Cache line 0: immutable config + watchdog telemetry */
    uint32_t magic;
    uint32_t abi_version;
    uint32_t capacity;
    uint32_t slot_size;
    int32_t  worker_pid;
    uint32_t status_flags;
    uint64_t heartbeat_ns;
    uint64_t reserved0[4];

    /* Cache line 1: producer-owned write index */
    uint64_t write_idx __attribute__((aligned(64)));

    /* Cache line 2: consumer-owned read index */
    uint64_t read_idx __attribute__((aligned(64)));
} __attribute__((aligned(64))) SulimoSpscHeader;

/* -------------------------------------------------------------------------
 * 6. C11 Compile-Time ABI Layout Assertions
 * ------------------------------------------------------------------------- */

_Static_assert(sizeof(bool) == 1, "ABI requires 1-byte bool");
_Static_assert(sizeof(SulimoIntelGen) == 4, "ABI requires 4-byte SulimoIntelGen");
_Static_assert(sizeof(SulimoDramType) == 4, "ABI requires 4-byte SulimoDramType");
_Static_assert(sizeof(SulimoFsType) == 4, "ABI requires 4-byte SulimoFsType");
_Static_assert(sizeof(SulimoQuantType) == 4, "ABI requires 4-byte SulimoQuantType");
_Static_assert(sizeof(_Atomic uint64_t) == sizeof(uint64_t), "Atomic u64 size mismatch");

/* SulimoHwProfile */
_Static_assert(offsetof(SulimoHwProfile, abi_version) == 0, "HwProfile.abi_version offset");
_Static_assert(offsetof(SulimoHwProfile, intel_gen) == 4, "HwProfile.intel_gen offset");
_Static_assert(offsetof(SulimoHwProfile, simd_flags) == 8, "HwProfile.simd_flags offset");
_Static_assert(offsetof(SulimoHwProfile, dram_type) == 12, "HwProfile.dram_type offset");
_Static_assert(offsetof(SulimoHwProfile, dram_probe_used) == 16, "HwProfile.dram_probe_used offset");
_Static_assert(offsetof(SulimoHwProfile, dram_bandwidth_gbps) == 24, "HwProfile.dram_bandwidth_gbps offset");
_Static_assert(offsetof(SulimoHwProfile, recommended_compute_threads) == 32, "HwProfile.recommended_compute_threads offset");
_Static_assert(offsetof(SulimoHwProfile, fs_type) == 48, "HwProfile.fs_type offset");
_Static_assert(offsetof(SulimoHwProfile, rapl_power_uw) == 56, "HwProfile.rapl_power_uw offset");
_Static_assert(offsetof(SulimoHwProfile, p_core_mask) == 64, "HwProfile.p_core_mask offset");
_Static_assert(offsetof(SulimoHwProfile, e_core_mask) == 192, "HwProfile.e_core_mask offset");
_Static_assert(sizeof(SulimoHwProfile) == 320, "SulimoHwProfile size must be 320");

/* SulimoTensorDesc */
_Static_assert(offsetof(SulimoTensorDesc, offset) == 0, "TensorDesc.offset offset");
_Static_assert(offsetof(SulimoTensorDesc, size_bytes) == 8, "TensorDesc.size_bytes offset");
_Static_assert(offsetof(SulimoTensorDesc, ne) == 16, "TensorDesc.ne offset");
_Static_assert(offsetof(SulimoTensorDesc, nb) == 48, "TensorDesc.nb offset");
_Static_assert(offsetof(SulimoTensorDesc, quant_type) == 80, "TensorDesc.quant_type offset");
_Static_assert(offsetof(SulimoTensorDesc, flags) == 84, "TensorDesc.flags offset");
_Static_assert(offsetof(SulimoTensorDesc, layer_idx) == 88, "TensorDesc.layer_idx offset");
_Static_assert(offsetof(SulimoTensorDesc, expert_idx) == 92, "TensorDesc.expert_idx offset");
_Static_assert(sizeof(SulimoTensorDesc) == 96, "SulimoTensorDesc size must be 96");

/* Vulkan Push Constants */
_Static_assert(sizeof(SulimoVkMatmulPush) == 32, "SulimoVkMatmulPush size must be 32");
_Static_assert((sizeof(SulimoVkMatmulPush) % 16) == 0, "SulimoVkMatmulPush must be 16B aligned");
_Static_assert(sizeof(SulimoVkNormPush) == 32, "SulimoVkNormPush size must be 32");
_Static_assert((sizeof(SulimoVkNormPush) % 16) == 0, "SulimoVkNormPush must be 16B aligned");
_Static_assert(sizeof(SulimoVkRopePush) == 32, "SulimoVkRopePush size must be 32");
_Static_assert((sizeof(SulimoVkRopePush) % 16) == 0, "SulimoVkRopePush must be 16B aligned");
_Static_assert(sizeof(SulimoVkAttnPush) == 48, "SulimoVkAttnPush size must be 48");
_Static_assert((sizeof(SulimoVkAttnPush) % 16) == 0, "SulimoVkAttnPush must be 16B aligned");

/* Sampler & PerfStats */
_Static_assert(offsetof(SulimoSamplerParams, seed) == 24, "SamplerParams.seed offset");
_Static_assert(offsetof(SulimoSamplerParams, grammar_bitmask) == 32, "SamplerParams.grammar_bitmask offset");
_Static_assert(sizeof(SulimoSamplerParams) == 48, "SulimoSamplerParams size must be 48");

_Static_assert(offsetof(SulimoPerfStats, rapl_watts) == 32, "PerfStats.rapl_watts offset");
_Static_assert(offsetof(SulimoPerfStats, pinned_layers) == 40, "PerfStats.pinned_layers offset");
_Static_assert(sizeof(SulimoPerfStats) == 56, "SulimoPerfStats size must be 56");

/* SulimoSpscHeader */
_Static_assert(offsetof(SulimoSpscHeader, magic) == 0, "SpscHeader.magic offset");
_Static_assert(offsetof(SulimoSpscHeader, heartbeat_ns) == 24, "SpscHeader.heartbeat_ns offset");
_Static_assert(offsetof(SulimoSpscHeader, write_idx) == 64, "SpscHeader.write_idx must be 64B aligned");
_Static_assert(offsetof(SulimoSpscHeader, read_idx) == 128, "SpscHeader.read_idx must be 64B aligned");
_Static_assert(sizeof(SulimoSpscHeader) == 192, "SulimoSpscHeader size must be 192");

/* -------------------------------------------------------------------------
 * 7. C11 Kernel & HAL API Functions
 * ------------------------------------------------------------------------- */

uint32_t sulimo_abi_get_version(void);

int sulimo_hal_probe(const char *probe_path, SulimoHwProfile *out_profile);
double sulimo_dram_probe_15ms(void);
int sulimo_pin_thread_mask(const uint64_t *cpu_mask, size_t mask_words);

void sulimo_gemv_q4_k_anti4k(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
);

void sulimo_gemv_vnni_q4_k(
    const void * restrict weights,
    const int8_t * restrict x_q8,
    const float * restrict x_scales,
    float * restrict y,
    uint32_t rows,
    uint32_t cols,
    uint32_t stride_bytes
);

void sulimo_gemv_q8_0(
    const void * restrict weights,
    const float * restrict x,
    float * restrict y,
    uint32_t rows,
    uint32_t cols
);

void sulimo_rmsnorm_f32(
    float *dst,
    const float *x,
    const float *weight,
    uint32_t n,
    float eps
);

void sulimo_rope_f32(
    float *q,
    float *k,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    float freq_base
);

void sulimo_silu_mul_f32(
    float *dst,
    const float *gate,
    const float *up,
    uint32_t n
);

void sulimo_softmax_f32(
    float *x,
    uint32_t n
);

void sulimo_quantize_q4_k_row(
    const float *src,
    uint8_t *dst,
    uint32_t k,
    const float *imatrix_weights
);

void sulimo_quantize_q8_0_row(
    const float * restrict src,
    int8_t * restrict dst_q,
    float * restrict dst_scales,
    uint32_t cols
);

void sulimo_quantize_q8_0_row_imatrix(
    const float * restrict src,
    int8_t * restrict dst_q,
    float * restrict dst_scales,
    uint32_t cols,
    const float * restrict imatrix_weights
);

int32_t sulimo_sample_logits(
    float * restrict logits,
    const SulimoSamplerParams *params,
    const int32_t *recent_tokens,
    uint32_t recent_count
);

bool sulimo_vk_probe(char *device_name_out, size_t name_len);

/* -------------------------------------------------------------------------
 * 8. C11 Transformer Inference Engine (LFM2 / LFM2-MoE / LLaMA / Qwen2)
 * ------------------------------------------------------------------------- */

typedef enum SulimoInferArch {
    SULIMO_ARCH_LLAMA   = 0,
    SULIMO_ARCH_LFM2    = 1,
    SULIMO_ARCH_LFM2MOE = 2
} SulimoInferArch;

typedef struct SulimoInferTensor {
    uint64_t offset;
    uint64_t size_bytes;
    uint32_t ggml_type; /* 0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 14=Q6_K */
    uint32_t rows;      /* ne[1] */
    uint32_t cols;      /* ne[0] */
    uint32_t n_slices;  /* ne[2] (for MoE 3D expert tensors) */
} SulimoInferTensor;

typedef struct SulimoInferLayerDesc {
    uint64_t span_file_offset;
    uint32_t n_kv_head;
    uint32_t has_shortconv;
    uint32_t is_moe;
    uint32_t reserved;

    SulimoInferTensor attn_norm;
    SulimoInferTensor attn_q;
    SulimoInferTensor attn_k;
    SulimoInferTensor attn_v;
    SulimoInferTensor attn_q_norm;
    SulimoInferTensor attn_k_norm;
    SulimoInferTensor attn_output;
    SulimoInferTensor attn_q_bias;
    SulimoInferTensor attn_k_bias;
    SulimoInferTensor attn_v_bias;

    SulimoInferTensor shortconv_in;
    SulimoInferTensor shortconv_conv;
    SulimoInferTensor shortconv_out;

    SulimoInferTensor ffn_norm;
    SulimoInferTensor ffn_gate;
    SulimoInferTensor ffn_up;
    SulimoInferTensor ffn_down;

    SulimoInferTensor ffn_gate_inp;
    SulimoInferTensor exp_probs_b;
    SulimoInferTensor ffn_gate_exps;
    SulimoInferTensor ffn_up_exps;
    SulimoInferTensor ffn_down_exps;
} SulimoInferLayerDesc;

typedef struct SulimoInferConfig {
    uint32_t arch_type;
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t shortconv_l_cache;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t n_ff_exp;
    uint32_t n_threads;
    uint32_t rope_neox;
    uint32_t anti4k_pad_bytes;
    float    rms_eps;
    float    rope_freq_base;

    SulimoInferTensor token_embd;
    SulimoInferTensor output_norm;
    SulimoInferTensor output_proj;

    SulimoHwProfile hw_profile;
} SulimoInferConfig;

typedef struct SulimoInferCtx SulimoInferCtx;

typedef const void *(*SulimoAcquireLayerFn)(uint32_t layer_idx, size_t *out_bytes, void *user_data);

SulimoInferCtx *sulimo_infer_create(
    const SulimoInferConfig *cfg,
    const SulimoInferLayerDesc *layers,
    const char *gguf_path
);

void sulimo_infer_destroy(SulimoInferCtx *ctx);
void sulimo_infer_reset(SulimoInferCtx *ctx);

void sulimo_infer_set_layer_ptr(
    SulimoInferCtx *ctx,
    uint32_t layer_idx,
    const void *base_ptr,
    uint64_t span_file_offset
);

void sulimo_infer_set_layer_callback(
    SulimoInferCtx *ctx,
    SulimoAcquireLayerFn acquire_fn,
    void *user_data
);

int sulimo_infer_eval_token(
    SulimoInferCtx *ctx,
    int32_t token_id,
    uint32_t pos,
    bool compute_logits,
    float *out_logits
);

void sulimo_rope_neox_f32(
    float *q,
    float *k,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    float freq_base
);

#ifdef __cplusplus
}
#endif

#endif /* SULIMO_ABI_H */
