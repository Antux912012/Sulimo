[CCode (cprefix = "sulimo_", lower_case_cprefix = "sulimo_", cheader_filename = "sulimo-abi.h")]
namespace Sulimo {
    [CCode (cname = "SULIMO_ABI_VERSION")]
    public const uint32 ABI_VERSION;

    [CCode (cname = "SULIMO_SPSC_MAGIC")]
    public const uint32 SPSC_MAGIC;

    [CCode (cname = "SULIMO_MAX_CPU_WORDS")]
    public const uint MAX_CPU_WORDS;

    [CCode (cname = "SULIMO_ANTI_4K_PAD_BYTES")]
    public const uint ANTI_4K_PAD_BYTES;

    [CCode (cname = "SulimoIntelGen", cprefix = "SULIMO_GEN_", has_type_id = false)]
    public enum IntelGen {
        UNKNOWN,
        HASWELL_BROADWELL,
        SKYLAKE_KABY,
        COFFEE_WHISKEY,
        ICE_TIGER,
        ALDER_RAPTOR
    }

    [Flags]
    [CCode (cname = "SulimoSimdFlags", cprefix = "SULIMO_SIMD_", has_type_id = false)]
    public enum SimdFlags {
        NONE,
        AVX2,
        FMA3,
        BMI2,
        AVX_VNNI,
        F16C
    }

    [CCode (cname = "SulimoDramType", cprefix = "SULIMO_DRAM_", has_type_id = false)]
    public enum DramType {
        UNKNOWN,
        UDIMM_DUAL,
        UDIMM_SINGLE,
        SODIMM_DUAL,
        SODIMM_SINGLE,
        DDR5_DUAL
    }

    [CCode (cname = "SulimoFsType", cprefix = "SULIMO_FS_", has_type_id = false)]
    public enum FsType {
        UNKNOWN,
        EXT4,
        BTRFS,
        OTHER
    }

    [CCode (cname = "SulimoQuantType", cprefix = "SULIMO_QUANT_", has_type_id = false)]
    public enum QuantType {
        Q4_K_M,
        Q5_K_M,
        Q8_0,
        IQ4_XS,
        F16,
        F32,
        COLIBRI_NIBBLE_SPLIT_Q4
    }

    [Flags]
    [CCode (cname = "SulimoTensorFlags", cprefix = "SULIMO_TENSOR_FLAG_", has_type_id = false)]
    public enum TensorFlags {
        NONE,
        PINNED,
        MOE_EXPERT,
        ANTI_4K_PADDED
    }

    [Flags]
    [CCode (cname = "SulimoSpscStatus", cprefix = "SULIMO_SPSC_STATUS_", has_type_id = false)]
    public enum SpscStatus {
        INIT,
        RUNNING,
        ERROR,
        SHUTDOWN
    }

    [CCode (cname = "SulimoHwProfile", has_type_id = false)]
    public struct HwProfile {
        public uint32 abi_version;
        public IntelGen intel_gen;
        public uint32 simd_flags;
        public DramType dram_type;
        public bool dram_probe_used;
        public bool io_uring_available;
        public bool fiemap_available;
        public bool ficlonerange_available;
        public bool igpu_vulkan_eligible;
        public double dram_bandwidth_gbps;
        public uint32 recommended_compute_threads;
        public uint32 p_core_count;
        public uint32 e_core_count;
        public uint32 dio_align_bytes;
        public FsType fs_type;
        public int32 nvme_temp_mc;
        public uint64 rapl_power_uw;
        public uint64 p_core_mask[16];
        public uint64 e_core_mask[16];
    }

    [CCode (cname = "SulimoTensorDesc", has_type_id = false)]
    public struct TensorDesc {
        public uint64 offset;
        public uint64 size_bytes;
        public uint64 ne[4];
        public uint64 nb[4];
        public QuantType quant_type;
        public uint32 flags;
        public int32 layer_idx;
        public int32 expert_idx;
    }

    [CCode (cname = "SulimoVkMatmulPush", has_type_id = false)]
    public struct VkMatmulPush {
        public uint32 M;
        public uint32 N;
        public uint32 K;
        public uint32 quant_type;
        public uint32 stride_a;
        public uint32 stride_b;
        public uint32 flags;
        public uint32 reserved;
    }

    [CCode (cname = "SulimoVkNormPush", has_type_id = false)]
    public struct VkNormPush {
        public uint32 n_cols;
        public uint32 n_rows;
        public uint32 stride;
        public uint32 flags;
        public float eps;
        public uint32 reserved[3];
    }

    [CCode (cname = "SulimoVkRopePush", has_type_id = false)]
    public struct VkRopePush {
        public uint32 n_heads;
        public uint32 head_dim;
        public uint32 pos_offset;
        public uint32 flags;
        public float freq_base;
        public float freq_scale;
        public uint32 reserved[2];
    }

    [CCode (cname = "SulimoVkAttnPush", has_type_id = false)]
    public struct VkAttnPush {
        public uint32 n_heads;
        public uint32 n_kv_heads;
        public uint32 head_dim;
        public uint32 seq_len;
        public uint32 kv_len;
        public uint32 flags;
        public uint32 reserved0;
        public uint32 reserved1;
        public float scale;
        public uint32 pad[3];
    }

    [CCode (cname = "SulimoSamplerParams", has_type_id = false)]
    public struct SamplerParams {
        public float temperature;
        public float top_p;
        public float min_p;
        public float repeat_penalty;
        public int32 top_k;
        public uint32 vocab_size;
        public uint64 seed;
        public uint32* grammar_bitmask;
        public uint32 grammar_words;
        public uint32 reserved;
    }

    [CCode (cname = "SulimoPerfStats", has_type_id = false)]
    public struct PerfStats {
        public double ttft_ms;
        public double tok_per_sec;
        public double rss_mb;
        public double nvme_temp_c;
        public double rapl_watts;
        public uint32 pinned_layers;
        public uint32 total_layers;
        public uint32 active_moe_experts;
        public uint32 total_moe_experts;
    }

    [CCode (cname = "SulimoSpscHeader", has_type_id = false)]
    public struct SpscHeader {
        public uint32 magic;
        public uint32 abi_version;
        public uint32 capacity;
        public uint32 slot_size;
        public int32 worker_pid;
        public uint32 status_flags;
        public uint64 heartbeat_ns;
        public uint64 reserved0[4];
        public uint64 write_idx;
        public uint64 read_idx;
    }

    [CCode (cname = "sulimo_abi_get_version")]
    public static uint32 abi_get_version ();

    [CCode (cname = "sulimo_hal_probe")]
    public static int hal_probe (string? probe_path, out HwProfile out_profile);

    [CCode (cname = "sulimo_dram_probe_15ms")]
    public static double dram_probe_15ms ();

    [CCode (cname = "sulimo_pin_thread_mask")]
    public static int pin_thread_mask ([CCode (array_length_type = "size_t")] uint64[] cpu_mask);

    [CCode (cname = "sulimo_gemv_q4_k_anti4k")]
    public static void gemv_q4_k_anti4k (
        void* weights,
        [CCode (array_length = false)] float[] x,
        [CCode (array_length = false)] float[] y,
        uint32 rows,
        uint32 cols,
        uint32 stride_bytes
    );

    [CCode (cname = "sulimo_gemv_vnni_q4_k")]
    public static void gemv_vnni_q4_k (
        void* weights,
        [CCode (array_length = false)] int8[] x_q8,
        [CCode (array_length = false)] float[] x_scales,
        [CCode (array_length = false)] float[] y,
        uint32 rows,
        uint32 cols,
        uint32 stride_bytes
    );

    [CCode (cname = "sulimo_gemv_q8_0")]
    public static void gemv_q8_0 (
        void* weights,
        [CCode (array_length = false)] float[] x,
        [CCode (array_length = false)] float[] y,
        uint32 rows,
        uint32 cols
    );

    [CCode (cname = "sulimo_rmsnorm_f32")]
    public static void rmsnorm_f32 (
        [CCode (array_length = false)] float[] dst,
        [CCode (array_length = false)] float[] x,
        [CCode (array_length = false)] float[]? weight,
        uint32 n,
        float eps
    );

    [CCode (cname = "sulimo_rope_f32")]
    public static void rope_f32 (
        [CCode (array_length = false)] float[]? q,
        [CCode (array_length = false)] float[]? k,
        uint32 n_heads,
        uint32 n_kv_heads,
        uint32 head_dim,
        uint32 pos,
        float freq_base
    );

    [CCode (cname = "sulimo_silu_mul_f32")]
    public static void silu_mul_f32 (
        [CCode (array_length = false)] float[] dst,
        [CCode (array_length = false)] float[] gate,
        [CCode (array_length = false)] float[] up,
        uint32 n
    );

    [CCode (cname = "sulimo_softmax_f32")]
    public static void softmax_f32 (
        [CCode (array_length = false)] float[] x,
        uint32 n
    );

    [CCode (cname = "sulimo_quantize_q4_k_row")]
    public static void quantize_q4_k_row (
        [CCode (array_length = false)] float[] src,
        [CCode (array_length = false)] uint8[] dst,
        uint32 k,
        [CCode (array_length = false)] float[]? imatrix_weights
    );

    [CCode (cname = "sulimo_quantize_q8_0_row")]
    public static void quantize_q8_0_row (
        [CCode (array_length = false)] float[] src,
        [CCode (array_length = false)] int8[] dst_q,
        [CCode (array_length = false)] float[] dst_scales,
        uint32 cols
    );

    [CCode (cname = "sulimo_quantize_q8_0_row_imatrix")]
    public static void quantize_q8_0_row_imatrix (
        [CCode (array_length = false)] float[] src,
        [CCode (array_length = false)] int8[] dst_q,
        [CCode (array_length = false)] float[] dst_scales,
        uint32 cols,
        [CCode (array_length = false)] float[]? imatrix_weights
    );

    [CCode (cname = "sulimo_sample_logits")]
    public static int32 sample_logits (
        [CCode (array_length = false)] float[] logits,
        SamplerParams* params,
        [CCode (array_length_type = "uint32_t")] int32[]? recent_tokens
    );

    [CCode (cname = "sulimo_vk_probe")]
    public static bool vk_probe ([CCode (array_length_type = "size_t")] uint8[] device_name_out);

    [CCode (cname = "SulimoInferArch", cprefix = "SULIMO_ARCH_", has_type_id = false)]
    public enum InferArch {
        LLAMA,
        LFM2,
        LFM2MOE
    }

    [CCode (cname = "SulimoInferTensor", has_type_id = false)]
    public struct InferTensor {
        public uint64 offset;
        public uint64 size_bytes;
        public uint32 ggml_type;
        public uint32 rows;
        public uint32 cols;
        public uint32 n_slices;
    }

    [CCode (cname = "SulimoInferLayerDesc", has_type_id = false)]
    public struct InferLayerDesc {
        public uint64 span_file_offset;
        public uint32 n_kv_head;
        public uint32 has_shortconv;
        public uint32 is_moe;
        public uint32 reserved;
        public InferTensor attn_norm;
        public InferTensor attn_q;
        public InferTensor attn_k;
        public InferTensor attn_v;
        public InferTensor attn_q_norm;
        public InferTensor attn_k_norm;
        public InferTensor attn_output;
        public InferTensor attn_q_bias;
        public InferTensor attn_k_bias;
        public InferTensor attn_v_bias;
        public InferTensor shortconv_in;
        public InferTensor shortconv_conv;
        public InferTensor shortconv_out;
        public InferTensor ffn_norm;
        public InferTensor ffn_gate;
        public InferTensor ffn_up;
        public InferTensor ffn_down;
        public InferTensor ffn_gate_inp;
        public InferTensor exp_probs_b;
        public InferTensor ffn_gate_exps;
        public InferTensor ffn_up_exps;
        public InferTensor ffn_down_exps;
    }

    [CCode (cname = "SulimoInferConfig", has_type_id = false)]
    public struct InferConfig {
        public uint32 arch_type;
        public uint32 n_layers;
        public uint32 n_embd;
        public uint32 n_ff;
        public uint32 n_head;
        public uint32 n_kv_head;
        public uint32 head_dim;
        public uint32 vocab_size;
        public uint32 max_seq_len;
        public uint32 shortconv_l_cache;
        public uint32 n_experts;
        public uint32 n_experts_used;
        public uint32 n_ff_exp;
        public uint32 n_threads;
        public uint32 rope_neox;
        public uint32 anti4k_pad_bytes;
        public float rms_eps;
        public float rope_freq_base;
        public InferTensor token_embd;
        public InferTensor output_norm;
        public InferTensor output_proj;
        public HwProfile hw_profile;
    }

    [CCode (cname = "SulimoAcquireLayerFn", has_target = true)]
    public delegate void* AcquireLayerFn (uint32 layer_idx, out size_t out_bytes);

    [CCode (cname = "SulimoInferCtx", free_function = "sulimo_infer_destroy", has_type_id = false)]
    [Compact]
    public class InferCtx {
        [CCode (cname = "sulimo_infer_create")]
        public static InferCtx? create (
            ref InferConfig cfg,
            [CCode (array_length = false)] InferLayerDesc[] layers,
            string gguf_path
        );

        [CCode (cname = "sulimo_infer_reset")]
        public void reset ();

        [CCode (cname = "sulimo_infer_set_layer_ptr")]
        public void set_layer_ptr (uint32 layer_idx, void* base_ptr, uint64 span_file_offset);

        [CCode (cname = "sulimo_infer_set_layer_callback")]
        public void set_layer_callback (AcquireLayerFn acquire_fn);

        [CCode (cname = "sulimo_infer_eval_token")]
        public int eval_token (
            int32 token_id,
            uint32 pos,
            bool compute_logits,
            [CCode (array_length = false)] float[]? out_logits
        );
    }
}
