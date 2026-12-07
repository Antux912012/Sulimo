[CCode (cprefix = "sulimo_vk_", lower_case_cprefix = "sulimo_vk_", cheader_filename = "sulimo_vk.h")]
namespace Sulimo {
    [CCode (cname = "sulimo_vk_probe_profile")]
    public static bool vk_probe_profile (
        HwProfile? profile,
        [CCode (array_length_type = "size_t")] uint8[]? device_name_out
    );

    [Compact]
    [CCode (cname = "SulimoVkBuffer", cheader_filename = "sulimo_vk.h")]
    public class VkBuffer {
        [CCode (cname = "sulimo_vk_buffer_map")]
        public void* map ();

        [CCode (cname = "sulimo_vk_buffer_size")]
        public size_t size ();
    }

    [Compact]
    [CCode (cname = "SulimoVkContext", free_function = "sulimo_vk_context_destroy", cheader_filename = "sulimo_vk.h")]
    public class VkContext {
        [CCode (cname = "sulimo_vk_context_create")]
        public static VkContext? create (HwProfile? profile);

        [CCode (cname = "sulimo_vk_context_device_name")]
        public unowned string device_name ();

        [CCode (cname = "sulimo_vk_context_subgroup_size")]
        public uint32 subgroup_size ();

        [CCode (cname = "sulimo_vk_context_is_uma")]
        public bool is_uma ();

        [CCode (cname = "sulimo_vk_load_shaders")]
        public int load_shaders (string shader_dir);

        [CCode (cname = "sulimo_vk_alloc_wc_buffer")]
        public unowned VkBuffer? alloc_wc_buffer (size_t size_bytes, bool device_local);

        [CCode (cname = "sulimo_vk_free_buffer")]
        public void free_buffer (VkBuffer? buf);

        [CCode (cname = "sulimo_vk_upload_buffer")]
        public int upload_buffer (
            VkBuffer dst,
            [CCode (array_length_type = "size_t")] uint8[] src,
            size_t dst_offset = 0
        );

        [CCode (cname = "sulimo_vk_download_buffer")]
        public int download_buffer (
            VkBuffer src,
            [CCode (array_length_type = "size_t")] uint8[] dst,
            size_t src_offset = 0
        );

        [CCode (cname = "sulimo_vk_begin_batch")]
        public int begin_batch ();

        [CCode (cname = "sulimo_vk_end_batch_and_wait")]
        public int end_batch_and_wait ();

        [CCode (cname = "sulimo_vk_dispatch_matmul_q4_k")]
        public int dispatch_matmul_q4_k (
            VkBuffer weights,
            VkBuffer activations,
            VkBuffer output,
            ref VkMatmulPush push
        );

        [CCode (cname = "sulimo_vk_dispatch_matmul_q8_0")]
        public int dispatch_matmul_q8_0 (
            VkBuffer weights,
            VkBuffer activations,
            VkBuffer output,
            ref VkMatmulPush push
        );

        [CCode (cname = "sulimo_vk_dispatch_rmsnorm")]
        public int dispatch_rmsnorm (
            VkBuffer input,
            VkBuffer weight,
            VkBuffer output,
            ref VkNormPush push
        );

        [CCode (cname = "sulimo_vk_dispatch_rope")]
        public int dispatch_rope (
            VkBuffer qk,
            ref VkRopePush push
        );

        [CCode (cname = "sulimo_vk_dispatch_flash_attn")]
        public int dispatch_flash_attn (
            VkBuffer q,
            VkBuffer k_cache,
            VkBuffer v_cache,
            VkBuffer output,
            ref VkAttnPush push
        );
    }
}
