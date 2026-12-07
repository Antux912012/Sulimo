#ifndef SULIMO_VK_H
#define SULIMO_VK_H

#include "sulimo-abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SulimoVkContext SulimoVkContext;
typedef struct SulimoVkBuffer SulimoVkBuffer;

/*
 * Profile-gated probe: returns false immediately without calling dlopen()
 * if profile is NULL or profile->igpu_vulkan_eligible is false.
 * Otherwise delegates to sulimo_vk_probe().
 */
bool sulimo_vk_probe_profile(
    const SulimoHwProfile *profile,
    char *device_name_out,
    size_t name_len
);

/*
 * Lazy-init Vulkan ANV context.
 * Returns NULL immediately without calling dlopen("libvulkan.so.1") if
 * profile == NULL or !profile->igpu_vulkan_eligible.
 */
SulimoVkContext *sulimo_vk_context_create(const SulimoHwProfile *profile);

void sulimo_vk_context_destroy(SulimoVkContext *ctx);

const char *sulimo_vk_context_device_name(const SulimoVkContext *ctx);
uint32_t sulimo_vk_context_subgroup_size(const SulimoVkContext *ctx);
bool sulimo_vk_context_is_uma(const SulimoVkContext *ctx);

/*
 * Optional runtime SPIR-V shader loader from a directory containing:
 *   matmul_q4_k.comp.spv, matmul_q8_0.comp.spv, rmsnorm.comp.spv,
 *   rope.comp.spv, flash_attn_decode.comp.spv
 * Returns 0 on success, negative errno on failure.
 */
int sulimo_vk_load_shaders(SulimoVkContext *ctx, const char *shader_dir);

/*
 * Allocate a GPU buffer.
 * - device_local == true: prefers VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
 *   (and avoids HOST_CACHED_BIT on UMA to prevent LLC snoop storms).
 * - device_local == false: allocates write-combined (HOST_VISIBLE |
 *   HOST_COHERENT without HOST_CACHED) staging/activation memory.
 */
SulimoVkBuffer *sulimo_vk_alloc_wc_buffer(
    SulimoVkContext *ctx,
    size_t size_bytes,
    bool device_local
);

void sulimo_vk_free_buffer(SulimoVkContext *ctx, SulimoVkBuffer *buf);

void *sulimo_vk_buffer_map(SulimoVkBuffer *buf);
size_t sulimo_vk_buffer_size(const SulimoVkBuffer *buf);

int sulimo_vk_upload_buffer(
    SulimoVkContext *ctx,
    SulimoVkBuffer *dst,
    const void *src,
    size_t size_bytes,
    size_t dst_offset
);

int sulimo_vk_download_buffer(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *src,
    void *dst,
    size_t size_bytes,
    size_t src_offset
);

/*
 * Command buffer batching for multi-op layer execution.
 * While inside a batch, compute dispatches record into a single VkCommandBuffer
 * separated by compute-to-compute memory barriers and are submitted once on
 * sulimo_vk_end_batch_and_wait().
 */
int sulimo_vk_begin_batch(SulimoVkContext *ctx);
int sulimo_vk_end_batch_and_wait(SulimoVkContext *ctx);

/* Compute dispatches using push_constant structs from sulimo-abi.h */
int sulimo_vk_dispatch_matmul_q4_k(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *weights,
    const SulimoVkBuffer *activations,
    SulimoVkBuffer *output,
    const SulimoVkMatmulPush *push
);

int sulimo_vk_dispatch_matmul_q8_0(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *weights,
    const SulimoVkBuffer *activations,
    SulimoVkBuffer *output,
    const SulimoVkMatmulPush *push
);

int sulimo_vk_dispatch_rmsnorm(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *input,
    const SulimoVkBuffer *weight,
    SulimoVkBuffer *output,
    const SulimoVkNormPush *push
);

int sulimo_vk_dispatch_rope(
    SulimoVkContext *ctx,
    SulimoVkBuffer *qk,
    const SulimoVkRopePush *push
);

int sulimo_vk_dispatch_flash_attn(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *q,
    const SulimoVkBuffer *k_cache,
    const SulimoVkBuffer *v_cache,
    SulimoVkBuffer *output,
    const SulimoVkAttnPush *push
);

#ifdef __cplusplus
}
#endif

#endif /* SULIMO_VK_H */
