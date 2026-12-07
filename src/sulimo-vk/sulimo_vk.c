#define VK_NO_PROTOTYPES
#include "sulimo_vk.h"

#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define SULIMO_INTEL_VENDOR_ID 0x8086U
#define SULIMO_MAX_BINDINGS    4U

typedef enum SulimoVkKernelId {
    SULIMO_VK_KERNEL_MATMUL_Q4_K = 0,
    SULIMO_VK_KERNEL_MATMUL_Q8_0 = 1,
    SULIMO_VK_KERNEL_RMSNORM     = 2,
    SULIMO_VK_KERNEL_ROPE        = 3,
    SULIMO_VK_KERNEL_FLASH_ATTN  = 4,
    SULIMO_VK_KERNEL_COUNT       = 5
} SulimoVkKernelId;

struct SulimoVkBuffer {
    VkBuffer       buffer;
    VkDeviceMemory memory;
    size_t         size;
    void          *mapped;
    bool           device_local;
    bool           host_visible;
    bool           host_coherent;
    bool           host_cached;
};

struct SulimoVkContext {
    void *libvulkan;

    /* Global / Instance functions */
    PFN_vkGetInstanceProcAddr                    vkGetInstanceProcAddr;
    PFN_vkDestroyInstance                        vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices               vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties            vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2           vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceMemoryProperties      vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties     vkEnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice                           vkCreateDevice;
    PFN_vkGetDeviceProcAddr                      vkGetDeviceProcAddr;

    /* Device functions */
    PFN_vkDestroyDevice               vkDestroyDevice;
    PFN_vkGetDeviceQueue              vkGetDeviceQueue;
    PFN_vkCreateCommandPool           vkCreateCommandPool;
    PFN_vkDestroyCommandPool          vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers      vkAllocateCommandBuffers;
    PFN_vkResetCommandBuffer          vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer          vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer            vkEndCommandBuffer;
    PFN_vkCreateFence                 vkCreateFence;
    PFN_vkDestroyFence                vkDestroyFence;
    PFN_vkWaitForFences               vkWaitForFences;
    PFN_vkResetFences                 vkResetFences;
    PFN_vkQueueSubmit                 vkQueueSubmit;
    PFN_vkCreateBuffer                vkCreateBuffer;
    PFN_vkDestroyBuffer               vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory              vkAllocateMemory;
    PFN_vkFreeMemory                  vkFreeMemory;
    PFN_vkBindBufferMemory            vkBindBufferMemory;
    PFN_vkMapMemory                   vkMapMemory;
    PFN_vkUnmapMemory                 vkUnmapMemory;
    PFN_vkCreateDescriptorSetLayout   vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout  vkDestroyDescriptorSetLayout;
    PFN_vkCreateDescriptorPool        vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool       vkDestroyDescriptorPool;
    PFN_vkResetDescriptorPool         vkResetDescriptorPool;
    PFN_vkAllocateDescriptorSets      vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets        vkUpdateDescriptorSets;
    PFN_vkCreatePipelineLayout        vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout       vkDestroyPipelineLayout;
    PFN_vkCreateShaderModule          vkCreateShaderModule;
    PFN_vkDestroyShaderModule         vkDestroyShaderModule;
    PFN_vkCreateComputePipelines      vkCreateComputePipelines;
    PFN_vkDestroyPipeline             vkDestroyPipeline;
    PFN_vkCmdBindPipeline             vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets       vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants            vkCmdPushConstants;
    PFN_vkCmdDispatch                 vkCmdDispatch;
    PFN_vkCmdCopyBuffer               vkCmdCopyBuffer;
    PFN_vkCmdPipelineBarrier          vkCmdPipelineBarrier;

    VkInstance                       instance;
    VkPhysicalDevice                 phys_device;
    VkDevice                         device;
    VkQueue                          compute_queue;
    uint32_t                         compute_queue_family;
    VkCommandPool                    cmd_pool;
    VkCommandBuffer                  cmd_buf;
    VkFence                          fence;
    VkDescriptorPool                 desc_pool;
    VkDescriptorPool                 batch_desc_pool;
    VkPhysicalDeviceMemoryProperties mem_props;

    VkDescriptorSetLayout desc_layouts[SULIMO_VK_KERNEL_COUNT];
    VkPipelineLayout      pipe_layouts[SULIMO_VK_KERNEL_COUNT];
    VkDescriptorSet       desc_sets[SULIMO_VK_KERNEL_COUNT];
    VkPipeline            pipelines[SULIMO_VK_KERNEL_COUNT];

    char     device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint32_t subgroup_size;
    bool     is_uma;
    bool     in_batch;
};

/* Helper to convert void* / PFN_vkVoidFunction without -Wpedantic warnings */
#define LOAD_SYM(dst, src_ptr)               \
    do {                                     \
        void *tmp_sym_ = (void *)(src_ptr);  \
        memcpy(&(dst), &tmp_sym_, sizeof(dst)); \
    } while (0)

#define LOAD_INST_PROC(ctx, fn)                                                      \
    do {                                                                             \
        PFN_vkVoidFunction p_ = (ctx)->vkGetInstanceProcAddr((ctx)->instance, #fn);  \
        LOAD_SYM((ctx)->fn, p_);                                                     \
    } while (0)

#define LOAD_DEV_PROC(ctx, fn)                                                   \
    do {                                                                         \
        PFN_vkVoidFunction p_ = (ctx)->vkGetDeviceProcAddr((ctx)->device, #fn);  \
        LOAD_SYM((ctx)->fn, p_);                                                 \
    } while (0)

static bool check_device_extensions(
    PFN_vkEnumerateDeviceExtensionProperties enum_ext_fn,
    VkPhysicalDevice phys
) {
    uint32_t ext_count = 0;
    if (enum_ext_fn(phys, NULL, &ext_count, NULL) != VK_SUCCESS || ext_count == 0) {
        return false;
    }

    VkExtensionProperties *exts = calloc(ext_count, sizeof(VkExtensionProperties));
    if (exts == NULL) {
        return false;
    }

    bool has_dot_prod = false;
    bool has_16bit    = false;

    if (enum_ext_fn(phys, NULL, &ext_count, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < ext_count; i++) {
            if (strcmp(exts[i].extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) {
                has_dot_prod = true;
            } else if (strcmp(exts[i].extensionName, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) == 0) {
                has_16bit = true;
            }
            if (has_dot_prod && has_16bit) {
                break;
            }
        }
    }

    free(exts);
    return has_dot_prod && has_16bit;
}

static int32_t find_compute_queue_family(
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf_fn,
    VkPhysicalDevice phys
) {
    uint32_t qf_count = 0;
    get_qf_fn(phys, &qf_count, NULL);
    if (qf_count == 0) {
        return -1;
    }

    VkQueueFamilyProperties *qfs = calloc(qf_count, sizeof(VkQueueFamilyProperties));
    if (qfs == NULL) {
        return -1;
    }

    get_qf_fn(phys, &qf_count, qfs);

    int32_t fallback_compute = -1;
    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U) {
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0U) {
                /* Prefer dedicated compute queue if ANV exposes one */
                free(qfs);
                return (int32_t)i;
            }
            if (fallback_compute < 0) {
                fallback_compute = (int32_t)i;
            }
        }
    }

    free(qfs);
    return fallback_compute;
}

static uint32_t choose_api_version(PFN_vkGetInstanceProcAddr get_inst_proc) {
    PFN_vkEnumerateInstanceVersion enum_ver = NULL;
    LOAD_SYM(enum_ver, get_inst_proc(NULL, "vkEnumerateInstanceVersion"));

    uint32_t loader_ver = VK_API_VERSION_1_0;
    if (enum_ver != NULL) {
        if (enum_ver(&loader_ver) != VK_SUCCESS) {
            loader_ver = VK_API_VERSION_1_0;
        }
    }

    if (loader_ver >= VK_API_VERSION_1_3) {
        return VK_API_VERSION_1_3;
    }
    if (loader_ver >= VK_API_VERSION_1_2) {
        return VK_API_VERSION_1_2;
    }
    return VK_API_VERSION_1_1;
}

bool sulimo_vk_probe(char *device_name_out, size_t name_len) {
    if (device_name_out != NULL && name_len > 0) {
        device_name_out[0] = '\0';
    }

    void *lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib == NULL) {
        return false;
    }

    PFN_vkGetInstanceProcAddr get_inst_proc = NULL;
    LOAD_SYM(get_inst_proc, dlsym(lib, "vkGetInstanceProcAddr"));
    if (get_inst_proc == NULL) {
        dlclose(lib);
        return false;
    }

    PFN_vkCreateInstance create_inst = NULL;
    LOAD_SYM(create_inst, get_inst_proc(NULL, "vkCreateInstance"));
    if (create_inst == NULL) {
        dlclose(lib);
        return false;
    }

    VkApplicationInfo app_info = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "SulimoProbe",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName        = "SulimoANV",
        .engineVersion      = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion         = choose_api_version(get_inst_proc)
    };

    VkInstanceCreateInfo inst_ci = {
        .sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info
    };

    VkInstance instance = VK_NULL_HANDLE;
    if (create_inst(&inst_ci, NULL, &instance) != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        dlclose(lib);
        return false;
    }

    PFN_vkDestroyInstance                        destroy_inst = NULL;
    PFN_vkEnumeratePhysicalDevices               enum_phys    = NULL;
    PFN_vkGetPhysicalDeviceProperties            get_props    = NULL;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf       = NULL;
    PFN_vkEnumerateDeviceExtensionProperties     enum_ext     = NULL;

    LOAD_SYM(destroy_inst, get_inst_proc(instance, "vkDestroyInstance"));
    LOAD_SYM(enum_phys,    get_inst_proc(instance, "vkEnumeratePhysicalDevices"));
    LOAD_SYM(get_props,    get_inst_proc(instance, "vkGetPhysicalDeviceProperties"));
    LOAD_SYM(get_qf,       get_inst_proc(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    LOAD_SYM(enum_ext,     get_inst_proc(instance, "vkEnumerateDeviceExtensionProperties"));

    bool found = false;
    if (enum_phys != NULL && get_props != NULL && get_qf != NULL && enum_ext != NULL) {
        uint32_t dev_count = 0;
        if (enum_phys(instance, &dev_count, NULL) == VK_SUCCESS && dev_count > 0) {
            VkPhysicalDevice *devs = calloc(dev_count, sizeof(VkPhysicalDevice));
            if (devs != NULL && enum_phys(instance, &dev_count, devs) == VK_SUCCESS) {
                for (uint32_t i = 0; i < dev_count; i++) {
                    VkPhysicalDeviceProperties props;
                    memset(&props, 0, sizeof(props));
                    get_props(devs[i], &props);

                    if (props.vendorID != SULIMO_INTEL_VENDOR_ID) {
                        continue;
                    }
                    if (find_compute_queue_family(get_qf, devs[i]) < 0) {
                        continue;
                    }
                    if (!check_device_extensions(enum_ext, devs[i])) {
                        continue;
                    }

                    if (device_name_out != NULL && name_len > 0) {
                        snprintf(device_name_out, name_len, "%s", props.deviceName);
                    }
                    found = true;
                    break;
                }
            }
            free(devs);
        }
    }

    if (destroy_inst != NULL) {
        destroy_inst(instance, NULL);
    }
    dlclose(lib);
    return found;
}

bool sulimo_vk_probe_profile(
    const SulimoHwProfile *profile,
    char *device_name_out,
    size_t name_len
) {
    if (device_name_out != NULL && name_len > 0) {
        device_name_out[0] = '\0';
    }
    if (profile == NULL || !profile->igpu_vulkan_eligible) {
        return false;
    }
    return sulimo_vk_probe(device_name_out, name_len);
}

static bool detect_uma_topology(const VkPhysicalDeviceMemoryProperties *mem_props) {
    bool all_device_local_host_visible = true;
    bool saw_device_local = false;

    for (uint32_t i = 0; i < mem_props->memoryTypeCount; i++) {
        VkMemoryPropertyFlags flags = mem_props->memoryTypes[i].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U) {
            saw_device_local = true;
            if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0U) {
                all_device_local_host_visible = false;
            }
        }
    }

    return (mem_props->memoryHeapCount == 1U) || (saw_device_local && all_device_local_host_visible);
}

static int32_t find_memory_type(
    const VkPhysicalDeviceMemoryProperties *mem_props,
    uint32_t type_filter,
    VkMemoryPropertyFlags required_flags,
    VkMemoryPropertyFlags forbidden_flags
) {
    for (uint32_t i = 0; i < mem_props->memoryTypeCount; i++) {
        if ((type_filter & (1U << i)) == 0U) {
            continue;
        }
        VkMemoryPropertyFlags flags = mem_props->memoryTypes[i].propertyFlags;
        if ((flags & required_flags) == required_flags && (flags & forbidden_flags) == 0U) {
            return (int32_t)i;
        }
    }
    return -1;
}

static int create_kernel_layouts(SulimoVkContext *ctx) {
    static const uint32_t binding_counts[SULIMO_VK_KERNEL_COUNT] = {
        3U, /* MATMUL_Q4_K */
        3U, /* MATMUL_Q8_0 */
        3U, /* RMSNORM */
        1U, /* ROPE */
        4U  /* FLASH_ATTN */
    };
    static const uint32_t push_sizes[SULIMO_VK_KERNEL_COUNT] = {
        (uint32_t)sizeof(SulimoVkMatmulPush),
        (uint32_t)sizeof(SulimoVkMatmulPush),
        (uint32_t)sizeof(SulimoVkNormPush),
        (uint32_t)sizeof(SulimoVkRopePush),
        (uint32_t)sizeof(SulimoVkAttnPush)
    };

    for (uint32_t k = 0; k < SULIMO_VK_KERNEL_COUNT; k++) {
        VkDescriptorSetLayoutBinding bindings[SULIMO_MAX_BINDINGS];
        memset(bindings, 0, sizeof(bindings));

        for (uint32_t b = 0; b < binding_counts[k]; b++) {
            bindings[b].binding         = b;
            bindings[b].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1U;
            bindings[b].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo dsl_ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = binding_counts[k],
            .pBindings    = bindings
        };
        if (ctx->vkCreateDescriptorSetLayout(ctx->device, &dsl_ci, NULL, &ctx->desc_layouts[k]) != VK_SUCCESS) {
            return -ENOMEM;
        }

        VkPushConstantRange pc_range = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset     = 0U,
            .size       = push_sizes[k]
        };

        VkPipelineLayoutCreateInfo pl_ci = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1U,
            .pSetLayouts            = &ctx->desc_layouts[k],
            .pushConstantRangeCount = 1U,
            .pPushConstantRanges    = &pc_range
        };
        if (ctx->vkCreatePipelineLayout(ctx->device, &pl_ci, NULL, &ctx->pipe_layouts[k]) != VK_SUCCESS) {
            return -ENOMEM;
        }

        VkDescriptorSetAllocateInfo ds_ai = {
            .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool     = ctx->desc_pool,
            .descriptorSetCount = 1U,
            .pSetLayouts        = &ctx->desc_layouts[k]
        };
        if (ctx->vkAllocateDescriptorSets(ctx->device, &ds_ai, &ctx->desc_sets[k]) != VK_SUCCESS) {
            return -ENOMEM;
        }
    }

    return 0;
}

SulimoVkContext *sulimo_vk_context_create(const SulimoHwProfile *profile) {
    if (profile == NULL || !profile->igpu_vulkan_eligible) {
        return NULL;
    }

    SulimoVkContext *ctx = calloc(1, sizeof(SulimoVkContext));
    if (ctx == NULL) {
        return NULL;
    }
    ctx->subgroup_size = 16U;

    ctx->libvulkan = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (ctx->libvulkan == NULL) {
        free(ctx);
        return NULL;
    }

    LOAD_SYM(ctx->vkGetInstanceProcAddr, dlsym(ctx->libvulkan, "vkGetInstanceProcAddr"));
    if (ctx->vkGetInstanceProcAddr == NULL) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    PFN_vkCreateInstance create_inst = NULL;
    LOAD_SYM(create_inst, ctx->vkGetInstanceProcAddr(NULL, "vkCreateInstance"));
    if (create_inst == NULL) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    uint32_t api_ver = choose_api_version(ctx->vkGetInstanceProcAddr);
    VkApplicationInfo app_info = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "SulimoCompute",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName        = "SulimoANV",
        .engineVersion      = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion         = api_ver
    };

    VkInstanceCreateInfo inst_ci = {
        .sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info
    };

    if (create_inst(&inst_ci, NULL, &ctx->instance) != VK_SUCCESS || ctx->instance == VK_NULL_HANDLE) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    LOAD_INST_PROC(ctx, vkDestroyInstance);
    LOAD_INST_PROC(ctx, vkEnumeratePhysicalDevices);
    LOAD_INST_PROC(ctx, vkGetPhysicalDeviceProperties);
    LOAD_INST_PROC(ctx, vkGetPhysicalDeviceProperties2);
    LOAD_INST_PROC(ctx, vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST_PROC(ctx, vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST_PROC(ctx, vkEnumerateDeviceExtensionProperties);
    LOAD_INST_PROC(ctx, vkCreateDevice);
    LOAD_INST_PROC(ctx, vkGetDeviceProcAddr);

    if (ctx->vkEnumeratePhysicalDevices == NULL ||
        ctx->vkGetPhysicalDeviceProperties == NULL ||
        ctx->vkGetPhysicalDeviceMemoryProperties == NULL ||
        ctx->vkGetPhysicalDeviceQueueFamilyProperties == NULL ||
        ctx->vkEnumerateDeviceExtensionProperties == NULL ||
        ctx->vkCreateDevice == NULL ||
        ctx->vkGetDeviceProcAddr == NULL) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    uint32_t dev_count = 0;
    if (ctx->vkEnumeratePhysicalDevices(ctx->instance, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    VkPhysicalDevice *devs = calloc(dev_count, sizeof(VkPhysicalDevice));
    if (devs == NULL) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    if (ctx->vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs) != VK_SUCCESS) {
        free(devs);
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    int32_t selected_qf = -1;
    bool selected_is_igpu = false;

    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDeviceProperties props;
        memset(&props, 0, sizeof(props));
        ctx->vkGetPhysicalDeviceProperties(devs[i], &props);

        if (props.vendorID != SULIMO_INTEL_VENDOR_ID) {
            continue;
        }
        int32_t qf = find_compute_queue_family(ctx->vkGetPhysicalDeviceQueueFamilyProperties, devs[i]);
        if (qf < 0) {
            continue;
        }
        if (!check_device_extensions(ctx->vkEnumerateDeviceExtensionProperties, devs[i])) {
            continue;
        }

        bool is_igpu = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        if (ctx->phys_device == VK_NULL_HANDLE || (!selected_is_igpu && is_igpu)) {
            ctx->phys_device          = devs[i];
            ctx->compute_queue_family = (uint32_t)qf;
            selected_qf               = qf;
            selected_is_igpu          = is_igpu;
            snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", props.deviceName);
        }
    }
    free(devs);

    if (ctx->phys_device == VK_NULL_HANDLE || selected_qf < 0) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    ctx->vkGetPhysicalDeviceMemoryProperties(ctx->phys_device, &ctx->mem_props);
    ctx->is_uma = detect_uma_topology(&ctx->mem_props);

    if (ctx->vkGetPhysicalDeviceProperties2 != NULL) {
        VkPhysicalDeviceSubgroupProperties sg_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sg_props
        };
        ctx->vkGetPhysicalDeviceProperties2(ctx->phys_device, &props2);
        if (sg_props.subgroupSize >= 8U) {
            ctx->subgroup_size = sg_props.subgroupSize;
        }
    }

    float queue_prio = 1.0f;
    VkDeviceQueueCreateInfo q_ci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->compute_queue_family,
        .queueCount       = 1U,
        .pQueuePriorities = &queue_prio
    };

    const char *enabled_exts[] = {
        VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME
    };

    VkPhysicalDeviceShaderIntegerDotProductFeatures dot_feat = {
        .sType                   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .shaderIntegerDotProduct = VK_TRUE
    };

    VkPhysicalDevice16BitStorageFeatures storage16_feat = {
        .sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .pNext                    = &dot_feat,
        .storageBuffer16BitAccess = VK_TRUE
    };

    VkDeviceCreateInfo dev_ci = {
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                   = &storage16_feat,
        .queueCreateInfoCount    = 1U,
        .pQueueCreateInfos       = &q_ci,
        .enabledExtensionCount   = (uint32_t)(sizeof(enabled_exts) / sizeof(enabled_exts[0])),
        .ppEnabledExtensionNames = enabled_exts
    };

    if (ctx->vkCreateDevice(ctx->phys_device, &dev_ci, NULL, &ctx->device) != VK_SUCCESS ||
        ctx->device == VK_NULL_HANDLE) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    LOAD_DEV_PROC(ctx, vkDestroyDevice);
    LOAD_DEV_PROC(ctx, vkGetDeviceQueue);
    LOAD_DEV_PROC(ctx, vkCreateCommandPool);
    LOAD_DEV_PROC(ctx, vkDestroyCommandPool);
    LOAD_DEV_PROC(ctx, vkAllocateCommandBuffers);
    LOAD_DEV_PROC(ctx, vkResetCommandBuffer);
    LOAD_DEV_PROC(ctx, vkBeginCommandBuffer);
    LOAD_DEV_PROC(ctx, vkEndCommandBuffer);
    LOAD_DEV_PROC(ctx, vkCreateFence);
    LOAD_DEV_PROC(ctx, vkDestroyFence);
    LOAD_DEV_PROC(ctx, vkWaitForFences);
    LOAD_DEV_PROC(ctx, vkResetFences);
    LOAD_DEV_PROC(ctx, vkQueueSubmit);
    LOAD_DEV_PROC(ctx, vkCreateBuffer);
    LOAD_DEV_PROC(ctx, vkDestroyBuffer);
    LOAD_DEV_PROC(ctx, vkGetBufferMemoryRequirements);
    LOAD_DEV_PROC(ctx, vkAllocateMemory);
    LOAD_DEV_PROC(ctx, vkFreeMemory);
    LOAD_DEV_PROC(ctx, vkBindBufferMemory);
    LOAD_DEV_PROC(ctx, vkMapMemory);
    LOAD_DEV_PROC(ctx, vkUnmapMemory);
    LOAD_DEV_PROC(ctx, vkCreateDescriptorSetLayout);
    LOAD_DEV_PROC(ctx, vkDestroyDescriptorSetLayout);
    LOAD_DEV_PROC(ctx, vkCreateDescriptorPool);
    LOAD_DEV_PROC(ctx, vkDestroyDescriptorPool);
    LOAD_DEV_PROC(ctx, vkResetDescriptorPool);
    LOAD_DEV_PROC(ctx, vkAllocateDescriptorSets);
    LOAD_DEV_PROC(ctx, vkUpdateDescriptorSets);
    LOAD_DEV_PROC(ctx, vkCreatePipelineLayout);
    LOAD_DEV_PROC(ctx, vkDestroyPipelineLayout);
    LOAD_DEV_PROC(ctx, vkCreateShaderModule);
    LOAD_DEV_PROC(ctx, vkDestroyShaderModule);
    LOAD_DEV_PROC(ctx, vkCreateComputePipelines);
    LOAD_DEV_PROC(ctx, vkDestroyPipeline);
    LOAD_DEV_PROC(ctx, vkCmdBindPipeline);
    LOAD_DEV_PROC(ctx, vkCmdBindDescriptorSets);
    LOAD_DEV_PROC(ctx, vkCmdPushConstants);
    LOAD_DEV_PROC(ctx, vkCmdDispatch);
    LOAD_DEV_PROC(ctx, vkCmdCopyBuffer);
    LOAD_DEV_PROC(ctx, vkCmdPipelineBarrier);

    ctx->vkGetDeviceQueue(ctx->device, ctx->compute_queue_family, 0U, &ctx->compute_queue);

    VkCommandPoolCreateInfo cp_ci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->compute_queue_family
    };
    if (ctx->vkCreateCommandPool(ctx->device, &cp_ci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    VkCommandBufferAllocateInfo cb_ai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = ctx->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U
    };
    if (ctx->vkAllocateCommandBuffers(ctx->device, &cb_ai, &ctx->cmd_buf) != VK_SUCCESS) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    VkFenceCreateInfo fence_ci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    };
    if (ctx->vkCreateFence(ctx->device, &fence_ci, NULL, &ctx->fence) != VK_SUCCESS) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    VkDescriptorPoolSize pool_size = {
        .type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 64U
    };
    VkDescriptorPoolCreateInfo dp_ci = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets       = 32U,
        .poolSizeCount = 1U,
        .pPoolSizes    = &pool_size
    };
    if (ctx->vkCreateDescriptorPool(ctx->device, &dp_ci, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    VkDescriptorPoolSize batch_pool_size = {
        .type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 8192U
    };
    VkDescriptorPoolCreateInfo bdp_ci = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags         = 0U,
        .maxSets       = 2048U,
        .poolSizeCount = 1U,
        .pPoolSizes    = &batch_pool_size
    };
    if (ctx->vkCreateDescriptorPool(ctx->device, &bdp_ci, NULL, &ctx->batch_desc_pool) != VK_SUCCESS) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    if (create_kernel_layouts(ctx) != 0) {
        sulimo_vk_context_destroy(ctx);
        return NULL;
    }

    return ctx;
}

void sulimo_vk_context_destroy(SulimoVkContext *ctx) {
    if (ctx == NULL) {
        return;
    }

    if (ctx->device != VK_NULL_HANDLE) {
        for (uint32_t i = 0; i < SULIMO_VK_KERNEL_COUNT; i++) {
            if (ctx->pipelines[i] != VK_NULL_HANDLE && ctx->vkDestroyPipeline != NULL) {
                ctx->vkDestroyPipeline(ctx->device, ctx->pipelines[i], NULL);
            }
            if (ctx->pipe_layouts[i] != VK_NULL_HANDLE && ctx->vkDestroyPipelineLayout != NULL) {
                ctx->vkDestroyPipelineLayout(ctx->device, ctx->pipe_layouts[i], NULL);
            }
            if (ctx->desc_layouts[i] != VK_NULL_HANDLE && ctx->vkDestroyDescriptorSetLayout != NULL) {
                ctx->vkDestroyDescriptorSetLayout(ctx->device, ctx->desc_layouts[i], NULL);
            }
        }
        if (ctx->batch_desc_pool != VK_NULL_HANDLE && ctx->vkDestroyDescriptorPool != NULL) {
            ctx->vkDestroyDescriptorPool(ctx->device, ctx->batch_desc_pool, NULL);
        }
        if (ctx->desc_pool != VK_NULL_HANDLE && ctx->vkDestroyDescriptorPool != NULL) {
            ctx->vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        }
        if (ctx->fence != VK_NULL_HANDLE && ctx->vkDestroyFence != NULL) {
            ctx->vkDestroyFence(ctx->device, ctx->fence, NULL);
        }
        if (ctx->cmd_pool != VK_NULL_HANDLE && ctx->vkDestroyCommandPool != NULL) {
            ctx->vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        }
        if (ctx->vkDestroyDevice != NULL) {
            ctx->vkDestroyDevice(ctx->device, NULL);
        }
    }

    if (ctx->instance != VK_NULL_HANDLE && ctx->vkDestroyInstance != NULL) {
        ctx->vkDestroyInstance(ctx->instance, NULL);
    }

    if (ctx->libvulkan != NULL) {
        dlclose(ctx->libvulkan);
    }

    free(ctx);
}

const char *sulimo_vk_context_device_name(const SulimoVkContext *ctx) {
    return (ctx != NULL) ? ctx->device_name : "";
}

uint32_t sulimo_vk_context_subgroup_size(const SulimoVkContext *ctx) {
    return (ctx != NULL) ? ctx->subgroup_size : 0U;
}

bool sulimo_vk_context_is_uma(const SulimoVkContext *ctx) {
    return (ctx != NULL) ? ctx->is_uma : false;
}

static int load_single_pipeline(
    SulimoVkContext *ctx,
    SulimoVkKernelId kernel_id,
    const char *spv_path
) {
    FILE *fp = fopen(spv_path, "rb");
    if (fp == NULL) {
        return -ENOENT;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -EIO;
    }
    long fsize = ftell(fp);
    if (fsize <= 0 || (fsize % 4L) != 0L) {
        fclose(fp);
        return -EINVAL;
    }
    rewind(fp);

    uint32_t *code = malloc((size_t)fsize);
    if (code == NULL) {
        fclose(fp);
        return -ENOMEM;
    }

    if (fread(code, 1, (size_t)fsize, fp) != (size_t)fsize) {
        free(code);
        fclose(fp);
        return -EIO;
    }
    fclose(fp);

    VkShaderModuleCreateInfo sm_ci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)fsize,
        .pCode    = code
    };
    VkShaderModule module = VK_NULL_HANDLE;
    VkResult res = ctx->vkCreateShaderModule(ctx->device, &sm_ci, NULL, &module);
    free(code);
    if (res != VK_SUCCESS) {
        return -EIO;
    }

    VkComputePipelineCreateInfo cp_ci = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage  = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName  = "main"
        },
        .layout = ctx->pipe_layouts[kernel_id]
    };

    VkPipeline new_pipe = VK_NULL_HANDLE;
    res = ctx->vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1U, &cp_ci, NULL, &new_pipe);
    ctx->vkDestroyShaderModule(ctx->device, module, NULL);
    if (res != VK_SUCCESS) {
        return -EIO;
    }

    if (ctx->pipelines[kernel_id] != VK_NULL_HANDLE) {
        ctx->vkDestroyPipeline(ctx->device, ctx->pipelines[kernel_id], NULL);
    }
    ctx->pipelines[kernel_id] = new_pipe;
    return 0;
}

int sulimo_vk_load_shaders(SulimoVkContext *ctx, const char *shader_dir) {
    if (ctx == NULL || shader_dir == NULL) {
        return -EINVAL;
    }

    static const char *const filenames[SULIMO_VK_KERNEL_COUNT] = {
        "matmul_q4_k.comp.spv",
        "matmul_q8_0.comp.spv",
        "rmsnorm.comp.spv",
        "rope.comp.spv",
        "flash_attn_decode.comp.spv"
    };

    char path_buf[1024];
    for (uint32_t i = 0; i < SULIMO_VK_KERNEL_COUNT; i++) {
        int n = snprintf(path_buf, sizeof(path_buf), "%s/%s", shader_dir, filenames[i]);
        if (n < 0 || (size_t)n >= sizeof(path_buf)) {
            return -ENAMETOOLONG;
        }
        int rc = load_single_pipeline(ctx, (SulimoVkKernelId)i, path_buf);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}

static SulimoVkBuffer *alloc_buffer_internal(
    SulimoVkContext *ctx,
    size_t size_bytes,
    VkMemoryPropertyFlags preferred_required,
    VkMemoryPropertyFlags preferred_forbidden,
    VkMemoryPropertyFlags fallback_required,
    VkMemoryPropertyFlags fallback_forbidden,
    bool allow_map,
    bool skip_map_if_cached
) {
    if (ctx == NULL || size_bytes == 0U) {
        return NULL;
    }

    SulimoVkBuffer *buf = calloc(1, sizeof(SulimoVkBuffer));
    if (buf == NULL) {
        return NULL;
    }
    buf->size = size_bytes;

    VkBufferCreateInfo buf_ci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = (VkDeviceSize)size_bytes,
        .usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    if (ctx->vkCreateBuffer(ctx->device, &buf_ci, NULL, &buf->buffer) != VK_SUCCESS) {
        free(buf);
        return NULL;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    ctx->vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &req);

    int32_t mem_idx = find_memory_type(
        &ctx->mem_props,
        req.memoryTypeBits,
        preferred_required,
        preferred_forbidden
    );
    if (mem_idx < 0) {
        mem_idx = find_memory_type(
            &ctx->mem_props,
            req.memoryTypeBits,
            fallback_required,
            fallback_forbidden
        );
    }

    if (mem_idx < 0) {
        ctx->vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }

    VkMemoryPropertyFlags chosen_flags = ctx->mem_props.memoryTypes[mem_idx].propertyFlags;
    buf->device_local  = (chosen_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U;
    buf->host_visible  = (chosen_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U;
    buf->host_coherent = (chosen_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
    buf->host_cached   = (chosen_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U;

    VkMemoryAllocateInfo alloc_info = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = (uint32_t)mem_idx
    };

    if (ctx->vkAllocateMemory(ctx->device, &alloc_info, NULL, &buf->memory) != VK_SUCCESS) {
        ctx->vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }

    if (ctx->vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0U) != VK_SUCCESS) {
        ctx->vkFreeMemory(ctx->device, buf->memory, NULL);
        ctx->vkDestroyBuffer(ctx->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }

    if (allow_map && buf->host_visible && (!skip_map_if_cached || !buf->host_cached)) {
        if (ctx->vkMapMemory(ctx->device, buf->memory, 0U, (VkDeviceSize)size_bytes, 0U, &buf->mapped) != VK_SUCCESS) {
            buf->mapped = NULL;
        }
    }

    return buf;
}

SulimoVkBuffer *sulimo_vk_alloc_wc_buffer(
    SulimoVkContext *ctx,
    size_t size_bytes,
    bool device_local
) {
    if (device_local) {
        /*
         * Prefer DEVICE_LOCAL without HOST_CACHED_BIT so Intel Iris Xe UMA
         * avoids LLC snoop storms between P-Cores and GPU execution units.
         * On UMA where DEVICE_LOCAL is also HOST_VISIBLE (and non-cached),
         * map directly so uploads bypass staging + vkCmdCopyBuffer.
         */
        return alloc_buffer_internal(
            ctx,
            size_bytes,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0U,
            true,
            true
        );
    }

    /*
     * Write-Combined (WC) staging/activation buffer:
     * HOST_VISIBLE | HOST_COHERENT without HOST_CACHED_BIT.
     */
    return alloc_buffer_internal(
        ctx,
        size_bytes,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0U,
        true,
        false
    );
}

void sulimo_vk_free_buffer(SulimoVkContext *ctx, SulimoVkBuffer *buf) {
    if (ctx == NULL || buf == NULL) {
        return;
    }
    if (buf->mapped != NULL && ctx->vkUnmapMemory != NULL) {
        ctx->vkUnmapMemory(ctx->device, buf->memory);
    }
    if (buf->buffer != VK_NULL_HANDLE && ctx->vkDestroyBuffer != NULL) {
        ctx->vkDestroyBuffer(ctx->device, buf->buffer, NULL);
    }
    if (buf->memory != VK_NULL_HANDLE && ctx->vkFreeMemory != NULL) {
        ctx->vkFreeMemory(ctx->device, buf->memory, NULL);
    }
    free(buf);
}

void *sulimo_vk_buffer_map(SulimoVkBuffer *buf) {
    return (buf != NULL) ? buf->mapped : NULL;
}

size_t sulimo_vk_buffer_size(const SulimoVkBuffer *buf) {
    return (buf != NULL) ? buf->size : 0U;
}

static int submit_and_wait(SulimoVkContext *ctx) {
    if (ctx->vkEndCommandBuffer(ctx->cmd_buf) != VK_SUCCESS) {
        return -EIO;
    }
    ctx->vkResetFences(ctx->device, 1U, &ctx->fence);

    VkSubmitInfo sub = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers    = &ctx->cmd_buf
    };
    if (ctx->vkQueueSubmit(ctx->compute_queue, 1U, &sub, ctx->fence) != VK_SUCCESS) {
        return -EIO;
    }
    if (ctx->vkWaitForFences(ctx->device, 1U, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return -EIO;
    }
    return 0;
}

int sulimo_vk_upload_buffer(
    SulimoVkContext *ctx,
    SulimoVkBuffer *dst,
    const void *src,
    size_t size_bytes,
    size_t dst_offset
) {
    if (ctx == NULL || dst == NULL || src == NULL) {
        return -EINVAL;
    }
    if (dst_offset > dst->size || size_bytes > (dst->size - dst_offset)) {
        return -ERANGE;
    }
    if (size_bytes == 0U) {
        return 0;
    }

    if (dst->mapped != NULL) {
        memcpy((uint8_t *)dst->mapped + dst_offset, src, size_bytes);
        return 0;
    }
    if (ctx->in_batch) {
        return -EBUSY;
    }

    SulimoVkBuffer *staging = sulimo_vk_alloc_wc_buffer(ctx, size_bytes, false);
    if (staging == NULL || staging->mapped == NULL) {
        sulimo_vk_free_buffer(ctx, staging);
        return -ENOMEM;
    }
    memcpy(staging->mapped, src, size_bytes);

    ctx->vkResetCommandBuffer(ctx->cmd_buf, 0U);
    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (ctx->vkBeginCommandBuffer(ctx->cmd_buf, &begin_info) != VK_SUCCESS) {
        sulimo_vk_free_buffer(ctx, staging);
        return -EIO;
    }

    VkBufferCopy region = {
        .srcOffset = 0U,
        .dstOffset = (VkDeviceSize)dst_offset,
        .size      = (VkDeviceSize)size_bytes
    };
    ctx->vkCmdCopyBuffer(ctx->cmd_buf, staging->buffer, dst->buffer, 1U, &region);

    int rc = submit_and_wait(ctx);
    sulimo_vk_free_buffer(ctx, staging);
    return rc;
}

int sulimo_vk_download_buffer(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *src,
    void *dst,
    size_t size_bytes,
    size_t src_offset
) {
    if (ctx == NULL || src == NULL || dst == NULL) {
        return -EINVAL;
    }
    if (src_offset > src->size || size_bytes > (src->size - src_offset)) {
        return -ERANGE;
    }
    if (size_bytes == 0U) {
        return 0;
    }

    if (src->mapped != NULL && src->host_cached) {
        memcpy(dst, (const uint8_t *)src->mapped + src_offset, size_bytes);
        return 0;
    }
    if (ctx->in_batch) {
        return -EBUSY;
    }

    /*
     * Allocate a HOST_CACHED readback staging buffer (fallback to non-cached
     * only if unavailable) so CPU readback avoids uncached WC read penalties.
     */
    SulimoVkBuffer *staging = alloc_buffer_internal(
        ctx,
        size_bytes,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        0U,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0U,
        true,
        false
    );
    if (staging == NULL || staging->mapped == NULL) {
        sulimo_vk_free_buffer(ctx, staging);
        return -ENOMEM;
    }

    ctx->vkResetCommandBuffer(ctx->cmd_buf, 0U);
    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (ctx->vkBeginCommandBuffer(ctx->cmd_buf, &begin_info) != VK_SUCCESS) {
        sulimo_vk_free_buffer(ctx, staging);
        return -EIO;
    }

    VkBufferCopy region = {
        .srcOffset = (VkDeviceSize)src_offset,
        .dstOffset = 0U,
        .size      = (VkDeviceSize)size_bytes
    };
    ctx->vkCmdCopyBuffer(ctx->cmd_buf, src->buffer, staging->buffer, 1U, &region);

    int rc = submit_and_wait(ctx);
    if (rc == 0) {
        memcpy(dst, staging->mapped, size_bytes);
    }
    sulimo_vk_free_buffer(ctx, staging);
    return rc;
}

int sulimo_vk_begin_batch(SulimoVkContext *ctx) {
    if (ctx == NULL) {
        return -EINVAL;
    }
    if (ctx->in_batch) {
        return -EBUSY;
    }

    if (ctx->vkResetCommandBuffer(ctx->cmd_buf, 0U) != VK_SUCCESS) {
        return -EIO;
    }
    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (ctx->vkBeginCommandBuffer(ctx->cmd_buf, &begin_info) != VK_SUCCESS) {
        return -EIO;
    }

    ctx->in_batch = true;
    return 0;
}

int sulimo_vk_end_batch_and_wait(SulimoVkContext *ctx) {
    if (ctx == NULL || !ctx->in_batch) {
        return -EINVAL;
    }

    ctx->in_batch = false;
    int rc = submit_and_wait(ctx);

    if (ctx->batch_desc_pool != VK_NULL_HANDLE && ctx->vkResetDescriptorPool != NULL) {
        ctx->vkResetDescriptorPool(ctx->device, ctx->batch_desc_pool, 0U);
    }

    return rc;
}

static int dispatch_compute_kernel(
    SulimoVkContext *ctx,
    SulimoVkKernelId kernel_id,
    const SulimoVkBuffer *const *buffers,
    uint32_t buffer_count,
    const void *push_data,
    uint32_t push_size,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
) {
    if (ctx == NULL || push_data == NULL || buffer_count == 0U || buffer_count > SULIMO_MAX_BINDINGS) {
        return -EINVAL;
    }
    if (ctx->pipelines[kernel_id] == VK_NULL_HANDLE) {
        return -ENODEV;
    }

    for (uint32_t i = 0; i < buffer_count; i++) {
        if (buffers[i] == NULL || buffers[i]->buffer == VK_NULL_HANDLE) {
            return -EINVAL;
        }
    }

    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    if (ctx->in_batch) {
        VkDescriptorSetAllocateInfo ds_ai = {
            .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool     = ctx->batch_desc_pool,
            .descriptorSetCount = 1U,
            .pSetLayouts        = &ctx->desc_layouts[kernel_id]
        };
        if (ctx->vkAllocateDescriptorSets(ctx->device, &ds_ai, &desc_set) != VK_SUCCESS) {
            return -ENOMEM;
        }
    } else {
        desc_set = ctx->desc_sets[kernel_id];
        if (desc_set == VK_NULL_HANDLE) {
            return -ENODEV;
        }
    }

    VkDescriptorBufferInfo buf_infos[SULIMO_MAX_BINDINGS];
    VkWriteDescriptorSet   writes[SULIMO_MAX_BINDINGS];
    memset(buf_infos, 0, sizeof(buf_infos));
    memset(writes, 0, sizeof(writes));

    for (uint32_t i = 0; i < buffer_count; i++) {
        buf_infos[i].buffer = buffers[i]->buffer;
        buf_infos[i].offset = 0U;
        buf_infos[i].range  = (VkDeviceSize)buffers[i]->size;

        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = desc_set;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1U;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &buf_infos[i];
    }

    ctx->vkUpdateDescriptorSets(ctx->device, buffer_count, writes, 0U, NULL);

    if (!ctx->in_batch) {
        ctx->vkResetCommandBuffer(ctx->cmd_buf, 0U);
        VkCommandBufferBeginInfo begin_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        if (ctx->vkBeginCommandBuffer(ctx->cmd_buf, &begin_info) != VK_SUCCESS) {
            return -EIO;
        }
    }

    ctx->vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipelines[kernel_id]);
    ctx->vkCmdBindDescriptorSets(
        ctx->cmd_buf,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        ctx->pipe_layouts[kernel_id],
        0U,
        1U,
        &desc_set,
        0U,
        NULL
    );
    ctx->vkCmdPushConstants(
        ctx->cmd_buf,
        ctx->pipe_layouts[kernel_id],
        VK_SHADER_STAGE_COMPUTE_BIT,
        0U,
        push_size,
        push_data
    );
    ctx->vkCmdDispatch(ctx->cmd_buf, gx, gy, gz);

    VkMemoryBarrier barrier = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = ctx->in_batch
                             ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
                             : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT)
    };
    ctx->vkCmdPipelineBarrier(
        ctx->cmd_buf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        ctx->in_batch
            ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            : (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT),
        0U,
        1U,
        &barrier,
        0U,
        NULL,
        0U,
        NULL
    );

    if (!ctx->in_batch) {
        return submit_and_wait(ctx);
    }
    return 0;
}

int sulimo_vk_dispatch_matmul_q4_k(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *weights,
    const SulimoVkBuffer *activations,
    SulimoVkBuffer *output,
    const SulimoVkMatmulPush *push
) {
    if (push == NULL || push->M == 0U || push->N == 0U || push->K == 0U) {
        return -EINVAL;
    }
    const SulimoVkBuffer *bufs[3] = { weights, activations, output };
    /* One workgroup computes one output row (N) for a batch slice (M) */
    return dispatch_compute_kernel(
        ctx,
        SULIMO_VK_KERNEL_MATMUL_Q4_K,
        bufs,
        3U,
        push,
        (uint32_t)sizeof(*push),
        push->N,
        push->M,
        1U
    );
}

int sulimo_vk_dispatch_matmul_q8_0(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *weights,
    const SulimoVkBuffer *activations,
    SulimoVkBuffer *output,
    const SulimoVkMatmulPush *push
) {
    if (push == NULL || push->M == 0U || push->N == 0U || push->K == 0U) {
        return -EINVAL;
    }
    const SulimoVkBuffer *bufs[3] = { weights, activations, output };
    return dispatch_compute_kernel(
        ctx,
        SULIMO_VK_KERNEL_MATMUL_Q8_0,
        bufs,
        3U,
        push,
        (uint32_t)sizeof(*push),
        push->N,
        push->M,
        1U
    );
}

int sulimo_vk_dispatch_rmsnorm(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *input,
    const SulimoVkBuffer *weight,
    SulimoVkBuffer *output,
    const SulimoVkNormPush *push
) {
    if (push == NULL || push->n_cols == 0U || push->n_rows == 0U) {
        return -EINVAL;
    }
    const SulimoVkBuffer *bufs[3] = { input, weight, output };
    return dispatch_compute_kernel(
        ctx,
        SULIMO_VK_KERNEL_RMSNORM,
        bufs,
        3U,
        push,
        (uint32_t)sizeof(*push),
        push->n_rows,
        1U,
        1U
    );
}

int sulimo_vk_dispatch_rope(
    SulimoVkContext *ctx,
    SulimoVkBuffer *qk,
    const SulimoVkRopePush *push
) {
    if (push == NULL || push->n_heads == 0U || push->head_dim == 0U) {
        return -EINVAL;
    }
    const SulimoVkBuffer *bufs[1] = { qk };
    uint32_t half_dim = push->head_dim / 2U;
    uint32_t gx = (half_dim + 63U) / 64U;
    if (gx == 0U) {
        gx = 1U;
    }
    return dispatch_compute_kernel(
        ctx,
        SULIMO_VK_KERNEL_ROPE,
        bufs,
        1U,
        push,
        (uint32_t)sizeof(*push),
        gx,
        push->n_heads,
        1U
    );
}

int sulimo_vk_dispatch_flash_attn(
    SulimoVkContext *ctx,
    const SulimoVkBuffer *q,
    const SulimoVkBuffer *k_cache,
    const SulimoVkBuffer *v_cache,
    SulimoVkBuffer *output,
    const SulimoVkAttnPush *push
) {
    if (push == NULL || push->n_heads == 0U || push->head_dim == 0U || push->kv_len == 0U) {
        return -EINVAL;
    }
    const SulimoVkBuffer *bufs[4] = { q, k_cache, v_cache, output };
    return dispatch_compute_kernel(
        ctx,
        SULIMO_VK_KERNEL_FLASH_ATTN,
        bufs,
        4U,
        push,
        (uint32_t)sizeof(*push),
        push->n_heads,
        (push->seq_len > 0U) ? push->seq_len : 1U,
        1U
    );
}
