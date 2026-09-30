/*
 * VK_LAYER_FORCE_fullDrawIndexUint32
 *
 * Dawn's Vulkan backend hard-requires the `fullDrawIndexUint32` physical-device
 * feature. Mesa Dozen (dzn, the Vulkan->D3D12 translation layer that is the only
 * GPU-Vulkan path under WSL2) reports it FALSE for every real device -- only the
 * llvmpipe software rasterizer reports TRUE. Dawn therefore rejects both GPUs and
 * silently falls back to llvmpipe (CPU), which is useless for GPU benchmarking.
 *
 * The 3GPP channel model runs compute-only pipelines: no indexed draws are ever
 * issued, so the feature is never exercised and spoofing it is harmless.
 *
 * What this layer does:
 *   1. vkGetPhysicalDeviceFeatures / Features2 / Features2KHR report
 *      fullDrawIndexUint32 = VK_TRUE, so Dawn's adapter check passes.
 *   2. vkGetPhysicalDeviceProperties / Properties2 report
 *      limits.maxDrawIndexedIndexValue = 0xFFFFFFFF, which Dawn cross-checks.
 *   3. vkCreateDevice strips the bit back to VK_FALSE in both
 *      VkDeviceCreateInfo::pEnabledFeatures and a chained
 *      VkPhysicalDeviceFeatures2 -- dzn would otherwise fail device creation
 *      with VK_ERROR_FEATURE_NOT_PRESENT.
 *
 * Build and usage: see build.sh and README.md next to this file.
 */

#include <stdlib.h>
#include <string.h>

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#define LAYER_NAME "VK_LAYER_FORCE_fullDrawIndexUint32"

/* Not defined by every vk_layer.h vintage; the layer is built -fvisibility=hidden. */
#ifndef VK_LAYER_EXPORT
#define VK_LAYER_EXPORT __attribute__((visibility("default")))
#endif

/*
 * Single-instance / single-device dispatch state. The consumer here is one
 * ns-3 process creating one Vulkan instance, so a global is sufficient and
 * avoids dragging in a hash map.
 */
static PFN_vkGetInstanceProcAddr g_next_gipa = NULL;
static PFN_vkGetDeviceProcAddr g_next_gdpa = NULL;
static VkInstance g_instance = VK_NULL_HANDLE;

static PFN_vkGetPhysicalDeviceFeatures g_get_features = NULL;
static PFN_vkGetPhysicalDeviceFeatures2 g_get_features2 = NULL;
static PFN_vkGetPhysicalDeviceFeatures2 g_get_features2_khr = NULL;
static PFN_vkGetPhysicalDeviceProperties g_get_props = NULL;
static PFN_vkGetPhysicalDeviceProperties2 g_get_props2 = NULL;
static PFN_vkGetPhysicalDeviceProperties2 g_get_props2_khr = NULL;
static PFN_vkCreateDevice g_create_device = NULL;
static PFN_vkDestroyInstance g_destroy_instance = NULL;

/* Walk the loader's chain info to the link for this layer. */
static VkLayerInstanceCreateInfo*
FindInstanceChainInfo(const VkInstanceCreateInfo* pCreateInfo)
{
    VkLayerInstanceCreateInfo* ci = (VkLayerInstanceCreateInfo*)pCreateInfo->pNext;
    while (ci && !(ci->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                   ci->function == VK_LAYER_LINK_INFO))
    {
        ci = (VkLayerInstanceCreateInfo*)ci->pNext;
    }
    return ci;
}

static VkLayerDeviceCreateInfo*
FindDeviceChainInfo(const VkDeviceCreateInfo* pCreateInfo)
{
    VkLayerDeviceCreateInfo* ci = (VkLayerDeviceCreateInfo*)pCreateInfo->pNext;
    while (ci && !(ci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                   ci->function == VK_LAYER_LINK_INFO))
    {
        ci = (VkLayerDeviceCreateInfo*)ci->pNext;
    }
    return ci;
}

static VKAPI_ATTR VkResult VKAPI_CALL
Layer_CreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                     const VkAllocationCallbacks* pAllocator,
                     VkInstance* pInstance)
{
    VkLayerInstanceCreateInfo* chain = FindInstanceChainInfo(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo)
    {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    /* Advance the chain so the next layer sees its own link. */
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance next_create =
        (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!next_create)
    {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS)
    {
        return res;
    }

    g_next_gipa = next_gipa;
    g_instance = *pInstance;

#define LOAD(fn) (void*)next_gipa(*pInstance, #fn)
    g_get_features = (PFN_vkGetPhysicalDeviceFeatures)LOAD(vkGetPhysicalDeviceFeatures);
    g_get_features2 = (PFN_vkGetPhysicalDeviceFeatures2)LOAD(vkGetPhysicalDeviceFeatures2);
    g_get_features2_khr =
        (PFN_vkGetPhysicalDeviceFeatures2)LOAD(vkGetPhysicalDeviceFeatures2KHR);
    g_get_props = (PFN_vkGetPhysicalDeviceProperties)LOAD(vkGetPhysicalDeviceProperties);
    g_get_props2 = (PFN_vkGetPhysicalDeviceProperties2)LOAD(vkGetPhysicalDeviceProperties2);
    g_get_props2_khr =
        (PFN_vkGetPhysicalDeviceProperties2)LOAD(vkGetPhysicalDeviceProperties2KHR);
    g_create_device = (PFN_vkCreateDevice)LOAD(vkCreateDevice);
    g_destroy_instance = (PFN_vkDestroyInstance)LOAD(vkDestroyInstance);
#undef LOAD

    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_DestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator)
{
    if (g_destroy_instance)
    {
        g_destroy_instance(instance, pAllocator);
    }
    g_instance = VK_NULL_HANDLE;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_GetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                                VkPhysicalDeviceFeatures* pFeatures)
{
    g_get_features(physicalDevice, pFeatures);
    pFeatures->fullDrawIndexUint32 = VK_TRUE;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_GetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice,
                                 VkPhysicalDeviceFeatures2* pFeatures)
{
    g_get_features2(physicalDevice, pFeatures);
    pFeatures->features.fullDrawIndexUint32 = VK_TRUE;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_GetPhysicalDeviceFeatures2KHR(VkPhysicalDevice physicalDevice,
                                    VkPhysicalDeviceFeatures2* pFeatures)
{
    g_get_features2_khr(physicalDevice, pFeatures);
    pFeatures->features.fullDrawIndexUint32 = VK_TRUE;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_GetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice,
                                  VkPhysicalDeviceProperties* pProperties)
{
    g_get_props(physicalDevice, pProperties);
    pProperties->limits.maxDrawIndexedIndexValue = 0xFFFFFFFFu;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                   VkPhysicalDeviceProperties2* pProperties)
{
    g_get_props2(physicalDevice, pProperties);
    pProperties->properties.limits.maxDrawIndexedIndexValue = 0xFFFFFFFFu;
}

static VKAPI_ATTR void VKAPI_CALL
Layer_GetPhysicalDeviceProperties2KHR(VkPhysicalDevice physicalDevice,
                                      VkPhysicalDeviceProperties2* pProperties)
{
    g_get_props2_khr(physicalDevice, pProperties);
    pProperties->properties.limits.maxDrawIndexedIndexValue = 0xFFFFFFFFu;
}

/*
 * Dawn asks for fullDrawIndexUint32 at device creation because it believes the
 * spoofed feature report. dzn would reject that, so strip the bit here. Both the
 * legacy pEnabledFeatures path and the VkPhysicalDeviceFeatures2 pNext path are
 * patched on private copies -- the caller's structs are const.
 */
static VKAPI_ATTR VkResult VKAPI_CALL
Layer_CreateDevice(VkPhysicalDevice physicalDevice,
                   const VkDeviceCreateInfo* pCreateInfo,
                   const VkAllocationCallbacks* pAllocator,
                   VkDevice* pDevice)
{
    VkLayerDeviceCreateInfo* chain = FindDeviceChainInfo(pCreateInfo);
    if (!chain || !chain->u.pLayerInfo)
    {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    g_next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateDevice next_create =
        (PFN_vkCreateDevice)next_gipa(g_instance, "vkCreateDevice");
    if (!next_create)
    {
        next_create = g_create_device;
    }
    if (!next_create)
    {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkDeviceCreateInfo info = *pCreateInfo;
    VkPhysicalDeviceFeatures enabled;

    if (info.pEnabledFeatures)
    {
        enabled = *info.pEnabledFeatures;
        enabled.fullDrawIndexUint32 = VK_FALSE;
        info.pEnabledFeatures = &enabled;
    }

    /*
     * The Features2 struct is reached through a const pNext chain owned by the
     * caller. Temporarily clear the bit in place and restore it afterwards, so
     * the caller observes no change.
     */
    VkPhysicalDeviceFeatures2* features2 = NULL;
    VkBool32 saved = VK_FALSE;
    for (VkBaseOutStructure* p = (VkBaseOutStructure*)info.pNext; p; p = p->pNext)
    {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
        {
            features2 = (VkPhysicalDeviceFeatures2*)p;
            saved = features2->features.fullDrawIndexUint32;
            features2->features.fullDrawIndexUint32 = VK_FALSE;
            break;
        }
    }

    VkResult res = next_create(physicalDevice, &info, pAllocator, pDevice);

    if (features2)
    {
        features2->features.fullDrawIndexUint32 = saved;
    }

    return res;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
Layer_GetDeviceProcAddr(VkDevice device, const char* pName);

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
Layer_GetInstanceProcAddr(VkInstance instance, const char* pName)
{
#define INTERCEPT(fn, impl)                                                                        \
    if (!strcmp(pName, fn))                                                                        \
    {                                                                                              \
        return (PFN_vkVoidFunction)impl;                                                           \
    }

    INTERCEPT("vkGetInstanceProcAddr", Layer_GetInstanceProcAddr)
    INTERCEPT("vkGetDeviceProcAddr", Layer_GetDeviceProcAddr)
    INTERCEPT("vkCreateInstance", Layer_CreateInstance)
    INTERCEPT("vkDestroyInstance", Layer_DestroyInstance)
    INTERCEPT("vkCreateDevice", Layer_CreateDevice)
    INTERCEPT("vkGetPhysicalDeviceFeatures", Layer_GetPhysicalDeviceFeatures)
    INTERCEPT("vkGetPhysicalDeviceProperties", Layer_GetPhysicalDeviceProperties)

    /* The *2 entry points only exist if the underlying driver exposes them. */
    if (g_get_features2 && !strcmp(pName, "vkGetPhysicalDeviceFeatures2"))
    {
        return (PFN_vkVoidFunction)Layer_GetPhysicalDeviceFeatures2;
    }
    if (g_get_features2_khr && !strcmp(pName, "vkGetPhysicalDeviceFeatures2KHR"))
    {
        return (PFN_vkVoidFunction)Layer_GetPhysicalDeviceFeatures2KHR;
    }
    if (g_get_props2 && !strcmp(pName, "vkGetPhysicalDeviceProperties2"))
    {
        return (PFN_vkVoidFunction)Layer_GetPhysicalDeviceProperties2;
    }
    if (g_get_props2_khr && !strcmp(pName, "vkGetPhysicalDeviceProperties2KHR"))
    {
        return (PFN_vkVoidFunction)Layer_GetPhysicalDeviceProperties2KHR;
    }
#undef INTERCEPT

    if (!g_next_gipa)
    {
        return NULL;
    }
    return g_next_gipa(instance, pName);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
Layer_GetDeviceProcAddr(VkDevice device, const char* pName)
{
    if (!strcmp(pName, "vkGetDeviceProcAddr"))
    {
        return (PFN_vkVoidFunction)Layer_GetDeviceProcAddr;
    }
    if (!g_next_gdpa)
    {
        return NULL;
    }
    return g_next_gdpa(device, pName);
}

/* Loader entry points. */
VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char* pName)
{
    return Layer_GetInstanceProcAddr(instance, pName);
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char* pName)
{
    return Layer_GetDeviceProcAddr(device, pName);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct)
{
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT)
    {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2)
    {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = Layer_GetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = Layer_GetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
