// This is an AI translated version of the original Nvidia source for GPU compute,
// but ported to WGPU for cross-platform support
// https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/testBenches/chanModels/src/sls_chan_src/sls_chan_large_scale_GPU.cu

#define WEBGPU_CPP_IMPLEMENTATION
#include "three-gpp-channel-model-wgpu.h"

#include <chrono>

#ifdef WEBGPU_BACKEND_WGPU
#include <webgpu/wgpu.h> // wgpu-native extras (WGPUInstanceExtras)
#endif

#include "sls-phase-timer.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <vector>

namespace
{
/**
 * Releases a WebGPU handle when the scope ends: the C++ wrapper's handles do
 * not release themselves, and a bind group or command buffer that is never
 * released keeps its descriptors allocated for the rest of the run.
 */
template <typename T>
class ScopedRelease
{
  public:
    /**
     * @param handle the handle to release at the end of the scope
     */
    explicit ScopedRelease(T& handle)
        : m_handle(handle)
    {
    }

    ~ScopedRelease()
    {
        if (m_handle)
        {
            m_handle.release();
        }
    }

    ScopedRelease(const ScopedRelease&) = delete;
    ScopedRelease& operator=(const ScopedRelease&) = delete;

  private:
    T& m_handle; ///< the handle released at the end of the scope
};

/**
 * Submit a command buffer and release it; the queue keeps what it needs.
 * @param queue the queue
 * @param commands the finished command buffer
 */
void
SubmitAndRelease(wgpu::Queue& queue, wgpu::CommandBuffer commands)
{
    queue.submit(1, &commands);
    commands.release();
}
} // namespace

#ifdef SLS_CHAN_HDF5
#include <H5Cpp.h>
#endif

// Memory diagnostic probe -- only compiled when profiling is enabled.
// Prints Private Bytes so we can track where CRN regeneration allocates.
#if SLS_PROFILE_INSTRUMENT && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
// clang-format off
// windows.h MUST precede psapi.h (DWORD/WINBOOL); keep clang-format from sorting.
#include <windows.h>
#include <psapi.h>
// clang-format on

static void
slsMemProbe(const char*)
{
}
#else
static void
slsMemProbe(const char*)
{
}
#endif

static std::string
readFile(const char* path)
{
    std::ifstream f(path);
    return {std::istreambuf_iterator<char>(f), {}};
}

// Map a backend enum value to its short textual name (also used as the
// `SLS_BACKEND` env-var keyword).
static const char*
backendName(WGPUBackendType b)
{
    switch (b)
    {
    case WGPUBackendType_D3D12:
        return "D3D12";
    case WGPUBackendType_D3D11:
        return "D3D11";
    case WGPUBackendType_Vulkan:
        return "Vulkan";
    case WGPUBackendType_Metal:
        return "Metal";
    case WGPUBackendType_OpenGL:
        return "OpenGL";
    case WGPUBackendType_OpenGLES:
        return "OpenGLES";
    case WGPUBackendType_Undefined:
        return "Auto";
    case WGPUBackendType_WebGPU:
        return "WebGPU";
    case WGPUBackendType_Null:
        return "Null";
    default:
        return "Unknown";
    }
}

// Optional adapter filter: when SLS_ADAPTER is set to "dgpu"/"discrete"/
// "highperformance" (resp. "igpu"/"integrated"/"lowpower"), the adapter is
// requested with the matching WebGPU power preference, which is how a
// dual-GPU host picks the discrete (resp. integrated) device. Anything else
// is ignored with a warning. The acquired adapter's vendor/device/type are
// always logged (see createDevice) so runs remain attributable.
static WGPUPowerPreference
resolvePowerPreference()
{
    const char* env = std::getenv("SLS_ADAPTER");
    if (!env || !*env)
    {
        return WGPUPowerPreference_Undefined;
    }
    std::string sel(env);
    for (auto& c : sel)
    {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (sel == "dgpu" || sel == "discrete" || sel == "highperformance")
    {
        return WGPUPowerPreference_HighPerformance;
    }
    if (sel == "igpu" || sel == "integrated" || sel == "lowpower")
    {
        return WGPUPowerPreference_LowPower;
    }
    SLS_LOG("[WARN] SLS_ADAPTER=%s not recognised (use dgpu or igpu); using driver default\n", env);
    return WGPUPowerPreference_Undefined;
}

// Request an adapter for the given backend; returns nullptr on failure.
static WGPUAdapter
tryAdapter(WGPUInstance instance, WGPUBackendType backend)
{
    WGPUAdapter adapter = nullptr;
    WGPURequestAdapterOptions aopts{};
    aopts.backendType = backend;
    aopts.powerPreference = resolvePowerPreference();
    SLS_LOG("[DEBUG] Trying %s backend...\n", backendName(backend));
    wgpuInstanceRequestAdapter(
        instance,
        &aopts,
        WGPURequestAdapterCallbackInfo{.mode = WGPUCallbackMode_AllowSpontaneous,
                                       .callback =
                                           [](WGPURequestAdapterStatus status,
                                              WGPUAdapter a,
                                              WGPUStringView,
                                              void* ud1,
                                              void*) {
                                               if (status == WGPURequestAdapterStatus_Success)
                                               {
                                                   *static_cast<WGPUAdapter*>(ud1) = a;
                                               }
                                           },
                                       .userdata1 = &adapter});
    wgpuInstanceProcessEvents(instance);
    if (adapter)
    {
        SLS_LOG("[DEBUG] %s adapter acquired\n", backendName(backend));
    }
    else
    {
        SLS_LOG("[DEBUG] %s adapter unavailable\n", backendName(backend));
    }
    return adapter;
}

// Resolve the desired backend order:
//   - If SLS_BACKEND is set to D3D12 / D3D11 / Vulkan / Metal / OpenGL /
//     OpenGLES / Auto (case-insensitive), try ONLY that backend, hard-fail
//     if it isn't available.
//   - Otherwise fall through to the default Windows-friendly chain:
//     D3D12 -> Vulkan -> Auto.
// Result is a small vector of backends to try in order; the first one
// that returns a usable adapter wins.
static std::vector<WGPUBackendType>
resolveBackendOrder()
{
    const char* env = std::getenv("SLS_BACKEND");
    if (env && *env)
    {
        std::string sel(env);
        for (auto& c : sel)
        {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (sel == "d3d12")
        {
            return {WGPUBackendType_D3D12};
        }
        if (sel == "d3d11")
        {
            return {WGPUBackendType_D3D11};
        }
        if (sel == "vulkan" || sel == "vk")
        {
            return {WGPUBackendType_Vulkan};
        }
        if (sel == "metal" || sel == "mtl")
        {
            return {WGPUBackendType_Metal};
        }
        if (sel == "opengl" || sel == "gl")
        {
            return {WGPUBackendType_OpenGL};
        }
        if (sel == "opengles" || sel == "gles")
        {
            return {WGPUBackendType_OpenGLES};
        }
        if (sel == "auto" || sel == "undefined")
        {
            return {WGPUBackendType_Undefined};
        }
        SLS_LOG("[WARN] SLS_BACKEND=%s not recognised; falling through to default chain\n", env);
    }
    // Default chain -- best on Windows, falls back for headless / non-D3D12 systems.
    return {WGPUBackendType_D3D12, WGPUBackendType_Vulkan, WGPUBackendType_Undefined};
}

namespace
{
void
AbortOnDeviceError(const char* message)
{
    std::fprintf(stderr, "[FATAL] WebGPU device error: %s\n", message);
    std::fflush(stderr);
    std::abort();
}

std::atomic<ns3::SlsDeviceErrorHandler> g_deviceErrorHandler{&AbortOnDeviceError};
} // namespace

ns3::SlsDeviceErrorHandler
ns3::SetSlsDeviceErrorHandler(SlsDeviceErrorHandler handler)
{
    return g_deviceErrorHandler.exchange(handler ? handler : &AbortOnDeviceError);
}

void
ns3::ReportSlsDeviceError(const char* message)
{
    g_deviceErrorHandler.load()(message);
}

struct DeviceBundle
{
    wgpu::Instance instance;
    wgpu::Device device;
    uint64_t maxStorageBufferBindingSize;
    uint64_t deviceLocalBytes; ///< largest device-local heap, 0 if unknown
};

static DeviceBundle
createDeviceImpl()
{
    WGPUInstanceDescriptor idesc{};
#ifdef WEBGPU_BACKEND_DAWN
    // Dawn rejects `instance.waitAny(..., timeoutNS != 0)` unless the
    // instance was created with the TimedWaitAny capability. wgpu-native
    // doesn't expose this struct, so it stays inside the Dawn ifdef.
    WGPUInstanceCapabilities caps{};
    caps.timedWaitAnyEnable = true;
    idesc.capabilities = caps;
#endif
#ifdef WEBGPU_BACKEND_WGPU
    // wgpu-native: restrict the instance to Vulkan. Adapter probing
    // otherwise initializes the GL backend (Zink), whose Mesa LLVM copies
    // clash with other LLVM users in-process ("inconsistency in registered
    // CommandLine options" abort).
    WGPUInstanceExtras iextras{};
    iextras.chain.sType = static_cast<WGPUSType>(WGPUSType_InstanceExtras);
    iextras.backends = WGPUInstanceBackend_Vulkan;
    idesc.nextInChain = reinterpret_cast<WGPUChainedStruct*>(&iextras);
    // Surface wgpu-hal's own diagnostics (e.g. why a physical device is
    // rejected) on stderr when SLS_DEBUG is set.
    if (slsDebugEnabled())
    {
        wgpuSetLogLevel(WGPULogLevel_Trace);
        wgpuSetLogCallback(
            [](WGPULogLevel level, WGPUStringView message, void*) {
                std::fprintf(stderr,
                             "[wgpu-native %d] %.*s\n",
                             (int)level,
                             (int)message.length,
                             message.data ? message.data : "");
            },
            nullptr);
    }
#endif
    WGPUInstance instance = wgpuCreateInstance(&idesc);
    assert(instance);

    WGPUAdapter adapter = nullptr;
    WGPUBackendType chosen = WGPUBackendType_Undefined;
    for (WGPUBackendType b : resolveBackendOrder())
    {
        adapter = tryAdapter(instance, b);
        if (adapter)
        {
            chosen = b;
            break;
        }
    }
    if (!adapter)
    {
        SLS_LOG("[FATAL] No GPU adapter available for any requested backend!\n");
        wgpuInstanceRelease(instance);
        exit(1);
    }

    // Always print the acquired adapter so benchmark runs are attributable
    // to a physical device (matters when SLS_ADAPTER pins dGPU vs iGPU).
    {
        WGPUAdapterInfo info{};
        // Return type differs across webgpu.h versions (void vs WGPUStatus);
        // calling it as a statement compiles against both.
        wgpuAdapterGetInfo(adapter, &info);
        std::fprintf(
            stderr,
            "[three-gpp-channel-model-wgpu] WebGPU adapter: %.*s %.*s (%.*s, backend %s, type %d, "
            "vendor 0x%04x device 0x%04x)\n",
            (int)info.vendor.length,
            info.vendor.data ? info.vendor.data : "",
            (int)info.device.length,
            info.device.data ? info.device.data : "",
            (int)info.description.length,
            info.description.data ? info.description.data : "",
            backendName(info.backendType),
            (int)info.adapterType,
            info.vendorID,
            info.deviceID);
        wgpuAdapterInfoFreeMembers(info);
    }

    // Query what the adapter actually supports first
    WGPULimits supported{};
    wgpuAdapterGetLimits(adapter, &supported);

    WGPUDevice device = nullptr;

    // Request max-buffer-size feature so we can create buffers > 256MB
    // Note: WGPUFeatureName_MaxBufferSize may not be in this version of wgpu-native
    // So we just set the limit to WGPU_LIMIT_U64_UNDEFINED (unlimited)
    WGPUDeviceDescriptor ddesc{};
    ddesc.uncapturedErrorCallbackInfo.callback =
        [](const WGPUDevice*, WGPUErrorType t, WGPUStringView msg, void*, void*) {
            // ALWAYS print -- never gate behind SLS_DEBUG. A swallowed shader
            // compile error (e.g. a UTF-8 BOM that invalidated the whole WGSL
            // module) silently nulls every pipeline; dispatches then no-op and
            // readbacks return zeros while the simulation self-heals through
            // CPU fallback paths, masking the failure entirely.
            std::fprintf(stderr, "[wgpu error %d] %.*s\n", (int)t, (int)msg.length, msg.data);
            const std::string text(msg.data ? msg.data : "", msg.data ? msg.length : 0);
            ns3::ReportSlsDeviceError(text.c_str());
        };
    ddesc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    ddesc.deviceLostCallbackInfo.callback =
        [](const WGPUDevice*, WGPUDeviceLostReason reason, WGPUStringView msg, void*, void*) {
            // Destruction at exit and a failed creation (handled below) are
            // not errors of a running simulation.
            if (reason != WGPUDeviceLostReason_Unknown)
            {
                return;
            }
            const std::string text =
                "device lost: " + std::string(msg.data ? msg.data : "", msg.data ? msg.length : 0);
            ns3::ReportSlsDeviceError(text.c_str());
        };
    // Set unlimited buffer size limit
    WGPULimits limits{};
    limits.maxBufferSize = WGPU_LIMIT_U64_UNDEFINED;
    ddesc.requiredLimits = &limits;
    wgpu::Limits::WGPULimits requiredLimits{};
    requiredLimits.maxBindGroups = WGPU_LIMIT_U32_UNDEFINED;
    // Dawn defaults maxBufferSize to 256 MB even when the adapter
    // supports much more. Explicitly request the adapter's max so
    // multi-hundred-MB CRN / channel-matrix / freqChan buffers can
    // be allocated. WGPU_LIMIT_U64_UNDEFINED means "use default",
    // not "unlimited" -- on Dawn it caps allocations at 256 MB and
    // silently rejects bigger ones from the kernel-uniform path,
    // which is what was making the NR-cali pipeline produce zero
    // output across the board.
    requiredLimits.maxBufferSize = supported.maxBufferSize;
    requiredLimits.maxColorAttachmentBytesPerSample = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxColorAttachments = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxComputeInvocationsPerWorkgroup = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxComputeWorkgroupSizeX = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxComputeWorkgroupSizeY = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxComputeWorkgroupSizeZ = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxComputeWorkgroupStorageSize = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxComputeWorkgroupsPerDimension = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxDynamicStorageBuffersPerPipelineLayout = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxDynamicUniformBuffersPerPipelineLayout = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxInterStageShaderVariables = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxSampledTexturesPerShaderStage = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxSamplersPerShaderStage = WGPU_LIMIT_U32_UNDEFINED;
    // Request the largest maxStorageBufferBindingSize the adapter supports
    requiredLimits.maxStorageBufferBindingSize = supported.maxStorageBufferBindingSize;
    // We use ~20 storage buffers per stage in cal_link_param / cluster_ray.
    // Ask for what the adapter actually supports (Dawn rejects
    // requests above adapter limits; wgpu-native is lenient).
    // The shader uses ~13 storage buffers per stage in
    // cal_link_param_kernel. Different runtimes handle this
    // differently: wgpu-native v24 is lenient (over-request OK), Dawn
    // enforces the WebGPU spec default of 10 even if the underlying
    // hardware supports more. For wgpu-native we keep the historical
    // 30; Dawn callers should refactor the shader to fewer SSBOs per
    // stage or enable the relevant adapter feature.
#ifdef WEBGPU_BACKEND_DAWN
    requiredLimits.maxStorageBuffersPerShaderStage = supported.maxStorageBuffersPerShaderStage;
#else
    requiredLimits.maxStorageBuffersPerShaderStage = 30;
#endif
    requiredLimits.maxStorageTexturesPerShaderStage = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxTextureDimension1D = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxTextureDimension2D = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxTextureDimension3D = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxUniformBufferBindingSize = WGPU_LIMIT_U64_UNDEFINED;
    requiredLimits.maxUniformBuffersPerShaderStage = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxVertexAttributes = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxVertexBufferArrayStride = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.maxVertexBuffers = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.minStorageBufferOffsetAlignment = WGPU_LIMIT_U32_UNDEFINED;
    requiredLimits.minUniformBufferOffsetAlignment = WGPU_LIMIT_U32_UNDEFINED;
    ddesc.requiredLimits = &requiredLimits;
    SLS_LOG("[DEBUG] Device created with maxStorageBufSize=%llu\n",
            (unsigned long long)requiredLimits.maxStorageBufferBindingSize);
    wgpuAdapterRequestDevice(
        adapter,
        &ddesc,
        WGPURequestDeviceCallbackInfo{
            .mode = WGPUCallbackMode_AllowSpontaneous,
            .callback =
                [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView, void* ud1, void*) {
                    if (status == WGPURequestDeviceStatus_Success)
                    {
                        *static_cast<WGPUDevice*>(ud1) = d;
                    }
                    else
                    {
                        SLS_LOG("requestDevice failed\n");
                    }
                },
            .userdata1 = &device});
    wgpuInstanceProcessEvents(instance); // process async callback
    if (!device)
    {
        SLS_LOG("[FATAL] Failed to create WGPU device!\n");
        wgpuAdapterRelease(adapter);
        wgpuInstanceRelease(instance);
        exit(1);
    }
    uint64_t deviceLocalBytes = 0;
#ifdef WEBGPU_BACKEND_DAWN
    if (wgpuAdapterHasFeature(adapter, WGPUFeatureName_AdapterPropertiesMemoryHeaps))
    {
        WGPUAdapterPropertiesMemoryHeaps heaps = WGPU_ADAPTER_PROPERTIES_MEMORY_HEAPS_INIT;
        WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
        info.nextInChain = &heaps.chain;
        if (wgpuAdapterGetInfo(adapter, &info) == WGPUStatus_Success)
        {
            for (size_t h = 0; h < heaps.heapCount; ++h)
            {
                if (heaps.heapInfo[h].properties & WGPUHeapProperty_DeviceLocal)
                {
                    deviceLocalBytes = std::max<uint64_t>(deviceLocalBytes, heaps.heapInfo[h].size);
                }
            }
        }
        wgpuAdapterInfoFreeMembers(info);
        wgpuAdapterPropertiesMemoryHeapsFreeMembers(heaps);
    }
#endif
    std::fprintf(stderr,
                 "[three-gpp-channel-model-wgpu] device-local memory: %llu MB\n",
                 (unsigned long long)(deviceLocalBytes >> 20));
    wgpu::Device dev(device);
    wgpu::Instance inst(instance);
    wgpuAdapterRelease(adapter);
    // Don't release the instance here -- its lifetime is tied to the
    // device callbacks. The wrapper takes ownership; it'll release on
    // its destructor.
    return DeviceBundle{inst, dev, supported.maxStorageBufferBindingSize, deviceLocalBytes};
}

// Share ONE dawn instance+device+queue across all SlsChanWgpu instances for the
// life of the process. The wgpu:: HANDLE wrappers are NON-OWNING (no release on
// destruction), so a SlsChanWgpu that created its own device LEAKED it; after a
// few mezzanine create/destroy cycles the accumulated dzn/Vulkan devices corrupt
// the backend (garbage channel output in a multi-run process -- e.g. multi-seed
// or multi-scenario ns-3 tests). One shared device removes both the re-init churn
// and the leak; per-instance buffers/pipelines are still created on it as before.
static DeviceBundle
createDevice()
{
    static DeviceBundle s_shared = createDeviceImpl();
    return s_shared;
}

uint64_t
ns3::SlsLtCacheBytes()
{
    static const uint64_t bytes = []() -> uint64_t {
        const char* e = std::getenv("MEZ_LT_CACHE_MB");
        const long v = e ? std::atol(e) : 0;
        if (v > 0)
        {
            return uint64_t(v) << 20;
        }
        constexpr uint64_t kMin = 120ull << 20;
        constexpr uint64_t kMax = 1024ull << 20;
        constexpr uint64_t kHeadroom = 8ull << 20;
        const uint64_t limit = createDevice().maxStorageBufferBindingSize;
        return limit > kMin + kHeadroom ? std::min(kMax, limit - kHeadroom) : kMin;
    }();
    return bytes;
}

void
ns3::RaiseSlsDeviceValidationErrorForTesting()
{
    auto bundle = createDevice();
    // MapRead may only be combined with CopyDst.
    WGPUBufferDescriptor desc{};
    desc.size = 16;
    desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_Storage;
    WGPUBuffer buf = wgpuDeviceCreateBuffer(bundle.device, &desc);
    wgpuInstanceProcessEvents(bundle.instance);
    if (buf)
    {
        wgpuBufferRelease(buf);
    }
}

// -- Constructor ---------------------------------------------------------------
SlsChanWgpu::SlsChanWgpu()
{
    auto result = createDevice();
    instance_ = std::move(result.instance);
    device_ = std::move(result.device);
    // Dawn passes binding sizes to the shader robustness checks as 32-bit values on
    // some back-ends (Metal), so a binding of 4 GiB or more is clamped to its size
    // modulo 2^32 and indices past it read the wrong elements. No binding may reach it.
    m_maxGpuBuffer_ = std::min<uint64_t>(result.maxStorageBufferBindingSize, (1ULL << 32) - 4);
    SLS_LOG("[DEBUG] Constructor: GPU max buffer size = %llu bytes (%.1f GB)\n",
            (unsigned long long)m_maxGpuBuffer_,
            (double)m_maxGpuBuffer_ / (1024.0 * 1024.0 * 1024.0));
    queue_ = device_.getQueue();
    // Locate three-gpp-channel-model-wgpu.wgsl relative to the build's source tree.
    // PROJECT_SOURCE_PATH is defined by CMake and points at the ns-3 checkout root, so the same
    // binary works on any host that built it without needing a hard-coded absolute path.
    const std::string wgslPath =
        std::string(PROJECT_SOURCE_PATH) + "/src/spectrum/model/three-gpp-channel-model-wgpu.wgsl";
    std::string wgsl = readFile(wgslPath.c_str());
    if (wgsl.empty())
    {
        SLS_LOG("ERROR: Failed to read WGSL shader\n");
        throw std::runtime_error("Failed to read WGSL shader");
    }
    SLS_COUT << "Loaded WGSL shader: " << wgsl.size() << " bytes\n";

    WGPUShaderSourceWGSL wgslSource{};
    wgslSource.chain.next = nullptr;
    wgslSource.chain.sType = WGPUSType_ShaderSourceWGSL;
    wgslSource.code = sv(wgsl.c_str());

    WGPUShaderModuleDescriptor smDescC{};
    smDescC.nextInChain = &wgslSource.chain;
    SLS_LOG("[DEBUG] Creating WGSL shader module (%zu bytes)...\n", wgsl.size());
    shader_ = wgpu::ShaderModule(wgpuDeviceCreateShaderModule(device_, &smDescC));
    if (!shader_)
    {
        SLS_LOG("[FATAL] WGSL shader module creation failed\n");
        throw std::runtime_error("WGSL failed to compile");
    }
    SLS_LOG("[DEBUG] WGSL shader module created successfully\n");

    // Large-scale pipelines compile eagerly -- every caller (LSP-only
    // ns-3 batch + full validation harness) needs them.
    linkParamPipeline_ = makePipeline("cal_link_param_kernel");
    assert(linkParamPipeline_ && "missing cal_link_param_kernel in WGSL");
    crnFillPipeline_ = makePipeline("fill_crn_kernel");
    assert(crnFillPipeline_ && "missing fill_crn_kernel in WGSL");
    crnConvPipeline_ = makePipeline("convolve_crn_kernel");
    assert(crnConvPipeline_ && "missing convolve_crn_kernel in WGSL");
    crnNormPipeline_ = makePipeline("normalize_crn_kernel");
    assert(crnNormPipeline_ && "missing normalize_crn_kernel in WGSL");
    // Small-scale pipelines (cluster-ray / CIR / CFR) compile lazily
    // in their owning methods. Some wgpu-native backends (notably the
    // bundled v24 Vulkan / OpenGL on certain drivers) crash inside
    // createComputePipeline when handed cal_cluster_ray_kernel; the
    // LSP-only ns-3 path never reaches that method, so deferring lets
    // those backends still produce LinkParams.
}

wgpu::ComputePipeline
SlsChanWgpu::makePipeline(const char* entryPoint)
{
    wgpu::ComputePipelineDescriptor desc{};
    desc.compute.module = shader_;
    desc.compute.entryPoint = sv(entryPoint);
    SLS_LOG("[DEBUG] Creating pipeline '%s'...\n", entryPoint);
    std::fflush(stderr);
    auto pipe = device_.createComputePipeline(desc);
    SLS_LOG("[DEBUG] Pipeline '%s': %s\n", entryPoint, pipe ? "OK" : "FAILED");
    std::fflush(stderr);
    return pipe;
}

// -- Buffer helper -------------------------------------------------------------
// wgpu::Buffer is a thin handle, not RAII: overwriting a member with a new
// buffer (or with wgpu::Buffer{}) leaked the old allocation, and the bind groups
// built per dispatch are never released, so they kept it alive too. Every
// replacement goes through dropBuffer: destroy() frees the device memory once
// the work already queued on it completes, whatever still references the handle.
void
SlsChanWgpu::dropBuffer(wgpu::Buffer& buf)
{
    if (buf)
    {
        buf.destroy();
        buf.release();
        buf = wgpu::Buffer{};
    }
}

wgpu::Buffer
SlsChanWgpu::makeBuffer(uint64_t size, wgpu::BufferUsage usage, const void* data)
{
    const uint64_t alignedSize = (size + 3) & ~uint64_t(3);

    wgpu::BufferDescriptor desc{};
    desc.size = alignedSize;
    desc.usage = usage | WGPUBufferUsage_CopyDst;
    desc.mappedAtCreation = false; // no longer needed

    wgpu::Buffer buf = device_.createBuffer(desc);

    if (data)
    {
        // writeBuffer also requires size % 4 == 0; pad if needed
        if (alignedSize == size)
        {
            queue_.writeBuffer(buf, 0, data, size);
        }
        else
        {
            std::vector<uint8_t> tmp(alignedSize, 0);
            std::memcpy(tmp.data(), data, size);
            queue_.writeBuffer(buf, 0, tmp.data(), alignedSize);
        }
    }
    return buf;
}

bool
SlsChanWgpu::growLinkBuffer(wgpu::Buffer& buf,
                            uint64_t size,
                            wgpu::BufferUsage usage,
                            const void* init)
{
    if (buf && buf.getSize() >= size)
    {
        return false;
    }
    wgpu::Buffer grown = makeBuffer(size, usage | WGPUBufferUsage_CopySrc, init);
    if (buf && sparseSlots_)
    {
        wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
        ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
        enc.copyBufferToBuffer(buf, 0, grown, 0, buf.getSize());
        SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    }
    dropBuffer(buf);
    buf = grown;
    return true;
}

// Shim: process queued GPU work. wgpu-native has `device.poll(wait,
// submissionIdx)`; Dawn has `device.tick()` which is always
// non-blocking. For Dawn we approximate "wait until idle" by calling
// `queue.onSubmittedWorkDone` and ticking until the future resolves --
// not strictly identical to wgpu-native's blocking poll, but adequate
// for our pattern of "submit, then read back" since we sleep between
// ticks.
#ifdef WEBGPU_BACKEND_DAWN
// Drive Dawn's event loop. `Instance::processEvents()` is what fires
// callbacks registered with `AllowProcessEvents` mode (mapAsync,
// onSubmittedWorkDone, ...). `Device::tick()` only drives
// device-internal state and does NOT fire those user callbacks.
inline void
SlsChanWgpu::dawnPumpEvents()
{
    instance_.processEvents();
    device_.tick();
}
#endif

namespace
{
/// Accumulated CPU time blocked on the GPU (MEZ_GPU_WAIT=1). Quantifies the
/// prefetch headroom: this is the wall time an async pipeline could hide.
struct GpuWaitStats
{
    double idleSec{0.0};
    double mapSec{0.0};
    uint64_t idleN{0};
    uint64_t mapN{0};

    ~GpuWaitStats()
    {
        if (std::getenv("MEZ_GPU_WAIT"))
        {
            std::fprintf(stderr,
                         "[gpu-wait] submitWait=%.2fs (n=%llu)  mapWait=%.2fs (n=%llu)  "
                         "total=%.2fs\n",
                         idleSec,
                         (unsigned long long)idleN,
                         mapSec,
                         (unsigned long long)mapN,
                         idleSec + mapSec);
        }
    }
};

GpuWaitStats g_gpuWait;

struct ScopedWait
{
    double& acc;
    uint64_t& n;
    std::chrono::steady_clock::time_point t0;

    ScopedWait(double& a, uint64_t& c)
        : acc(a),
          n(c),
          t0(std::chrono::steady_clock::now())
    {
    }

    ~ScopedWait()
    {
        acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        // Report periodically, NOT from a static destructor: this scenario
        // segfaults during teardown, so an at-exit print never runs.
        static const bool s_on = std::getenv("MEZ_GPU_WAIT") != nullptr;
        if (s_on && (n % 200) == 0)
        {
            std::fprintf(stderr,
                         "[gpu-wait] submitWait=%.2fs (n=%llu)  mapWait=%.2fs (n=%llu)  "
                         "total=%.2fs\n",
                         g_gpuWait.idleSec,
                         (unsigned long long)g_gpuWait.idleN,
                         g_gpuWait.mapSec,
                         (unsigned long long)g_gpuWait.mapN,
                         g_gpuWait.idleSec + g_gpuWait.mapSec);
        }
    }
};
} // namespace

void
SlsChanWgpu::waitIdle()
{
    SLS_PHASE_SCOPE("WGPU::WaitIdle");
#ifdef WEBGPU_BACKEND_DAWN
    // Wait for any submitted work to finish. We use waitAny on a
    // queue.onSubmittedWorkDone future with WaitAnyOnly mode -- this is
    // the synchronous equivalent of wgpu-native's poll(wait=true).
    ScopedWait _sw(g_gpuWait.idleSec, g_gpuWait.idleN);
    auto fut = queue_.onSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                          [](wgpu::QueueWorkDoneStatus) {});
    wgpu::FutureWaitInfo waitInfo{};
    waitInfo.future = fut;
    waitInfo.completed = false;
    instance_.waitAny(1, &waitInfo, UINT64_MAX);
    // Also drive any AllowProcessEvents-mode callbacks (mapAsync,
    // ...) that may be pending. wgpu-native's poll(wait=true) does
    // both implicitly; Dawn splits them across waitAny + processEvents.
    instance_.processEvents();
    // Tick the device so Dawn recycles upload staging buffers created by
    // writeBuffer calls and D3D12 command allocators for completed serials.
    // Without this, every writeBuffer > ring-buffer threshold keeps its
    // temporary upload heap allocation alive until the next device_.tick()
    // call, accumulating ~443 MB/tick (127 writeBuffer * 3.5 MB each).
    device_.tick();
#else
    device_.poll(true, nullptr);
#endif
}

// -- Large-scale topology uploads ----------------------------------------------
void
SlsChanWgpu::uploadCellParams(const std::vector<CellParam>& cells, uint32_t nSectorPerSite)
{
    dropBuffer(cellParamsBuf_);
    cellParamsBuf_ =
        makeBuffer(cells.size() * sizeof(CellParam), WGPUBufferUsage_Storage, cells.data());
    // nSite_ is the number of *sites*. With a sectorised deployment the
    // CellParam vector holds nSite * nSectorPerSite entries -- the
    // Phase-1 calibration harness uses 3-sectors-per-site. Callers that
    // pass a single cell per site (e.g. the ThreeGppChannelModel batch
    // back-end) should pass `nSectorPerSite=1`.
    assert(nSectorPerSite > 0 && "nSectorPerSite must be > 0");
    nSite_ = static_cast<uint32_t>(cells.size() / nSectorPerSite);
    cellsCache_ = cells;
    nSectorPerSiteCache_ = nSectorPerSite;
}

void
SlsChanWgpu::uploadUtParams(const std::vector<UtParam>& uts)
{
    dropBuffer(utParamsBuf_);
    utParamsBuf_ = makeBuffer(uts.size() * sizeof(UtParam), WGPUBufferUsage_Storage, uts.data());
    utsCache_ = uts;
    nUTCache_ = static_cast<uint32_t>(uts.size());
}

void
SlsChanWgpu::setSlotTable(const std::vector<SlotDescGpu>& table, bool sparse)
{
    sparseSlots_ = sparse;
    slotTableCount_ = table.size();
    if (table.empty())
    {
        // A storage binding still needs a buffer, so keep one dead entry: the
        // dense kernels then use the cell's own position.
        static const SlotDescGpu kNone{};
        if (!slotTableBuf_ || slotTableBuf_.getSize() < sizeof(kNone))
        {
            dropBuffer(slotTableBuf_);
            slotTableBuf_ = makeBuffer(sizeof(kNone), WGPUBufferUsage_Storage);
        }
        queue_.writeBuffer(slotTableBuf_, 0, &kNone, sizeof(kNone));
        return;
    }
    const uint64_t bytes = table.size() * sizeof(SlotDescGpu);
    if (!slotTableBuf_ || slotTableBuf_.getSize() < bytes)
    {
        dropBuffer(slotTableBuf_);
        slotTableBuf_ = makeBuffer(bytes, WGPUBufferUsage_Storage);
    }
    queue_.writeBuffer(slotTableBuf_, 0, table.data(), bytes);
}

void
SlsChanWgpu::setSystemLevelConfig(uint32_t scenario,
                                  uint32_t enablePropagationDelay,
                                  uint32_t o2iBldg,
                                  uint32_t o2iCar,
                                  float forceLosIndoor,
                                  float forceLosOutdoor)
{
    SystemLevelConfigGPU slc{scenario,
                             enablePropagationDelay,
                             o2iBldg,
                             o2iCar,
                             forceLosIndoor,
                             forceLosOutdoor,
                             {0.0f, 0.0f}};
    // `calLinkParam` lazily allocates this buffer if it doesn't already
    // exist; for an explicit caller override we (re)create it with the
    // provided values so subsequent calLinkParam runs pick them up.
    dropBuffer(sysConfigBuf_);
    sysConfigBuf_ = makeBuffer(sizeof(SystemLevelConfigGPU),
                               WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                               &slc);
}

void
SlsChanWgpu::setCenterFrequencyHz(float centerFreqHz)
{
    centerFreqHzCache_ = centerFreqHz;
    SimConfigGPU sc{centerFreqHz, 0.0f, 0.0f, 0.0f};
    dropBuffer(simConfigBuf_);
    simConfigBuf_ =
        makeBuffer(sizeof(SimConfigGPU), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, &sc);
}

// -- Small-scale topology uploads ---------------------------------------------
void
SlsChanWgpu::uploadCellParamsSS(const std::vector<CellParamSS>& cells)
{
    dropBuffer(ssCellParamsBuf_);
    ssCellParamsBuf_ =
        makeBuffer(cells.size() * sizeof(CellParamSS), WGPUBufferUsage_Storage, cells.data());
    cellsSSCache_ = cells;
}

void
SlsChanWgpu::uploadUtParamsSS(const std::vector<UtParamSS>& uts)
{
    dropBuffer(ssUtParamsBuf_);
    ssUtParamsBuf_ =
        makeBuffer(uts.size() * sizeof(UtParamSS), WGPUBufferUsage_Storage, uts.data());
    utsSSCache_ = uts;
}

// -- Antenna panel configs -----------------------------------------------------
void
SlsChanWgpu::uploadAntPanelConfigs(const std::vector<AntPanelConfigGPU>& configs,
                                   const std::vector<float>& antThetaFlat,
                                   const std::vector<float>& antPhiFlat)
{
    // The theta and phi per-degree tables share ONE GPU buffer
    // ([theta | phi], phi offsets rebased by the theta length): the matrix
    // kernel sits at the device's 10-storage-buffers-per-stage limit, and
    // merging the two tables frees the binding needed for the field
    // precompute buffer. antPhiBuf_ aliases the same buffer so the CIR
    // kernel's separate phi binding keeps working with the rebased offsets.
    std::vector<AntPanelConfigGPU> cfgsRebased(configs);
    for (auto& c : cfgsRebased)
    {
        c.phiOffset += static_cast<uint32_t>(antThetaFlat.size());
    }
    std::vector<float> combined(antThetaFlat);
    combined.insert(combined.end(), antPhiFlat.begin(), antPhiFlat.end());
    dropBuffer(antPanelConfigBuf_);
    antPanelConfigBuf_ = makeBuffer(cfgsRebased.size() * sizeof(AntPanelConfigGPU),
                                    WGPUBufferUsage_Storage,
                                    cfgsRebased.data());
    dropBuffer(antThetaBuf_);
    antThetaBuf_ =
        makeBuffer(combined.size() * sizeof(float), WGPUBufferUsage_Storage, combined.data());
    antPhiBuf_ = antThetaBuf_;
    // validation uses configs[0] = BS panel, configs[1] = UE panel
    ssNBsAnt_ = configs[0].nAnt;
    ssNUeAnt_ = configs[1].nAnt;
    antCfgsCache_ = configs;
}

// -- mapAsync readback core --------------------------------------------------
namespace
{
struct MapCtx
{
    bool done = false;
};
} // namespace

template <typename T>
std::vector<T>
SlsChanWgpu::mapReadBuffer(wgpu::Buffer& staging, uint64_t byteSize)
{
    std::vector<T> result(byteSize / sizeof(T));

    MapCtx ctx;

#ifdef WEBGPU_BACKEND_DAWN
    // Dawn: use WaitAnyOnly + waitAny on the returned future for a true
    // blocking wait. AllowProcessEvents + spin-on-tick races with the
    // submit's onSubmittedWorkDone callback (different future);
    // WaitAnyOnly is the synchronous primitive Dawn provides for this
    // exact pattern.
    ScopedWait _mw(g_gpuWait.mapSec, g_gpuWait.mapN);
    auto fut =
        staging.mapAsync(wgpu::MapMode::Read,
                         0,
                         byteSize,
                         wgpu::CallbackMode::WaitAnyOnly,
                         [&ctx](wgpu::MapAsyncStatus, wgpu::StringView) { ctx.done = true; });
    wgpu::FutureWaitInfo waitInfo{};
    waitInfo.future = fut;
    waitInfo.completed = false;
    instance_.waitAny(1, &waitInfo, UINT64_MAX);
#else
    // wgpu-native v24 takes (mode, offset, size, BufferMapCallbackInfo).
    wgpu::BufferMapCallbackInfo cbInfo = wgpu::Default;
    cbInfo.mode = wgpu::CallbackMode::AllowProcessEvents;
    cbInfo.callback = [](WGPUMapAsyncStatus, WGPUStringView, void* ud1, void*) {
        static_cast<MapCtx*>(ud1)->done = true;
    };
    cbInfo.userdata1 = &ctx;

    staging.mapAsync(wgpu::MapMode::Read, 0, byteSize, cbInfo);
    while (!ctx.done)
    {
        device_.poll(false, nullptr);
    }
#endif

    // Dawn validates that buffers mapped with MapMode::Read are read
    // back via `getConstMappedRange` (writable getMappedRange returns
    // null for read maps). wgpu-native accepts either, but the const
    // variant is the WebGPU-spec way for read-only buffers.
    const void* mapped = staging.getConstMappedRange(0, byteSize);
    if (mapped)
    {
        std::memcpy(result.data(), mapped, byteSize);
    }
    else
    {
        SLS_LOG("[ERROR] mapReadBuffer: getConstMappedRange returned null\n");
    }
    staging.unmap();
    return result;
}

// No-allocation readback. Mirrors mapReadBuffer but memcpys into a
// caller-supplied destination -- used by the chunked mezzanine path to
// avoid the per-chunk std::vector alloc that was scaling the host
// working-set linearly with chunk count.
bool
SlsChanWgpu::mapReadBufferInto(wgpu::Buffer& staging, uint64_t byteSize, void* dst)
{
    SLS_PHASE_SCOPE("WGPU::MapReadBufferInto");
    return mapReadBufferWith(staging, byteSize, [&](const void* mapped) {
        SLS_PHASE_SCOPE("WGPU::MapReadBufferInto::Memcpy");
        std::memcpy(dst, mapped, byteSize);
    });
}

bool
SlsChanWgpu::mapReadBufferWith(wgpu::Buffer& staging,
                               uint64_t byteSize,
                               const std::function<void(const void*)>& use)
{
    MapCtx ctx;

#ifdef WEBGPU_BACKEND_DAWN
    wgpu::MapAsyncStatus mapStatus = wgpu::MapAsyncStatus::Force32;
    wgpu::StringView mapMsg;
    {
        SLS_PHASE_SCOPE("WGPU::MapReadBufferInto::MapAsyncWait");
        auto fut = staging.mapAsync(
            wgpu::MapMode::Read,
            0,
            byteSize,
            wgpu::CallbackMode::WaitAnyOnly,
            [&ctx, &mapStatus, &mapMsg](wgpu::MapAsyncStatus s, wgpu::StringView m) {
                mapStatus = s;
                mapMsg = m;
                ctx.done = true;
            });
        wgpu::FutureWaitInfo waitInfo{};
        waitInfo.future = fut;
        waitInfo.completed = false;
        auto waitStatus = instance_.waitAny(1, &waitInfo, UINT64_MAX);
        if (waitStatus != wgpu::WaitStatus::Success)
        {
            std::fprintf(stderr,
                         "[ERROR] mapReadBufferInto: waitAny returned %d (not Success)\n",
                         (int)waitStatus);
            std::fflush(stderr);
        }
        if (mapStatus != wgpu::MapAsyncStatus::Success)
        {
            std::fprintf(stderr,
                         "[ERROR] mapReadBufferInto: mapAsync status=%d msg='%.*s'\n",
                         (int)mapStatus,
                         (int)mapMsg.length,
                         mapMsg.data ? mapMsg.data : "");
            std::fflush(stderr);
        }
    } // end MapAsyncWait scope
#else
    wgpu::BufferMapCallbackInfo cbInfo = wgpu::Default;
    cbInfo.mode = wgpu::CallbackMode::AllowProcessEvents;
    cbInfo.callback = [](WGPUMapAsyncStatus, WGPUStringView, void* ud1, void*) {
        static_cast<MapCtx*>(ud1)->done = true;
    };
    cbInfo.userdata1 = &ctx;
    staging.mapAsync(wgpu::MapMode::Read, 0, byteSize, cbInfo);
    while (!ctx.done)
    {
        device_.poll(false, nullptr);
    }
    wgpu::MapAsyncStatus mapStatus = wgpu::MapAsyncStatus::Success;
#endif
    const void* mapped = staging.getConstMappedRange(0, byteSize);
    bool ok = false;
    if (mapped)
    {
        use(mapped);
        ok = true;
    }
    else
    {
        std::fprintf(stderr,
                     "[ERROR] mapReadBufferInto: getConstMappedRange returned null, mapStatus=%d, "
                     "byteSize=%llu, stagingSize=%llu\n",
                     (int)mapStatus,
                     (unsigned long long)byteSize,
                     (unsigned long long)staging.getSize());
        std::fflush(stderr);
    }
    staging.unmap();
    return ok;
}

// -- readLinkParams ------------------------------------------------------------
std::vector<LinkParams>
SlsChanWgpu::readLinkParams(uint32_t nSite, uint32_t nUT)
{
    uint64_t sz = uint64_t(nSite) * nUT * sizeof(LinkParams);
    return mapReadBuffer<LinkParams>(stagingBuf_, sz);
}

// -- generateCRN ---------------------------------------------------------------
void
SlsChanWgpu::generateCRN(float maxX,
                         float minX,
                         float maxY,
                         float minY,
                         const float corrLos[8],
                         const float corrNlos[7],
                         const float corrO2i[7])
{
    // Logical random-field sites (the index the link kernel looks up) and the
    // fields actually drawn: co-located cells may share one field.
    const uint32_t nCrn = crnSites();
    const uint32_t nField = crnFields();
    SLS_LOG("[DEBUG] generateCRN: nSite=%u, maxX=%.1f, minX=%.1f, maxY=%.1f, minY=%.1f\n",
            nCrn,
            maxX,
            minX,
            maxY,
            minY);
    fflush(stderr);

    // Short-circuit when the cached CRN field still covers the current
    // bounds and the deployment-level inputs (site count, correlation
    // distances, step) are unchanged. CRN buffers stay resident on the
    // GPU between calls.
    uint64_t corrKey = 0;
    {
        const auto qf = [](float x) { return static_cast<int32_t>(std::round(x * 10.0f)); };
        corrKey = 1469598103934665603ull;
        auto mix = [&](uint64_t v) {
            corrKey ^= v;
            corrKey *= 1099511628211ull;
        };
        mix(static_cast<uint32_t>(qf(crnStep_)));
        for (int i = 0; i < 8; ++i)
        {
            mix(static_cast<uint32_t>(qf(corrLos[i])));
        }
        for (int i = 0; i < 7; ++i)
        {
            mix(static_cast<uint32_t>(qf(corrNlos[i])));
        }
        for (int i = 0; i < 7; ++i)
        {
            mix(static_cast<uint32_t>(qf(corrO2i[i])));
        }
        mix(crnFieldOf_.size());
        for (const uint32_t f : crnFieldOf_)
        {
            mix(f);
        }
    }
    // Bounds cache. A change smaller than half a grid step doesn't shift the
    // bilinear-interpolated pixel address, so the existing CRN is still valid.
    // The previous "exact match" guard missed every tick in mobile deployments
    // (UEs move a few cm per 100 ms slot) and wasted ~0.34 GB/tick on Dawn
    // internal state for the 418 GPU dispatches. Using step_m/2 as tolerance
    // (typically 5 m) is safe: the grid origin drifts by < 0.5 pixels relative
    // to the lookup kernel, which is below the bilinear-interpolation resolution.
    // If the bounds grow beyond the tolerance the CRN is re-generated so the
    // grid always covers the whole deployment.
    // The old 500 m padding bug: padded bounds at generation but unpadded at
    // lookup -> 50-pixel index error -> K-factor drawn from wrong cells. The
    // tolerance here is intentionally < step_m (max 5 m) so the index error
    // is < 0.5 pixels.
    {
        const float crnTol = crnStep_ * 0.5f;
        // A field is a realization: drawing it again redraws the large-scale
        // parameters of every link. Keep it while it covers the deployment
        // (the lookup uses the bounds it was drawn for, see calLinkParam).
        if (crnCacheValid_ && nCrn == crnCacheNSite_ && corrKey == crnCacheCorrKey_ &&
            maxX <= crnCacheMaxX_ + crnTol && minX >= crnCacheMinX_ - crnTol &&
            maxY <= crnCacheMaxY_ + crnTol && minY >= crnCacheMinY_ - crnTol)
        {
            SLS_LOG("[DEBUG] generateCRN: cache hit (sub-step motion); skipping GPU dispatch\n");
            return;
        }
    }

    // Draw over a slack around the deployment, so that terminals moving out
    // of it do not force a new realization at every refresh.
    maxX += kCrnSlackMeters;
    minX -= kCrnSlackMeters;
    maxY += kCrnSlackMeters;
    minY -= kCrnSlackMeters;
    crnCacheMaxX_ = maxX;
    crnCacheMinX_ = minX;
    crnCacheMaxY_ = maxY;
    crnCacheMinY_ = minY;
    crnCacheNSite_ = nCrn;
    crnCacheCorrKey_ = corrKey;
    crnCacheValid_ = true;
    slsMemProbe("start-of-full-regen");

    // Calculate grid dimensions matching WGSL shader: round(bound + 1 + 2*D) where D=3*corrDist
    float maxCorrDist = 0.0f;
    for (int i = 0; i < 8; i++)
    {
        maxCorrDist = std::max(maxCorrDist, corrLos[i]);
    }
    for (int i = 0; i < 7; i++)
    {
        maxCorrDist = std::max(maxCorrDist, corrNlos[i]);
    }
    for (int i = 0; i < 7; i++)
    {
        maxCorrDist = std::max(maxCorrDist, corrO2i[i]);
    }

    // Auto-coarsen the CRN step so the CRN buffers stay under the
    // safety cap. Big NR-cali deployments (~8 km square x 57 sites)
    // would otherwise hit ~1.3 GB at step=10 and abort. The grid is a
    // metres -> pixels rasterisation, so the actual LSP read at a
    // given (x,y) lands in the same pixel up to a sub-step quantisation
    // error -- coarsening the step trades small bilinear-interp
    // accuracy for fitting in the cap.
    constexpr uint64_t CRN_BUFFER_SAFETY_CAP = 1ULL << 30; // 1 GB
    uint64_t effectiveCapEarly = CRN_BUFFER_SAFETY_CAP;
    if (m_maxGpuBuffer_ != 0)
    {
        effectiveCapEarly = std::min(effectiveCapEarly, m_maxGpuBuffer_);
    }
    float step_m = std::max(crnStep_, 1.0f);
    // Worst-case CRN buffer = nSite * 8 (LOS) * gridSz * sizeof(float).
    // gridSz = nX * nY scales like ~1/step^2 (the +2*D px pad also
    // shrinks because D is corrDist/step). Solve for the minimum step
    // such that nSite * 8 * nX * nY * 4 <= cap, with a ~5% margin for
    // the D-pad term. Round UP to the nearest 5 m so the grid step
    // remains predictable and the kernel doesn't flicker step-to-step.
    {
        const float xSpan = std::max(maxX - minX, 1.0f);
        const float ySpan = std::max(maxY - minY, 1.0f);
        // Total CRN payload is LOS(8) + NLOS(7) + O2I(7) = 22 floats/pixel/site.
        // The downstream "combined upload" guard rejects this whole thing if
        // it's bigger than the cap, so size for the combined total here.
        const double bufScalar = double(nField) * 22.0 * 4.0;
        const double maxPixels = double(effectiveCapEarly) / bufScalar * 0.95;
        for (int iter = 0; iter < 10; ++iter)
        {
            const float D_px = 3.0f * (maxCorrDist / step_m);
            const double pxX = double(xSpan) / step_m + 1.0 + 2.0 * D_px;
            const double pxY = double(ySpan) / step_m + 1.0 + 2.0 * D_px;
            if (pxX * pxY <= maxPixels)
            {
                break;
            }
            // Scale step by the required pixel reduction. nX*nY scales
            // ~ 1/step^2 so step *= sqrt(pxX*pxY/maxPixels).
            const float scale = static_cast<float>(std::sqrt(pxX * pxY / maxPixels));
            step_m = std::ceil(step_m * scale / 5.0f) * 5.0f;
        }
        if (step_m != crnStep_)
        {
            SLS_LOG("[INFO] generateCRN: auto-coarsened step from %.1f to %.1f m to fit CRN cap\n",
                    (double)crnStep_,
                    (double)step_m);
            crnStep_ = step_m;
        }
    }

    SLS_LOG("[DEBUG] generateCRN: maxCorrDist=%.1f step=%.1f\n", maxCorrDist, crnStep_);
    // Each field is white noise through a separable exponential filter of
    // 2*iD+1 taps per axis (convolve_crn_kernel), so neighbouring pixels
    // correlate by sum(h_k h_k+1) / sum(h_k^2) along either axis.
    auto neighbourRho = [this](float corrDist) {
        const float corrPx = corrDist / std::max(crnStep_, 1.0f);
        if (corrDist == 0.0f)
        {
            return 0.0f;
        }
        const int iD = static_cast<int>(3.0f * corrPx);
        double num = 0.0;
        double den = 0.0;
        for (int k = -iD; k <= iD; ++k)
        {
            const double h = std::exp(-std::abs(k) / double(corrPx));
            den += h * h;
            if (k < iD)
            {
                num += h * std::exp(-std::abs(k + 1) / double(corrPx));
            }
        }
        return static_cast<float>(num / den);
    };
    for (uint32_t i = 0; i < 8; ++i)
    {
        crnRho_[i] = neighbourRho(corrLos[i]);
    }
    for (uint32_t i = 0; i < 7; ++i)
    {
        crnRho_[8 + i] = neighbourRho(corrNlos[i]);
        crnRho_[15 + i] = neighbourRho(corrO2i[i]);
    }
    // All grid sizing is in PIXELS. corrDist (metres) maps to corrDist/step
    // pixels of correlation; D = 3*corr_px is the per-side filter pad; the
    // total grid is round(bound/step + 1 + 2*D) pixels per axis.
    const float D_px = 3.0f * (maxCorrDist / step_m);
    const int32_t nX = static_cast<int32_t>((maxX - minX) / step_m + 1.0f + 2.0f * D_px + 0.5f);
    const int32_t nY = static_cast<int32_t>((maxY - minY) / step_m + 1.0f + 2.0f * D_px + 0.5f);
    SLS_LOG("[DEBUG] generateCRN: nX=%d, nY=%d, gridSz=%llu\n",
            nX,
            nY,
            (unsigned long long)uint64_t(nX) * nY);

    nX_ = nX;
    nY_ = nY;

    const uint64_t gridSz = uint64_t(nX) * nY;
    const uint64_t losBufSz = uint64_t(nField) * 8 * gridSz * sizeof(float);
    const uint64_t nlosBufSz = uint64_t(nField) * 7 * gridSz * sizeof(float);
    const uint64_t o2iBufSz = uint64_t(nField) * 7 * gridSz * sizeof(float);
    SLS_LOG("[DEBUG] generateCRN: losBufSz=%llu, nlosBufSz=%llu, o2iBufSz=%llu\n",
            (unsigned long long)losBufSz,
            (unsigned long long)nlosBufSz,
            (unsigned long long)o2iBufSz);

    // Hard safety guard. On D3D12 we have observed that requesting a CRN buffer
    // anywhere near the device's maxStorageBufferBindingSize triggers a BSOD
    // (VIDEO_SCHEDULER_INTERNAL_ERROR / 0x119) -- likely a dxgkrnl TDR cascading
    // on the multi-GB allocation + chunked dispatch. Refuse to allocate any CRN
    // buffer larger than 1 GB. The buffer scales linearly with deployment area
    // squared and site count; if you blow this budget, shrink the deployment
    // (and/or coarsen the CRN grid step via the third arg to generateCRN).
    const uint64_t maxCrn = std::max({losBufSz, nlosBufSz, o2iBufSz});
    uint64_t effectiveCap = CRN_BUFFER_SAFETY_CAP;
    if (m_maxGpuBuffer_ != 0)
    {
        effectiveCap = std::min(effectiveCap, m_maxGpuBuffer_);
    }
    if (maxCrn > effectiveCap)
    {
        SLS_LOG("[FATAL] CRN buffer size %.2f GB exceeds safety cap %.2f GB "
                "(device limit %.2f GB).\n"
                "        nSite=%u, gridSz=%llu (nX=%d nY=%d).\n"
                "        Reduce deployment radius / site count or coarsen the "
                "CRN grid step.\n",
                (double)maxCrn / (1024.0 * 1024.0 * 1024.0),
                (double)effectiveCap / (1024.0 * 1024.0 * 1024.0),
                (double)m_maxGpuBuffer_ / (1024.0 * 1024.0 * 1024.0),
                nCrn,
                (unsigned long long)gridSz,
                nX,
                nY);
        std::fflush(stderr);
        std::abort();
    }

    auto tempBufBytes = [&, step_m](float cd) -> uint64_t {
        // Must match what fill_crn_kernel writes: padded_nx x padded_ny
        // floats, where padded = final + (L-1) and L = 2*floor(3*cd/step)+1.
        // The convolve kernel ALSO reads at padded stride. Sizing this for
        // the *final* grid (which is what the previous version did) left
        // the filter-padding tail spilling into adjacent allocations.
        const float Dpx = 3.0f * (cd / step_m);
        const uint64_t iDpx = static_cast<uint64_t>(Dpx);
        const uint64_t L = (cd > 0.0f) ? (2 * iDpx + 1) : 1ULL;
        const uint64_t pad = (L > 0) ? (L - 1) : 0;
        const uint64_t finalX =
            static_cast<uint64_t>((maxX - minX) / step_m + 1.0f + 2.0f * Dpx + 0.5f);
        const uint64_t finalY =
            static_cast<uint64_t>((maxY - minY) / step_m + 1.0f + 2.0f * Dpx + 0.5f);
        return (finalX + pad) * (finalY + pad) * sizeof(float);
    };

    float maxCorr = 0.0f;
    for (int i = 0; i < 8; i++)
    {
        maxCorr = std::max(maxCorr, corrLos[i]);
    }
    for (int i = 0; i < 7; i++)
    {
        maxCorr = std::max(maxCorr, corrNlos[i]);
    }
    for (int i = 0; i < 7; i++)
    {
        maxCorr = std::max(maxCorr, corrO2i[i]);
    }
    SLS_LOG("[DEBUG] generateCRN: maxCorr=%.1f, tempBufBytes=%llu\n",
            maxCorr,
            (unsigned long long)tempBufBytes(maxCorr));

    wgpu::Buffer tempBuf =
        makeBuffer(tempBufBytes(maxCorr), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    SLS_LOG("[DEBUG] generateCRN: tempBuf created\n");

    // Check if GPU can handle the CRN output buffers
    // CRN buffers are nSite * channels * gridSz * sizeof(float) each
    // With nSite=19, gridSz=20259001: LOS=11.5GB, NLOS/O2I=10GB
    // Use the adapter's actual maxStorageBufferBindingSize (set in createDevice)
    SLS_LOG("[DEBUG] generateCRN: GPU max buffer size = %llu bytes (%.1f GB)\n",
            (unsigned long long)m_maxGpuBuffer_,
            (double)m_maxGpuBuffer_ / (1024.0 * 1024.0 * 1024.0));

    // NOTE: This wgpu-native version does NOT support the max-buffer-size feature
    // (WGPUFeatureName_MaxBufferSize is not in the enum). Large buffers (>256MB) will
    // always fail validation. We rely entirely on CPU-side buffers + staging for output.

    const uint32_t nCrnRng = 128u * 256u;
    std::vector<RngState> crnSeeds(nCrnRng);
    for (uint32_t i = 0; i < nCrnRng; i++)
    {
        // Cell index mixed with the run seed (setSeed) so the spatially
        // consistent LSP field differs per RngRun; seed 0 = historical field.
        const uint32_t s = i ^ (seed_ * 2246822519u);
        crnSeeds[i] = {s * 1234567891u + 1,
                       s * 2345678901u + 1,
                       s * 3456789011u + 1,
                       (uint32_t)(s * 4567890121u + 1)};
    }

    wgpu::Buffer crnRngBuf =
        makeBuffer(uint64_t(nCrnRng) * sizeof(RngState), WGPUBufferUsage_Storage, crnSeeds.data());
    wgpu::Buffer gridBuf =
        makeBuffer(gridSz * sizeof(float),
                   WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    slsMemProbe("crn-after-local-bufs"); // after tempBuf/crnRngBuf/gridBuf created

    auto dispatchGrid = [&](wgpu::Buffer& outputBuf,
                            float corrDist,
                            uint32_t gridIndex,
                            uint32_t rowOffset = 0,
                            uint32_t chunkY = 0,
                            uint64_t baseDstOffset = 0) {
        // Match WGSL: grid in pixels = round(bound/step + 1 + 2*D)
        // where D = 3 * (corrDist / step).
        const float Dpx = 3.0f * (corrDist / step_m);
        const uint64_t pnx =
            static_cast<uint64_t>((maxX - minX) / step_m + 1.0f + 2.0f * Dpx + 0.5f);
        const uint64_t pny =
            static_cast<uint64_t>((maxY - minY) / step_m + 1.0f + 2.0f * Dpx + 0.5f);
        const uint64_t curTempBytes = pnx * pny * sizeof(float);
        // Use chunkY for the output grid size if chunking; otherwise use full gridSz
        const uint64_t gridBytes = (chunkY > 0) ? static_cast<uint64_t>(chunkY) * nX * sizeof(float)
                                                : gridSz * sizeof(float);
        // destOffset = channel offset (full grid) + Y offset from rowOffset
        const uint64_t fullGridBytes = static_cast<uint64_t>(nX) * nY * sizeof(float);
        // When chunking, write to staging buffer at rowOffset position; otherwise write to output
        // buffer
        const uint64_t destOffset =
            baseDstOffset + ((chunkY > 0) ? uint64_t(rowOffset) * nX * sizeof(float)
                                          : uint64_t(gridIndex) * fullGridBytes +
                                                uint64_t(rowOffset) * nX * sizeof(float));
        const uint64_t rngBytes = uint64_t(nCrnRng) * sizeof(RngState);

        // Clamp to tempBuf size to avoid OOB
        const uint64_t maxTempBytes = tempBufBytes(maxCorr);
        const uint64_t actualTempBytes = std::min(curTempBytes, maxTempBytes);

        // Bind group sizes must match actual buffer sizes, not curTempBytes
        // (curTempBytes may be smaller than nX*nY when corrDist < maxCorrDist)
        const uint64_t tempBufActualSize = maxTempBytes;
        const uint64_t gridBufActualSize = gridSz * sizeof(float);

        struct CRNGenUniforms
        {
            float maxX, minX, maxY, minY;
            float corrDist;
            uint32_t maxRngStates, outputGridOffset, _pad;
            uint32_t nX, nY;
            float step;
            uint32_t _pad2;
            float boundX, boundY;
            uint32_t rowOffset;
            uint32_t chunkY;
        };
        const float boundX_val = maxX - minX;
        const float boundY_val = maxY - minY;
        CRNGenUniforms genUni{maxX,
                              minX,
                              maxY,
                              minY,
                              corrDist,
                              nCrnRng,
                              0u,
                              0u,
                              (uint32_t)nX,
                              (uint32_t)nY,
                              step_m,
                              0u,
                              boundX_val,
                              boundY_val,
                              rowOffset,
                              chunkY};
        wgpu::Buffer genUniBuf =
            makeBuffer(sizeof(genUni), WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage, &genUni);

        struct NormUniforms
        {
            uint32_t totalElements, gridOffset, _p0, _p1;
        };
        NormUniforms normUni{(uint32_t)gridSz, 0u, 0u, 0u};
        wgpu::Buffer normUniBuf = makeBuffer(sizeof(normUni),
                                             WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage,
                                             &normUni);

        // -- Fill bind group --
        SLS_LOG("[DEBUG] dispatchGrid: corrDist=%.1f, curTempBytes=%llu, actualTempBytes=%llu, "
                "pnx=%llu, pny=%llu\n",
                corrDist,
                (unsigned long long)curTempBytes,
                (unsigned long long)actualTempBytes,
                (unsigned long long)pnx,
                (unsigned long long)pny);
        SLS_LOG("[DEBUG] dispatchGrid: genUniBuf=%p, tempBuf=%p, crnRngBuf=%p\n",
                (void*)genUniBuf,
                (void*)tempBuf,
                (void*)crnRngBuf);
        SLS_LOG("[DEBUG] dispatchGrid: genUni values: maxX=%.1f minX=%.1f maxY=%.1f minY=%.1f "
                "corrDist=%.1f maxRngStates=%u nX=%u nY=%u step=%.1f boundX=%.1f boundY=%.1f\n",
                genUni.maxX,
                genUni.minX,
                genUni.maxY,
                genUni.minY,
                genUni.corrDist,
                genUni.maxRngStates,
                genUni.nX,
                genUni.nY,
                genUni.step,
                genUni.boundX,
                genUni.boundY);
        auto fillLayout = crnFillPipeline_.getBindGroupLayout(0);
        ScopedRelease<wgpu::BindGroupLayout> fillLayoutRelease(fillLayout);
        std::vector<wgpu::BindGroupEntry> fillEntries(3, wgpu::Default);
        fillEntries[0].binding = 0;
        fillEntries[0].buffer = genUniBuf;
        fillEntries[0].size = sizeof(genUni);
        fillEntries[1].binding = 1;
        fillEntries[1].buffer = tempBuf;
        fillEntries[1].size = tempBufActualSize;
        fillEntries[2].binding = 2;
        fillEntries[2].buffer = crnRngBuf;
        fillEntries[2].size = rngBytes;
        wgpu::BindGroupDescriptor fillBgDesc = wgpu::Default;
        fillBgDesc.layout = fillLayout;
        fillBgDesc.entryCount = 3;
        fillBgDesc.entries = fillEntries.data();
        SLS_LOG("[DEBUG] dispatchGrid: creating fill bind group...\n");
        wgpu::BindGroup fillBg = device_.createBindGroup(fillBgDesc);
        ScopedRelease<wgpu::BindGroup> fillBgRelease(fillBg);
        SLS_LOG("[DEBUG] dispatchGrid: fill bind group created, fillBg=%p\n", (void*)fillBg);

        // -- Conv bind group --
        auto convLayout = crnConvPipeline_.getBindGroupLayout(0);
        ScopedRelease<wgpu::BindGroupLayout> convLayoutRelease(convLayout);
        std::vector<wgpu::BindGroupEntry> convEntries(3, wgpu::Default);
        convEntries[0].binding = 0;
        convEntries[0].buffer = genUniBuf;
        convEntries[0].size = sizeof(genUni);
        convEntries[1].binding = 1;
        convEntries[1].buffer = tempBuf;
        convEntries[1].size = tempBufActualSize;
        convEntries[2].binding = 3;
        convEntries[2].buffer = gridBuf;
        convEntries[2].size = gridBufActualSize;
        wgpu::BindGroupDescriptor convBgDesc = wgpu::Default;
        convBgDesc.layout = convLayout;
        convBgDesc.entryCount = 3;
        convBgDesc.entries = convEntries.data();
        wgpu::BindGroup convBg = device_.createBindGroup(convBgDesc);
        ScopedRelease<wgpu::BindGroup> convBgRelease(convBg);

        // -- Norm bind group --
        auto normLayout = crnNormPipeline_.getBindGroupLayout(0);
        ScopedRelease<wgpu::BindGroupLayout> normLayoutRelease(normLayout);
        std::vector<wgpu::BindGroupEntry> normEntries(2, wgpu::Default);
        normEntries[0].binding = 4;
        normEntries[0].buffer = normUniBuf;
        normEntries[0].size = sizeof(normUni);
        normEntries[1].binding = 5;
        normEntries[1].buffer = gridBuf;
        normEntries[1].size = gridBufActualSize;
        wgpu::BindGroupDescriptor normBgDesc = wgpu::Default;
        normBgDesc.layout = normLayout;
        normBgDesc.entryCount = 2;
        normBgDesc.entries = normEntries.data();
        wgpu::BindGroup normBg = device_.createBindGroup(normBgDesc);
        ScopedRelease<wgpu::BindGroup> normBgRelease(normBg);

        // Pass 1: fill
        {
            // Calculate dispatch workgroups using 1D grid to stay under WebGPU 65535 limit
            // chunk_total = padded_nx * chunk_ny (elements to process in this chunk)
            const uint64_t chunk_total = (chunkY > 0) ? (pnx * chunkY) : (pnx * pny);
            const uint32_t workgroups = static_cast<uint32_t>((chunk_total + 255u) / 256u);
            SLS_LOG("[DEBUG] dispatchGrid: dispatching %u workgroups for %llu elements\\n",
                    workgroups,
                    (unsigned long long)chunk_total);
            wgpu::CommandEncoder enc1 = device_.createCommandEncoder(wgpu::Default);
            ScopedRelease<wgpu::CommandEncoder> enc1Release(enc1);
            auto pass = enc1.beginComputePass(wgpu::Default);
            ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
            pass.setPipeline(crnFillPipeline_);
            pass.setBindGroup(0u, fillBg, (size_t)0, nullptr);
            pass.dispatchWorkgroups(workgroups, 1u, 1u);
            pass.end();
            SubmitAndRelease(queue_, enc1.finish(wgpu::Default));
            // No waitIdle here: WebGPU queue ordering ensures enc2 sees enc1's writes.
        }

        // Pass 2: convolve + normalize + copy
        {
            wgpu::CommandEncoder enc2 = device_.createCommandEncoder(wgpu::Default);
            ScopedRelease<wgpu::CommandEncoder> enc2Release(enc2);
            {
                // Convolve dispatch: use 1D grid to stay under WebGPU 65535 limit
                const uint64_t chunk_total = (chunkY > 0) ? (pnx * chunkY) : (pnx * pny);
                const uint32_t convWorkgroups = static_cast<uint32_t>((chunk_total + 255u) / 256u);
                SLS_LOG(
                    "[DEBUG] dispatchGrid: convolve dispatching %u workgroups for %llu elements\\n",
                    convWorkgroups,
                    (unsigned long long)chunk_total);
                auto pass1 = enc2.beginComputePass(wgpu::Default);
                ScopedRelease<wgpu::ComputePassEncoder> pass1Release(pass1);
                pass1.setPipeline(crnConvPipeline_);
                pass1.setBindGroup(0u, convBg, (size_t)0, nullptr);
                pass1.dispatchWorkgroups(convWorkgroups, 1u, 1u);
                pass1.end();
            }
            {
                auto pass2 = enc2.beginComputePass(wgpu::Default);
                ScopedRelease<wgpu::ComputePassEncoder> pass2Release(pass2);
                pass2.setPipeline(crnNormPipeline_);
                pass2.setBindGroup(0u, normBg, (size_t)0, nullptr);
                pass2.dispatchWorkgroups(1u, 1u, 1u);
                pass2.end();
            }
            enc2.copyBufferToBuffer(gridBuf, 0, outputBuf, destOffset, gridBytes);
            SubmitAndRelease(queue_, enc2.finish(wgpu::Default));
            // No waitIdle: caller is responsible for flushing after all dispatches.
        }
    };

    // -- Chunk the grid along Y axis to stay under WebGPU 65535 workgroup limit --
    const uint64_t wgLimitChunkY = 16776961u / static_cast<uint64_t>(nX);
    const uint64_t clampedMaxChunkY = std::max(static_cast<uint64_t>(1u), wgLimitChunkY);
    const uint64_t nChunksY = (static_cast<uint64_t>(nY) + clampedMaxChunkY - 1) / clampedMaxChunkY;
    SLS_LOG("[DEBUG] CRN chunking: nX=%d nY=%d clampedMaxChunkY=%llu nChunksY=%llu\n",
            nX,
            nY,
            (unsigned long long)clampedMaxChunkY,
            (unsigned long long)nChunksY);

    // Build the combined CRN buffer layout: [LOS | NLOS | O2I].
    // crnDataBuf_ is created with CopyDst so GPU dispatches write directly into
    // it -- no CPU readback round-trip required.
    const uint64_t combinedBytes = losBufSz + nlosBufSz + o2iBufSz;
    {
        const uint64_t cap =
            (m_maxGpuBuffer_ == 0) ? (1ULL << 30) : std::min<uint64_t>(1ULL << 30, m_maxGpuBuffer_);
        if (combinedBytes > cap)
        {
            SLS_LOG("[FATAL] CRN combined %.2f GB > safety cap %.2f GB\n",
                    (double)combinedBytes / 1e9,
                    (double)cap / 1e9);
            std::fflush(stderr);
            std::abort();
        }
    }

    // Reuse crnDataBuf_ when the buffer is already large enough. The grid
    // dimensions change slightly each regen (bounding box shifts ~1 cell as UEs
    // move), so combinedBytes oscillates by ~441 KB per regen. Releasing and
    // reallocating 123 MB each time causes D3D12 heap growth because freed
    // committed pages are not immediately returned. Only allocate a larger
    // buffer when truly needed; the dispatch writes are bounded by the current
    // nX/nY regardless of the buffer's over-allocation.
    const bool needRebuild = !crnDataBuf_ || (crnDataBuf_.getSize() < combinedBytes);
    const bool gridChanged = (nX != crnLastNX_) || (nY != crnLastNY_);
    slsMemProbe("crn-pre-rebuild");
    if (needRebuild)
    {
        dropBuffer(crnDataBuf_);
        dropBuffer(crnOffsetsBuf_);
        // Dawn assigns the zombie to mPendingCommandSerial (the NEXT unsubmitted serial),
        // not the last submitted one. device_.tick() inside waitIdle() only frees zombies
        // whose serial has been submitted AND completed by the GPU. Without a submit,
        // the old buffer's serial is never signaled, so it leaks ~151 MB per regen.
        // Submitting a no-op command here forces Dawn to assign the zombie to serial S
        // (this submit), which the GPU completes, allowing tick() to free it.
        {
            wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
            ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
            SubmitAndRelease(queue_, enc.finish(wgpu::Default));
        }
        waitIdle();
        slsMemProbe("crn-after-release");
        // Allocate with 25% headroom so subsequent small grid growths (~0.5 MB per regen
        // as UEs spread) don't trigger another needRebuild and this no-op/waitIdle dance.
        const uint64_t allocBytes = combinedBytes + combinedBytes / 4;
        dropBuffer(crnDataBuf_);
        crnDataBuf_ =
            makeBuffer(allocBytes,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
        slsMemProbe("crn-after-crnDataBuf-alloc");
    }
    crnLastNX_ = nX;
    crnLastNY_ = nY;

    // LOS: nField * 8 channels
    for (uint32_t s = 0; s < nField; s++)
    {
        for (uint32_t ch = 0; ch < 8; ch++)
        {
            const uint64_t sectionBase = (uint64_t(s) * 8 + ch) * nX * nY * sizeof(float);
            for (uint32_t c = 0; c < nChunksY; c++)
            {
                const uint32_t yOff = static_cast<uint32_t>(c * clampedMaxChunkY);
                const uint32_t yRows = static_cast<uint32_t>(
                    std::min(clampedMaxChunkY, static_cast<uint64_t>(nY) - c * clampedMaxChunkY));
                dispatchGrid(crnDataBuf_, corrLos[ch], 0u, yOff, yRows, sectionBase);
            }
        }
    }

    // NLOS: nField * 7 channels
    for (uint32_t s = 0; s < nField; s++)
    {
        for (uint32_t ch = 0; ch < 7; ch++)
        {
            const uint64_t sectionBase =
                losBufSz + (uint64_t(s) * 7 + ch) * nX * nY * sizeof(float);
            for (uint32_t c = 0; c < nChunksY; c++)
            {
                const uint32_t yOff = static_cast<uint32_t>(c * clampedMaxChunkY);
                const uint32_t yRows = static_cast<uint32_t>(
                    std::min(clampedMaxChunkY, static_cast<uint64_t>(nY) - c * clampedMaxChunkY));
                dispatchGrid(crnDataBuf_, corrNlos[ch], 0u, yOff, yRows, sectionBase);
            }
        }
    }

    // O2I: nField * 7 channels
    for (uint32_t s = 0; s < nField; s++)
    {
        for (uint32_t ch = 0; ch < 7; ch++)
        {
            const uint64_t sectionBase =
                losBufSz + nlosBufSz + (uint64_t(s) * 7 + ch) * nX * nY * sizeof(float);
            for (uint32_t c = 0; c < nChunksY; c++)
            {
                const uint32_t yOff = static_cast<uint32_t>(c * clampedMaxChunkY);
                const uint32_t yRows = static_cast<uint32_t>(
                    std::min(clampedMaxChunkY, static_cast<uint64_t>(nY) - c * clampedMaxChunkY));
                dispatchGrid(crnDataBuf_, corrO2i[ch], 0u, yOff, yRows, sectionBase);
            }
        }
    }

    slsMemProbe("crn-after-dispatch-loops");
    // All dispatches submitted; one sync point flushes the whole pipeline.
    waitIdle();
    slsMemProbe("crn-after-waitIdle");

    // (Re)build crnOffsetsBuf_ at every new draw: besides the grid dimensions
    // it carries the field of each site, which may have changed.
    {
        const uint32_t gs = uint32_t(nX) * uint32_t(nY);
        const uint32_t losElems = nField * 8u * gs;
        const uint32_t nlosElems = nField * 7u * gs;
        const uint32_t losOffsetCount = nCrn * 8u;
        const uint32_t nlosOffsetCount = nCrn * 7u;
        const uint32_t o2iOffsetCount = nCrn * 7u;
        const uint32_t totalOffsets = losOffsetCount + nlosOffsetCount + o2iOffsetCount;
        std::vector<uint32_t> combinedOffsets(totalOffsets);
        // Each logical site points at the channels of its field.
        auto fieldOf = [this](uint32_t site) {
            return crnFieldOf_.empty() ? site : crnFieldOf_[site];
        };
        for (uint32_t i = 0; i < losOffsetCount; ++i)
        {
            combinedOffsets[i] = (fieldOf(i / 8u) * 8u + i % 8u) * gs;
        }
        for (uint32_t i = 0; i < nlosOffsetCount; ++i)
        {
            combinedOffsets[losOffsetCount + i] = losElems + (fieldOf(i / 7u) * 7u + i % 7u) * gs;
        }
        for (uint32_t i = 0; i < o2iOffsetCount; ++i)
        {
            combinedOffsets[losOffsetCount + nlosOffsetCount + i] =
                losElems + nlosElems + (fieldOf(i / 7u) * 7u + i % 7u) * gs;
        }
        dropBuffer(crnOffsetsBuf_);
        crnOffsetsBuf_ = makeBuffer(totalOffsets * sizeof(uint32_t),
                                    WGPUBufferUsage_Storage,
                                    combinedOffsets.data());
    }
}

// -- calLinkParam --------------------------------------------------------------
void
SlsChanWgpu::calLinkParam(uint32_t nSite,
                          uint32_t nUT,
                          uint32_t nSectorPerSite,
                          float maxX,
                          float minX,
                          float maxY,
                          float minY,
                          bool updatePL,
                          bool updateAllLSPs,
                          bool updateLos,
                          bool updateOptionalPL,
                          int32_t nX,
                          int32_t nY)
{
    assert(!isDead());

    nSite_ = nSite;
    const uint32_t nSlots = slotCount(nSite, nUT);

    // The kernel takes the random-field sections from nSite; a sparse table
    // runs as one row of nSlots slots and names each slot's site itself.
    // The random fields are looked up over the bounds they were drawn for.
    if (crnCacheValid_)
    {
        maxX = crnCacheMaxX_;
        minX = crnCacheMinX_;
        maxY = crnCacheMaxY_;
        minY = crnCacheMinY_;
    }
    LinkParamUniforms uniData{maxX,
                              minX,
                              maxY,
                              minY,
                              crnSites(),
                              sparseSlots_ ? nSlots : nUT,
                              nSectorPerSite,
                              (uint32_t)updatePL,
                              (uint32_t)updateAllLSPs,
                              (uint32_t)updateLos,
                              (uint32_t)updateOptionalPL,
                              nX,
                              nY,
                              independentLsp_ ? 1u : 0u,
                              sparseSlots_ ? 1u : 0u,
                              0u,
                              {}};
    std::copy(crnRho_.begin(), crnRho_.end(), uniData.crnRho);
    wgpu::Buffer uniBuf = makeBuffer(sizeof(uniData), WGPUBufferUsage_Uniform, &uniData);

    // Cell buffer is one entry per (site, sector); WGSL kernel indexes it as
    // cell_params[site_idx * nSectorPerSite + sector]. Sizing the binding by
    // nSite alone clips the buffer to the first nSite/nSectorPerSite-th of
    // the data and the kernel reads zeros for higher site indices.
    const uint64_t cellParamsSz = uint64_t(nSite) * uint64_t(nSectorPerSite) * sizeof(CellParam);
    const uint64_t utParamsSz = nUT * sizeof(UtParam);
    const uint64_t linkParamsSz = uint64_t(nSlots) * sizeof(LinkParams);
    const uint64_t rngStatesSz = uint64_t(nSlots) * sizeof(RngState);

    // Grow-on-demand (nSite*nUT-dependent): see the rngStatesBuf_ comment below.
    // linkParamsBuf_ holds no cross-call state (it is the per-dispatch LSP output),
    // so a plain grow is safe.
    if (!linkParamsBuf_ || linkParamsBuf_.getSize() < linkParamsSz)
    {
        dropBuffer(linkParamsBuf_);
        linkParamsBuf_ = makeBuffer(linkParamsSz,
                                    WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc |
                                        WGPUBufferUsage_CopyDst); // CopyDst: uploadLosOverride
    }
    if (!cellParamsBuf_)
    {
        dropBuffer(cellParamsBuf_);
        cellParamsBuf_ =
            makeBuffer(cellParamsSz, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    }
    if (!utParamsBuf_)
    {
        dropBuffer(utParamsBuf_);
        utParamsBuf_ = makeBuffer(utParamsSz, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    }

    if (!sysConfigBuf_)
    {
        SystemLevelConfigGPU slc{0, 1, 0, 0, -1.0f, -1.0f, {0, 0}};
        dropBuffer(sysConfigBuf_);
        sysConfigBuf_ = makeBuffer(sizeof(SystemLevelConfigGPU),
                                   WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                                   &slc);
    }
    if (!simConfigBuf_)
    {
        SimConfigGPU sc{3.5e9f, 0, 0, 0};
        dropBuffer(simConfigBuf_);
        simConfigBuf_ = makeBuffer(sizeof(SimConfigGPU),
                                   WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                                   &sc);
    }
    if (!cmnLinkBuf_)
    {
        // Fallback defaults (UMa-ish at 3.5 GHz, identity cross-correlation)
        // for the standalone validation harness. The ns-3 mezzanine path
        // uploads scenario-correct values via uploadCmnLinkParams() before
        // dispatch, so this block never runs there.
        CmnLinkParamsGPU cl{};
        for (int i = 0; i < 7; i++)
        {
            cl.sqrtCorrMatLos[i * 7 + i] = 1.0f;
        }
        for (int i = 0; i < 6; i++)
        {
            cl.sqrtCorrMatNlos[i * 6 + i] = 1.0f;
        }
        for (int i = 0; i < 6; i++)
        {
            cl.sqrtCorrMatO2i[i * 6 + i] = 1.0f;
        }
        cl.lgfc = std::log10(3.5f);
        cl.mu_K[0] = 9.0f;
        cl.sigma_K[0] = 3.5f;
        cl.mu_lgDS[0] = -7.03f;
        cl.sigma_lgDS[0] = 0.66f;
        cl.mu_lgDS[1] = -6.44f;
        cl.sigma_lgDS[1] = 0.39f;
        cl.mu_lgDS[2] = -6.62f;
        cl.sigma_lgDS[2] = 0.32f;
        cl.mu_lgASD[0] = 1.15f;
        cl.sigma_lgASD[0] = 0.28f;
        cl.mu_lgASD[1] = 1.41f;
        cl.sigma_lgASD[1] = 0.28f;
        cl.mu_lgASD[2] = 1.25f;
        cl.sigma_lgASD[2] = 0.42f;
        cl.mu_lgASA[0] = 1.81f;
        cl.sigma_lgASA[0] = 0.20f;
        cl.mu_lgASA[1] = 1.87f;
        cl.sigma_lgASA[1] = 0.20f;
        cl.mu_lgASA[2] = 1.76f;
        cl.sigma_lgASA[2] = 0.16f;
        cl.mu_lgZSA[0] = 0.95f;
        cl.sigma_lgZSA[0] = 0.16f;
        cl.mu_lgZSA[1] = 1.26f;
        cl.sigma_lgZSA[1] = 0.35f;
        cl.mu_lgZSA[2] = 1.01f;
        cl.sigma_lgZSA[2] = 0.43f;
        dropBuffer(cmnLinkBuf_);
        cmnLinkBuf_ =
            makeBuffer(sizeof(cl),
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                       &cl);
    }
    // Grow-on-demand (not just allocate-if-null): the per-link RNG state buffer
    // is sized nSite*nUT. An earlier caller with a SMALLER grid (e.g. the maxRSRP
    // attachment sweep, which batches UEs in chunks of ~nUT<<live-traffic-nUT)
    // would otherwise leave this buffer too small and the next, larger-grid
    // dispatch (live traffic) would bind past its end. The seeds are a pure
    // function of the linear (site,ut) index, so reseeding on growth reproduces
    // EXACTLY the state a fresh allocation at the larger grid would have had --
    // i.e. growth makes the prior small-grid use transparent to the larger grid.
    // A sparse table keeps the streams of the slots it already holds (see
    // growLinkBuffer); the new slots start from the same seeds.
    if (!rngStatesBuf_ || rngStatesBuf_.getSize() < rngStatesSz)
    {
        std::vector<RngState> seeds(nSlots);
        for (uint32_t i = 0; i < nSlots; ++i)
        {
            // Link index mixed with the run seed (setSeed) so each RngRun
            // draws an independent realization; seed 0 reproduces the
            // historical geometry-only seeding.
            uint32_t h = (i + 1) ^ (seed_ * 2654435761u);
            h = (h == 0) ? 1u : h;
            seeds[i] = {h * 747796405u + 1,
                        h * 2246822519u + 1,
                        h * 2654435769u + 1,
                        h * 3266489917u + 1};
        }
        growLinkBuffer(rngStatesBuf_, rngStatesSz, WGPUBufferUsage_Storage, seeds.data());
    }

    if (!stagingBuf_ || stagingBuf_.getSize() < linkParamsSz)
    {
        dropBuffer(stagingBuf_);
        stagingBuf_ = makeBuffer(linkParamsSz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }

    auto bg0Layout = linkParamPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bg0LayoutRelease(bg0Layout);
    // cal_link_param_kernel uses bindings 6-16 (11 entries: 1 uniform +
    // 10 storage). The combined crn_data + crn_offsets bindings replaced
    // the previous 3+3 split; binding 16 carries the per-link transmitter
    // position that wraparound needs and, for a sparse table, the slot's
    // site and terminal.
    std::vector<wgpu::BindGroupEntry> entries(11, wgpu::Default);
    auto E = [&](int i, uint32_t binding, wgpu::Buffer buf, uint64_t size = WGPU_WHOLE_SIZE) {
        entries[i].binding = binding;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = size;
        if (!buf)
        {
            SLS_CERR << "null buffer at entry " << i << " (binding " << binding << ")" << std::endl;
            abort();
        }
    };
    if (!slotTableBuf_)
    {
        setSlotTable({}, false);
    }
    const uint64_t slotTableSz = (slotTableCount_ ? slotTableCount_ : 1ULL) * sizeof(SlotDescGpu);
    const uint64_t combinedCrnSz =
        uint64_t(crnFields()) * 22ULL * uint64_t(nX_) * nY_ * sizeof(float);
    const uint64_t combinedOffSz = uint64_t(crnSites()) * 22ULL * sizeof(uint32_t);
    E(0, 6, uniBuf, sizeof(uniData));
    E(1, 7, cellParamsBuf_, cellParamsSz);
    E(2, 8, utParamsBuf_, utParamsSz);
    E(3, 9, sysConfigBuf_, sizeof(SystemLevelConfigGPU));
    E(4, 10, simConfigBuf_, sizeof(SimConfigGPU));
    E(5, 11, cmnLinkBuf_, sizeof(CmnLinkParamsGPU));
    E(6, 12, linkParamsBuf_, linkParamsSz);
    E(7, 13, rngStatesBuf_, rngStatesSz);
    E(8, 14, crnDataBuf_, combinedCrnSz);
    E(9, 15, crnOffsetsBuf_, combinedOffSz);
    E(10, 16, slotTableBuf_, slotTableSz);

    wgpu::BindGroupDescriptor bgDesc = wgpu::Default;
    bgDesc.layout = bg0Layout;
    bgDesc.entryCount = (uint32_t)entries.size();
    bgDesc.entries = entries.data();
    wgpu::BindGroup bg0 = device_.createBindGroup(bgDesc);
    ScopedRelease<wgpu::BindGroup> bg0Release(bg0);

    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(linkParamPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    if (sparseSlots_)
    {
        pass.dispatchWorkgroups(1u, (nSlots + 255u) / 256u, 1u);
    }
    else
    {
        pass.dispatchWorkgroups(nSite, (nUT + 255u) / 256u, 1u);
    }
    pass.end();
    enc.copyBufferToBuffer(linkParamsBuf_, 0, stagingBuf_, 0, linkParamsSz);
    wgpu::CommandBufferDescriptor cbDesc = wgpu::Default;
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(cbDesc));
    waitIdle();
    assert(!isDead());
}

// -- uploadSmallScaleConfig ----------------------------------------------------
// Populates BOTH binding 20 (uni_sim / SmallScaleSimConfig)
//           AND binding 21 (uni_sys / SmallScaleSysConfig).
void
SlsChanWgpu::uploadSmallScaleConfig(float scSpacingHz,
                                    uint32_t fftSize,
                                    uint32_t nPrb,
                                    uint32_t nPrbg,
                                    uint32_t nSnapshotPerSlot,
                                    uint32_t enablePropagationDelay,
                                    uint32_t disableSmallScaleFading,
                                    uint32_t disablePlShadowing,
                                    uint32_t optionalCfrDim,
                                    float lambda0)
{
    // binding 20 -- uni_sim
    SmallScaleSimConfig sc{};
    sc.scSpacingHz = scSpacingHz;
    sc.fftSize = fftSize;
    sc.nPrb = nPrb;
    sc.nPrbg = nPrbg;
    sc.nSnapshotPerSlot = nSnapshotPerSlot;
    sc.enablePropagationDelay = enablePropagationDelay;
    sc.disableSmallScaleFading = disableSmallScaleFading;
    sc.disablePlShadowing = disablePlShadowing;
    sc.optionalCfrDim = optionalCfrDim;
    sc.lambda0 = lambda0;
    dropBuffer(ssSimConfigBuf_);
    ssSimConfigBuf_ =
        makeBuffer(sizeof(sc), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopySrc, &sc);
    ssNPrbg_ = nPrbg;
    scSpacingHzCache_ = scSpacingHz;
    fftSizeCache_ = fftSize;
    nPrbCache_ = nPrb;
    nSnapshotPerSlotCache_ = nSnapshotPerSlot;

    // binding 21 -- uni_sys
    SmallScaleSysConfig sys{};
    sys.enablePropagationDelay = enablePropagationDelay;
    sys.disableSmallScaleFading = disableSmallScaleFading;
    sys.disablePlShadowing = disablePlShadowing;
    sys._pad0 = 0u;
    dropBuffer(ssSysConfigBuf_);
    ssSysConfigBuf_ =
        makeBuffer(sizeof(sys), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopySrc, &sys);
}

void
SlsChanWgpu::uploadCmnLinkParamsSmallScale(const SsCmnParams& cmn)
{
    dropBuffer(ssCmnLinkBuf_);
    ssCmnLinkBuf_ = makeBuffer(sizeof(cmn), WGPUBufferUsage_Storage, &cmn);
    ssCmnCache_ = cmn;
    ssCmnCacheValid_ = true;
}

void
SlsChanWgpu::uploadCmnLinkParams(const CmnLinkParamsGPU& cl)
{
    if (!cmnLinkBuf_)
    {
        dropBuffer(cmnLinkBuf_);
        cmnLinkBuf_ =
            makeBuffer(sizeof(cl),
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                       &cl);
    }
    else
    {
        queue_.writeBuffer(cmnLinkBuf_, 0, &cl, sizeof(cl));
    }
}

// -- calClusterRay -------------------------------------------------------------
void
SlsChanWgpu::calClusterRay(uint32_t nSite, uint32_t nUT, float nowSec)
{
    assert(ssSimConfigBuf_ && "call uploadSmallScaleConfig before calClusterRay");
    assert(ssCellParamsBuf_ && "call uploadCellParamsSS before calClusterRay");
    assert(ssUtParamsBuf_ && "call uploadUtParamsSS before calClusterRay");
    assert(ssCmnLinkBuf_ && "call uploadCmnLinkParamsSmallScale before calClusterRay");
    assert(!isDead());
    if (!clusterRayPipeline_)
    {
        clusterRayPipeline_ = makePipeline("cal_cluster_ray_kernel");
        assert(clusterRayPipeline_ && "missing cal_cluster_ray_kernel in WGSL "
                                      "(or backend can't compile it)");
    }

    const uint32_t nSlots = slotCount(nSite, nUT);
    const uint64_t clusterSz = uint64_t(nSlots) * sizeof(ClusterParamsGpu);
    // Grow-on-demand (slot-count-dependent): a prior smaller-grid caller (the
    // chunked maxRSRP attachment sweep) would otherwise leave this output buffer
    // too small, and readAllClusterData's copyBufferToBuffer would then read past
    // its end on the next, larger-grid dispatch (live traffic). A kept or drifted
    // link reads its previous clusters from here, so a sparse table keeps them.
    growLinkBuffer(clusterParamsBuf_, clusterSz, WGPUBufferUsage_Storage, nullptr);

    // Build dispatch uniform first -- it goes into the single bind group
    struct DispUni
    {
        uint32_t nSite, nUT, nActiveLinks;
        float refTime, cfr_norm;
        uint32_t _p0, _p1, _p2;
        uint32_t scActive, scSeed;
        float scCorr[3];
        uint32_t _p3, _p4, _p5;
    };

    // The last word tells the kernel to take each slot's terminal from the
    // link table; a sparse table runs as one row of nSlots slots.
    DispUni du{sparseSlots_ ? 1u : nSite,
               sparseSlots_ ? nSlots : nUT,
               0u,
               nowSec,
               1.0f,
               0,
               0,
               sparseSlots_ ? 1u : 0u,
               smallScaleFields_ ? 1u : 0u,
               seed_,
               {smallScaleCorr_[0], smallScaleCorr_[1], smallScaleCorr_[2]},
               0,
               0,
               0};
    if (!ssDispatchBuf_)
    {
        dropBuffer(ssDispatchBuf_);
        ssDispatchBuf_ = makeBuffer(sizeof(du), WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage);
    }
    queue_.writeBuffer(ssDispatchBuf_, 0, &du, sizeof(du));
    // Procedure-A state, one 3476 B DriftState record per grid slot (264 B of
    // cluster state plus the per-ray Doppler phases and rates). Grow-on-demand
    // with zero fill (valid = 0): a grown grid renumbers nothing here (indices are
    // stable per node), but any record beyond the old size starts invalid.
    {
        const uint64_t stateSz = uint64_t(nSlots) * 3476u;
        growLinkBuffer(driftStateBuf_, stateSz, WGPUBufferUsage_Storage, nullptr);
    }

    // Pack 6 logically-separate per-link f32 arrays (xpr,
    // randomPhases, phi_nm_AoA/AoD, theta_nm_ZOA/ZOD) into one
    // storage buffer. Layout per link (PACKED_LINK_STRIDE = 3600 f32):
    //   offset 0    .. 399  : xpr           (MAX_CR  = 400)
    //   offset 400  .. 1999 : randomPhases  (MAX_CR4 = 1600)
    //   offset 2000 .. 2399 : phi_nm_AoA    (MAX_CR  = 400)
    //   offset 2400 .. 2799 : phi_nm_AoD    (MAX_CR  = 400)
    //   offset 2800 .. 3199 : theta_nm_ZOA  (MAX_CR  = 400)
    //   offset 3200 .. 3599 : theta_nm_ZOD  (MAX_CR  = 400)
    // The PACKED_OFF_* / PACKED_LINK_STRIDE constants in
    // three-gpp-channel-model-wgpu.wgsl must mirror these exactly.
    constexpr uint32_t PACKED_OFF_XPR = 0u;
    constexpr uint32_t PACKED_OFF_RNDP = 400u;
    constexpr uint32_t PACKED_OFF_AOA = 2000u;
    constexpr uint32_t PACKED_OFF_AOD = 2400u;
    constexpr uint32_t PACKED_OFF_ZOA = 2800u;
    constexpr uint32_t PACKED_OFF_ZOD = 3200u;
    constexpr uint32_t PACKED_LINK_STRIDE = 3600u;
    (void)PACKED_OFF_XPR;
    (void)PACKED_OFF_RNDP;
    (void)PACKED_OFF_AOA;
    (void)PACKED_OFF_AOD;
    (void)PACKED_OFF_ZOA;
    (void)PACKED_OFF_ZOD;
    const uint64_t clusterOutputsSz = uint64_t(nSlots) * PACKED_LINK_STRIDE * sizeof(float);
    growLinkBuffer(clusterOutputsBuf_,
                   clusterOutputsSz,
                   WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage,
                   nullptr);

    // Spatial-consistency skip mask (binding 7). When the caller didn't
    // upload a mask for this refresh, bind an all-zero buffer of the right
    // size so every link redraws (the pre-drift behavior).
    const uint64_t skipBytes = uint64_t(nSlots) * sizeof(uint32_t);
    if (!clusterSkipBuf_ || clusterSkipBuf_.getSize() < skipBytes)
    {
        std::vector<uint32_t> zeros(nSlots, 0u);
        dropBuffer(clusterSkipBuf_);
        clusterSkipBuf_ =
            makeBuffer(skipBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, zeros.data());
    }

    auto layout1 = clusterRayPipeline_.getBindGroupLayout(1);
    ScopedRelease<wgpu::BindGroupLayout> layout1Release(layout1);
    // Was 12 bindings (6 separate output arrays at bindings 6..11);
    // packed into one at binding 6, plus the skip mask at 7, the drift state
    // at 9 and the link table at 12.
    if (!slotTableBuf_)
    {
        setSlotTable({}, false);
    }
    std::vector<wgpu::BindGroupEntry> e0(10, wgpu::Default);
    auto E = [](std::vector<wgpu::BindGroupEntry>& v,
                int i,
                uint32_t b,
                wgpu::Buffer buf,
                uint64_t sz = WGPU_WHOLE_SIZE) {
        v[i].binding = b;
        v[i].buffer = buf;
        v[i].size = sz;
    };
    E(e0, 0, 0, linkParamsBuf_);                     // cray_buf_link
    E(e0, 1, 1, ssUtParamsBuf_);                     // cray_buf_ut
    E(e0, 2, 2, ssCmnLinkBuf_, sizeof(SsCmnParams)); // cray_buf_cmn (non-array storage)
    E(e0, 3, 3, clusterParamsBuf_);                  // cray_buf_cluster
    E(e0, 4, 4, rngStatesBuf_);                      // cray_buf_rng
    E(e0, 5, 5, ssDispatchBuf_);                     // cray_disp
    E(e0, 6, 6, clusterOutputsBuf_);                 // cray_packed_out
    E(e0, 7, 7, clusterSkipBuf_);                    // cray_skip
    E(e0, 8, 9, driftStateBuf_);                     // cray_state
    E(e0, 9, 12, slotTableBuf_);                     // cray_slots

    wgpu::BindGroupDescriptor bgd1 = wgpu::Default;
    bgd1.layout = layout1;
    bgd1.entryCount = e0.size();
    bgd1.entries = e0.data();
    auto bg0 = emptyBg(clusterRayPipeline_, 0);
    auto bg1 = device_.createBindGroup(bgd1);
    ScopedRelease<wgpu::BindGroup> bg1Release(bg1);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(clusterRayPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    pass.setBindGroup(1u, bg1, (size_t)0, nullptr);
    pass.dispatchWorkgroups(du.nSite, (du.nUT + 255u) / 256u, 1u);
    pass.end();
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    assert(!isDead());
}

// -- per-link LOS-condition sync ----------------------------------------------
void
SlsChanWgpu::uploadLosOverride(const std::vector<uint32_t>& losInd)
{
    // The ns-3 channel-condition model is the single source of truth for
    // LOS/NLOS (the pathloss model consumes it CPU-side). The GPU kernel's
    // own probabilistic draw is independent, so ~2 P(1-P) of links would
    // otherwise get LOS pathloss with NLOS fading (or vice versa) -- losing
    // the boresight LOS ray on serving links. Write the ns-3 conditions
    // into LinkParams.losInd BEFORE cal_link_param (its LSP table slot
    // selection depends on it) and call calLinkParam with updateLos=false.
    const uint64_t sz = losInd.size() * sizeof(LinkParams);
    if (!linkParamsBuf_ || linkParamsBuf_.getSize() < sz)
    {
        std::vector<LinkParams> zeros(losInd.size());
        std::memset(zeros.data(), 0, losInd.size() * sizeof(LinkParams));
        dropBuffer(linkParamsBuf_);
        linkParamsBuf_ =
            makeBuffer(sz,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                       zeros.data());
    }
    for (size_t i = 0; i < losInd.size(); ++i)
    {
        queue_.writeBuffer(linkParamsBuf_,
                           uint64_t(i) * sizeof(LinkParams) + offsetof(LinkParams, losInd),
                           &losInd[i],
                           sizeof(uint32_t));
    }
}

// -- spatial-consistency drift support ----------------------------------------
void
SlsChanWgpu::uploadClusterSkipMask(const std::vector<uint32_t>& mask)
{
    const uint64_t bytes = mask.size() * sizeof(uint32_t);
    if (!clusterSkipBuf_ || clusterSkipBuf_.getSize() < bytes)
    {
        dropBuffer(clusterSkipBuf_);
        clusterSkipBuf_ =
            makeBuffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, mask.data());
    }
    else
    {
        queue_.writeBuffer(clusterSkipBuf_, 0, mask.data(), bytes);
    }
}

void
SlsChanWgpu::writeClusterParams(uint32_t linkIdx, const ClusterParamsGpu& cp)
{
    assert(clusterParamsBuf_ && "calClusterRay must have run before writeClusterParams");
    queue_.writeBuffer(clusterParamsBuf_,
                       uint64_t(linkIdx) * sizeof(ClusterParamsGpu),
                       &cp,
                       sizeof(ClusterParamsGpu));
}

void
SlsChanWgpu::driftPackedAngles(const std::vector<DriftEntryGpu>& entries)
{
    if (entries.empty())
    {
        return;
    }
    if (!driftPipeline_)
    {
        driftPipeline_ = makePipeline("drift_packed_angles_kernel");
        assert(driftPipeline_ && "missing drift_packed_angles_kernel in WGSL");
    }
    const uint64_t bytes = entries.size() * sizeof(DriftEntryGpu);
    if (!driftBuf_ || driftBuf_.getSize() != bytes)
    {
        // Exact-size buffer: the kernel derives the entry count from
        // arrayLength(), so a stale larger buffer would over-dispatch.
        dropBuffer(driftBuf_);
        driftBuf_ = makeBuffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(driftBuf_, 0, entries.data(), bytes);

    auto layout1 = driftPipeline_.getBindGroupLayout(1);
    ScopedRelease<wgpu::BindGroupLayout> layout1Release(layout1);
    std::vector<wgpu::BindGroupEntry> e0(2, wgpu::Default);
    e0[0].binding = 6;
    e0[0].buffer = clusterOutputsBuf_;
    e0[0].size = WGPU_WHOLE_SIZE;
    e0[1].binding = 8;
    e0[1].buffer = driftBuf_;
    e0[1].size = WGPU_WHOLE_SIZE;
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout1;
    bgd.entryCount = e0.size();
    bgd.entries = e0.data();
    auto bg0 = emptyBg(driftPipeline_, 0);
    auto bg1 = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bg1Release(bg1);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(driftPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    pass.setBindGroup(1u, bg1, (size_t)0, nullptr);
    const uint32_t total = static_cast<uint32_t>(entries.size()) * 400u;
    pass.dispatchWorkgroups((total + 63u) / 64u, 1u, 1u);
    pass.end();
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
}

// -- uploadActiveLinkBuf -------------------------------------------------------
void
SlsChanWgpu::driftClustersGpu(float nowSec,
                              uint32_t nSite,
                              uint32_t nUT,
                              float dcorLos,
                              float dcorNlos,
                              float dcorO2i)
{
    assert(clusterParamsBuf_ && driftStateBuf_ && clusterSkipBuf_ &&
           "calClusterRay must have run before driftClustersGpu");
    if (!driftClusterPipeline_)
    {
        driftClusterPipeline_ = makePipeline("drift_cluster_kernel");
        assert(driftClusterPipeline_ && "missing drift_cluster_kernel in WGSL");
    }
    if (!driftAllPipeline_)
    {
        driftAllPipeline_ = makePipeline("drift_packed_angles_all_kernel");
        assert(driftAllPipeline_ && "missing drift_packed_angles_all_kernel in WGSL");
    }
    const uint32_t nLinks = slotCount(nSite, nUT);
    const uint64_t deltaBytes = uint64_t(nLinks) * 80u * sizeof(float);
    if (!driftDeltaBuf_ || driftDeltaBuf_.getSize() < deltaBytes)
    {
        dropBuffer(driftDeltaBuf_);
        driftDeltaBuf_ = makeBuffer(deltaBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }

    struct DriftUni
    {
        float nowSec;
        uint32_t nUT, nLinks, _p;
        float dcor[4];
    } du{nowSec, nUT, nLinks, sparseSlots_ ? 1u : 0u, {dcorLos, dcorNlos, dcorO2i, 0.0f}};

    if (!driftUniBuf_)
    {
        dropBuffer(driftUniBuf_);
        driftUniBuf_ = makeBuffer(sizeof(du), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(driftUniBuf_, 0, &du, sizeof(du));

    auto E = [](std::vector<wgpu::BindGroupEntry>& v,
                uint32_t b,
                wgpu::Buffer buf,
                uint64_t sz = WGPU_WHOLE_SIZE) {
        wgpu::BindGroupEntry e = wgpu::Default;
        e.binding = b;
        e.buffer = buf;
        e.size = sz;
        v.push_back(e);
    };
    // drift_cluster_kernel: link, ut, cmn (xi), cluster, rng, skip, state,
    // uniform, delta, link table. The entry list must match EXACTLY the bindings the
    // kernel references: an extra or missing entry fails bind-group
    // validation and the pass is silently dropped (the audit then reads
    // back the undrifted realization).
    std::vector<wgpu::BindGroupEntry> ea;
    E(ea, 0, linkParamsBuf_);
    E(ea, 1, ssUtParamsBuf_);
    E(ea, 2, ssCmnLinkBuf_, sizeof(SsCmnParams));
    E(ea, 3, clusterParamsBuf_);
    E(ea, 4, rngStatesBuf_);
    E(ea, 6, clusterOutputsBuf_);
    E(ea, 7, clusterSkipBuf_);
    E(ea, 9, driftStateBuf_);
    E(ea, 10, driftUniBuf_);
    E(ea, 11, driftDeltaBuf_);
    E(ea, 12, slotTableBuf_);
    wgpu::BindGroupDescriptor bda = wgpu::Default;
    wgpu::BindGroupLayout bgLayout1 = driftClusterPipeline_.getBindGroupLayout(1);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout1Release(bgLayout1);
    bda.layout = bgLayout1;
    bda.entryCount = ea.size();
    bda.entries = ea.data();
    auto bgA0 = emptyBg(driftClusterPipeline_, 0);
    auto bgA1 = device_.createBindGroup(bda);
    ScopedRelease<wgpu::BindGroup> bgA1Release(bgA1);
    // drift_packed_angles_all_kernel: cluster, packed, skip, state, uniform, delta
    std::vector<wgpu::BindGroupEntry> eb;
    E(eb, 3, clusterParamsBuf_);
    E(eb, 6, clusterOutputsBuf_);
    E(eb, 7, clusterSkipBuf_);
    E(eb, 9, driftStateBuf_);
    E(eb, 10, driftUniBuf_);
    E(eb, 11, driftDeltaBuf_);
    wgpu::BindGroupDescriptor bdb = wgpu::Default;
    wgpu::BindGroupLayout bgLayout2 = driftAllPipeline_.getBindGroupLayout(1);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout2Release(bgLayout2);
    bdb.layout = bgLayout2;
    bdb.entryCount = eb.size();
    bdb.entries = eb.data();
    auto bgB0 = emptyBg(driftAllPipeline_, 0);
    auto bgB1 = device_.createBindGroup(bdb);
    ScopedRelease<wgpu::BindGroup> bgB1Release(bgB1);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(driftClusterPipeline_);
        pass.setBindGroup(0u, bgA0, (size_t)0, nullptr);
        pass.setBindGroup(1u, bgA1, (size_t)0, nullptr);
        pass.dispatchWorkgroups((nLinks + 63u) / 64u, 1u, 1u);
        pass.end();
    }
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(driftAllPipeline_);
        pass.setBindGroup(0u, bgB0, (size_t)0, nullptr);
        pass.setBindGroup(1u, bgB1, (size_t)0, nullptr);
        const uint64_t total = uint64_t(nLinks) * 20u; // (link, cluster) threads
        pass.dispatchWorkgroups(uint32_t((total + 63u) / 64u), 1u, 1u);
        pass.end();
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
}

void
SlsChanWgpu::uploadActiveLinkBuf(const std::vector<ActiveLink>& activeLinks)
{
    const uint64_t activeLinksBytes = activeLinks.size() * sizeof(ActiveLink);
    if (!activeLinkBuf_ || activeLinkBuf_.getSize() < activeLinksBytes)
    {
        dropBuffer(activeLinkBuf_);
        activeLinkBuf_ =
            makeBuffer(activeLinksBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(activeLinkBuf_, 0, activeLinks.data(), activeLinksBytes);
}

// -- generateCIR ---------------------------------------------------------------
void
SlsChanWgpu::generateCIR(const std::vector<ActiveLink>& activeLinks,
                         uint32_t nActiveLinks,
                         uint32_t nSnapshots,
                         float refTime)
{
    activeLinksCache_ = activeLinks;
    nSnapshotsCache_ = nSnapshots;
    if (!generateCIRPipeline_)
    {
        generateCIRPipeline_ = makePipeline("generate_cir_kernel");
        assert(generateCIRPipeline_ && "missing generate_cir_kernel in WGSL "
                                       "(or backend can't compile it)");
    }
    assert(ssSimConfigBuf_ && "call uploadSmallScaleConfig before generateCIR");
    assert(ssSysConfigBuf_ && "call uploadSmallScaleConfig before generateCIR");
    assert(ssCellParamsBuf_ && "call uploadCellParamsSS before generateCIR");
    assert(ssUtParamsBuf_ && "call uploadUtParamsSS before generateCIR");
    assert(ssCmnLinkBuf_ && "call uploadCmnLinkParamsSmallScale before generateCIR");
    assert(!isDead());

    {
        const uint64_t activeLinksBytes = activeLinks.size() * sizeof(ActiveLink);
        if (!activeLinkBuf_ || activeLinkBuf_.getSize() < activeLinksBytes)
        {
            dropBuffer(activeLinkBuf_);
            activeLinkBuf_ =
                makeBuffer(activeLinksBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        }
        queue_.writeBuffer(activeLinkBuf_, 0, activeLinks.data(), activeLinksBytes);
    }

    // Packed output buffer. Per link u32-stride:
    //   cirCoe (nSnap * nUeAnt * nBsAnt * 24 vec2f, 2 u32 each)
    //   cirNormDelay (24 u32)
    //   cirNtaps (1 u32)
    const uint32_t cirCoeU32PerLink = nSnapshots * ssNBsAnt_ * ssNUeAnt_ * 24u * 2u;
    cirPackedStrideU32_ = cirCoeU32PerLink + 24u + 1u;
    if (!cirOutputsPackedBuf_ || cirPackedNLinks_ != nActiveLinks)
    {
        dropBuffer(cirOutputsPackedBuf_);
        cirOutputsPackedBuf_ =
            makeBuffer(uint64_t(nActiveLinks) * cirPackedStrideU32_ * sizeof(uint32_t),
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        cirPackedNLinks_ = nActiveLinks;
    }

    struct DispUni
    {
        uint32_t nSite, nUT, nActiveLinks;
        float refTime, cfr_norm;
        uint32_t cirNormDelayRegionBase;
        uint32_t cirNtapsRegionBase;
        uint32_t _p0;
    };

    // Region bases inside cirOutputsPackedBuf_ (u32 units):
    //   cirCoe region:        offset 0
    //   cirNormDelay region:  offset nLinks * cirCoeU32PerLink
    //   cirNtaps region:      offset prev + nLinks * 24
    const uint32_t cirNormDelayRegionBase = nActiveLinks * cirCoeU32PerLink;
    const uint32_t cirNtapsRegionBase = cirNormDelayRegionBase + nActiveLinks * 24u;
    DispUni du{0u, 0u, nActiveLinks, refTime, 1.0f, cirNormDelayRegionBase, cirNtapsRegionBase, 0u};
    dropBuffer(ssDispatchBuf_);
    ssDispatchBuf_ = makeBuffer(sizeof(du), WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage, &du);

    // Build the small CIR uniform from the cached SsCmnParams data.
    // Layout matches the WGSL CirCmn struct exactly (vec4-padded arrays).
    {
        struct alignas(16) CirCmnUni
        {
            float lambda_0;
            uint32_t nSubCluster;
            uint32_t _pad0;
            uint32_t _pad1;
            float C_DS[4];                     // .xyz used
            uint32_t raysInSubClusterSizes[4]; // .xyz used
            uint32_t raysInSubCluster[3][3]
                                     [4]; // [subcluster][vec4_idx][lane] -- 12 lanes hold 10 values
        };

        static_assert(sizeof(CirCmnUni) == 192, "CirCmnUni size must match WGSL CirCmn");
        CirCmnUni cu{};
        cu.lambda_0 = ssCmnCache_.lambda_0;
        cu.nSubCluster = ssCmnCache_.nSubCluster;
        for (int i = 0; i < 3; ++i)
        {
            cu.C_DS[i] = ssCmnCache_.C_DS[i];
        }
        for (int i = 0; i < 3; ++i)
        {
            cu.raysInSubClusterSizes[i] = ssCmnCache_.raysInSubClusterSizes[i];
        }
        for (int sc = 0; sc < 3; ++sc)
        {
            const uint32_t* src = (sc == 0)   ? ssCmnCache_.raysInSubCluster0
                                  : (sc == 1) ? ssCmnCache_.raysInSubCluster1
                                              : ssCmnCache_.raysInSubCluster2;
            for (int ri = 0; ri < 10; ++ri)
            {
                cu.raysInSubCluster[sc][ri / 4][ri % 4] = src[ri];
            }
        }
        dropBuffer(cirCmnUniformBuf_);
        cirCmnUniformBuf_ = makeBuffer(sizeof(cu), WGPUBufferUsage_Uniform, &cu);
    }

    auto layout2 = generateCIRPipeline_.getBindGroupLayout(2);
    ScopedRelease<wgpu::BindGroupLayout> layout2Release(layout2);
    // 14 entries after the Dawn SSBO-pack refactor:
    //   3 outputs (cirCoe + cirNormDelay + cirNtaps) -> one packed at 11
    //   cir_dbg removed (was at 16)
    //   cir_buf_cmn changed from storage SsCmnParams to uniform CirCmn
    std::vector<wgpu::BindGroupEntry> e0(14, wgpu::Default);
    auto E = [](std::vector<wgpu::BindGroupEntry>& v,
                int i,
                uint32_t b,
                wgpu::Buffer buf,
                uint64_t sz = WGPU_WHOLE_SIZE) {
        v[i].binding = b;
        v[i].buffer = buf;
        v[i].size = sz;
    };
    E(e0, 0, 0, ssSimConfigBuf_);        // cir_uni_sim
    E(e0, 1, 1, ssSysConfigBuf_);        // cir_uni_sys
    E(e0, 2, 2, cirCmnUniformBuf_);      // cir_buf_cmn (uniform CirCmn)
    E(e0, 3, 3, ssCellParamsBuf_);       // cir_buf_cell
    E(e0, 4, 4, ssUtParamsBuf_);         // cir_buf_ut
    E(e0, 5, 5, linkParamsBuf_);         // cir_buf_link
    E(e0, 6, 6, clusterParamsBuf_);      // cir_buf_cluster
    E(e0, 7, 7, antPanelConfigBuf_);     // cir_buf_antCfg
    E(e0, 8, 8, antThetaBuf_);           // cir_buf_antTheta
    E(e0, 9, 9, antPhiBuf_);             // cir_buf_antPhi
    E(e0, 10, 10, activeLinkBuf_);       // cir_buf_activeLink
    E(e0, 11, 11, cirOutputsPackedBuf_); // cir_buf_packed_out
    E(e0, 12, 14, ssDispatchBuf_);       // cir_disp
    E(e0, 13, 15, clusterOutputsBuf_);   // cir_packed_in

    wgpu::BindGroupDescriptor bgd2 = wgpu::Default;
    bgd2.layout = layout2;
    bgd2.entryCount = e0.size();
    bgd2.entries = e0.data();
    auto bg0 = emptyBg(generateCIRPipeline_, 0);
    auto bg1 = emptyBg(generateCIRPipeline_, 1);
    auto bg2 = device_.createBindGroup(bgd2);
    ScopedRelease<wgpu::BindGroup> bg2Release(bg2);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(generateCIRPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    pass.setBindGroup(1u, bg1, (size_t)0, nullptr);
    pass.setBindGroup(2u, bg2, (size_t)0, nullptr);
    pass.dispatchWorkgroups(nActiveLinks, nSnapshots, 1u);
    pass.end();
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    assert(!isDead());
}

// -- generateCFR ---------------------------------------------------------------
void
SlsChanWgpu::generateCFR(const std::vector<ActiveLink>& activeLinks,
                         uint32_t nActiveLinks,
                         uint32_t nSnapshots)
{
    if (!generateCFRPipeline_)
    {
        generateCFRPipeline_ = makePipeline("generate_cfr_kernel_mode1");
        assert(generateCFRPipeline_ && "missing generate_cfr_kernel_mode1 in WGSL "
                                       "(or backend can't compile it)");
    }
    assert(ssSimConfigBuf_ && "call uploadSmallScaleConfig before generateCFR");
    assert(ssCellParamsBuf_ && "call uploadCellParamsSS before generateCFR");
    assert(ssUtParamsBuf_ && "call uploadUtParamsSS before generateCFR");
    assert(antPanelConfigBuf_ && "call uploadAntPanelConfigs before generateCFR");
    assert(activeLinkBuf_ && "call generateCIR before generateCFR (missing activeLinkBuf_)");
    assert(cirOutputsPackedBuf_ && "call generateCIR before generateCFR (missing packed output)");
    assert(!isDead());

    // Probe device health before doing anything
#ifdef WEBGPU_BACKEND_DAWN
    dawnPumpEvents();
#else
    wgpuDevicePoll(device_, false, nullptr);
#endif
    SLS_CERR << "CFR entry: device alive" << std::endl;

    if (!freqChanPrbgBuf_)
    {
        const uint64_t cfrElems =
            uint64_t(nActiveLinks) * nSnapshots * ssNBsAnt_ * ssNUeAnt_ * ssNPrbg_;
        const uint64_t bufBytes = cfrElems * sizeof(float) * 2;
        SLS_LOG("CFR: cfrElems=%llu, freqChanPrbgBuf size=%.1f MB\n",
                (unsigned long long)cfrElems,
                (double)bufBytes / (1024.0 * 1024.0));
        dropBuffer(freqChanPrbgBuf_);
        freqChanPrbgBuf_ = makeBuffer(cfrElems * sizeof(float) * 2,
                                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    }

    struct DispUni
    {
        uint32_t nSite, nUT, nActiveLinks;
        float refTime, cfr_norm;
        uint32_t _p0, _p1, _p2;
    };

    DispUni du{0u, 0u, nActiveLinks, 0.0f, 1.0f, 0, 0, 0};
    dropBuffer(ssDispatchBuf_);
    ssDispatchBuf_ = makeBuffer(sizeof(du), WGPUBufferUsage_Uniform, &du);

    auto layout3 = generateCFRPipeline_.getBindGroupLayout(3);
    ScopedRelease<wgpu::BindGroupLayout> layout3Release(layout3);
    std::vector<wgpu::BindGroupEntry> e0(10, wgpu::Default);
    auto E = [](std::vector<wgpu::BindGroupEntry>& v,
                int i,
                uint32_t b,
                wgpu::Buffer buf,
                uint64_t sz = WGPU_WHOLE_SIZE) {
        v[i].binding = b;
        v[i].buffer = buf;
        v[i].size = sz;
    };
    // Sub-range bindings into cirOutputsPackedBuf_:
    //   cirCoe region:        offset 0,                            size = nLinks * cirCoeU32 * 4
    //   cirNormDelay region:  offset cirNormDelayRegionBase * 4,   size = nLinks * 24 * 4
    //   cirNtaps region:      offset cirNtapsRegionBase     * 4,   size = nLinks * 4
    const uint32_t cirCoeU32 = nSnapshots * ssNBsAnt_ * ssNUeAnt_ * 24u * 2u;
    const uint64_t cirCoeRegionBytes = uint64_t(nActiveLinks) * cirCoeU32 * 4u;
    const uint64_t cirNormDelayBytes = uint64_t(nActiveLinks) * 24u * 4u;
    const uint64_t cirNtapsBytes = uint64_t(nActiveLinks) * 4u;
    E(e0, 0, 0, ssSimConfigBuf_);    // cfr_uni_sim
    E(e0, 1, 1, ssCellParamsBuf_);   // cfr_buf_cell
    E(e0, 2, 2, ssUtParamsBuf_);     // cfr_buf_ut
    E(e0, 3, 3, antPanelConfigBuf_); // cfr_buf_antCfg
    E(e0, 4, 4, activeLinkBuf_);     // cfr_buf_activeLink
    e0[5].binding = 5;
    e0[5].buffer = cirOutputsPackedBuf_;
    e0[5].offset = 0;
    e0[5].size = cirCoeRegionBytes; // cfr_buf_cirCoe
    e0[6].binding = 6;
    e0[6].buffer = cirOutputsPackedBuf_;
    e0[6].offset = cirCoeRegionBytes;
    e0[6].size = cirNormDelayBytes; // cfr_buf_cirNormDelay
    e0[7].binding = 7;
    e0[7].buffer = cirOutputsPackedBuf_;
    e0[7].offset = cirCoeRegionBytes + cirNormDelayBytes;
    e0[7].size = cirNtapsBytes;              // cfr_buf_cirNtaps
    E(e0, 8, 8, freqChanPrbgBuf_);           // cfr_buf_freqChanPrbg
    E(e0, 9, 9, ssDispatchBuf_, sizeof(du)); // cfr_disp

    wgpu::BindGroupDescriptor bgd3 = wgpu::Default;
    bgd3.layout = layout3;
    bgd3.entryCount = e0.size();
    bgd3.entries = e0.data();
    auto bg0 = emptyBg(generateCFRPipeline_, 0);
    auto bg1 = emptyBg(generateCFRPipeline_, 1);
    auto bg2 = emptyBg(generateCFRPipeline_, 2);
    auto bg3 = device_.createBindGroup(bgd3);
    ScopedRelease<wgpu::BindGroup> bg3Release(bg3);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(generateCFRPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    pass.setBindGroup(1u, bg1, (size_t)0, nullptr);
    pass.setBindGroup(2u, bg2, (size_t)0, nullptr);
    pass.setBindGroup(3u, bg3, (size_t)0, nullptr);
    pass.dispatchWorkgroups(nActiveLinks, nSnapshots, 1u);
    pass.end();
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    assert(!isDead());
}

// -- Batched CFR (splits large active-link sets into smaller GPU batches) --------
void
SlsChanWgpu::generateCFRBatched(const std::vector<ActiveLink>& activeLinks,
                                uint32_t nActiveLinks,
                                uint32_t nSnapshots)
{
    if (!generateCFRPipeline_)
    {
        generateCFRPipeline_ = makePipeline("generate_cfr_kernel_mode1");
        assert(generateCFRPipeline_ && "missing generate_cfr_kernel_mode1 in WGSL "
                                       "(or backend can't compile it)");
    }
    assert(ssSimConfigBuf_ && "call uploadSmallScaleConfig before generateCFR");
    assert(ssCellParamsBuf_ && "call uploadCellParamsSS before generateCFR");
    assert(ssUtParamsBuf_ && "call uploadUtParamsSS before generateCFR");
    assert(antPanelConfigBuf_ && "call uploadAntPanelConfigs before generateCFR");
    assert(activeLinkBuf_ && "call generateCIR before generateCFR (missing activeLinkBuf_)");
    assert(cirOutputsPackedBuf_ && "call generateCIR before generateCFR (missing packed output)");
    assert(!isDead());

    // Precompute per-link element counts
    const uint32_t elemsPerLink = nSnapshots * ssNUeAnt_ * ssNBsAnt_ * ssNPrbg_;

    // Host-side accumulator for CFR results (float2 per element)
    const uint64_t totalHostElems = uint64_t(nActiveLinks) * elemsPerLink;
    std::vector<std::complex<float>> cfrHostBuf(totalHostElems);

    // Batch the active links
    const uint32_t nBatches = (nActiveLinks + CFR_BATCH_SIZE - 1u) / CFR_BATCH_SIZE;
    for (uint32_t b = 0; b < nBatches; ++b)
    {
        const uint32_t batchStart = b * CFR_BATCH_SIZE;
        const uint32_t batchLen = std::min(CFR_BATCH_SIZE, nActiveLinks - batchStart);
        if (batchLen == 0u)
        {
            break;
        }

        // Allocate per-batch GPU buffer
        const uint64_t batchElems = uint64_t(batchLen) * elemsPerLink;
        const uint64_t batchBufBytes = batchElems * sizeof(float) * 2;

        // Check if device is healthy before allocating
#ifdef WEBGPU_BACKEND_DAWN
        dawnPumpEvents();
#else
        wgpuDevicePoll(device_, false, nullptr);
#endif
        if (isDead())
        {
            SLS_CERR << "CFR batch " << b << ": device lost before buffer alloc" << std::endl;
            return;
        }

        auto batchBuf =
            makeBuffer(batchBufBytes,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);

        // Build per-batch active-link info: same layout as ActiveLink for WGSL
        struct BatchLinkInfo
        {
            uint32_t cid;
            uint32_t uid;
            uint32_t linkIdx;
            uint32_t lspReadIdx;
            uint32_t cirCoeOffset;
            uint32_t cirNormDelayOffset;
            uint32_t cirNtapsOffset;
            uint32_t freqChanPrbgOffset; // offset into the per-batch output buffer
        };

        std::vector<BatchLinkInfo> batchLinks(batchLen);
        for (uint32_t i = 0; i < batchLen; ++i)
        {
            batchLinks[i].cid = activeLinks[batchStart + i].cid;
            batchLinks[i].uid = activeLinks[batchStart + i].uid;
            batchLinks[i].linkIdx = activeLinks[batchStart + i].linkIdx;
            batchLinks[i].lspReadIdx = activeLinks[batchStart + i].lspReadIdx;
            batchLinks[i].cirCoeOffset = activeLinks[batchStart + i].cirCoeOffset;
            batchLinks[i].cirNormDelayOffset = activeLinks[batchStart + i].cirNormDelayOffset;
            batchLinks[i].cirNtapsOffset = activeLinks[batchStart + i].cirNtapsOffset;
            batchLinks[i].freqChanPrbgOffset =
                i * elemsPerLink; // relative offset within per-batch buffer
        }
        auto batchLinkBuf = makeBuffer(sizeof(BatchLinkInfo) * batchLen,
                                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                       batchLinks.data());

        // Dispatch uniforms
        struct DispUni
        {
            uint32_t nSite, nUT, nActiveLinks;
            float refTime, cfr_norm;
            uint32_t _p0, _p1, _p2;
        };

        DispUni du{0u, 0u, batchLen, 0.0f, 1.0f, 0, 0, 0};
        auto ssDispatchBuf = makeBuffer(sizeof(du), WGPUBufferUsage_Uniform, &du);

        // Build bind group
        auto layout3 = generateCFRPipeline_.getBindGroupLayout(3);
        ScopedRelease<wgpu::BindGroupLayout> layout3Release(layout3);
        std::vector<wgpu::BindGroupEntry> entries(10, wgpu::Default);
        auto E = [](std::vector<wgpu::BindGroupEntry>& v,
                    int i,
                    uint32_t b,
                    wgpu::Buffer buf,
                    uint64_t sz = WGPU_WHOLE_SIZE) {
            v[i].binding = b;
            v[i].buffer = buf;
            v[i].size = sz;
        };
        E(entries, 0, 0, ssSimConfigBuf_);
        E(entries, 1, 1, ssCellParamsBuf_);
        E(entries, 2, 2, ssUtParamsBuf_);
        E(entries, 3, 3, antPanelConfigBuf_);
        E(entries, 4, 4, batchLinkBuf);
        E(entries, 5, 5, cirCoeBuf_);
        E(entries, 6, 6, cirNormDelayBuf_);
        E(entries, 7, 7, cirNtapsBuf_);
        E(entries, 8, 8, batchBuf);
        E(entries, 9, 9, ssDispatchBuf, sizeof(du));

        wgpu::BindGroupDescriptor bgd = wgpu::Default;
        bgd.layout = layout3;
        bgd.entryCount = entries.size();
        bgd.entries = entries.data();
        auto bg0 = emptyBg(generateCFRPipeline_, 0);
        auto bg1 = emptyBg(generateCFRPipeline_, 1);
        auto bg2 = emptyBg(generateCFRPipeline_, 2);
        auto bg3 = device_.createBindGroup(bgd);
        ScopedRelease<wgpu::BindGroup> bg3Release(bg3);

        // Compute pass -- dispatch CFR per batch
        auto enc = device_.createCommandEncoder(wgpu::Default);
        ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(generateCFRPipeline_);
        pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
        pass.setBindGroup(1u, bg1, (size_t)0, nullptr);
        pass.setBindGroup(2u, bg2, (size_t)0, nullptr);
        pass.setBindGroup(3u, bg3, (size_t)0, nullptr);
        pass.dispatchWorkgroups(batchLen, nSnapshots, 1u);
        pass.end();
        assert(!isDead());
        SubmitAndRelease(queue_, enc.finish(wgpu::Default));
        waitIdle();
        assert(!isDead());

        // Read back this batch (create a NEW encoder -- the previous one is already finished)
        auto staging = makeBuffer(batchBufBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
        auto enc2 = device_.createCommandEncoder(wgpu::Default);
        ScopedRelease<wgpu::CommandEncoder> enc2Release(enc2);
        enc2.copyBufferToBuffer(batchBuf, 0, staging, 0, batchBufBytes);
        SubmitAndRelease(queue_, enc2.finish(wgpu::Default));
        waitIdle();

        // Copy into host accumulator
        auto mapped = mapReadBuffer<std::complex<float>>(staging, batchBufBytes);
        for (uint32_t i = 0; i < batchLen; ++i)
        {
            const uint64_t base = uint64_t(batchStart + i) * elemsPerLink;
            const uint64_t len = uint64_t(elemsPerLink);
            for (uint64_t j = 0; j < len; ++j)
            {
                cfrHostBuf[base + j] = mapped[i * elemsPerLink + j];
            }
        }
    }

    // Store result in member for later readback by readFreqChanPrbgBatched
    m_cfrBatchedResult_ = std::move(cfrHostBuf);
    m_cfrBatchedNActiveLinks_ = nActiveLinks;
    m_cfrBatchedNSnapshots_ = nSnapshots;

    SLS_CERR << "CFR batched done: " << nActiveLinks << " links in " << nBatches << " batches"
             << std::endl;
}

void
SlsChanWgpu::readFreqChanPrbgBatched(std::vector<std::complex<float>>& outBuf)
{
    assert(m_cfrBatchedNActiveLinks_ > 0 && "call generateCFRBatched first");
    outBuf = m_cfrBatchedResult_;
}

std::vector<std::complex<float>>
SlsChanWgpu::readCirCoe(uint32_t nActiveLinks,
                        uint32_t nSnapshots,
                        uint32_t nUtAnt,
                        uint32_t nBsAnt)
{
    // cirCoe is the first region of cirOutputsPackedBuf_ (offset 0).
    const uint64_t sz = uint64_t(nActiveLinks) * nSnapshots * nUtAnt * nBsAnt * 24 * 8;
    if (!cirStagingBuf_)
    {
        dropBuffer(cirStagingBuf_);
        cirStagingBuf_ = makeBuffer(sz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(cirOutputsPackedBuf_, 0, cirStagingBuf_, 0, sz);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBuffer<std::complex<float>>(cirStagingBuf_, sz);
}

std::vector<std::complex<float>>
SlsChanWgpu::readFreqChanPrbg(uint32_t nActiveLinks,
                              uint32_t nSnapshots,
                              uint32_t nUtAnt,
                              uint32_t nBsAnt)
{
    const uint64_t sz =
        uint64_t(nActiveLinks) * nSnapshots * nUtAnt * nBsAnt * ssNPrbg_ * sizeof(float) * 2;
    if (!cfrStagingBuf_)
    {
        dropBuffer(cfrStagingBuf_);
        cfrStagingBuf_ = makeBuffer(sz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(freqChanPrbgBuf_, 0, cfrStagingBuf_, 0, sz);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBuffer<std::complex<float>>(cfrStagingBuf_, sz);
}

void
SlsChanWgpu::invalidateOutputBuffers()
{
    dropBuffer(cirCoeBuf_);
    dropBuffer(cirNormDelayBuf_);
    dropBuffer(cirNtapsBuf_);
    dropBuffer(freqChanPrbgBuf_);
    dropBuffer(cirStagingBuf_);
    dropBuffer(cfrStagingBuf_);
}

void
SlsChanWgpu::resetBatchScratchCapacities()
{
    // Zeroing the trackers makes every "cfg < n" / "cfg != dim" realloc guard
    // fire on the next dispatch, so the scratch buffers are rebuilt to that
    // dispatch's true byte size regardless of what the previous (uncached batch)
    // dispatch sized them to. See the header for the underlying hazard.
    matFieldPreCfgNLinks_ = 0;
    channelMatrixCfgUSize_ = 0;
    channelMatrixCfgSSize_ = 0;
    channelMatrixCfgNLinks_ = 0;
    longTermCfgNLinks_ = 0;
    longTermCfgSPorts_ = 0;
    longTermCfgUPorts_ = 0;
    longTermCfgSPortElems_ = 0;
    longTermCfgUPortElems_ = 0;
    specChanCfgNumRxPorts_ = 0;
    specChanCfgNumTxPorts_ = 0;
    specChanCfgNumRb_ = 0;
    specBatchCfgNumRb_ = 0;
    reduceBatchCfgNLinks_ = 0;
    reduceBatchCfgNumRb_ = 0;
    reduceBatchCfgNSlots_ = 0;
    // Drop the scratch buffers themselves as well: an uncached REM chunk of 4096
    // 128x128-element links sizes channelMatrixBuf_ at ~4 GB, and nothing in a
    // simulation needs that between chunks.
    dropBuffer(matFieldPreBuf_);
    dropBuffer(channelMatrixBuf_);
    dropBuffer(longTermOutBuf_);
    dropBuffer(specChanOutBuf_);
    dropBuffer(specChanStagingBuf_);
    dropBuffer(reduceBatchOutBuf_);
    dropBuffer(reduceBatchStagingBuf_);
    dropBuffer(powBatchOutBuf_);
    dropBuffer(powBatchStagingBuf_);
    {
        wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
        ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
        SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    }
    waitIdle();
}

wgpu::BindGroup
SlsChanWgpu::emptyBg(wgpu::ComputePipeline& pip, uint32_t slot)
{
    wgpu::BindGroupDescriptor d = wgpu::Default;
    d.layout = pip.getBindGroupLayout(slot);
    d.entryCount = 0;
    d.entries = nullptr;
    return device_.createBindGroup(d);
}

bool
SlsChanWgpu::isDead()
{
    WGPUBufferDescriptor probeDesc{};
    probeDesc.size = 4;
    probeDesc.usage = WGPUBufferUsage_CopyDst;

    WGPUBuffer probe = wgpuDeviceCreateBuffer(device_, &probeDesc);
    if (probe)
    {
        SLS_LOG("Device alive\n");
        return false;
    }
    else
    {
        SLS_LOG("Device dead\n");
        return true;
    }
}

std::vector<ClusterParamsGpu>
SlsChanWgpu::readClusterParams(uint32_t nSite, uint32_t nUT)
{
    assert(clusterParamsBuf_ && "call calClusterRay before readClusterParams");

    const uint64_t sz = uint64_t(nSite) * nUT * sizeof(ClusterParamsGpu);
    // Reuse a persistent staging buffer to avoid per-call D3D12 READBACK
    // heap allocation overhead.
    if (!clusterParamsStagingBuf_ || clusterParamsStagingBuf_.getSize() < sz)
    {
        dropBuffer(clusterParamsStagingBuf_);
        clusterParamsStagingBuf_ =
            makeBuffer(sz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }

    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(clusterParamsBuf_, 0, clusterParamsStagingBuf_, 0, sz);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();

    return mapReadBuffer<ClusterParamsGpu>(clusterParamsStagingBuf_, sz);
}

// -- downloadClusterOutputsPacked ---------------------------------------------
// Download the full clusterOutputsBuf_ in one shot.  The caller slices the
// five per-ray sub-arrays (XPR, AoA, AoD, ZoA, ZoD) from the returned flat
// vector using the kPackedOff* / kMaxCr constants -- one GPU readback replaces
// the five that readXpr/readPhiNm*/readTheta* would each issue independently.
std::vector<float>
SlsChanWgpu::downloadClusterOutputsPacked()
{
    if (!clusterOutputsBuf_)
    {
        return {};
    }

    const uint64_t totalBytes = clusterOutputsBuf_.getSize();
    // Reuse persistent staging to avoid per-call D3D12 READBACK heap alloc.
    if (!clusterOutputsStagingBuf_ || clusterOutputsStagingBuf_.getSize() < totalBytes)
    {
        dropBuffer(clusterOutputsStagingBuf_);
        clusterOutputsStagingBuf_ =
            makeBuffer(totalBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }

    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(clusterOutputsBuf_, 0, clusterOutputsStagingBuf_, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();

    return mapReadBuffer<float>(clusterOutputsStagingBuf_, totalBytes);
}

// -- readAllClusterData --------------------------------------------------------
// Submit one encoder with both copies (clusterParamsBuf_ and
// clusterOutputsBuf_), wait once, then map both staging buffers.  Compared to
// calling readClusterParams() + downloadClusterOutputsPacked() sequentially
// this saves one GPU submission round-trip (and thus one D3D12 fence wait).
SlsChanWgpu::AllClusterData
SlsChanWgpu::readAllClusterData(uint32_t nSite, uint32_t nUT)
{
    assert(clusterParamsBuf_ && "call calClusterRay before readAllClusterData");

    const uint64_t cpSz = uint64_t(nSite) * nUT * sizeof(ClusterParamsGpu);
    const uint64_t coSz = clusterOutputsBuf_ ? clusterOutputsBuf_.getSize() : 0u;

    if (!clusterParamsStagingBuf_ || clusterParamsStagingBuf_.getSize() < cpSz)
    {
        dropBuffer(clusterParamsStagingBuf_);
        clusterParamsStagingBuf_ =
            makeBuffer(cpSz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    if (coSz > 0 && (!clusterOutputsStagingBuf_ || clusterOutputsStagingBuf_.getSize() < coSz))
    {
        dropBuffer(clusterOutputsStagingBuf_);
        clusterOutputsStagingBuf_ =
            makeBuffer(coSz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }

    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(clusterParamsBuf_, 0, clusterParamsStagingBuf_, 0, cpSz);
    if (coSz > 0)
    {
        enc.copyBufferToBuffer(clusterOutputsBuf_, 0, clusterOutputsStagingBuf_, 0, coSz);
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();

    AllClusterData result;
    {
        SLS_PHASE_SCOPE("WGPU::MapClusterParams");
        result.clusterParams = mapReadBuffer<ClusterParamsGpu>(clusterParamsStagingBuf_, cpSz);
    }
    if (coSz > 0)
    {
        SLS_PHASE_SCOPE("WGPU::MapClusterOutputs");
        result.packedOutputs = mapReadBuffer<float>(clusterOutputsStagingBuf_, coSz);
    }
    return result;
}

std::vector<uint32_t>
SlsChanWgpu::readCirNtaps()
{
    assert(cirOutputsPackedBuf_ && "call generateCIR before readCirNtaps");
    // cirNtaps region starts at (cirCoe + cirNormDelay) bytes; size is
    // nActiveLinks * 4 (one u32 per link). cirPackedNLinks_ snapshots
    // the active-link count from the last generateCIR call.
    const uint64_t cirCoeU32PerLink = cirPackedStrideU32_ > 25u ? (cirPackedStrideU32_ - 25u) : 0u;
    const uint64_t cirCoeBytes = uint64_t(cirPackedNLinks_) * cirCoeU32PerLink * 4u;
    const uint64_t normDelayBytes = uint64_t(cirPackedNLinks_) * 24u * 4u;
    const uint64_t sz = uint64_t(cirPackedNLinks_) * 4u;
    wgpu::Buffer staging = makeBuffer(sz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(cirOutputsPackedBuf_, cirCoeBytes + normDelayBytes, staging, 0, sz);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBuffer<uint32_t>(staging, sz);
}

std::vector<float>
SlsChanWgpu::readCirDebug(uint32_t /*nActiveLinks*/)
{
    // cir_dbg was removed in the SSBO-pack refactor (Dawn 10/stage
    // limit). Return empty so existing callers' `if (!dbg.empty())`
    // guards skip the diagnostic block cleanly.
    return {};
}

namespace
{
// Mirrors PACKED_OFF_* / PACKED_LINK_STRIDE in calClusterRay() above
// and in three-gpp-channel-model-wgpu.wgsl. These describe how the six per-link f32
// arrays are laid out inside clusterOutputsBuf_ -- they must stay
// in sync across the three places (calClusterRay alloc, WGSL
// constants, here).
constexpr uint32_t kPackedOffXpr = 0u;
constexpr uint32_t kPackedOffRndp = 400u;
constexpr uint32_t kPackedOffAoA = 2000u;
constexpr uint32_t kPackedOffAoD = 2400u;
constexpr uint32_t kPackedOffZoA = 2800u;
constexpr uint32_t kPackedOffZoD = 3200u;
constexpr uint32_t kPackedLinkStride = 3600u;
constexpr uint32_t kMaxCr = 400u; // MAX_CLUSTERS * MAX_RAYS

} // namespace

// Slice one of the six per-link sub-views out of the packed
// cluster-output buffer into a flat std::vector<float>. Each
// sub-view is `perLinkLen` f32 per link (400 for the angle /
// xpr arrays, 1600 for randomPhases), and lives at byte
// offset `linkOff*sizeof(float)` inside each link's
// kPackedLinkStride-f32 slab.
std::vector<float>
SlsChanWgpu::sliceClusterOutput(uint32_t linkOffF32, uint32_t perLinkLenF32)
{
    if (!clusterOutputsBuf_)
    {
        return {};
    }
    const uint64_t totalBytes = clusterOutputsBuf_.getSize();
    const uint64_t totalF32 = totalBytes / sizeof(float);
    assert(totalF32 % kPackedLinkStride == 0u &&
           "clusterOutputsBuf_ size is not a multiple of kPackedLinkStride");
    const uint64_t nLinks = totalF32 / kPackedLinkStride;

    // Copy the whole buffer to host (one mapAsync round-trip) and
    // gather. Simpler than a per-link copyBufferToBuffer chain and
    // dwarfed by the actual GPU work for any meaningful nLinks.
    wgpu::Buffer staging =
        makeBuffer(totalBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(clusterOutputsBuf_, 0, staging, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    auto whole = mapReadBuffer<float>(staging, totalBytes);

    std::vector<float> out(static_cast<size_t>(nLinks) * perLinkLenF32);
    for (uint64_t l = 0; l < nLinks; ++l)
    {
        const float* src = whole.data() + l * kPackedLinkStride + linkOffF32;
        float* dst = out.data() + l * perLinkLenF32;
        std::memcpy(dst, src, perLinkLenF32 * sizeof(float));
    }
    return out;
}

std::vector<float>
SlsChanWgpu::readXpr()
{
    return sliceClusterOutput(kPackedOffXpr, kMaxCr);
}

std::vector<float>
SlsChanWgpu::readPhiNmAoA()
{
    return sliceClusterOutput(kPackedOffAoA, kMaxCr);
}

std::vector<float>
SlsChanWgpu::readPhiNmAoD()
{
    return sliceClusterOutput(kPackedOffAoD, kMaxCr);
}

std::vector<float>
SlsChanWgpu::readThetaNmZOA()
{
    return sliceClusterOutput(kPackedOffZoA, kMaxCr);
}

std::vector<float>
SlsChanWgpu::readThetaNmZOD()
{
    return sliceClusterOutput(kPackedOffZoD, kMaxCr);
}

// -- genChannelMatrix -----------------------------------------------------------
// Dispatch gen_channel_matrix_kernel. Reads cluster-ray angles from
// clusterOutputsBuf_ (written by calClusterRay) and writes the full
// per-link H[u,s,n] matrix into channelMatrixBuf_ (uSize*sSize*kMatMaxPages
// complex floats per link). activeLinkBuf_ must be set before calling.
void
SlsChanWgpu::genChannelMatrix(const std::vector<ActiveLink>& activeLinks,
                              uint32_t nActiveLinks,
                              uint32_t uSize,
                              uint32_t sSize,
                              uint32_t numOverallCluster,
                              uint32_t numReducedCluster,
                              uint32_t nRays,
                              uint8_t cluster1st,
                              uint8_t cluster2nd)
{
    assert(linkParamsBuf_ && "call calLinkParam before genChannelMatrix");
    assert(clusterParamsBuf_ && "call calClusterRay before genChannelMatrix");
    assert(clusterOutputsBuf_ && "call calClusterRay before genChannelMatrix");
    assert(activeLinkBuf_ && "call uploadActiveLinkBuf before genChannelMatrix");

    if (!channelMatrixPipeline_)
    {
        channelMatrixPipeline_ = makePipeline("gen_channel_matrix_kernel");
        assert(channelMatrixPipeline_ &&
               "missing gen_channel_matrix_kernel in WGSL (or backend can't compile it)");
    }
    if (!matFieldPrePipeline_)
    {
        matFieldPrePipeline_ = makePipeline("mat_field_precompute_kernel");
        assert(matFieldPrePipeline_ && "missing mat_field_precompute_kernel in WGSL");
    }
    // Field-precompute buffer: 481 cluster-ray slots x MAT_FIELD_PRE_STRIDE(=11)
    // vec2f per link (4 field components + 7 ray-invariant geometry/polarisation).
    const uint64_t fpBytes = uint64_t(nActiveLinks) * 481u * 11u * sizeof(float) * 2;
    if (!matFieldPreBuf_ || matFieldPreCfgNLinks_ < nActiveLinks)
    {
        dropBuffer(matFieldPreBuf_);
        matFieldPreBuf_ = makeBuffer(fpBytes, WGPUBufferUsage_Storage);
        matFieldPreCfgNLinks_ = nActiveLinks;
    }

    // (Re)alloc output buffer if shape changed. Sized for the maximum page
    // count (kMatMaxPages) so the kernel doesn't have to special-case the
    // strongest-2 subcluster split.
    const uint64_t perLink = uint64_t(uSize) * sSize * kMatMaxPages * sizeof(float) * 2;
    const uint64_t totalBytes = perLink * nActiveLinks;
    if (!channelMatrixBuf_ || channelMatrixCfgUSize_ != uSize || channelMatrixCfgSSize_ != sSize ||
        channelMatrixCfgNLinks_ < nActiveLinks)
    {
        dropBuffer(channelMatrixBuf_);
        channelMatrixBuf_ =
            makeBuffer(totalBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        channelMatrixCfgUSize_ = uSize;
        channelMatrixCfgSSize_ = sSize;
        channelMatrixCfgNLinks_ = nActiveLinks;
    }

    struct MatDispUni
    {
        uint32_t nActiveLinks;
        uint32_t nOverallCluster;
        uint32_t uSize;
        uint32_t sSize;
        uint32_t nRays;
        uint32_t _pad0;
        uint32_t _pad1;
        uint32_t _pad2;
        float lambda0;
        float _pad3;
        float _pad4;
        float _pad5;
    };

    // cluster1st/cluster2nd/numReducedCluster are no longer carried in the
    // uniform -- the kernel reads them per-link from ClusterParams.
    (void)numReducedCluster;
    (void)cluster1st;
    (void)cluster2nd;
    const float lambda0 = centerFreqHzCache_ > 0.0f
                              ? 3.0e8f / centerFreqHzCache_ /* 3e8 matches the CPU model's lambda */
                              : 0.0f;
    MatDispUni du{nActiveLinks,
                  numOverallCluster,
                  uSize,
                  sSize,
                  nRays,
                  0u,
                  0u,
                  0u,
                  lambda0,
                  0.0f,
                  0.0f,
                  0.0f};
    if (!matrixDispatchBuf_)
    {
        dropBuffer(matrixDispatchBuf_);
        matrixDispatchBuf_ =
            makeBuffer(sizeof(du),
                       WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(matrixDispatchBuf_, 0, &du, sizeof(du));

    std::vector<wgpu::BindGroupEntry> entries(11, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    // Bindings 30-41 chosen to avoid clashing with the LSP kernels'
    // group(0) bindings (0..15). See three-gpp-channel-model-wgpu.wgsl for the matching
    // declarations.
    E(0, 30, matrixDispatchBuf_, sizeof(du));
    E(1, 31, linkParamsBuf_);
    E(2, 32, clusterParamsBuf_);
    E(3, 33, clusterOutputsBuf_);
    E(4, 34, activeLinkBuf_);
    E(5, 35, ssCellParamsBuf_);
    E(6, 36, ssUtParamsBuf_);
    E(7, 37, antPanelConfigBuf_);
    E(8, 38, antThetaBuf_); // combined [theta | phi] table
    E(9, 40, channelMatrixBuf_);
    E(10, 41, matFieldPreBuf_);

    // Both kernels statically reference the same binding set, so the same
    // entry list builds a bind group for each pipeline's auto layout.
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    wgpu::BindGroupLayout bgLayout3 = channelMatrixPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout3Release(bgLayout3);
    bgd.layout = bgLayout3;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg0 = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bg0Release(bg0);
    wgpu::BindGroupLayout bgLayout4 = matFieldPrePipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout4Release(bgLayout4);
    bgd.layout = bgLayout4;
    wgpu::BindGroup bgFp = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgFpRelease(bgFp);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    {
        // Field precompute: one thread per (link, cluster-ray) slot. The
        // implicit barrier between passes makes the writes visible to the
        // matrix kernel below.
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(matFieldPrePipeline_);
        pass.setBindGroup(0u, bgFp, (size_t)0, nullptr);
        pass.dispatchWorkgroups((nActiveLinks * 481u + 63u) / 64u, 1u, 1u);
        pass.end();
    }
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(channelMatrixPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    // workgroup_size = (64, 1, 1)
    // dispatch z = ceil(uSize*sSize / 64)
    const uint32_t usThreads = uSize * sSize;
    const uint32_t usGroups = (usThreads + 63u) / 64u;
    pass.dispatchWorkgroups(nActiveLinks, numOverallCluster, usGroups);
    pass.end();
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    (void)activeLinks; // bound via activeLinkBuf_ from uploadActiveLinkBuf
}

std::vector<std::complex<float>>
SlsChanWgpu::readChannelMatrix(uint32_t nLinks, uint32_t uSize, uint32_t sSize)
{
    const uint64_t totalBytes =
        uint64_t(nLinks) * uSize * sSize * kMatMaxPages * sizeof(std::complex<float>);
    std::vector<std::complex<float>> result(totalBytes / sizeof(std::complex<float>));
    if (!readChannelMatrixInto(nLinks, uSize, sSize, result.data()))
    {
        return {};
    }
    return result;
}

bool
SlsChanWgpu::readChannelMatrixInto(uint32_t nLinks,
                                   uint32_t uSize,
                                   uint32_t sSize,
                                   std::complex<float>* dst)
{
    if (!channelMatrixBuf_)
    {
        return false;
    }
    const uint64_t totalBytes =
        uint64_t(nLinks) * uSize * sSize * kMatMaxPages * sizeof(std::complex<float>);
    assert(channelMatrixBuf_.getSize() >= totalBytes);
    if (!channelMatrixStagingBuf_ || channelMatrixStagingBuf_.getSize() < totalBytes)
    {
        dropBuffer(channelMatrixStagingBuf_);
        channelMatrixStagingBuf_ =
            makeBuffer(totalBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(channelMatrixBuf_, 0, channelMatrixStagingBuf_, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBufferInto(channelMatrixStagingBuf_, totalBytes, dst);
}

// -- gen_long_term_kernel -------------------------------------------------
void
SlsChanWgpu::genLongTerm(uint32_t nActiveLinks,
                         uint32_t uSize,
                         uint32_t sSize,
                         uint32_t sPorts,
                         uint32_t uPorts,
                         uint32_t sPortElems,
                         uint32_t uPortElems,
                         uint32_t sElemsPerPort,
                         uint32_t uElemsPerPort,
                         uint32_t sIncVal,
                         uint32_t uIncVal,
                         const std::vector<std::complex<float>>& sWFlat,
                         const std::vector<std::complex<float>>& uWFlat,
                         const std::vector<uint32_t>& startS,
                         const std::vector<uint32_t>& startU)
{
    genLongTerm(nActiveLinks,
                uSize,
                sSize,
                sPorts,
                uPorts,
                sPortElems,
                uPortElems,
                sElemsPerPort,
                uElemsPerPort,
                sIncVal,
                uIncVal,
                sWFlat.data(),
                sWFlat.size(),
                uWFlat.data(),
                uWFlat.size(),
                startS,
                startU);
}

void
SlsChanWgpu::genLongTerm(uint32_t nActiveLinks,
                         uint32_t uSize,
                         uint32_t sSize,
                         uint32_t sPorts,
                         uint32_t uPorts,
                         uint32_t sPortElems,
                         uint32_t uPortElems,
                         uint32_t sElemsPerPort,
                         uint32_t uElemsPerPort,
                         uint32_t sIncVal,
                         uint32_t uIncVal,
                         const std::complex<float>* sWData,
                         size_t sWLen,
                         const std::complex<float>* uWData,
                         size_t uWLen,
                         const std::vector<uint32_t>& startS,
                         const std::vector<uint32_t>& startU)
{
    assert(channelMatrixBuf_ && "genLongTerm requires genChannelMatrix to have run first");
    assert(sWLen == size_t(nActiveLinks) * sPortElems);
    assert(uWLen == size_t(nActiveLinks) * uPortElems);
    assert(startS.size() == sPorts);
    assert(startU.size() == uPorts);

    if (!longTermPipeline_)
    {
        longTermPipeline_ = makePipeline("gen_long_term_kernel");
        assert(longTermPipeline_ &&
               "missing gen_long_term_kernel in WGSL (or backend can't compile it)");
    }

    // (Re)alloc output buffer if shape changed.
    const uint64_t outBytes =
        uint64_t(nActiveLinks) * sPorts * uPorts * kMatMaxPages * sizeof(float) * 2;
    if (!longTermOutBuf_ || longTermCfgNLinks_ < nActiveLinks || longTermCfgSPorts_ != sPorts ||
        longTermCfgUPorts_ != uPorts)
    {
        // CopyDst is needed so uploadLongTermBatch can writeBuffer into
        // this same buffer for the chunked spec-batch pass.
        dropBuffer(longTermOutBuf_);
        longTermOutBuf_ =
            makeBuffer(outBytes,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
        longTermCfgNLinks_ = nActiveLinks;
        longTermCfgSPorts_ = sPorts;
        longTermCfgUPorts_ = uPorts;
    }
    const uint64_t sWBytes = sWLen * sizeof(float) * 2;
    const uint64_t uWBytes = uWLen * sizeof(float) * 2;
    if (!longTermSWBuf_ || longTermSWBuf_.getSize() < sWBytes)
    {
        dropBuffer(longTermSWBuf_);
        longTermSWBuf_ = makeBuffer(sWBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermSWBuf_, 0, sWData, sWBytes);
    if (!longTermUWBuf_ || longTermUWBuf_.getSize() < uWBytes)
    {
        dropBuffer(longTermUWBuf_);
        longTermUWBuf_ = makeBuffer(uWBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermUWBuf_, 0, uWData, uWBytes);
    const uint64_t startSBytes = startS.size() * sizeof(uint32_t);
    if (!longTermStartSBuf_ || longTermStartSBuf_.getSize() < startSBytes)
    {
        dropBuffer(longTermStartSBuf_);
        longTermStartSBuf_ =
            makeBuffer(startSBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermStartSBuf_, 0, startS.data(), startSBytes);
    const uint64_t startUBytes = startU.size() * sizeof(uint32_t);
    if (!longTermStartUBuf_ || longTermStartUBuf_.getSize() < startUBytes)
    {
        dropBuffer(longTermStartUBuf_);
        longTermStartUBuf_ =
            makeBuffer(startUBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermStartUBuf_, 0, startU.data(), startUBytes);

    struct LongTermDispUni
    {
        uint32_t nActiveLinks;
        uint32_t uSize;
        uint32_t sSize;
        uint32_t nPages;
        uint32_t sPorts;
        uint32_t uPorts;
        uint32_t sPortElems;
        uint32_t uPortElems;
        uint32_t sElemsPerPort;
        uint32_t uElemsPerPort;
        uint32_t sIncVal;
        uint32_t uIncVal;
    } du{nActiveLinks,
         uSize,
         sSize,
         kMatMaxPages,
         sPorts,
         uPorts,
         sPortElems,
         uPortElems,
         sElemsPerPort,
         uElemsPerPort,
         sIncVal,
         uIncVal};

    if (!longTermDispatchBuf_)
    {
        dropBuffer(longTermDispatchBuf_);
        longTermDispatchBuf_ =
            makeBuffer(sizeof(du),
                       WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermDispatchBuf_, 0, &du, sizeof(du));

    auto layout0 = longTermPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layout0Release(layout0);
    std::vector<wgpu::BindGroupEntry> entries(7, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 50, longTermDispatchBuf_, sizeof(du));
    E(1, 51, channelMatrixBuf_);
    E(2, 52, longTermSWBuf_);
    E(3, 53, longTermUWBuf_);
    E(4, 54, longTermStartSBuf_);
    E(5, 55, longTermStartUBuf_);
    E(6, 56, longTermOutBuf_);

    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout0;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg0 = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bg0Release(bg0);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(longTermPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    // workgroup_size = (64, 1, 1)
    // total threads = nActiveLinks * uPorts * sPorts * kMatMaxPages
    const uint64_t total = uint64_t(nActiveLinks) * sPorts * uPorts * kMatMaxPages;
    const uint32_t groups = static_cast<uint32_t>((total + 63u) / 64u);
    pass.dispatchWorkgroups(groups, 1u, 1u);
    pass.end();
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    longTermCfgSPortElems_ = sPortElems;
    longTermCfgUPortElems_ = uPortElems;
}

std::vector<std::complex<float>>
SlsChanWgpu::readLongTerm(uint32_t nLinks, uint32_t sPorts, uint32_t uPorts)
{
    const uint64_t totalBytes =
        uint64_t(nLinks) * sPorts * uPorts * kMatMaxPages * sizeof(std::complex<float>);
    std::vector<std::complex<float>> result(totalBytes / sizeof(std::complex<float>));
    if (!readLongTermInto(nLinks, sPorts, uPorts, result.data()))
    {
        return {};
    }
    return result;
}

bool
SlsChanWgpu::readLongTermInto(uint32_t nLinks,
                              uint32_t sPorts,
                              uint32_t uPorts,
                              std::complex<float>* dst)
{
    if (!longTermOutBuf_)
    {
        return false;
    }
    const uint64_t totalBytes =
        uint64_t(nLinks) * sPorts * uPorts * kMatMaxPages * sizeof(std::complex<float>);
    assert(longTermOutBuf_.getSize() >= totalBytes);
    if (!longTermStagingBuf_ || longTermStagingBuf_.getSize() < totalBytes)
    {
        dropBuffer(longTermStagingBuf_);
        longTermStagingBuf_ =
            makeBuffer(totalBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(longTermOutBuf_, 0, longTermStagingBuf_, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBufferInto(longTermStagingBuf_, totalBytes, dst);
}

bool
SlsChanWgpu::genChannelMatrixAndLongTermFused(uint32_t nActiveLinks,
                                              uint32_t uSize,
                                              uint32_t sSize,
                                              uint32_t numOverallCluster,
                                              uint32_t nRays,
                                              uint32_t sPorts,
                                              uint32_t uPorts,
                                              uint32_t sPortElems,
                                              uint32_t uPortElems,
                                              uint32_t sElemsPerPort,
                                              uint32_t uElemsPerPort,
                                              uint32_t sIncVal,
                                              uint32_t uIncVal,
                                              const std::complex<float>* sWData,
                                              size_t sWLen,
                                              const std::complex<float>* uWData,
                                              size_t uWLen,
                                              const std::vector<uint32_t>& startS,
                                              const std::vector<uint32_t>& startU,
                                              std::complex<float>* cmDst,
                                              std::complex<float>* ltDst)
{
    // -- Part 1: genChannelMatrix buffer alloc + uniform upload ----------
    assert(linkParamsBuf_ && "call calLinkParam before genChannelMatrixAndLongTermFused");
    assert(clusterParamsBuf_ && "call calClusterRay before genChannelMatrixAndLongTermFused");
    assert(clusterOutputsBuf_ && "call calClusterRay before genChannelMatrixAndLongTermFused");
    assert(activeLinkBuf_ && "call uploadActiveLinkBuf before genChannelMatrixAndLongTermFused");

    if (!channelMatrixPipeline_)
    {
        channelMatrixPipeline_ = makePipeline("gen_channel_matrix_kernel");
        assert(channelMatrixPipeline_ && "missing gen_channel_matrix_kernel in WGSL");
    }
    if (!matFieldPrePipeline_)
    {
        matFieldPrePipeline_ = makePipeline("mat_field_precompute_kernel");
        assert(matFieldPrePipeline_ && "missing mat_field_precompute_kernel in WGSL");
    }
    if (!matFieldPreBuf_ || matFieldPreCfgNLinks_ < nActiveLinks)
    {
        // 481 cluster-ray slots x MAT_FIELD_PRE_STRIDE(=11) vec2f per link.
        dropBuffer(matFieldPreBuf_);
        matFieldPreBuf_ = makeBuffer(uint64_t(nActiveLinks) * 481u * 11u * sizeof(float) * 2,
                                     WGPUBufferUsage_Storage);
        matFieldPreCfgNLinks_ = nActiveLinks;
    }
    if (!longTermPipeline_)
    {
        longTermPipeline_ = makePipeline("gen_long_term_kernel");
        assert(longTermPipeline_ && "missing gen_long_term_kernel in WGSL");
    }

    // channelMatrixBuf_ alloc
    const uint64_t cmBytesPerLink = uint64_t(uSize) * sSize * kMatMaxPages * sizeof(float) * 2;
    const uint64_t cmTotalBytes = cmBytesPerLink * nActiveLinks;
    if (!channelMatrixBuf_ || channelMatrixCfgUSize_ != uSize || channelMatrixCfgSSize_ != sSize ||
        channelMatrixCfgNLinks_ < nActiveLinks)
    {
        dropBuffer(channelMatrixBuf_);
        channelMatrixBuf_ =
            makeBuffer(cmTotalBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        channelMatrixCfgUSize_ = uSize;
        channelMatrixCfgSSize_ = sSize;
        channelMatrixCfgNLinks_ = nActiveLinks;
    }

    // genChannelMatrix uniform
    struct MatDispUni
    {
        uint32_t nActiveLinks;
        uint32_t nOverallCluster;
        uint32_t uSize;
        uint32_t sSize;
        uint32_t nRays;
        uint32_t _pad0, _pad1, _pad2;
        float lambda0;
        float _pad3, _pad4, _pad5;
    };

    const float lambda0 = centerFreqHzCache_ > 0.0f
                              ? 3.0e8f / centerFreqHzCache_ /* 3e8 matches the CPU model's lambda */
                              : 0.0f;
    MatDispUni mdu{nActiveLinks,
                   numOverallCluster,
                   uSize,
                   sSize,
                   nRays,
                   0u,
                   0u,
                   0u,
                   lambda0,
                   0.0f,
                   0.0f,
                   0.0f};
    if (!matrixDispatchBuf_)
    {
        dropBuffer(matrixDispatchBuf_);
        matrixDispatchBuf_ =
            makeBuffer(sizeof(mdu),
                       WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(matrixDispatchBuf_, 0, &mdu, sizeof(mdu));

    // -- Part 2: genLongTerm buffer alloc + weight uploads ---------------
    assert(sWLen == size_t(nActiveLinks) * sPortElems);
    assert(uWLen == size_t(nActiveLinks) * uPortElems);
    assert(startS.size() == sPorts);
    assert(startU.size() == uPorts);

    // longTermOutBuf_ alloc
    const uint64_t ltTotalBytes =
        uint64_t(nActiveLinks) * sPorts * uPorts * kMatMaxPages * sizeof(float) * 2;
    if (!longTermOutBuf_ || longTermCfgNLinks_ < nActiveLinks || longTermCfgSPorts_ != sPorts ||
        longTermCfgUPorts_ != uPorts)
    {
        dropBuffer(longTermOutBuf_);
        longTermOutBuf_ =
            makeBuffer(ltTotalBytes,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
        longTermCfgNLinks_ = nActiveLinks;
        longTermCfgSPorts_ = sPorts;
        longTermCfgUPorts_ = uPorts;
    }

    // weight buffers
    const uint64_t sWBytes = sWLen * sizeof(float) * 2;
    const uint64_t uWBytes = uWLen * sizeof(float) * 2;
    if (!longTermSWBuf_ || longTermSWBuf_.getSize() < sWBytes)
    {
        dropBuffer(longTermSWBuf_);
        longTermSWBuf_ = makeBuffer(sWBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermSWBuf_, 0, sWData, sWBytes);
    if (!longTermUWBuf_ || longTermUWBuf_.getSize() < uWBytes)
    {
        dropBuffer(longTermUWBuf_);
        longTermUWBuf_ = makeBuffer(uWBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermUWBuf_, 0, uWData, uWBytes);

    const uint64_t startSBytes = startS.size() * sizeof(uint32_t);
    if (!longTermStartSBuf_ || longTermStartSBuf_.getSize() < startSBytes)
    {
        dropBuffer(longTermStartSBuf_);
        longTermStartSBuf_ =
            makeBuffer(startSBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermStartSBuf_, 0, startS.data(), startSBytes);
    const uint64_t startUBytes = startU.size() * sizeof(uint32_t);
    if (!longTermStartUBuf_ || longTermStartUBuf_.getSize() < startUBytes)
    {
        dropBuffer(longTermStartUBuf_);
        longTermStartUBuf_ =
            makeBuffer(startUBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermStartUBuf_, 0, startU.data(), startUBytes);

    // longTerm uniform
    struct LongTermDispUni
    {
        uint32_t nActiveLinks;
        uint32_t uSize;
        uint32_t sSize;
        uint32_t nPages;
        uint32_t sPorts;
        uint32_t uPorts;
        uint32_t sPortElems;
        uint32_t uPortElems;
        uint32_t sElemsPerPort;
        uint32_t uElemsPerPort;
        uint32_t sIncVal;
        uint32_t uIncVal;
    } ldu{nActiveLinks,
          uSize,
          sSize,
          kMatMaxPages,
          sPorts,
          uPorts,
          sPortElems,
          uPortElems,
          sElemsPerPort,
          uElemsPerPort,
          sIncVal,
          uIncVal};

    if (!longTermDispatchBuf_)
    {
        dropBuffer(longTermDispatchBuf_);
        longTermDispatchBuf_ =
            makeBuffer(sizeof(ldu),
                       WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(longTermDispatchBuf_, 0, &ldu, sizeof(ldu));
    longTermCfgSPortElems_ = sPortElems;
    longTermCfgUPortElems_ = uPortElems;

    // -- Part 3: staging buffer alloc ------------------------------------
    // The channel-matrix staging buffer + readback are only needed when the
    // caller wants the per-element matrix (cmDst != nullptr). The lite
    // uncached/REM path passes cmDst == nullptr: channelMatrixBuf_ is still
    // generated on the GPU (genLongTerm reads it) but never copied to the host.
    if (cmDst && (!channelMatrixStagingBuf_ || channelMatrixStagingBuf_.getSize() < cmTotalBytes))
    {
        dropBuffer(channelMatrixStagingBuf_);
        channelMatrixStagingBuf_ =
            makeBuffer(cmTotalBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    if (!longTermStagingBuf_ || longTermStagingBuf_.getSize() < ltTotalBytes)
    {
        dropBuffer(longTermStagingBuf_);
        longTermStagingBuf_ =
            makeBuffer(ltTotalBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }

    // -- Part 4: build bind groups ----------------------------------------
    std::vector<wgpu::BindGroupEntry> cmEntries(11, wgpu::Default);
    {
        auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
            cmEntries[i].binding = b;
            cmEntries[i].buffer = buf;
            cmEntries[i].offset = 0;
            cmEntries[i].size = sz;
        };
        E(0, 30, matrixDispatchBuf_, sizeof(mdu));
        E(1, 31, linkParamsBuf_);
        E(2, 32, clusterParamsBuf_);
        E(3, 33, clusterOutputsBuf_);
        E(4, 34, activeLinkBuf_);
        E(5, 35, ssCellParamsBuf_);
        E(6, 36, ssUtParamsBuf_);
        E(7, 37, antPanelConfigBuf_);
        E(8, 38, antThetaBuf_); // combined [theta | phi] table
        E(9, 40, channelMatrixBuf_);
        E(10, 41, matFieldPreBuf_);
    }
    wgpu::BindGroupDescriptor cmBgd = wgpu::Default;
    wgpu::BindGroupLayout bgLayout5 = channelMatrixPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout5Release(bgLayout5);
    cmBgd.layout = bgLayout5;
    cmBgd.entryCount = static_cast<uint32_t>(cmEntries.size());
    cmBgd.entries = cmEntries.data();
    wgpu::BindGroup cmBG = device_.createBindGroup(cmBgd);
    ScopedRelease<wgpu::BindGroup> cmBGRelease(cmBG);
    wgpu::BindGroupLayout bgLayout6 = matFieldPrePipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout6Release(bgLayout6);
    cmBgd.layout = bgLayout6;
    wgpu::BindGroup fpBG = device_.createBindGroup(cmBgd);
    ScopedRelease<wgpu::BindGroup> fpBGRelease(fpBG);

    auto ltLayout = longTermPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> ltLayoutRelease(ltLayout);
    std::vector<wgpu::BindGroupEntry> ltEntries(7, wgpu::Default);
    {
        auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
            ltEntries[i].binding = b;
            ltEntries[i].buffer = buf;
            ltEntries[i].offset = 0;
            ltEntries[i].size = sz;
        };
        E(0, 50, longTermDispatchBuf_, sizeof(ldu));
        E(1, 51, channelMatrixBuf_);
        E(2, 52, longTermSWBuf_);
        E(3, 53, longTermUWBuf_);
        E(4, 54, longTermStartSBuf_);
        E(5, 55, longTermStartUBuf_);
        E(6, 56, longTermOutBuf_);
    }
    wgpu::BindGroupDescriptor ltBgd = wgpu::Default;
    ltBgd.layout = ltLayout;
    ltBgd.entryCount = static_cast<uint32_t>(ltEntries.size());
    ltBgd.entries = ltEntries.data();
    wgpu::BindGroup ltBG = device_.createBindGroup(ltBgd);
    ScopedRelease<wgpu::BindGroup> ltBGRelease(ltBG);

    // -- Part 5: ONE encoder -- compute(CM) + copy(CM) + compute(LT) + copy(LT)
    // WebGPU guarantees execution order within an encoder; implicit storage
    // barriers between separate compute passes and copy commands ensure that
    // genChannelMatrix writes are visible to both the staging copy and to
    // genLongTerm's reads of channelMatrixBuf_.
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);

    // Compute pass 0: field precompute (one thread per (link, cluster-ray);
    // implicit barrier between passes makes the writes visible to pass 1).
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(matFieldPrePipeline_);
        pass.setBindGroup(0u, fpBG, (size_t)0, nullptr);
        pass.dispatchWorkgroups((nActiveLinks * 481u + 63u) / 64u, 1u, 1u);
        pass.end();
    }

    // Compute pass 1: gen_channel_matrix_kernel
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(channelMatrixPipeline_);
        pass.setBindGroup(0u, cmBG, (size_t)0, nullptr);
        const uint32_t usGroups = (uSize * sSize + 63u) / 64u;
        pass.dispatchWorkgroups(nActiveLinks, numOverallCluster, usGroups);
        pass.end();
    }

    // Copy channelMatrixBuf_ to staging (implicit barrier after compute pass
    // ensures channelMatrix writes are flushed before this copy reads them).
    // Skipped when cmDst == nullptr (lite uncached/REM path) -- genLongTerm
    // below still reads channelMatrixBuf_ directly on the GPU.
    if (cmDst)
    {
        enc.copyBufferToBuffer(channelMatrixBuf_, 0, channelMatrixStagingBuf_, 0, cmTotalBytes);
    }

    // Compute pass 2: gen_long_term_kernel (reads channelMatrixBuf_ which was
    // written by pass 1; implicit barrier before this pass guarantees ordering)
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(longTermPipeline_);
        pass.setBindGroup(0u, ltBG, (size_t)0, nullptr);
        const uint64_t ltTotal = uint64_t(nActiveLinks) * sPorts * uPorts * kMatMaxPages;
        pass.dispatchWorkgroups(static_cast<uint32_t>((ltTotal + 63u) / 64u), 1u, 1u);
        pass.end();
    }

    // Copy longTermOutBuf_ to staging
    enc.copyBufferToBuffer(longTermOutBuf_, 0, longTermStagingBuf_, 0, ltTotalBytes);

    // ONE submit + ONE waitIdle instead of 4
    assert(!isDead());
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();

    // Map both staging buffers (uses Dawn waitAny, not counted as WaitIdle).
    // The channel-matrix readback is skipped when cmDst == nullptr.
    if (cmDst && !mapReadBufferInto(channelMatrixStagingBuf_, cmTotalBytes, cmDst))
    {
        return false;
    }
    return mapReadBufferInto(longTermStagingBuf_, ltTotalBytes, ltDst);
}

void
SlsChanWgpu::uploadLongTermBatch(const std::complex<float>* hostData,
                                 uint32_t nLinks,
                                 uint32_t sPorts,
                                 uint32_t uPorts,
                                 uint32_t nBeams)
{
    // Used by the chunked spec-batch path: chunk-1 read longTerm back
    // to the host; chunk-2 needs the same per-link slab visible to
    // gen_spec_batch_kernel as longTermOutBuf_, but the GPU buffer
    // was overwritten by the LAST chunk of gen_long_term. Re-uploading
    // from the host accumulator is far cheaper than re-running
    // gen_long_term per chunk in pass 2.
    const uint64_t bytes = uint64_t(nLinks) * sPorts * uPorts * kMatMaxPages *
                           std::max(nBeams, 1u) * sizeof(std::complex<float>);
    const bool needRealloc = !longTermOutBuf_ || longTermOutBuf_.getSize() < bytes;
    if (needRealloc)
    {
        dropBuffer(longTermOutBuf_);
        longTermOutBuf_ =
            makeBuffer(bytes,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
        // Only update capacity tracking when we actually reallocate; keeping
        // longTermCfgNLinks_ at the high-water mark prevents genLongTerm from
        // reallocating the buffer again on the next tick's first chunk.
        longTermCfgNLinks_ = nLinks;
        longTermCfgSPorts_ = sPorts;
        longTermCfgUPorts_ = uPorts;
    }
    queue_.writeBuffer(longTermOutBuf_, 0, hostData, bytes);
}

// -- deferred_spec_kernel (deferred-H flush) ------------------------------
uint64_t
SlsChanWgpu::chanRingCapElems()
{
    if (!device_)
    {
        return 0;
    }
    static const uint64_t capBytes = []() -> uint64_t {
        const char* e = std::getenv("MEZ_CHAN_CACHE_MB");
        const long v = e ? std::atol(e) : 0;
        return (v > 0 ? uint64_t(v) : 192ull) << 20;
    }();
    const uint64_t cap = std::min<uint64_t>(capBytes, m_maxGpuBuffer_);
    return cap / sizeof(std::complex<float>);
}

bool
SlsChanWgpu::ltGenDispatch(const std::vector<uint64_t>& chanUpOffsets,
                           const std::vector<uint32_t>& chanUpLens,
                           const std::vector<std::complex<float>>& chanUpArena,
                           const std::vector<uint32_t>& meta,
                           const std::vector<uint32_t>& maps,
                           const std::vector<std::complex<float>>& weights,
                           uint32_t nReq,
                           uint32_t maxClus,
                           const std::vector<ChanSlotSource>* devSources)
{
    if (!device_ || nReq == 0 || maxClus == 0 || (devSources && !devSources->empty()))
    {
        return false;
    }
    if (!lgPipeline_)
    {
        lgPipeline_ = makePipeline("lt_gen_kernel");
        if (!lgPipeline_)
        {
            return false;
        }
    }
    const uint64_t chanBytes = chanRingCapElems() * sizeof(std::complex<float>);
    if (!dhChanBuf_)
    {
        dropBuffer(dhChanBuf_);
        dhChanBuf_ = makeBuffer(chanBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        if (!dhChanBuf_)
        {
            return false;
        }
    }
    if (!dhLtCacheBuf_)
    {
        return false; // LT cache not created yet: nothing to write into
    }
    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(std::max<uint64_t>(bytes, 256), usage);
        }
        return static_cast<bool>(buf);
    };

    struct LgPar
    {
        uint32_t nReq, maxClus, pad0, pad1;
    } par{nReq, maxClus, 0, 0};

    if (!ensureB(lgParBuf_, sizeof(par), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst) ||
        !ensureB(lgMetaBuf_, meta.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(lgMapsBuf_, maps.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(lgWBuf_, weights.size() * 8, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst))
    {
        return false;
    }
    size_t src = 0;
    for (size_t k = 0; k < chanUpOffsets.size(); ++k)
    {
        queue_.writeBuffer(dhChanBuf_,
                           chanUpOffsets[k],
                           chanUpArena.data() + src,
                           uint64_t(chanUpLens[k]) * sizeof(std::complex<float>));
        src += chanUpLens[k];
    }
    queue_.writeBuffer(lgParBuf_, 0, &par, sizeof(par));
    queue_.writeBuffer(lgMetaBuf_, 0, meta.data(), meta.size() * 4);
    if (!maps.empty())
    {
        queue_.writeBuffer(lgMapsBuf_, 0, maps.data(), maps.size() * 4);
    }
    if (!weights.empty())
    {
        queue_.writeBuffer(lgWBuf_, 0, weights.data(), weights.size() * 8);
    }
    std::array<WGPUBindGroupEntry, 6> entries{};
    auto E = [&](size_t i, uint32_t binding, wgpu::Buffer& b, uint64_t sz) {
        entries[i] = WGPUBindGroupEntry{};
        entries[i].binding = binding;
        entries[i].buffer = b;
        entries[i].size = sz;
    };
    E(0, 120, lgParBuf_, sizeof(par));
    E(1, 121, lgMetaBuf_, std::max<uint64_t>(meta.size() * 4, 256));
    E(2, 122, dhChanBuf_, dhChanBuf_.getSize());
    E(3, 123, lgMapsBuf_, std::max<uint64_t>(maps.size() * 4, 256));
    E(4, 124, lgWBuf_, std::max<uint64_t>(weights.size() * 8, 256));
    E(5, 125, dhLtCacheBuf_, dhLtCacheBuf_.getSize());
    WGPUBindGroupDescriptor bgd{};
    wgpu::BindGroupLayout bgLayout7 = lgPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout7Release(bgLayout7);
    bgd.layout = bgLayout7;
    bgd.entryCount = 6;
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);
    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(lgPipeline_);
    pass.setBindGroup(0, bg, 0, nullptr);
    pass.dispatchWorkgroups((nReq * maxClus + 63) / 64, 1, 1);
    pass.end();
    wgpu::CommandBuffer cmd = enc.finish(wgpu::Default);
    queue_.submit(1, &cmd);
    cmd.release();
    return true;
}

uint32_t
SlsChanWgpu::ltRayMaxLinks()
{
    if (!device_)
    {
        return 0;
    }
    const uint64_t cap = getMaxStorageBufferBindingSize();
    const uint64_t perLink = 481ull * 11ull * sizeof(std::complex<float>);
    return uint32_t(std::max<uint64_t>((cap ? cap : (128ull << 20)) - (1ull << 20), perLink) /
                    perLink);
}

bool
SlsChanWgpu::ltRayDispatch(const std::vector<uint32_t>& metaMaps,
                           const std::vector<std::complex<float>>& weights,
                           const std::vector<uint32_t>& links,
                           uint32_t nReq,
                           uint32_t maxPages,
                           uint32_t maxPp,
                           uint32_t nRays,
                           bool rayDoppler,
                           float nowSec)
{
    const uint32_t nLinks = uint32_t(links.size() / 4);
    if (!device_ || nReq == 0 || maxPages == 0 || maxPp == 0 || nRays == 0 || nLinks == 0 ||
        nLinks > ltRayMaxLinks())
    {
        return false;
    }
    // The kernels read the grid buffers of the last refresh; all must exist.
    // The LT cache they write may not: a wave of ray requests alone uploads
    // nothing before this, so create it here as the upload path would.
    if (!linkParamsBuf_ || !clusterParamsBuf_ || !clusterOutputsBuf_ || !ssCellParamsBuf_ ||
        !ssUtParamsBuf_ || !antPanelConfigBuf_ || !antThetaBuf_)
    {
        static bool s_once = false;
        if (!s_once)
        {
            s_once = true;
            std::fprintf(stderr,
                         "[three-gpp-channel-model-wgpu] lt_ray_kernel: grid buffers missing\n");
        }
        return false;
    }
    if (!dhLtCacheBuf_ && !uploadLtSlotsFlat({}, {}, {}))
    {
        return false;
    }
    if (!lrPipeline_ || !lrFieldPipeline_)
    {
        lrPipeline_ = makePipeline("lt_ray_kernel");
        lrFieldPipeline_ = makePipeline("lt_ray_field_kernel");
        std::fprintf(stderr,
                     "[three-gpp-channel-model-wgpu] lt_ray_kernel pipelines: %s\n",
                     (lrPipeline_ && lrFieldPipeline_) ? "OK" : "FAILED");
        if (!lrPipeline_ || !lrFieldPipeline_)
        {
            return false;
        }
    }
    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(std::max<uint64_t>(bytes, 256), usage);
        }
        return static_cast<bool>(buf);
    };

    const uint64_t threads = uint64_t(nReq) * maxPages * maxPp;
    const uint64_t workgroups = (threads + 63) / 64;
    const uint32_t wgX = uint32_t(std::min<uint64_t>(workgroups, 65535));
    const uint32_t wgY = uint32_t((workgroups + wgX - 1) / wgX);
    if (wgY > 65535)
    {
        return false;
    }

    struct LrPar
    {
        uint32_t nReq, maxPages, maxPp, nRays;
        float lambda0;
        uint32_t wgX, nLinks, rayDop;
        float nowSec;
        uint32_t pad3, pad4, pad5;
    } par{nReq,
          maxPages,
          maxPp,
          nRays,
          centerFreqHzCache_ > 0.0f ? 3.0e8f / centerFreqHzCache_ : 0.0f,
          wgX,
          nLinks,
          rayDoppler ? 1u : 0u,
          nowSec,
          0,
          0,
          0};

    // The kernel binds the Procedure-A state (per-ray Doppler phases) whether or not it applies it
    if (!driftStateBuf_)
    {
        return false;
    }

    const uint64_t fieldBytes = uint64_t(nLinks) * 481ull * 11ull * sizeof(std::complex<float>);
    if (!ensureB(lrParBuf_, sizeof(par), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst) ||
        !ensureB(lrMmBuf_,
                 metaMaps.size() * 4,
                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(lrWBuf_, weights.size() * 8, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(lrLinksBuf_,
                 links.size() * 4,
                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(lrFieldBuf_, fieldBytes, WGPUBufferUsage_Storage))
    {
        return false;
    }
    queue_.writeBuffer(lrParBuf_, 0, &par, sizeof(par));
    queue_.writeBuffer(lrMmBuf_, 0, metaMaps.data(), metaMaps.size() * 4);
    if (!weights.empty())
    {
        queue_.writeBuffer(lrWBuf_, 0, weights.data(), weights.size() * 8);
    }
    queue_.writeBuffer(lrLinksBuf_, 0, links.data(), links.size() * 4);
    auto E =
        [](std::vector<WGPUBindGroupEntry>& v, uint32_t binding, wgpu::Buffer& b, uint64_t sz) {
            WGPUBindGroupEntry e{};
            e.binding = binding;
            e.buffer = b;
            e.size = sz;
            v.push_back(e);
        };
    // Pass 1: fields per (link, ray) from the grid's ray parameters.
    std::vector<WGPUBindGroupEntry> e1;
    E(e1, 130, lrParBuf_, sizeof(par));
    E(e1, 31, linkParamsBuf_, linkParamsBuf_.getSize());
    E(e1, 32, clusterParamsBuf_, clusterParamsBuf_.getSize());
    E(e1, 33, clusterOutputsBuf_, clusterOutputsBuf_.getSize());
    E(e1, 35, ssCellParamsBuf_, ssCellParamsBuf_.getSize());
    E(e1, 36, ssUtParamsBuf_, ssUtParamsBuf_.getSize());
    E(e1, 37, antPanelConfigBuf_, antPanelConfigBuf_.getSize());
    E(e1, 38, antThetaBuf_, antThetaBuf_.getSize());
    E(e1, 135, lrFieldBuf_, fieldBytes);
    E(e1, 136, lrLinksBuf_, std::max<uint64_t>(links.size() * 4, 256));
    // Pass 2: port contraction per (request, page, port pair).
    std::vector<WGPUBindGroupEntry> e2;
    E(e2, 130, lrParBuf_, sizeof(par));
    E(e2, 31, linkParamsBuf_, linkParamsBuf_.getSize());
    E(e2, 32, clusterParamsBuf_, clusterParamsBuf_.getSize());
    E(e2, 35, ssCellParamsBuf_, ssCellParamsBuf_.getSize());
    E(e2, 36, ssUtParamsBuf_, ssUtParamsBuf_.getSize());
    E(e2, 37, antPanelConfigBuf_, antPanelConfigBuf_.getSize());
    E(e2, 131, lrMmBuf_, std::max<uint64_t>(metaMaps.size() * 4, 256));
    E(e2, 133, lrWBuf_, std::max<uint64_t>(weights.size() * 8, 256));
    E(e2, 134, dhLtCacheBuf_, dhLtCacheBuf_.getSize());
    E(e2, 135, lrFieldBuf_, fieldBytes);
    E(e2, 137, driftStateBuf_, driftStateBuf_.getSize());
    WGPUBindGroupDescriptor bgd1{};
    wgpu::BindGroupLayout bgLayout8 = lrFieldPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout8Release(bgLayout8);
    bgd1.layout = bgLayout8;
    bgd1.entryCount = e1.size();
    bgd1.entries = e1.data();
    wgpu::BindGroup bg1 = device_.createBindGroup(bgd1);
    ScopedRelease<wgpu::BindGroup> bg1Release(bg1);
    WGPUBindGroupDescriptor bgd2{};
    wgpu::BindGroupLayout bgLayout9 = lrPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout9Release(bgLayout9);
    bgd2.layout = bgLayout9;
    bgd2.entryCount = e2.size();
    bgd2.entries = e2.data();
    wgpu::BindGroup bg2 = device_.createBindGroup(bgd2);
    ScopedRelease<wgpu::BindGroup> bg2Release(bg2);
    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(lrFieldPipeline_);
    pass.setBindGroup(0, bg1, 0, nullptr);
    // One thread per (link, cluster-ray); past the per-dimension limit the
    // groups spread over y, and the kernel linearises (x, y).
    const uint64_t fieldGroups = (uint64_t(nLinks) * 481ull + 63) / 64;
    const uint32_t fieldX = uint32_t(std::min<uint64_t>(fieldGroups, 65535u));
    pass.dispatchWorkgroups(fieldX, uint32_t((fieldGroups + fieldX - 1) / fieldX), 1);
    pass.setPipeline(lrPipeline_);
    pass.setBindGroup(0, bg2, 0, nullptr);
    pass.dispatchWorkgroups(wgX, wgY, 1);
    pass.end();
    wgpu::CommandBuffer cmd = enc.finish(wgpu::Default);
    queue_.submit(1, &cmd);
    cmd.release();
    return true;
}

std::vector<float>
SlsChanWgpu::pairSweep(uint32_t nPairs,
                       uint32_t nTx,
                       uint32_t nRx,
                       uint32_t numRb,
                       uint32_t sElems,
                       uint32_t uElems,
                       uint32_t uPorts,
                       const std::vector<std::array<uint32_t, 4>>& meta,
                       const std::vector<std::complex<float>>& hFlat,
                       const std::vector<float>& delayFlat,
                       const std::vector<float>& rbfRel,
                       const std::vector<std::complex<float>>& txwFlat,
                       const std::vector<std::complex<float>>& rxwFlat,
                       const std::vector<std::complex<float>>& dopFlat)
{
    return pairSweepImpl(nPairs,
                         nTx,
                         nRx,
                         numRb,
                         sElems,
                         uElems,
                         uPorts,
                         meta,
                         &hFlat,
                         delayFlat,
                         rbfRel,
                         txwFlat,
                         rxwFlat,
                         dopFlat);
}

std::vector<float>
SlsChanWgpu::pairSweepDeviceH(uint32_t nPairs,
                              uint32_t nTx,
                              uint32_t nRx,
                              uint32_t numRb,
                              uint32_t sElems,
                              uint32_t uElems,
                              uint32_t uPorts,
                              const std::vector<std::array<uint32_t, 4>>& meta,
                              const std::vector<float>& delayFlat,
                              const std::vector<float>& rbfRel,
                              const std::vector<std::complex<float>>& txwFlat,
                              const std::vector<std::complex<float>>& rxwFlat,
                              const std::vector<std::complex<float>>& dopFlat)
{
    if (!channelMatrixBuf_)
    {
        return {};
    }
    return pairSweepImpl(nPairs,
                         nTx,
                         nRx,
                         numRb,
                         sElems,
                         uElems,
                         uPorts,
                         meta,
                         nullptr,
                         delayFlat,
                         rbfRel,
                         txwFlat,
                         rxwFlat,
                         dopFlat);
}

std::vector<float>
SlsChanWgpu::pairSweepPorts(uint32_t nPairs,
                            uint32_t nTx,
                            uint32_t nRx,
                            uint32_t numRb,
                            uint32_t sElems,
                            uint32_t uElems,
                            const std::vector<uint32_t>& sPortOf,
                            const std::vector<uint32_t>& uPortOf,
                            const std::vector<std::array<uint32_t, 4>>& meta,
                            const std::vector<std::complex<float>>* hFlat,
                            const std::vector<float>& delayFlat,
                            const std::vector<float>& rbfRel,
                            const std::vector<std::complex<float>>& txwFlat,
                            const std::vector<std::complex<float>>& rxwFlat,
                            const std::vector<std::complex<float>>& dopFlat)
{
    if (sPortOf.size() != sElems || uPortOf.size() != uElems || (!hFlat && !channelMatrixBuf_))
    {
        return {};
    }
    uint32_t sPorts = 0;
    uint32_t uPorts = 0;
    for (const uint32_t p : sPortOf)
    {
        sPorts = std::max(sPorts, p + 1);
    }
    for (const uint32_t p : uPortOf)
    {
        uPorts = std::max(uPorts, p + 1);
    }
    std::vector<uint32_t> portMap(sPortOf);
    portMap.insert(portMap.end(), uPortOf.begin(), uPortOf.end());
    return pairSweepImpl(nPairs,
                         nTx,
                         nRx,
                         numRb,
                         sElems,
                         uElems,
                         uPorts,
                         meta,
                         hFlat,
                         delayFlat,
                         rbfRel,
                         txwFlat,
                         rxwFlat,
                         dopFlat,
                         &portMap,
                         sPorts);
}

std::vector<float>
SlsChanWgpu::pairSweepImpl(uint32_t nPairs,
                           uint32_t nTx,
                           uint32_t nRx,
                           uint32_t numRb,
                           uint32_t sElems,
                           uint32_t uElems,
                           uint32_t uPorts,
                           const std::vector<std::array<uint32_t, 4>>& meta,
                           const std::vector<std::complex<float>>* hFlat,
                           const std::vector<float>& delayFlat,
                           const std::vector<float>& rbfRel,
                           const std::vector<std::complex<float>>& txwFlat,
                           const std::vector<std::complex<float>>& rxwFlat,
                           const std::vector<std::complex<float>>& dopFlat,
                           const std::vector<uint32_t>* portMap,
                           uint32_t sPorts)
{
    if (!device_ || nPairs == 0 || nTx == 0 || nRx == 0 || numRb == 0)
    {
        return {};
    }
    wgpu::ComputePipeline& pipeline = portMap ? psPortsPipeline_ : psPipeline_;
    if (!pipeline)
    {
        pipeline = makePipeline(portMap ? "pair_sweep_ports_kernel" : "pair_sweep_kernel");
        if (!pipeline)
        {
            return {};
        }
    }
    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(std::max<uint64_t>(bytes, 256), usage);
        }
        return static_cast<bool>(buf);
    };

    struct PsPar
    {
        uint32_t nPairs, nTx, nRx, numRb, sElems, uElems, uPorts, pad1;
    } par{nPairs, nTx, nRx, numRb, sElems, uElems, uPorts, portMap ? sPorts : 0};

    const uint64_t outBytes = uint64_t(nPairs) * nTx * nRx * sizeof(float);
    if (!ensureB(psParBuf_, sizeof(par), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst) ||
        !ensureB(psMetaBuf_, meta.size() * 16, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        (hFlat &&
         !ensureB(psHBuf_, hFlat->size() * 8, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst)) ||
        !ensureB(psDelayBuf_,
                 delayFlat.size() * 4,
                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(psRbfBuf_, rbfRel.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(psTxwBuf_,
                 txwFlat.size() * 8,
                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(psRxwBuf_,
                 rxwFlat.size() * 8,
                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        !ensureB(psDopBuf_,
                 dopFlat.size() * 8,
                 WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst) ||
        (portMap && !ensureB(psPortBuf_,
                             portMap->size() * 4,
                             WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst)) ||
        !ensureB(psOutBuf_, outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc) ||
        !ensureB(psStagingBuf_, outBytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst))
    {
        return {};
    }
    queue_.writeBuffer(psParBuf_, 0, &par, sizeof(par));
    queue_.writeBuffer(psMetaBuf_, 0, meta.data(), meta.size() * 16);
    if (hFlat)
    {
        queue_.writeBuffer(psHBuf_, 0, hFlat->data(), hFlat->size() * 8);
    }
    queue_.writeBuffer(psDelayBuf_, 0, delayFlat.data(), delayFlat.size() * 4);
    queue_.writeBuffer(psRbfBuf_, 0, rbfRel.data(), rbfRel.size() * 4);
    queue_.writeBuffer(psTxwBuf_, 0, txwFlat.data(), txwFlat.size() * 8);
    queue_.writeBuffer(psRxwBuf_, 0, rxwFlat.data(), rxwFlat.size() * 8);
    queue_.writeBuffer(psDopBuf_, 0, dopFlat.data(), dopFlat.size() * 8);
    if (portMap)
    {
        queue_.writeBuffer(psPortBuf_, 0, portMap->data(), portMap->size() * 4);
    }

    std::array<WGPUBindGroupEntry, 10> entries{};
    auto E = [&](size_t i, uint32_t binding, wgpu::Buffer& b, uint64_t sz) {
        entries[i] = WGPUBindGroupEntry{};
        entries[i].binding = binding;
        entries[i].buffer = b;
        entries[i].size = sz;
    };
    E(0, 110, psParBuf_, sizeof(par));
    E(1, 111, psMetaBuf_, std::max<uint64_t>(meta.size() * 16, 256));
    if (hFlat)
    {
        E(2, 112, psHBuf_, std::max<uint64_t>(hFlat->size() * 8, 256));
    }
    else
    {
        E(2, 112, channelMatrixBuf_, channelMatrixBuf_.getSize());
    }
    E(3, 113, psDelayBuf_, std::max<uint64_t>(delayFlat.size() * 4, 256));
    E(4, 114, psRbfBuf_, std::max<uint64_t>(rbfRel.size() * 4, 256));
    E(5, 115, psTxwBuf_, std::max<uint64_t>(txwFlat.size() * 8, 256));
    E(6, 116, psRxwBuf_, std::max<uint64_t>(rxwFlat.size() * 8, 256));
    E(7, 117, psOutBuf_, outBytes);
    E(8, 118, psDopBuf_, std::max<uint64_t>(dopFlat.size() * 8, 256));
    if (portMap)
    {
        E(9, 119, psPortBuf_, std::max<uint64_t>(portMap->size() * 4, 256));
    }
    WGPUBindGroupDescriptor bgd{};
    wgpu::BindGroupLayout bgLayout10 = pipeline.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout10Release(bgLayout10);
    bgd.layout = bgLayout10;
    bgd.entryCount = portMap ? 10 : 9;
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);
    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg, 0, nullptr);
    // Spread over two dimensions: a sweep with per-port transmit weights
    // exceeds the 65535 workgroups of one dimension.
    const uint32_t total = nPairs * nTx * nRx;
    const uint32_t groups = (total + 63) / 64;
    const uint32_t gx = std::min<uint32_t>(groups, 65535u);
    pass.dispatchWorkgroups(gx, (groups + gx - 1) / gx, 1);
    pass.end();
    enc.copyBufferToBuffer(psOutBuf_, 0, psStagingBuf_, 0, outBytes);
    wgpu::CommandBuffer cmd = enc.finish(wgpu::Default);
    queue_.submit(1, &cmd);
    cmd.release();
    std::vector<float> out = mapReadBuffer<float>(psStagingBuf_, outBytes);
    return out;
}

uint64_t
SlsChanWgpu::WavePoolBudget()
{
    static const uint64_t budget = []() -> uint64_t {
        const char* e = std::getenv("MEZ_DH_POOL_MB");
        const long v = e ? std::atol(e) : 0;
        if (v > 0)
        {
            return uint64_t(v) << 20;
        }
        // Receivers read back whatever an evicted wave still holds, so a pool
        // the GPU can afford pays for itself; the gain levels off near 4 GB
        // at 554 terminals.
        constexpr uint64_t kMin = 768ull << 20;
        constexpr uint64_t kMax = 4096ull << 20;
        return std::clamp<uint64_t>(createDevice().deviceLocalBytes / 12, kMin, kMax);
    }();
    return budget;
}

bool
SlsChanWgpu::WaveRetainEnabled()
{
    static const bool retain = []() {
        const char* e = std::getenv("MEZ_COV_RESIDENT");
        const char* h = std::getenv("MEZ_H_RESIDENT");
        return (e && e[0] == '1') || (h && h[0] == '1');
    }();
    return retain;
}

std::vector<uint64_t>
SlsChanWgpu::wavesEvictedBy(uint64_t outBytes) const
{
    std::vector<uint64_t> victims;
    if (!WaveRetainEnabled())
    {
        return victims;
    }
    // The allocation rule of deferredContract: a free buffer that fits, else
    // a power-of-two bucket of at least 1 MB.
    uint64_t allocBytes = 0;
    for (const auto& b : dhWaveFree_)
    {
        if (b.getSize() >= outBytes)
        {
            allocBytes = b.getSize();
            break;
        }
    }
    if (allocBytes == 0)
    {
        allocBytes = 1ull << 20;
        while (allocBytes < outBytes)
        {
            allocBytes <<= 1;
        }
    }
    uint64_t bytes = dhWaveBytes_ + allocBytes;
    // The new wave joins the order before the loop runs, so every existing
    // wave may go.
    size_t remaining = dhWaveOrder_.size() + 1;
    for (uint64_t id : dhWaveOrder_)
    {
        if (bytes <= WavePoolBudget() || remaining <= 1)
        {
            break;
        }
        auto it = dhWaves_.find(id);
        if (it != dhWaves_.end())
        {
            bytes -= it->second.getSize();
        }
        victims.push_back(id);
        --remaining;
    }
    return victims;
}

bool
SlsChanWgpu::deferredContract(uint32_t nReq,
                              uint32_t numRb,
                              uint32_t rxtx,
                              const std::vector<std::array<uint32_t, 4>>& meta,
                              const std::vector<std::complex<float>>& ltFlat,
                              const std::vector<float>& delayFlat,
                              const std::vector<std::complex<float>>& dopFlat,
                              const std::vector<float>& rbFreqs,
                              const std::vector<float>& svitFlat,
                              std::vector<std::complex<float>>& hOut,
                              uint64_t* waveIdOut,
                              bool skipReadback,
                              bool ltResident,
                              std::vector<float>* psdOut)
{
    if (nReq == 0 || rxtx == 0 || numRb == 0)
    {
        return false;
    }
    if (!deferredSpecPipeline_)
    {
        deferredSpecPipeline_ = makePipeline("deferred_spec_kernel");
        std::fprintf(stderr,
                     "[three-gpp-channel-model-wgpu] deferred_spec_kernel pipeline: %s\n",
                     deferredSpecPipeline_ ? "OK" : "FAILED");
        std::fflush(stderr);
        if (!deferredSpecPipeline_)
        {
            return false;
        }
    }
    if (!deferredSpecWgPipeline_)
    {
        deferredSpecWgPipeline_ = makePipeline("deferred_spec_wg_kernel");
        std::fprintf(stderr,
                     "[three-gpp-channel-model-wgpu] deferred_spec_wg_kernel pipeline: %s\n",
                     deferredSpecWgPipeline_ ? "OK" : "FAILED");
    }
    // The workgroup kernel holds a request's port products and phasors in
    // workgroup memory; anything wider takes the per-thread kernel.
    bool fitsWorkgroup = bool(deferredSpecWgPipeline_);
    for (size_t k = 0; k < meta.size() && fitsWorkgroup; ++k)
    {
        const uint32_t packed = meta[k][2];
        const uint32_t nCluster = packed & 0xFFu;
        const uint32_t nRx = std::max<uint32_t>((packed >> 8) & 0xFFu, 1u);
        const uint32_t nTx = (packed >> 16) & 0xFFu;
        const uint32_t reqRxtx = nTx != 0 ? nRx * nTx : rxtx;
        fitsWorkgroup = nCluster <= 64 && reqRxtx <= 1024;
    }
    wgpu::ComputePipeline& specPipeline =
        fitsWorkgroup ? deferredSpecWgPipeline_ : deferredSpecPipeline_;

    struct DhParams
    {
        uint32_t nReq;
        uint32_t numRb;
        uint32_t rxtx;
        uint32_t psdMode;
    } up{nReq, numRb, rxtx, psdOut ? 1u : 0u};

    auto ensure = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(bytes, usage);
        }
    };
    const uint64_t metaBytes = meta.size() * sizeof(std::array<uint32_t, 4>);
    const uint64_t ltBytes = ltFlat.size() * sizeof(std::complex<float>);
    const uint64_t dtBytes = delayFlat.size() * sizeof(float);
    const uint64_t dopBytes = dopFlat.size() * sizeof(std::complex<float>);
    const uint64_t rbfBytes = rbFreqs.size() * sizeof(float);
    const uint64_t svBytes = svitFlat.size() * sizeof(float);
    // Requests carry their own port shape in the meta, so the output is the
    // extent of the last one, not nReq * numRb * rxtx.
    uint64_t outElems = 0;
    for (const auto& m : meta)
    {
        const uint32_t nRx = (m[2] >> 8) & 0xFF;
        const uint32_t nTx = (m[2] >> 16) & 0xFF;
        outElems = std::max<uint64_t>(outElems,
                                      uint64_t(m[3]) + uint64_t(numRb) * (nTx ? nRx * nTx : rxtx));
    }
    const uint64_t outBytes = outElems * sizeof(std::complex<float>);
    if (!dhParamsBuf_)
    {
        dropBuffer(dhParamsBuf_);
        dhParamsBuf_ = makeBuffer(sizeof(up), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    }
    ensure(dhMetaBuf_, metaBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    if (!ltResident)
    {
        ensure(dhLtBuf_, ltBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    ensure(dhDtBuf_, dtBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensure(dhDopBuf_, dopBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensure(dhRbfBuf_, rbfBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensure(dhSvitBuf_, svBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    const uint64_t psdBytes = uint64_t(nReq) * numRb * sizeof(float);
    ensure(dhPsdBuf_, psdBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    ensure(dhPsdStagingBuf_, psdBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    // Pooled per-dispatch output: kept resident (byte-budgeted FIFO) so the
    // covariance batch can consume H via GPU-to-GPU copies instead of the
    // CPU round trip. Budget default 768 MB (MEZ_DH_POOL_MB overrides).
    const uint64_t poolBudget = WavePoolBudget();
    // Resident wave retention only pays when the covariance consumer is
    // enabled; otherwise creating a fresh GPU buffer per dispatch measured
    // ~22 s of pure allocation overhead. Default: persistent scratch.
    const bool s_waveRetain = WaveRetainEnabled();
    wgpu::Buffer waveBuf;
    uint64_t waveId = 0;
    if (s_waveRetain)
    {
        // Reuse an evicted wave buffer of sufficient size instead of a fresh
        // allocation (fresh-per-dispatch measured ~22 s of pure creation cost).
        for (size_t fi = 0; fi < dhWaveFree_.size(); ++fi)
        {
            if (dhWaveFree_[fi].getSize() >= outBytes)
            {
                waveBuf = dhWaveFree_[fi];
                dhWaveFree_.erase(dhWaveFree_.begin() + fi);
                break;
            }
        }
        uint64_t allocBytes = outBytes;
        if (!waveBuf)
        {
            // Round the allocation up to a coarse power-of-two bucket so an evicted
            // buffer is reusable by later dispatches of any smaller size. Without
            // this, size-varied dispatches (dense multi-UE CSI-RS) keep missing the
            // <=16-entry free list and churn makeBuffer()/destroy() per wave, which
            // exhausts the dzn/D3D12 resource pool and gets the device removed
            // (VK_ERROR_OUT_OF_*). Bucketed sizes bound the distinct allocations to
            // a handful of size classes that recycle cleanly.
            uint64_t bucket = 1ull << 20; // 1 MB floor
            while (bucket < outBytes)
            {
                bucket <<= 1;
            }
            allocBytes = bucket;
            waveBuf = makeBuffer(allocBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        }
        else
        {
            allocBytes = waveBuf.getSize();
        }
        waveId = dhNextWaveId_++;
        dhWaves_.emplace(waveId, waveBuf);
        dhWaveOrder_.push_back(waveId);
        dhWaveBytes_ += allocBytes;
        while (dhWaveBytes_ > poolBudget && dhWaveOrder_.size() > 1)
        {
            const uint64_t victim = dhWaveOrder_.front();
            dhWaveOrder_.pop_front();
            auto it = dhWaves_.find(victim);
            if (it != dhWaves_.end())
            {
                dhWaveBytes_ -= it->second.getSize();
                // Recycle rather than destroy (bounded free list).
                if (dhWaveFree_.size() < 16)
                {
                    dhWaveFree_.push_back(it->second);
                }
                else
                {
                    it->second.destroy();
                }
                dhWaves_.erase(it);
            }
        }
    }
    else
    {
        ensure(dhOutBuf_, outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        waveBuf = dhOutBuf_;
    }
    ensure(dhStagingBuf_, outBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);

    queue_.writeBuffer(dhParamsBuf_, 0, &up, sizeof(up));
    queue_.writeBuffer(dhMetaBuf_, 0, meta.data(), metaBytes);
    if (!ltResident)
    {
        queue_.writeBuffer(dhLtBuf_, 0, ltFlat.data(), ltBytes);
    }
    queue_.writeBuffer(dhDtBuf_, 0, delayFlat.data(), dtBytes);
    queue_.writeBuffer(dhDopBuf_, 0, dopFlat.data(), dopBytes);
    // rb freqs are constant per run; upload once.
    if (dhRbfHash_ != rbfBytes + (rbFreqs.empty() ? 0 : uint64_t(rbFreqs[0])))
    {
        queue_.writeBuffer(dhRbfBuf_, 0, rbFreqs.data(), rbfBytes);
        dhRbfHash_ = rbfBytes + (rbFreqs.empty() ? 0 : uint64_t(rbFreqs[0]));
    }
    queue_.writeBuffer(dhSvitBuf_, 0, svitFlat.data(), svBytes);

    auto layout0 = specPipeline.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layout0Release(layout0);
    std::vector<wgpu::BindGroupEntry> entries(9, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 90, dhParamsBuf_, sizeof(up));
    E(1, 91, dhMetaBuf_, metaBytes);
    if (ltResident)
    {
        E(2, 92, dhLtCacheBuf_, dhLtCacheBuf_.getSize());
    }
    else
    {
        E(2, 92, dhLtBuf_, ltBytes);
    }
    E(3, 93, dhDtBuf_, dtBytes);
    E(4, 94, dhSvitBuf_, svBytes);
    E(5, 95, waveBuf, outBytes);
    E(6, 100, dhDopBuf_, dopBytes);
    E(7, 101, dhRbfBuf_, rbfBytes);
    E(8, 102, dhPsdBuf_, psdBytes);
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout0;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg0 = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bg0Release(bg0);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(specPipeline);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    const uint64_t total = uint64_t(nReq) * numRb;
    const uint64_t groups = fitsWorkgroup ? total : (total + 63u) / 64u;
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(groups, 65535u));
    pass.dispatchWorkgroups(gx, static_cast<uint32_t>((groups + gx - 1) / gx), 1u);
    pass.end();
    if (skipReadback)
    {
        // M5: H stays resident. Copy a 256 B sentinel window so a silently
        // invalidated submit is still detectable (all-zero probe). Each
        // contraction reads back through its own staging buffers, so several
        // can be in flight.
        DhTicket t;
        t.probeBytes = std::min<uint64_t>(outBytes, 256);
        t.probe = TakeDhStaging(256);
        enc.copyBufferToBuffer(waveBuf, 0, t.probe, 0, t.probeBytes);
        if (psdOut)
        {
            t.psdBytes = psdBytes;
            t.psd = TakeDhStaging(psdBytes);
            enc.copyBufferToBuffer(dhPsdBuf_, 0, t.psd, 0, psdBytes);
        }
        SubmitAndRelease(queue_, enc.finish(wgpu::Default));
        if (waveIdOut)
        {
            *waveIdOut = waveId;
        }
        if (dhStartTicket_)
        {
            *dhStartTicket_ = ++dhLastTicket_;
            dhTickets_.emplace(*dhStartTicket_, t);
            return true;
        }
        waitIdle();
        return FinishDhTicket(t, hOut, psdOut);
    }
    enc.copyBufferToBuffer(waveBuf, 0, dhStagingBuf_, 0, outBytes);
    if (psdOut)
    {
        enc.copyBufferToBuffer(dhPsdBuf_, 0, dhPsdStagingBuf_, 0, psdBytes);
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    hOut = mapReadBuffer<std::complex<float>>(dhStagingBuf_, outBytes);
    if (psdOut)
    {
        *psdOut = mapReadBuffer<float>(dhPsdStagingBuf_, psdBytes);
    }
    if (waveIdOut)
    {
        *waveIdOut = waveId; // 0 = not retained (scratch mode)
    }
    return hOut.size() == size_t(nReq) * numRb * rxtx;
}

// -- gen_spec_chan_kernel (per-eval dispatch) -----------------------------
std::vector<std::complex<float>>
SlsChanWgpu::genSpecChan(uint32_t linkIdx,
                         uint32_t numClusters,
                         uint32_t numRb,
                         uint32_t numRxPorts,
                         uint32_t numTxPorts,
                         uint32_t ltUPorts,
                         uint32_t ltSPorts,
                         bool isReverse,
                         const std::vector<std::complex<float>>& delayT,
                         const std::vector<float>& sqrtVit)
{
    assert(longTermOutBuf_ && "genSpecChan requires genLongTerm to have run first");
    assert(delayT.size() == size_t(numClusters) * numRb);
    assert(sqrtVit.size() == numRb);

    if (!specChanPipeline_)
    {
        specChanPipeline_ = makePipeline("gen_spec_chan_kernel");
        assert(specChanPipeline_ &&
               "missing gen_spec_chan_kernel in WGSL (or backend can't compile it)");
    }

    // (Re)alloc output buffer if shape changed. Sized for one eval --
    // we readback per call so it doesn't need to fit a whole batch.
    const uint64_t outBytes = uint64_t(numRxPorts) * numTxPorts * numRb * sizeof(float) * 2;
    if (!specChanOutBuf_ || specChanCfgNumRxPorts_ != numRxPorts ||
        specChanCfgNumTxPorts_ != numTxPorts || specChanCfgNumRb_ != numRb)
    {
        dropBuffer(specChanOutBuf_);
        specChanOutBuf_ = makeBuffer(outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        dropBuffer(specChanStagingBuf_);
        specChanStagingBuf_ =
            makeBuffer(outBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
        specChanCfgNumRxPorts_ = numRxPorts;
        specChanCfgNumTxPorts_ = numTxPorts;
        specChanCfgNumRb_ = numRb;
    }

    const uint64_t delayBytes = delayT.size() * sizeof(float) * 2;
    const uint64_t sqrtBytes = sqrtVit.size() * sizeof(float);
    // Keep delayT / sqrtVit / dispatch-uniform buffers persistent across
    // evals; only realloc on size growth. Re-upload via queue.writeBuffer
    // (much cheaper than fresh GPU buffer creation).
    if (!specChanDelayTBuf_ || specChanDelayTBuf_.getSize() < delayBytes)
    {
        dropBuffer(specChanDelayTBuf_);
        specChanDelayTBuf_ =
            makeBuffer(delayBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specChanDelayTBuf_, 0, delayT.data(), delayBytes);

    if (!specChanSqrtVitBuf_ || specChanSqrtVitBuf_.getSize() < sqrtBytes)
    {
        dropBuffer(specChanSqrtVitBuf_);
        specChanSqrtVitBuf_ =
            makeBuffer(sqrtBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specChanSqrtVitBuf_, 0, sqrtVit.data(), sqrtBytes);

    struct SpecChanDispUni
    {
        uint32_t nClusters;
        uint32_t nRb;
        uint32_t nRxPorts;
        uint32_t nTxPorts;
        uint32_t isReverse;
        uint32_t linkIdx;
        uint32_t ltUPorts;
        uint32_t ltSPorts;
        uint32_t ltNPages;
        uint32_t _pad0;
        uint32_t _pad1;
        uint32_t _pad2;
    } du{numClusters,
         numRb,
         numRxPorts,
         numTxPorts,
         isReverse ? 1u : 0u,
         linkIdx,
         ltUPorts,
         ltSPorts,
         kMatMaxPages,
         0u,
         0u,
         0u};

    if (!specChanDispatchBuf_)
    {
        dropBuffer(specChanDispatchBuf_);
        specChanDispatchBuf_ =
            makeBuffer(sizeof(du),
                       WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specChanDispatchBuf_, 0, &du, sizeof(du));

    // Note: we re-create the bind group every dispatch. Caching it
    // across calls was measured to make things WORSE on Dawn/D3D12 --
    // the bind group is part of Dawn's buffer-hazard tracking, so
    // reusing it while we writeBuffer to its members confuses barrier
    // insertion and causes the GPU to stall. Per-call createBindGroup
    // is the right pattern when buffer contents change every dispatch.
    auto layout0 = specChanPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layout0Release(layout0);
    std::vector<wgpu::BindGroupEntry> entries(5, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 60, specChanDispatchBuf_, sizeof(du));
    E(1, 61, longTermOutBuf_);
    E(2, 62, specChanDelayTBuf_);
    E(3, 63, specChanSqrtVitBuf_);
    E(4, 64, specChanOutBuf_);

    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout0;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg0 = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bg0Release(bg0);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    pass.setPipeline(specChanPipeline_);
    pass.setBindGroup(0u, bg0, (size_t)0, nullptr);
    const uint64_t total = uint64_t(numRxPorts) * numTxPorts * numRb;
    const uint32_t groups = static_cast<uint32_t>((total + 63u) / 64u);
    pass.dispatchWorkgroups(groups, 1u, 1u);
    pass.end();
    enc.copyBufferToBuffer(specChanOutBuf_, 0, specChanStagingBuf_, 0, outBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBuffer<std::complex<float>>(specChanStagingBuf_, outBytes);
}

// -- gen_spec_batch_kernel (per-tick batched dispatch) --------------------
void
SlsChanWgpu::genSpecBatch(uint32_t nLinks,
                          uint32_t numClusters,
                          uint32_t numRb,
                          uint32_t numRxPorts,
                          uint32_t numTxPorts,
                          uint32_t ltUPorts,
                          uint32_t ltSPorts,
                          const std::vector<float>& delays,
                          const std::vector<std::complex<float>>& doppler,
                          const std::vector<float>& rbFreqs,
                          uint32_t outSlotOffset,
                          uint32_t totalBatchSlots,
                          uint32_t nBeams)
{
    assert(longTermOutBuf_ && "genSpecBatch requires genLongTerm to have run first");
    assert(delays.size() == size_t(nLinks) * numClusters);
    assert(doppler.size() == size_t(nLinks) * numClusters);
    assert(rbFreqs.size() == numRb);
    assert(outSlotOffset < totalBatchSlots);

    // Lazy-init the fused outer-product + reduction pipeline.
    if (!genSpecPowPipeline_)
    {
        genSpecPowPipeline_ = makePipeline("gen_spec_pow_kernel");
        assert(genSpecPowPipeline_ && "missing gen_spec_pow_kernel in WGSL");
    }

    // (Re)alloc the per-port H output + staging buffers. Sized for all M
    // slots so the caller can submit M dispatches without stalling between
    // them. The kernel writes the full complex per-port matrix
    // H[rx,tx,rb] per link: numRxPorts*numTxPorts complex floats per
    // (link, rb), one slot section after another. It also writes the two
    // scalar power reductions (fwd + rev sections) into a separate small
    // buffer so 1-rx-port evals can skip the per-port copy on the host.
    const uint64_t rxtx = uint64_t(numRxPorts) * numTxPorts;
    const uint64_t nB = std::max(nBeams, 1u);
    const uint64_t redOutBytes =
        uint64_t(totalBatchSlots) * nLinks * numRb * rxtx * 2u * sizeof(float) * nB;
    const uint64_t powOutBytes = 2ull * totalBatchSlots * nLinks * numRb * sizeof(float) * nB;
    if (!reduceBatchOutBuf_ || reduceBatchOutBuf_.getSize() < redOutBytes || !powBatchOutBuf_ ||
        powBatchOutBuf_.getSize() < powOutBytes || reduceBatchCfgNLinks_ != nLinks ||
        reduceBatchCfgNumRb_ != numRb || reduceBatchCfgNSlots_ != totalBatchSlots ||
        reduceBatchCfgNBeams_ != static_cast<uint32_t>(nB))
    {
        dropBuffer(reduceBatchOutBuf_);
        reduceBatchOutBuf_ =
            makeBuffer(redOutBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        dropBuffer(reduceBatchStagingBuf_);
        reduceBatchStagingBuf_ =
            makeBuffer(redOutBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
        dropBuffer(powBatchOutBuf_);
        powBatchOutBuf_ =
            makeBuffer(powOutBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        dropBuffer(powBatchStagingBuf_);
        powBatchStagingBuf_ =
            makeBuffer(powOutBytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
        reduceBatchCfgNLinks_ = nLinks;
        reduceBatchCfgNumRb_ = numRb;
        reduceBatchCfgNSlots_ = totalBatchSlots;
        reduceBatchCfgNBeams_ = static_cast<uint32_t>(nB);
    }

    // Per-tick inputs -- realloc on size grow, re-upload otherwise.
    const uint64_t dopplerBytes = doppler.size() * sizeof(float) * 2;
    const uint64_t delaysBytes = delays.size() * sizeof(float);
    const uint64_t rbFreqsBytes = rbFreqs.size() * sizeof(float);
    if (!specBatchDopplerBuf_ || specBatchDopplerBuf_.getSize() < dopplerBytes)
    {
        dropBuffer(specBatchDopplerBuf_);
        specBatchDopplerBuf_ =
            makeBuffer(dopplerBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specBatchDopplerBuf_, 0, doppler.data(), dopplerBytes);
    if (!specBatchDelaysBuf_ || specBatchDelaysBuf_.getSize() < delaysBytes)
    {
        dropBuffer(specBatchDelaysBuf_);
        specBatchDelaysBuf_ =
            makeBuffer(delaysBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specBatchDelaysBuf_, 0, delays.data(), delaysBytes);
    if (!specBatchRbFreqsBuf_ || specBatchRbFreqsBuf_.getSize() < rbFreqsBytes)
    {
        dropBuffer(specBatchRbFreqsBuf_);
        specBatchRbFreqsBuf_ =
            makeBuffer(rbFreqsBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specBatchRbFreqsBuf_, 0, rbFreqs.data(), rbFreqsBytes);

    struct SpecBatchDispUni
    {
        uint32_t nLinks;
        uint32_t nClusters;
        uint32_t nRb;
        uint32_t nRxPorts;
        uint32_t nTxPorts;
        uint32_t ltUPorts;
        uint32_t ltSPorts;
        uint32_t ltNPages;
        uint32_t outOffset;    // COMPLEX index = outSlotOffset * nLinks * numRb * rxtx
        uint32_t outOffsetRev; // FLOAT index of the reverse scalar-power section
        uint32_t nBeamsU;
        uint32_t beamLtStride;
        uint32_t beamHStride;
        uint32_t beamPowStride;
    } du{nLinks,
         numClusters,
         numRb,
         numRxPorts,
         numTxPorts,
         ltUPorts,
         ltSPorts,
         kMatMaxPages,
         outSlotOffset * nLinks * numRb * numRxPorts * numTxPorts,
         (totalBatchSlots + outSlotOffset) * nLinks * numRb,
         std::max(nBeams, 1u),
         nLinks * ltSPorts * ltUPorts * kMatMaxPages,
         totalBatchSlots * nLinks * numRb * numRxPorts * numTxPorts,
         2u * totalBatchSlots * nLinks * numRb};

    if (!specBatchDispatchBuf_)
    {
        dropBuffer(specBatchDispatchBuf_);
        specBatchDispatchBuf_ =
            makeBuffer(sizeof(du),
                       WGPUBufferUsage_Uniform | WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    }
    queue_.writeBuffer(specBatchDispatchBuf_, 0, &du, sizeof(du));
    specBatchCfgNumRb_ = numRb;

    // Build bind group: {70=dispatch, 71=longTerm, 72=doppler, 73=delays,
    //                    74=rbFreqs, 77=powOut, 78=hOut}
    auto layout = genSpecPowPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layoutRelease(layout);
    std::vector<wgpu::BindGroupEntry> entries(7, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 70, specBatchDispatchBuf_, sizeof(du));
    E(1, 71, longTermOutBuf_);
    E(2, 72, specBatchDopplerBuf_);
    E(3, 73, specBatchDelaysBuf_);
    E(4, 74, specBatchRbFreqsBuf_);
    E(5, 77, powBatchOutBuf_);
    E(6, 78, reduceBatchOutBuf_);

    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);

    // Submit compute pass without stalling -- caller drives the WaitIdle
    // once all M slot dispatches are queued (via waitForSpecBatch()).
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(genSpecPowPipeline_);
        pass.setBindGroup(0u, bg, (size_t)0, nullptr);
        const uint32_t total = nLinks * numRb;
        const uint32_t xGrps = (total + 63u) / 64u;
        pass.dispatchWorkgroups(xGrps, 1u, 1u);
        pass.end();
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    // No waitIdle here -- batched caller calls waitForSpecBatch() after all M dispatches.
}

std::vector<float>
SlsChanWgpu::computeInterfCov(const std::vector<float>& chanFlat,
                              const std::vector<float>& noisePerRb,
                              uint32_t nRxPorts,
                              uint32_t nTxPorts,
                              uint32_t nRb,
                              uint32_t nInterferers)
{
    SLS_PHASE_SCOPE("WGPU::InterfCov");
    if (!interfCovPipeline_)
    {
        interfCovPipeline_ = makePipeline("gen_interf_cov_kernel");
        assert(interfCovPipeline_ && "missing gen_interf_cov_kernel in WGSL");
    }

    struct InterfCovCfg
    {
        uint32_t nRxPorts;
        uint32_t nTxPorts;
        uint32_t nRb;
        uint32_t nInterferers;
    } cfg{nRxPorts, nTxPorts, nRb, nInterferers};

    wgpu::Buffer cfgBuf =
        makeBuffer(sizeof(cfg), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, &cfg);
    // chanFlat can be empty (0 interferers); the binding still needs >=1 element.
    const uint64_t chanBytes =
        std::max<uint64_t>(chanFlat.size() * sizeof(float), 2 * sizeof(float));
    wgpu::Buffer chanBuf = makeBuffer(chanBytes,
                                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                      chanFlat.empty() ? nullptr : chanFlat.data());
    wgpu::Buffer noiseBuf = makeBuffer(noisePerRb.size() * sizeof(float),
                                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                       noisePerRb.data());

    const uint64_t outElems = static_cast<uint64_t>(nRxPorts) * nRxPorts * nRb; // complex
    const uint64_t outBytes = outElems * 2 * sizeof(float);
    wgpu::Buffer outBuf = makeBuffer(outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    wgpu::Buffer stagingBuf =
        makeBuffer(outBytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);

    auto layout = interfCovPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layoutRelease(layout);
    std::vector<wgpu::BindGroupEntry> entries(4, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 80, cfgBuf, sizeof(cfg));
    E(1, 81, chanBuf);
    E(2, 82, noiseBuf);
    E(3, 83, outBuf);
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(interfCovPipeline_);
        pass.setBindGroup(0u, bg, (size_t)0, nullptr);
        const uint32_t total = nRxPorts * nRxPorts * nRb;
        pass.dispatchWorkgroups((total + 63u) / 64u, 1u, 1u);
        pass.end();
    }
    enc.copyBufferToBuffer(outBuf, 0, stagingBuf, 0, outBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));

    return mapReadBuffer<float>(stagingBuf, outBytes);
}

bool
SlsChanWgpu::uploadLtSlotsFlat(const std::vector<uint64_t>& offsets,
                               const std::vector<uint32_t>& lens,
                               const std::vector<std::complex<float>>& arena)
{
    if (offsets.size() != lens.size())
    {
        return false;
    }
    if (!dhLtCacheBuf_)
    {
        const uint64_t capBytes = ns3::SlsLtCacheBytes();
        dropBuffer(dhLtCacheBuf_);
        dhLtCacheBuf_ =
            makeBuffer(capBytes,
                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
        if (!dhLtCacheBuf_)
        {
            return false;
        }
    }
    if (offsets.empty())
    {
        return true;
    }
    // One staging write for the whole arena, then GPU-side copies into the
    // scattered ring slots. One writeBuffer per slot made Dawn create and
    // zero-fill a staging buffer per call (3% of a run in MapAtCreation memset
    // and CreateBuffer alone).
    const uint64_t arenaBytes =
        (uint64_t(arena.size()) * sizeof(std::complex<float>) + 3) & ~uint64_t(3);
    if (!ltStagingBuf_ || ltStagingBuf_.getSize() < arenaBytes)
    {
        const uint64_t cap = std::max<uint64_t>(arenaBytes, ltStagingCap_ * 2);
        dropBuffer(ltStagingBuf_);
        ltStagingBuf_ = makeBuffer(cap, WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
        ltStagingCap_ = cap;
        if (!ltStagingBuf_)
        {
            return false;
        }
    }
    queue_.writeBuffer(ltStagingBuf_, 0, arena.data(), arenaBytes);
    wgpu::CommandEncoder enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    uint64_t src = 0;
    for (size_t k = 0; k < offsets.size(); ++k)
    {
        const uint64_t bytes = uint64_t(lens[k]) * sizeof(std::complex<float>);
        enc.copyBufferToBuffer(ltStagingBuf_, src, dhLtCacheBuf_, offsets[k], bytes);
        src += bytes;
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    return true;
}

bool
SlsChanWgpu::readLtSlots(const std::vector<uint64_t>& offsets,
                         const std::vector<uint64_t>& bytes,
                         std::vector<std::complex<float>>& out)
{
    out.clear();
    if (!dhLtCacheBuf_ || offsets.size() != bytes.size() || offsets.empty())
    {
        return false;
    }
    uint64_t total = 0;
    for (uint64_t b : bytes)
    {
        total += b;
    }
    if (!dhSlabStagingBuf_ || dhSlabStagingBuf_.getSize() < total)
    {
        dropBuffer(dhSlabStagingBuf_);
        dhSlabStagingBuf_ = makeBuffer(total, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    uint64_t dst = 0;
    for (size_t k = 0; k < offsets.size(); ++k)
    {
        enc.copyBufferToBuffer(dhLtCacheBuf_, offsets[k], dhSlabStagingBuf_, dst, bytes[k]);
        dst += bytes[k];
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    out = mapReadBuffer<std::complex<float>>(dhSlabStagingBuf_, total);
    return out.size() * sizeof(std::complex<float>) == total;
}

bool
SlsChanWgpu::readWaveSlabs(const std::vector<SlabReadSpec>& slabs,
                           std::vector<std::complex<float>>& out)
{
    SLS_PHASE_SCOPE("WGPU::ReadWaveSlabs");
    out.clear();
    if (slabs.empty())
    {
        return false;
    }
    uint64_t total = 0;
    for (const auto& sl : slabs)
    {
        if (dhWaves_.count(sl.waveId) == 0)
        {
            return false; // evicted -> caller falls back
        }
        total += sl.bytes;
    }
    if (!dhSlabStagingBuf_ || dhSlabStagingBuf_.getSize() < total)
    {
        dropBuffer(dhSlabStagingBuf_);
        dhSlabStagingBuf_ = makeBuffer(total, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    uint64_t dst = 0;
    for (const auto& sl : slabs)
    {
        enc.copyBufferToBuffer(dhWaves_[sl.waveId], sl.srcOffset, dhSlabStagingBuf_, dst, sl.bytes);
        dst += sl.bytes;
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    out = mapReadBuffer<std::complex<float>>(dhSlabStagingBuf_, total);
    return out.size() * sizeof(std::complex<float>) == total;
}

bool
SlsChanWgpu::readWaveSlabs(const std::vector<SlabReadSpec>& slabs, const SlabConsumer& consume)
{
    SLS_PHASE_SCOPE("WGPU::ReadWaveSlabsMapped");
    uint64_t total = 0;
    for (const auto& sl : slabs)
    {
        if (dhWaves_.count(sl.waveId) == 0)
        {
            return false;
        }
        total += sl.bytes;
    }
    if (total == 0)
    {
        return false;
    }
    if (!dhSlabStagingBuf_ || dhSlabStagingBuf_.getSize() < total)
    {
        dropBuffer(dhSlabStagingBuf_);
        dhSlabStagingBuf_ = makeBuffer(total, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    uint64_t dst = 0;
    for (const auto& sl : slabs)
    {
        enc.copyBufferToBuffer(dhWaves_[sl.waveId], sl.srcOffset, dhSlabStagingBuf_, dst, sl.bytes);
        dst += sl.bytes;
    }
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBufferWith(dhSlabStagingBuf_, total, [&](const void* mapped) {
        consume(static_cast<const std::complex<float>*>(mapped),
                total / sizeof(std::complex<float>));
    });
}

bool
SlsChanWgpu::EncodeCovGather(wgpu::ComputePassEncoder& pass,
                             const std::vector<CovCopySpec>& copies,
                             wgpu::Buffer chanBuf,
                             uint64_t chanBytes)
{
    if (copies.empty())
    {
        return true;
    }
    if (!dhGatherPipeline_)
    {
        dhGatherPipeline_ = makePipeline("dh_gather_kernel");
        if (!dhGatherPipeline_)
        {
            return false;
        }
    }
    // One gather dispatch per source wave replaces a copy command per matrix.
    const uint64_t perMatBytes = copies.front().bytes;
    const uint32_t elems = uint32_t(perMatBytes / sizeof(std::complex<float>));
    std::map<uint64_t, std::vector<std::array<uint32_t, 2>>> byWave;
    for (const auto& cp : copies)
    {
        if (dhWaves_.count(cp.waveId) == 0 || cp.bytes != perMatBytes)
        {
            return false;
        }
        byWave[cp.waveId].push_back({uint32_t(cp.srcOffset / sizeof(std::complex<float>)),
                                     uint32_t(cp.dstOffset / sizeof(std::complex<float>))});
    }
    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(bytes, usage);
        }
    };
    auto gatherLayout = dhGatherPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> gatherLayoutRelease(gatherLayout);
    pass.setPipeline(dhGatherPipeline_);
    size_t groupIdx = 0;
    for (const auto& [waveId, specs] : byWave)
    {
        struct GP
        {
            uint32_t nSpec;
            uint32_t elems;
            uint32_t p0;
            uint32_t p1;
        } gp{uint32_t(specs.size()), elems, 0u, 0u};

        // Pooled per-group scratch (grown on demand, reused across batches).
        if (dhGatherGpBufs_.size() <= groupIdx)
        {
            dhGatherGpBufs_.resize(groupIdx + 1);
            dhGatherSpecBufs_.resize(groupIdx + 1);
        }
        if (!dhGatherGpBufs_[groupIdx])
        {
            dhGatherGpBufs_[groupIdx] =
                makeBuffer(sizeof(gp), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        }
        ensureB(dhGatherSpecBufs_[groupIdx],
                specs.size() * sizeof(std::array<uint32_t, 2>),
                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        queue_.writeBuffer(dhGatherGpBufs_[groupIdx], 0, &gp, sizeof(gp));
        queue_.writeBuffer(dhGatherSpecBufs_[groupIdx],
                           0,
                           specs.data(),
                           specs.size() * sizeof(std::array<uint32_t, 2>));
        wgpu::Buffer gpBuf = dhGatherGpBufs_[groupIdx];
        wgpu::Buffer specBuf = dhGatherSpecBufs_[groupIdx];
        ++groupIdx;
        std::vector<wgpu::BindGroupEntry> ge(4, wgpu::Default);
        auto GE = [&](int i2, uint32_t b, wgpu::Buffer buf, uint64_t sz) {
            ge[i2].binding = b;
            ge[i2].buffer = buf;
            ge[i2].offset = 0;
            ge[i2].size = sz;
        };
        GE(0, 96, gpBuf, sizeof(gp));
        GE(1, 97, specBuf, specs.size() * sizeof(std::array<uint32_t, 2>));
        GE(2, 98, dhWaves_[waveId], dhWaves_[waveId].getSize());
        GE(3, 99, chanBuf, chanBytes);
        wgpu::BindGroupDescriptor gbgd = wgpu::Default;
        gbgd.layout = gatherLayout;
        gbgd.entryCount = static_cast<uint32_t>(ge.size());
        gbgd.entries = ge.data();
        wgpu::BindGroup gbg = device_.createBindGroup(gbgd);
        ScopedRelease<wgpu::BindGroup> gbgRelease(gbg);
        pass.setBindGroup(0u, gbg, (size_t)0, nullptr);
        const uint64_t chunksPerSpec = (uint64_t(elems) + 7u) / 8u;
        const uint64_t threads = uint64_t(specs.size()) * chunksPerSpec;
        pass.dispatchWorkgroups(static_cast<uint32_t>((threads + 63u) / 64u), 1u, 1u);
    }

    return true;
}

wgpu::Buffer
SlsChanWgpu::TakeDhStaging(uint64_t bytes)
{
    for (size_t i = 0; i < dhStagingFree_.size(); ++i)
    {
        if (dhStagingFree_[i].getSize() >= bytes)
        {
            wgpu::Buffer b = dhStagingFree_[i];
            dhStagingFree_.erase(dhStagingFree_.begin() + i);
            return b;
        }
    }
    uint64_t size = 256;
    while (size < bytes)
    {
        size <<= 1;
    }
    return makeBuffer(size, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
}

bool
SlsChanWgpu::FinishDhTicket(DhTicket& t,
                            std::vector<std::complex<float>>& probe,
                            std::vector<float>* psdOut)
{
    probe = mapReadBuffer<std::complex<float>>(t.probe, t.probeBytes);
    if (psdOut && t.psd)
    {
        *psdOut = mapReadBuffer<float>(t.psd, t.psdBytes);
    }
    for (wgpu::Buffer* b : {&t.probe, &t.psd})
    {
        if (!*b)
        {
            continue;
        }
        if (dhStagingFree_.size() < 64)
        {
            dhStagingFree_.push_back(*b);
        }
        else
        {
            dropBuffer(*b);
        }
    }
    return !probe.empty();
}

bool
SlsChanWgpu::deferredContractStart(uint32_t nReq,
                                   uint32_t numRb,
                                   uint32_t rxtx,
                                   const std::vector<std::array<uint32_t, 4>>& meta,
                                   const std::vector<std::complex<float>>& ltFlat,
                                   const std::vector<float>& delayFlat,
                                   const std::vector<std::complex<float>>& dopFlat,
                                   const std::vector<float>& rbFreqs,
                                   const std::vector<float>& svitFlat,
                                   uint64_t* waveIdOut,
                                   bool ltResident,
                                   bool wantPsd,
                                   uint64_t& ticketOut)
{
    std::vector<std::complex<float>> unused;
    std::vector<float> psdUnused;
    dhStartTicket_ = &ticketOut;
    const bool ok = deferredContract(nReq,
                                     numRb,
                                     rxtx,
                                     meta,
                                     ltFlat,
                                     delayFlat,
                                     dopFlat,
                                     rbFreqs,
                                     svitFlat,
                                     unused,
                                     waveIdOut,
                                     true,
                                     ltResident,
                                     wantPsd ? &psdUnused : nullptr);
    dhStartTicket_ = nullptr;
    return ok;
}

bool
SlsChanWgpu::deferredContractFinish(uint64_t ticket,
                                    std::vector<std::complex<float>>& probe,
                                    std::vector<float>* psdOut)
{
    auto it = dhTickets_.find(ticket);
    if (it == dhTickets_.end())
    {
        return false;
    }
    DhTicket t = it->second;
    dhTickets_.erase(it);
    const bool ok = FinishDhTicket(t, probe, psdOut);
    if (dhTickets_.empty())
    {
        // Recycle the upload staging of the waves just read.
        device_.tick();
    }
    return ok;
}

std::vector<float>
SlsChanWgpu::computeInterfCovBatchResident(const std::vector<CovCopySpec>& copies,
                                           uint64_t chanBytes,
                                           const std::vector<uint32_t>& desc,
                                           const std::vector<float>& noiseFlat,
                                           uint32_t nChunks,
                                           uint32_t nRxPorts,
                                           uint32_t nTxPorts,
                                           uint32_t nRb)
{
    SLS_PHASE_SCOPE("WGPU::InterfCovResident");
    if (copies.empty() || chanBytes == 0)
    {
        return {};
    }
    if (!interfCovBatchPipeline_)
    {
        interfCovBatchPipeline_ = makePipeline("gen_interf_cov_batch_kernel");
        if (!interfCovBatchPipeline_)
        {
            return {};
        }
    }

    struct Cfg
    {
        uint32_t nChunks;
        uint32_t nRxPorts;
        uint32_t nTxPorts;
        uint32_t nRb;
    } cfg{nChunks, nRxPorts, nTxPorts, nRb};

    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(bytes, usage);
        }
    };
    const uint64_t outElems = static_cast<uint64_t>(nChunks) * nRxPorts * nRxPorts * nRb;
    const uint64_t outBytes = outElems * 2 * sizeof(float);
    if (!covCfgBuf_)
    {
        dropBuffer(covCfgBuf_);
        covCfgBuf_ = makeBuffer(sizeof(cfg), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    }
    ensureB(covChanBuf_, chanBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensureB(covDescBuf_,
            desc.size() * sizeof(uint32_t),
            WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensureB(covNoiseBuf_,
            noiseFlat.size() * sizeof(float),
            WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensureB(covOutBuf_, outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    ensureB(covStagingBuf_, outBytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    queue_.writeBuffer(covCfgBuf_, 0, &cfg, sizeof(cfg));
    queue_.writeBuffer(covDescBuf_, 0, desc.data(), desc.size() * sizeof(uint32_t));
    queue_.writeBuffer(covNoiseBuf_, 0, noiseFlat.data(), noiseFlat.size() * sizeof(float));
    wgpu::Buffer cfgBuf = covCfgBuf_;
    wgpu::Buffer chanBuf = covChanBuf_;
    wgpu::Buffer descBuf = covDescBuf_;
    wgpu::Buffer noiseBuf = covNoiseBuf_;
    wgpu::Buffer outBuf = covOutBuf_;
    wgpu::Buffer stagingBuf = covStagingBuf_;

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);

    // Gathers write chanBuf; dispatch-order visibility makes the covariance
    // dispatch below see the assembled input.
    if (!EncodeCovGather(pass, copies, chanBuf, chanBytes))
    {
        return {};
    }

    // Covariance dispatch over the assembled input.
    auto layout = interfCovBatchPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layoutRelease(layout);
    std::vector<wgpu::BindGroupEntry> entries(5, wgpu::Default);
    auto E = [&](int i2, uint32_t b, wgpu::Buffer buf, uint64_t sz) {
        entries[i2].binding = b;
        entries[i2].buffer = buf;
        entries[i2].offset = 0;
        entries[i2].size = sz;
    };
    E(0, 84, cfgBuf, sizeof(cfg));
    E(1, 85, chanBuf, chanBytes);
    E(2, 86, descBuf, desc.size() * sizeof(uint32_t));
    E(3, 87, noiseBuf, noiseFlat.size() * sizeof(float));
    E(4, 88, outBuf, outBytes);
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);
    pass.setPipeline(interfCovBatchPipeline_);
    pass.setBindGroup(0u, bg, (size_t)0, nullptr);
    const uint64_t threads = static_cast<uint64_t>(nChunks) * nRxPorts * nRxPorts * nRb;
    pass.dispatchWorkgroups(static_cast<uint32_t>((threads + 63u) / 64u), 1u, 1u);
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, stagingBuf, 0, outBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBuffer<float>(stagingBuf, outBytes);
}

std::vector<float>
SlsChanWgpu::computeInterfCovPrecoded(const std::vector<CovCopySpec>& copies,
                                      const std::vector<float>& hostChan,
                                      uint64_t hostChanOffset,
                                      uint64_t chanBytes,
                                      const std::vector<uint32_t>& chunkDesc,
                                      const std::vector<uint32_t>& intfDesc,
                                      const std::vector<float>& gramFlat,
                                      const std::vector<float>& noiseFlat,
                                      uint32_t nChunks,
                                      uint32_t nRxPorts,
                                      uint32_t nTxPorts,
                                      uint32_t nRb)
{
    SLS_PHASE_SCOPE("WGPU::InterfCovPrecoded");
    if (nChunks == 0 || chunkDesc.size() != size_t(nChunks) * 2 ||
        noiseFlat.size() != size_t(nChunks) * nRb)
    {
        return {};
    }
    if (!interfCovPrecPipeline_)
    {
        interfCovPrecPipeline_ = makePipeline("gen_interf_cov_prec_kernel");
        if (!interfCovPrecPipeline_)
        {
            return {};
        }
    }
    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(bytes, usage);
        }
        return bool(buf);
    };

    struct Cfg
    {
        uint32_t nChunks;
        uint32_t nRxPorts;
        uint32_t nTxPorts;
        uint32_t nRb;
    } cfg{nChunks, nRxPorts, nTxPorts, nRb};

    // Storage bindings must not be empty, so absent inputs bind a stub.
    const uint64_t chanB = std::max<uint64_t>(chanBytes, 8);
    const uint64_t intfB = std::max<uint64_t>(intfDesc.size() * sizeof(uint32_t), 8);
    const uint64_t gramB = std::max<uint64_t>(gramFlat.size() * sizeof(float), 8);
    const uint64_t chunkB = chunkDesc.size() * sizeof(uint32_t);
    const uint64_t noiseB = noiseFlat.size() * sizeof(float);
    const uint64_t outElems = uint64_t(nChunks) * nRxPorts * nRxPorts * nRb;
    const uint64_t outBytes = outElems * 2 * sizeof(float);
    const auto storageIn = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    if (!covCfgBuf_)
    {
        covCfgBuf_ = makeBuffer(sizeof(cfg), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    }
    if (!covCfgBuf_ || !ensureB(covChanBuf_, chanB, storageIn) ||
        !ensureB(covChunkDescBuf_, chunkB, storageIn) || !ensureB(covDescBuf_, intfB, storageIn) ||
        !ensureB(covGramBuf_, gramB, storageIn) || !ensureB(covNoiseBuf_, noiseB, storageIn) ||
        !ensureB(covOutBuf_, outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc) ||
        !ensureB(covStagingBuf_, outBytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst))
    {
        return {};
    }
    queue_.writeBuffer(covCfgBuf_, 0, &cfg, sizeof(cfg));
    if (!hostChan.empty())
    {
        queue_.writeBuffer(covChanBuf_,
                           hostChanOffset,
                           hostChan.data(),
                           hostChan.size() * sizeof(float));
    }
    queue_.writeBuffer(covChunkDescBuf_, 0, chunkDesc.data(), chunkB);
    if (!intfDesc.empty())
    {
        queue_.writeBuffer(covDescBuf_, 0, intfDesc.data(), intfDesc.size() * sizeof(uint32_t));
    }
    if (!gramFlat.empty())
    {
        queue_.writeBuffer(covGramBuf_, 0, gramFlat.data(), gramFlat.size() * sizeof(float));
    }
    queue_.writeBuffer(covNoiseBuf_, 0, noiseFlat.data(), noiseB);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    auto pass = enc.beginComputePass(wgpu::Default);
    ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
    if (!EncodeCovGather(pass, copies, covChanBuf_, chanB))
    {
        pass.end();
        return {};
    }
    std::vector<wgpu::BindGroupEntry> entries(7, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 140, covCfgBuf_, sizeof(cfg));
    E(1, 141, covChanBuf_, chanB);
    E(2, 142, covChunkDescBuf_, chunkB);
    E(3, 143, covDescBuf_, intfB);
    E(4, 144, covGramBuf_, gramB);
    E(5, 145, covNoiseBuf_, noiseB);
    E(6, 146, covOutBuf_, outBytes);
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    wgpu::BindGroupLayout bgLayout11 = interfCovPrecPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> bgLayout11Release(bgLayout11);
    bgd.layout = bgLayout11;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);
    pass.setPipeline(interfCovPrecPipeline_);
    pass.setBindGroup(0u, bg, (size_t)0, nullptr);
    const uint64_t groups = (outElems + 63) / 64;
    const uint32_t gx = uint32_t(std::min<uint64_t>(groups, 65535u));
    pass.dispatchWorkgroups(gx, uint32_t((groups + gx - 1) / gx), 1);
    pass.end();
    enc.copyBufferToBuffer(covOutBuf_, 0, covStagingBuf_, 0, outBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBuffer<float>(covStagingBuf_, outBytes);
}

std::vector<float>
SlsChanWgpu::computeInterfCovBatch(const std::vector<float>& chanFlat,
                                   const std::vector<uint32_t>& desc,
                                   const std::vector<float>& noiseFlat,
                                   uint32_t nChunks,
                                   uint32_t nRxPorts,
                                   uint32_t nTxPorts,
                                   uint32_t nRb)
{
    SLS_PHASE_SCOPE("WGPU::InterfCovBatch");
    if (!interfCovBatchPipeline_)
    {
        interfCovBatchPipeline_ = makePipeline("gen_interf_cov_batch_kernel");
        assert(interfCovBatchPipeline_ && "missing gen_interf_cov_batch_kernel in WGSL");
    }

    struct Cfg
    {
        uint32_t nChunks;
        uint32_t nRxPorts;
        uint32_t nTxPorts;
        uint32_t nRb;
    } cfg{nChunks, nRxPorts, nTxPorts, nRb};

    auto ensureB = [this](wgpu::Buffer& buf, uint64_t bytes, WGPUBufferUsage usage) {
        if (!buf || buf.getSize() < bytes)
        {
            dropBuffer(buf);
            buf = makeBuffer(bytes, usage);
        }
    };
    const uint64_t chanBytes =
        std::max<uint64_t>(chanFlat.size() * sizeof(float), 2 * sizeof(float));
    const uint64_t outElems = static_cast<uint64_t>(nChunks) * nRxPorts * nRxPorts * nRb;
    const uint64_t outBytes = outElems * 2 * sizeof(float);
    if (!covCfgBuf_)
    {
        dropBuffer(covCfgBuf_);
        covCfgBuf_ = makeBuffer(sizeof(cfg), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    }
    ensureB(covChanBuf_, chanBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensureB(covDescBuf_,
            desc.size() * sizeof(uint32_t),
            WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensureB(covNoiseBuf_,
            noiseFlat.size() * sizeof(float),
            WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    ensureB(covOutBuf_, outBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    ensureB(covStagingBuf_, outBytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    queue_.writeBuffer(covCfgBuf_, 0, &cfg, sizeof(cfg));
    if (!chanFlat.empty())
    {
        queue_.writeBuffer(covChanBuf_, 0, chanFlat.data(), chanFlat.size() * sizeof(float));
    }
    queue_.writeBuffer(covDescBuf_, 0, desc.data(), desc.size() * sizeof(uint32_t));
    queue_.writeBuffer(covNoiseBuf_, 0, noiseFlat.data(), noiseFlat.size() * sizeof(float));
    wgpu::Buffer cfgBuf = covCfgBuf_;
    wgpu::Buffer chanBuf = covChanBuf_;
    wgpu::Buffer descBuf = covDescBuf_;
    wgpu::Buffer noiseBuf = covNoiseBuf_;
    wgpu::Buffer outBuf = covOutBuf_;
    wgpu::Buffer stagingBuf = covStagingBuf_;

    auto layout = interfCovBatchPipeline_.getBindGroupLayout(0);
    ScopedRelease<wgpu::BindGroupLayout> layoutRelease(layout);
    std::vector<wgpu::BindGroupEntry> entries(5, wgpu::Default);
    auto E = [&](int i, uint32_t b, wgpu::Buffer buf, uint64_t sz = WGPU_WHOLE_SIZE) {
        entries[i].binding = b;
        entries[i].buffer = buf;
        entries[i].offset = 0;
        entries[i].size = sz;
    };
    E(0, 84, cfgBuf, sizeof(cfg));
    E(1, 85, chanBuf, chanBytes);
    E(2, 86, descBuf, desc.size() * sizeof(uint32_t));
    E(3, 87, noiseBuf, noiseFlat.size() * sizeof(float));
    E(4, 88, outBuf, outBytes);
    wgpu::BindGroupDescriptor bgd = wgpu::Default;
    bgd.layout = layout;
    bgd.entryCount = static_cast<uint32_t>(entries.size());
    bgd.entries = entries.data();
    wgpu::BindGroup bg = device_.createBindGroup(bgd);
    ScopedRelease<wgpu::BindGroup> bgRelease(bg);

    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    {
        auto pass = enc.beginComputePass(wgpu::Default);
        ScopedRelease<wgpu::ComputePassEncoder> passRelease(pass);
        pass.setPipeline(interfCovBatchPipeline_);
        pass.setBindGroup(0u, bg, (size_t)0, nullptr);
        const uint32_t total = nChunks * nRxPorts * nRxPorts * nRb;
        pass.dispatchWorkgroups((total + 63u) / 64u, 1u, 1u);
        pass.end();
    }
    enc.copyBufferToBuffer(outBuf, 0, stagingBuf, 0, outBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));

    return mapReadBuffer<float>(stagingBuf, outBytes);
}

void
SlsChanWgpu::waitForSpecBatch()
{
    waitIdle();
}

bool
SlsChanWgpu::readSpecHBatchInto(uint32_t nLinks,
                                uint32_t numRb,
                                uint32_t rxtx,
                                uint32_t nSlots,
                                std::complex<float>* dst)
{
    if (!reduceBatchOutBuf_)
    {
        return false;
    }
    // Per-port H sections for all nSlots:
    // dst[slot][link][rb][tx*nRx+rx], nSlots * nLinks * numRb * rxtx complexes.
    const uint64_t totalBytes =
        uint64_t(nSlots) * nLinks * numRb * rxtx * sizeof(std::complex<float>);
    assert(reduceBatchOutBuf_.getSize() >= totalBytes);
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(reduceBatchOutBuf_, 0, reduceBatchStagingBuf_, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBufferInto(reduceBatchStagingBuf_, totalBytes, dst);
}

bool
SlsChanWgpu::readPowBatchInto(uint32_t nLinks, uint32_t numRb, uint32_t nSlots, float* dst)
{
    if (!powBatchOutBuf_)
    {
        return false;
    }
    // Forward scalar-power sections for all nSlots, then the mirrored
    // reverse sections: dst must hold 2 * nSlots * nLinks * numRb floats.
    const uint64_t totalBytes = 2ull * nSlots * nLinks * numRb * sizeof(float);
    assert(powBatchOutBuf_.getSize() >= totalBytes);
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(powBatchOutBuf_, 0, powBatchStagingBuf_, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBufferInto(powBatchStagingBuf_, totalBytes, dst);
}

bool
SlsChanWgpu::readSpecHAndPowBatchInto(uint32_t nLinks,
                                      uint32_t numRb,
                                      uint32_t rxtx,
                                      uint32_t nSlots,
                                      std::complex<float>* hDst,
                                      float* powDst,
                                      uint32_t beamIdx)
{
    if (!reduceBatchOutBuf_ || !powBatchOutBuf_)
    {
        return false;
    }
    // Fused readback: both copies in ONE encoder/submit/waitIdle. The
    // separate readSpecHBatchInto + readPowBatchInto pair costs two full
    // GPU round-trips per chunk; the wait dominates (~ms each on D3D12),
    // so fusing halves the per-chunk readback latency.
    const uint64_t hBytes = uint64_t(nSlots) * nLinks * numRb * rxtx * sizeof(std::complex<float>);
    const uint64_t powBytes = 2ull * nSlots * nLinks * numRb * sizeof(float);
    assert(reduceBatchOutBuf_.getSize() >= hBytes);
    assert(powBatchOutBuf_.getSize() >= powBytes);
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    // Beam sections are contiguous; beamIdx selects which to copy back.
    const uint64_t hSrcOff = uint64_t(beamIdx) * hBytes;
    const uint64_t powSrcOff = uint64_t(beamIdx) * powBytes;
    enc.copyBufferToBuffer(reduceBatchOutBuf_, hSrcOff, reduceBatchStagingBuf_, 0, hBytes);
    enc.copyBufferToBuffer(powBatchOutBuf_, powSrcOff, powBatchStagingBuf_, 0, powBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    const bool okH = mapReadBufferInto(reduceBatchStagingBuf_, hBytes, hDst);
    const bool okP = mapReadBufferInto(powBatchStagingBuf_, powBytes, powDst);
    return okH && okP;
}

std::vector<std::complex<float>>
SlsChanWgpu::readSpecBatch(uint32_t nLinks,
                           uint32_t numRb,
                           uint32_t numRxPorts,
                           uint32_t numTxPorts)
{
    const uint64_t totalBytes =
        uint64_t(nLinks) * numRxPorts * numTxPorts * numRb * sizeof(std::complex<float>);
    std::vector<std::complex<float>> result(totalBytes / sizeof(std::complex<float>));
    if (!readSpecBatchInto(nLinks, numRb, numRxPorts, numTxPorts, result.data()))
    {
        return {};
    }
    return result;
}

bool
SlsChanWgpu::readSpecBatchInto(uint32_t /*nLinks*/,
                               uint32_t /*numRb*/,
                               uint32_t /*numRxPorts*/,
                               uint32_t /*numTxPorts*/,
                               std::complex<float>* /*dst*/)
{
    // specBatchOutBuf_ is no longer allocated; gen_spec_pow_kernel replaced
    // gen_spec_batch + reduce with a fused kernel that outputs rb_pow_out
    // directly. Use readReducedPowInto() instead.
    return false;
}

bool
SlsChanWgpu::readReducedPowInto(uint32_t nLinks, uint32_t numRb, float* dst)
{
    if (!reduceBatchOutBuf_)
    {
        return false;
    }
    const uint64_t totalBytes = uint64_t(nLinks) * numRb * sizeof(float);
    assert(reduceBatchOutBuf_.getSize() >= totalBytes);
    auto enc = device_.createCommandEncoder(wgpu::Default);
    ScopedRelease<wgpu::CommandEncoder> encRelease(enc);
    enc.copyBufferToBuffer(reduceBatchOutBuf_, 0, reduceBatchStagingBuf_, 0, totalBytes);
    SubmitAndRelease(queue_, enc.finish(wgpu::Default));
    waitIdle();
    return mapReadBufferInto(reduceBatchStagingBuf_, totalBytes, dst);
}

// -- Save all channel metrics to HDF5 (matches NVIDIA slsChan::saveSlsChanToH5File) --
#ifdef SLS_CHAN_HDF5
namespace
{

void
createGroup(hid_t loc, const char* name)
{
    if (H5Lexists(loc, name, H5P_DEFAULT) <= 0)
    {
        hid_t grp = H5Gcreate2(loc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Gclose(grp);
    }
}

void
writeDatasetFloat(hid_t loc, const char* name, const float* data, hsize_t count)
{
    hid_t dset = H5Tcopy(H5T_NATIVE_FLOAT);
    hid_t space = H5Screate_simple(1, &count, nullptr);
    hid_t dsetId = H5Dcreate(loc, name, dset, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dsetId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(dsetId);
    H5Sclose(space);
    H5Tclose(dset);
}

void
writeDatasetUint32(hid_t loc, const char* name, const uint32_t* data, hsize_t count)
{
    hid_t dset = H5Tcopy(H5T_NATIVE_UINT32);
    hid_t space = H5Screate_simple(1, &count, nullptr);
    hid_t dsetId = H5Dcreate(loc, name, dset, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dsetId, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(dsetId);
    H5Sclose(space);
    H5Tclose(dset);
}

static void writeSlsChanHdf5File(const std::string& filename,
                                 const std::vector<LinkParams>& links,
                                 uint32_t nSite,
                                 uint32_t nUT,
                                 const std::vector<ClusterParamsGpu>& clusterParams,
                                 const std::vector<ActiveLink>& activeLinks,
                                 const std::vector<std::complex<float>>& cirCoe,
                                 const std::vector<uint32_t>& cirNormDelay,
                                 const std::vector<uint32_t>& cirNtaps,
                                 const std::vector<std::complex<float>>& cfrPrbg,
                                 uint32_t nPrbg,
                                 const std::vector<float>& xpr,
                                 const std::vector<float>& phiNmAoA,
                                 const std::vector<float>& phiNmAoD,
                                 const std::vector<float>& thetaNmZOA,
                                 const std::vector<float>& thetaNmZOD,
                                 float scSpacingHz,
                                 uint32_t fftSize,
                                 uint32_t nPrb,
                                 uint32_t nSnapshotPerSlot,
                                 float centerFreqHz,
                                 float bandwidthHz,
                                 uint32_t nUeAnt,
                                 uint32_t nBsAnt,
                                 const SsCmnParams& ssCmn,
                                 const std::vector<CellParam>& cells,
                                 const std::vector<CellParamSS>& cellsSS,
                                 const std::vector<UtParam>& uts,
                                 float isd,
                                 float bsHeight,
                                 float minBsUeDist2d,
                                 float maxBsUeDist2dIndoor,
                                 float indoorUtPercent,
                                 uint32_t nSectorPerSite);

} // namespace

// Minimal HDF5 writer for the ns-3 LSP-only batch path. Emits just the
// datasets `minimal_analyzer.py` / `analysis_channel_stats.py` need for
// outdoor coupling-loss / SIR / SINR calibration: `linkParams`,
// `activeLinkParams`, and `topology/{nSite,nUT,nSector}`. Used when
// the small-scale GPU buffers (clusters, rays, CIR, CFR) weren't
// populated.
namespace
{

static void
writeLspOnlyHdf5(const std::string& filename,
                 const std::vector<LinkParams>& links,
                 const std::vector<CellParam>& cells,
                 const std::vector<UtParam>& uts,
                 uint32_t nSite,
                 uint32_t nUT,
                 uint32_t nSectorPerSite,
                 uint32_t gpuScenario,
                 float centerFreqHz)
{
    if (std::filesystem::exists(filename))
    {
        SLS_CERR << "writeLspOnlyHdf5: " << filename << " already exists" << std::endl;
        return;
    }
    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0)
    {
        SLS_CERR << "writeLspOnlyHdf5: failed to create " << filename << std::endl;
        return;
    }
    const uint32_t nLinks = nSite * nUT;

    // linkParams compound matches the LinkParamsHdf5 layout the
    // NVIDIA analyzer reads. All 24 fields are emitted; the LSP-only
    // path leaves the small-scale-specific ones (mu_lgZSD etc) at
    // their GPU-computed values from cal_link_param_kernel.
    {
        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(LinkParamsHdf5));
        H5Tinsert(compoundType, "cid", offsetof(LinkParamsHdf5, cid), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "d2d", offsetof(LinkParamsHdf5, d2d), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "d2d_in", offsetof(LinkParamsHdf5, d2d_in), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "d2d_out", offsetof(LinkParamsHdf5, d2d_out), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "d3d", offsetof(LinkParamsHdf5, d3d), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "d3d_in", offsetof(LinkParamsHdf5, d3d_in), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "d3d_out", offsetof(LinkParamsHdf5, d3d_out), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType,
                  "phi_LOS_AOD",
                  offsetof(LinkParamsHdf5, phi_LOS_AOD),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType,
                  "theta_LOS_ZOD",
                  offsetof(LinkParamsHdf5, theta_LOS_ZOD),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType,
                  "phi_LOS_AOA",
                  offsetof(LinkParamsHdf5, phi_LOS_AOA),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType,
                  "theta_LOS_ZOA",
                  offsetof(LinkParamsHdf5, theta_LOS_ZOA),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "losInd", offsetof(LinkParamsHdf5, losInd), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "pathloss", offsetof(LinkParamsHdf5, pathloss), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "SF", offsetof(LinkParamsHdf5, SF), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "K", offsetof(LinkParamsHdf5, K), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "DS", offsetof(LinkParamsHdf5, DS), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "ASD", offsetof(LinkParamsHdf5, ASD), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "ASA", offsetof(LinkParamsHdf5, ASA), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "mu_lgZSD", offsetof(LinkParamsHdf5, mu_lgZSD), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType,
                  "sigma_lgZSD",
                  offsetof(LinkParamsHdf5, sigma_lgZSD),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType,
                  "mu_offset_ZOD",
                  offsetof(LinkParamsHdf5, mu_offset_ZOD),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "ZSD", offsetof(LinkParamsHdf5, ZSD), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "ZSA", offsetof(LinkParamsHdf5, ZSA), H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "delta_tau", offsetof(LinkParamsHdf5, delta_tau), H5T_NATIVE_FLOAT);

        std::vector<LinkParamsHdf5> h5(nLinks);
        for (uint32_t i = 0; i < nLinks && i < links.size(); ++i)
        {
            const LinkParams& lk = links[i];
            h5[i].cid = (nUT > 0) ? i / nUT : 0u;
            h5[i].d2d = lk.d2d;
            h5[i].d2d_in = lk.d2d_in;
            h5[i].d2d_out = lk.d2d_out;
            h5[i].d3d = lk.d3d;
            h5[i].d3d_in = lk.d3d_in;
            h5[i].d3d_out = lk.d3d_out;
            // Note: LinkParams stores phi/theta in
            //   phi_LOS_AOD, phi_LOS_AOA, theta_LOS_ZOD, theta_LOS_ZOA
            // which matches the HDF5 names.
            h5[i].phi_LOS_AOD = lk.phi_LOS_AOD;
            h5[i].phi_LOS_AOA = lk.phi_LOS_AOA;
            h5[i].theta_LOS_ZOD = lk.theta_LOS_ZOD;
            h5[i].theta_LOS_ZOA = lk.theta_LOS_ZOA;
            h5[i].losInd = lk.losInd;
            h5[i].pathloss = lk.pathloss;
            h5[i].SF = lk.SF;
            h5[i].K = lk.K;
            h5[i].DS = lk.DS;
            h5[i].ASD = lk.ASD;
            h5[i].ASA = lk.ASA;
            h5[i].ZSD = lk.ZSD;
            h5[i].ZSA = lk.ZSA;
            h5[i].mu_lgZSD = lk.mu_lgZSD;
            h5[i].sigma_lgZSD = lk.sigma_lgZSD;
            h5[i].mu_offset_ZOD = lk.mu_offset_ZOD;
            h5[i].delta_tau = 0.0f;
        }
        hsize_t dims = nLinks;
        hid_t space = H5Screate_simple(1, &dims, nullptr);
        hid_t dset = H5Dcreate2(file,
                                "linkParams",
                                compoundType,
                                space,
                                H5P_DEFAULT,
                                H5P_DEFAULT,
                                H5P_DEFAULT);
        H5Dwrite(dset, compoundType, H5S_ALL, H5S_ALL, H5P_DEFAULT, h5.data());
        H5Dclose(dset);
        H5Sclose(space);
        H5Tclose(compoundType);
    }

    // activeLinkParams compound -- synthesised from site-major flat
    // layout. minimal_analyzer.py reads this just to obtain the link
    // count.
    {
        struct ActiveRec
        {
            uint32_t cid, uid, linkIdx, lspReadIdx;
        };

        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(ActiveRec));
        H5Tinsert(compoundType, "cid", offsetof(ActiveRec, cid), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "uid", offsetof(ActiveRec, uid), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "linkIdx", offsetof(ActiveRec, linkIdx), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "lspReadIdx", offsetof(ActiveRec, lspReadIdx), H5T_NATIVE_UINT32);

        std::vector<ActiveRec> rec(nLinks);
        for (uint32_t i = 0; i < nLinks; ++i)
        {
            rec[i].cid = (nUT > 0) ? i / nUT : 0u;
            rec[i].uid = (nUT > 0) ? i % nUT : 0u;
            rec[i].linkIdx = i;
            rec[i].lspReadIdx = i;
        }
        hsize_t dims = nLinks;
        hid_t space = H5Screate_simple(1, &dims, nullptr);
        hid_t dset = H5Dcreate2(file,
                                "activeLinkParams",
                                compoundType,
                                space,
                                H5P_DEFAULT,
                                H5P_DEFAULT,
                                H5P_DEFAULT);
        H5Dwrite(dset, compoundType, H5S_ALL, H5S_ALL, H5P_DEFAULT, rec.data());
        H5Dclose(dset);
        H5Sclose(space);
        H5Tclose(compoundType);
    }

    // topology group with nSite / nUT / nSector scalars + cellParams +
    // utParams (group-of-arrays layout the analyzer expects).
    {
        hid_t topo = H5Gcreate2(file, "topology", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        auto writeU32 = [&](const char* name, uint32_t val) {
            hsize_t one = 1;
            hid_t space = H5Screate_simple(1, &one, nullptr);
            hid_t dset = H5Dcreate2(topo,
                                    name,
                                    H5T_NATIVE_UINT32,
                                    space,
                                    H5P_DEFAULT,
                                    H5P_DEFAULT,
                                    H5P_DEFAULT);
            H5Dwrite(dset, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val);
            H5Dclose(dset);
            H5Sclose(space);
        };
        writeU32("nSite", nSite);
        writeU32("nUT", nUT);
        writeU32("nSector", nSectorPerSite);

        // topology/cellParams: compound dataset with cid, siteId,
        // loc[3], antPanelIdx, antPanelOrientation[3].
        if (!cells.empty())
        {
            struct CellRec
            {
                uint32_t cid;
                uint32_t siteId;
                float loc[3];
                uint32_t antPanelIdx;
                float antPanelOrientation[3];
            };

            const hsize_t arr3Dims[1] = {3};
            hid_t arr3 = H5Tarray_create(H5T_NATIVE_FLOAT, 1, arr3Dims);
            hid_t cellType = H5Tcreate(H5T_COMPOUND, sizeof(CellRec));
            H5Tinsert(cellType, "cid", offsetof(CellRec, cid), H5T_NATIVE_UINT32);
            H5Tinsert(cellType, "siteId", offsetof(CellRec, siteId), H5T_NATIVE_UINT32);
            H5Tinsert(cellType, "loc", offsetof(CellRec, loc), arr3);
            H5Tinsert(cellType, "antPanelIdx", offsetof(CellRec, antPanelIdx), H5T_NATIVE_UINT32);
            H5Tinsert(cellType,
                      "antPanelOrientation",
                      offsetof(CellRec, antPanelOrientation),
                      arr3);

            std::vector<CellRec> rec(cells.size());
            for (size_t i = 0; i < cells.size(); ++i)
            {
                rec[i].cid = cells[i].cid;
                rec[i].siteId = cells[i].siteId;
                rec[i].loc[0] = cells[i].loc[0];
                rec[i].loc[1] = cells[i].loc[1];
                rec[i].loc[2] = cells[i].loc[2];
                rec[i].antPanelIdx = cells[i].antPanelIdx;
                rec[i].antPanelOrientation[0] = cells[i].antPanelOrientation[0];
                rec[i].antPanelOrientation[1] = cells[i].antPanelOrientation[1];
                rec[i].antPanelOrientation[2] = cells[i].antPanelOrientation[2];
            }
            hsize_t dims = rec.size();
            hid_t space = H5Screate_simple(1, &dims, nullptr);
            hid_t dset = H5Dcreate2(topo,
                                    "cellParams",
                                    cellType,
                                    space,
                                    H5P_DEFAULT,
                                    H5P_DEFAULT,
                                    H5P_DEFAULT);
            H5Dwrite(dset, cellType, H5S_ALL, H5S_ALL, H5P_DEFAULT, rec.data());
            H5Dclose(dset);
            H5Sclose(space);
            H5Tclose(cellType);
            H5Tclose(arr3);
        }

        // topology/utParams: group of separate-array datasets. The
        // analyzer reads uid / loc_x / loc_y / loc_z / outdoor_ind /
        // antPanelIdx / velocity_x/y/z / d_2d_in.
        if (!uts.empty())
        {
            hid_t utg = H5Gcreate2(topo, "utParams", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            const size_t n = uts.size();
            std::vector<uint32_t> uid(n), outdoor(n), antIdx(n);
            std::vector<float> lx(n), ly(n), lz(n), vx(n), vy(n), vz(n), d2din(n);
            for (size_t i = 0; i < n; ++i)
            {
                uid[i] = static_cast<uint32_t>(i);
                lx[i] = uts[i].loc.x;
                ly[i] = uts[i].loc.y;
                lz[i] = uts[i].loc.z;
                outdoor[i] = uts[i].outdoor_ind;
                antIdx[i] = 0u;
                vx[i] = 0.0f;
                vy[i] = 0.0f;
                vz[i] = 0.0f;
                d2din[i] = uts[i].d_2d_in;
            }
            auto writeArr = [&](const char* name, hid_t dtype, const void* data) {
                hsize_t dims = n;
                hid_t space = H5Screate_simple(1, &dims, nullptr);
                hid_t dset =
                    H5Dcreate2(utg, name, dtype, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
                H5Dclose(dset);
                H5Sclose(space);
            };
            writeArr("uid", H5T_NATIVE_UINT32, uid.data());
            writeArr("loc_x", H5T_NATIVE_FLOAT, lx.data());
            writeArr("loc_y", H5T_NATIVE_FLOAT, ly.data());
            writeArr("loc_z", H5T_NATIVE_FLOAT, lz.data());
            writeArr("outdoor_ind", H5T_NATIVE_UINT32, outdoor.data());
            writeArr("antPanelIdx", H5T_NATIVE_UINT32, antIdx.data());
            writeArr("velocity_x", H5T_NATIVE_FLOAT, vx.data());
            writeArr("velocity_y", H5T_NATIVE_FLOAT, vy.data());
            writeArr("velocity_z", H5T_NATIVE_FLOAT, vz.data());
            writeArr("d_2d_in", H5T_NATIVE_FLOAT, d2din.data());
            H5Gclose(utg);
        }
        H5Gclose(topo);
    }

    // systemLevelConfig compound: the analyzer reads scenario + isd +
    // n_site etc here. Minimal-but-sufficient set.
    {
        struct SysRec
        {
            uint32_t scenario;
            float isd;
            uint32_t n_site;
            uint32_t n_sector_per_site;
            uint32_t n_ut;
            uint32_t optional_pl_ind;
            uint32_t o2i_building_penetr_loss_ind;
            uint32_t o2i_car_penetr_loss_ind;
            uint32_t enable_near_field_effect;
            uint32_t enable_non_stationarity;
            float force_los_prob[2];
            float force_ut_speed[3];
            float force_indoor_ratio;
            uint32_t disable_pl_shadowing;
            uint32_t disable_small_scale_fading;
            uint32_t enable_per_tti_lsp;
            uint32_t enable_propagation_delay;
        };

        SysRec rec{};
        rec.scenario = gpuScenario;
        rec.isd = 0.0f;
        rec.n_site = nSite;
        rec.n_sector_per_site = nSectorPerSite;
        rec.n_ut = nUT;
        rec.force_los_prob[0] = -1.0f;
        rec.force_los_prob[1] = -1.0f;
        rec.enable_propagation_delay = 1u;

        const hsize_t arr2Dims[1] = {2};
        const hsize_t arr3SysDims[1] = {3};
        hid_t arr2 = H5Tarray_create(H5T_NATIVE_FLOAT, 1, arr2Dims);
        hid_t arr3 = H5Tarray_create(H5T_NATIVE_FLOAT, 1, arr3SysDims);
        hid_t sysType = H5Tcreate(H5T_COMPOUND, sizeof(SysRec));
        H5Tinsert(sysType, "scenario", offsetof(SysRec, scenario), H5T_NATIVE_UINT32);
        H5Tinsert(sysType, "isd", offsetof(SysRec, isd), H5T_NATIVE_FLOAT);
        H5Tinsert(sysType, "n_site", offsetof(SysRec, n_site), H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "n_sector_per_site",
                  offsetof(SysRec, n_sector_per_site),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType, "n_ut", offsetof(SysRec, n_ut), H5T_NATIVE_UINT32);
        H5Tinsert(sysType, "optional_pl_ind", offsetof(SysRec, optional_pl_ind), H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "o2i_building_penetr_loss_ind",
                  offsetof(SysRec, o2i_building_penetr_loss_ind),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "o2i_car_penetr_loss_ind",
                  offsetof(SysRec, o2i_car_penetr_loss_ind),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "enable_near_field_effect",
                  offsetof(SysRec, enable_near_field_effect),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "enable_non_stationarity",
                  offsetof(SysRec, enable_non_stationarity),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType, "force_los_prob", offsetof(SysRec, force_los_prob), arr2);
        H5Tinsert(sysType, "force_ut_speed", offsetof(SysRec, force_ut_speed), arr3);
        H5Tinsert(sysType,
                  "force_indoor_ratio",
                  offsetof(SysRec, force_indoor_ratio),
                  H5T_NATIVE_FLOAT);
        H5Tinsert(sysType,
                  "disable_pl_shadowing",
                  offsetof(SysRec, disable_pl_shadowing),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "disable_small_scale_fading",
                  offsetof(SysRec, disable_small_scale_fading),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "enable_per_tti_lsp",
                  offsetof(SysRec, enable_per_tti_lsp),
                  H5T_NATIVE_UINT32);
        H5Tinsert(sysType,
                  "enable_propagation_delay",
                  offsetof(SysRec, enable_propagation_delay),
                  H5T_NATIVE_UINT32);

        hsize_t one = 1;
        hid_t space = H5Screate_simple(1, &one, nullptr);
        hid_t dset = H5Dcreate2(file,
                                "systemLevelConfig",
                                sysType,
                                space,
                                H5P_DEFAULT,
                                H5P_DEFAULT,
                                H5P_DEFAULT);
        H5Dwrite(dset, sysType, H5S_ALL, H5S_ALL, H5P_DEFAULT, &rec);
        H5Dclose(dset);
        H5Sclose(space);
        H5Tclose(sysType);
        H5Tclose(arr2);
        H5Tclose(arr3);
    }

    // simConfig compound with at least center_freq_hz, so the analyzer
    // knows the scenario frequency.
    {
        struct SimRec
        {
            uint32_t link_sim_ind;
            float center_freq_hz;
            float bandwidth_hz;
            float sc_spacing_hz;
            uint32_t fft_size;
            uint32_t n_prb;
            uint32_t n_prbg;
            uint32_t n_snapshot_per_slot;
            uint32_t run_mode;
            uint32_t internal_memory_mode;
            uint32_t freq_convert_type;
            uint32_t sc_sampling;
            uint32_t proc_sig_freq;
        };

        SimRec r{};
        r.center_freq_hz = centerFreqHz;
        hid_t simType = H5Tcreate(H5T_COMPOUND, sizeof(SimRec));
        H5Tinsert(simType, "link_sim_ind", offsetof(SimRec, link_sim_ind), H5T_NATIVE_UINT32);
        H5Tinsert(simType, "center_freq_hz", offsetof(SimRec, center_freq_hz), H5T_NATIVE_FLOAT);
        H5Tinsert(simType, "bandwidth_hz", offsetof(SimRec, bandwidth_hz), H5T_NATIVE_FLOAT);
        H5Tinsert(simType, "sc_spacing_hz", offsetof(SimRec, sc_spacing_hz), H5T_NATIVE_FLOAT);
        H5Tinsert(simType, "fft_size", offsetof(SimRec, fft_size), H5T_NATIVE_UINT32);
        H5Tinsert(simType, "n_prb", offsetof(SimRec, n_prb), H5T_NATIVE_UINT32);
        H5Tinsert(simType, "n_prbg", offsetof(SimRec, n_prbg), H5T_NATIVE_UINT32);
        H5Tinsert(simType,
                  "n_snapshot_per_slot",
                  offsetof(SimRec, n_snapshot_per_slot),
                  H5T_NATIVE_UINT32);
        H5Tinsert(simType, "run_mode", offsetof(SimRec, run_mode), H5T_NATIVE_UINT32);
        H5Tinsert(simType,
                  "internal_memory_mode",
                  offsetof(SimRec, internal_memory_mode),
                  H5T_NATIVE_UINT32);
        H5Tinsert(simType,
                  "freq_convert_type",
                  offsetof(SimRec, freq_convert_type),
                  H5T_NATIVE_UINT32);
        H5Tinsert(simType, "sc_sampling", offsetof(SimRec, sc_sampling), H5T_NATIVE_UINT32);
        H5Tinsert(simType, "proc_sig_freq", offsetof(SimRec, proc_sig_freq), H5T_NATIVE_UINT32);
        hsize_t one = 1;
        hid_t space = H5Screate_simple(1, &one, nullptr);
        hid_t dset =
            H5Dcreate2(file, "simConfig", simType, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(dset, simType, H5S_ALL, H5S_ALL, H5P_DEFAULT, &r);
        H5Dclose(dset);
        H5Sclose(space);
        H5Tclose(simType);
    }

    H5Fclose(file);
    SLS_COUT << "Wrote LSP-only HDF5: " << filename << " (" << nLinks << " links)" << std::endl;
}

} // namespace

void
SlsChanWgpu::saveSlsChanToHdf5(const std::string& filename, const SceneMeta& meta)
{
    // Pull outputs from the GPU buffers. Each readback method returns
    // an empty vector if its source buffer wasn't populated (e.g. the
    // ns-3 LSP-only path never runs calClusterRay / generateCIR).
    std::vector<LinkParams> links;
    if (linkParamsBuf_)
    {
        links = readLinkParams(nSite_, nUTCache_);
    }

    // If the small-scale path didn't run, drop down to the lightweight
    // writer: it just emits linkParams + activeLinkParams (synthesised)
    // + topology, which is everything `minimal_analyzer.py` /
    // `analysis_channel_stats.py` need to compute the outdoor
    // coupling-loss / SIR / SINR calibration.
    if (activeLinksCache_.empty() || ssNUeAnt_ == 0 || ssNBsAnt_ == 0)
    {
        // gpuScenario isn't directly cached; default to UMa(0). Callers
        // that care can call setSystemLevelConfig before saving and the
        // simConfig will reflect the right centerFreqHz at least.
        writeLspOnlyHdf5(filename,
                         links,
                         cellsCache_,
                         utsCache_,
                         nSite_,
                         nUTCache_,
                         nSectorPerSiteCache_,
                         /*gpuScenario=*/0u,
                         centerFreqHzCache_);
        (void)meta; // bandwidth/isd/etc. carried in SceneMeta are
                    // unused by the LSP-only writer for now.
        return;
    }

    std::vector<ClusterParamsGpu> clusterParams;
    if (clusterParamsBuf_)
    {
        clusterParams = readClusterParams(nSite_, nUTCache_);
    }

    std::vector<uint32_t> cirNtaps;
    if (cirOutputsPackedBuf_)
    {
        cirNtaps = readCirNtaps();
    }

    std::vector<float> xprVec, phiNmAoAVec, phiNmAoDVec, thetaNmZOAVec, thetaNmZODVec;
    if (clusterOutputsBuf_)
    {
        xprVec = readXpr();
        phiNmAoAVec = readPhiNmAoA();
        phiNmAoDVec = readPhiNmAoD();
        thetaNmZOAVec = readThetaNmZOA();
        thetaNmZODVec = readThetaNmZOD();
    }

    // CIR coefficients and CFR are typically the largest payloads. We
    // skip the readback when the buffers aren't there (LSP-only path)
    // or when the caller hasn't built activeLinks. The caller is
    // expected to call generateCIR / generateCFR first if they want
    // these populated.
    std::vector<std::complex<float>> cirCoe;
    std::vector<std::complex<float>> cfrPrbg;
    const std::vector<ActiveLink>& activeLinks = activeLinksCache_;
    if (cirOutputsPackedBuf_ && !activeLinks.empty() && ssNUeAnt_ > 0 && ssNBsAnt_ > 0)
    {
        cirCoe = readCirCoe(static_cast<uint32_t>(activeLinks.size()),
                            nSnapshotsCache_,
                            ssNUeAnt_,
                            ssNBsAnt_);
    }
    if (!m_cfrBatchedResult_.empty())
    {
        cfrPrbg = m_cfrBatchedResult_;
    }

    // 24-tap normalised-delay scratch vector. The kernel produces a
    // monotonically-increasing 0..NMAXTAPS-1 ramp, so we recreate it
    // host-side rather than reading back.
    constexpr uint32_t kNmaxTaps = 24;
    std::vector<uint32_t> cirNormDelay(kNmaxTaps);
    for (uint32_t i = 0; i < kNmaxTaps; ++i)
    {
        cirNormDelay[i] = i;
    }

    writeSlsChanHdf5File(filename,
                         links,
                         nSite_,
                         nUTCache_,
                         clusterParams,
                         activeLinks,
                         cirCoe,
                         cirNormDelay,
                         cirNtaps,
                         cfrPrbg,
                         ssNPrbg_,
                         xprVec,
                         phiNmAoAVec,
                         phiNmAoDVec,
                         thetaNmZOAVec,
                         thetaNmZODVec,
                         scSpacingHzCache_,
                         fftSizeCache_,
                         nPrbCache_,
                         nSnapshotPerSlotCache_,
                         centerFreqHzCache_,
                         meta.bandwidthHz,
                         ssNUeAnt_,
                         ssNBsAnt_,
                         ssCmnCache_,
                         cellsCache_,
                         cellsSSCache_,
                         utsCache_,
                         meta.isd,
                         meta.bsHeight,
                         meta.minBsUeDist2d,
                         meta.maxBsUeDist2dIndoor,
                         meta.indoorUtPercent,
                         nSectorPerSiteCache_);
}

namespace
{

static void
writeSlsChanHdf5File(const std::string& filename,
                     const std::vector<LinkParams>& links,
                     uint32_t nSite,
                     uint32_t nUT,
                     const std::vector<ClusterParamsGpu>& clusterParams,
                     const std::vector<ActiveLink>& activeLinks,
                     const std::vector<std::complex<float>>& cirCoe,
                     const std::vector<uint32_t>& cirNormDelay,
                     const std::vector<uint32_t>& cirNtaps,
                     const std::vector<std::complex<float>>& cfrPrbg,
                     uint32_t nPrbg,
                     const std::vector<float>& xpr,
                     const std::vector<float>& phiNmAoA,
                     const std::vector<float>& phiNmAoD,
                     const std::vector<float>& thetaNmZOA,
                     const std::vector<float>& thetaNmZOD,
                     float scSpacingHz,
                     uint32_t fftSize,
                     uint32_t nPrb,
                     uint32_t nSnapshotPerSlot,
                     float centerFreqHz,
                     float bandwidthHz,
                     uint32_t nUeAnt,
                     uint32_t nBsAnt,
                     const SsCmnParams& ssCmn,
                     const std::vector<CellParam>& cells,
                     const std::vector<CellParamSS>& cellsSS,
                     const std::vector<UtParam>& uts,
                     float isd,
                     float bsHeight,
                     float minBsUeDist2d,
                     float maxBsUeDist2dIndoor,
                     float indoorUtPercent,
                     uint32_t nSectorPerSite)
{
    const uint32_t nLinks = nSite * nUT;
    const uint32_t nCells = nSite * nSectorPerSite;

    const size_t nCFRComplexElems = cfrPrbg.size();

    // Open HDF5 file
    // On Windows, H5F_ACC_TRUNC may fail (GetLastError == 33) if the file
    // is already open by another process.  Check first and give a clear
    // message instead of cascading HDF5 errors.
    if (std::filesystem::exists(filename))
    {
        SLS_CERR << "saveSlsChanToHdf5: " << filename
                 << " already exists -- close it in any external program and retry" << std::endl;
        return;
    }

    hid_t file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0)
    {
        SLS_CERR << "saveSlsChanToHdf5: failed to create " << filename << std::endl;
        return;
    }

    // -- simConfig (compound dataset for Python compatibility) --
    {
        struct SimConfigRecord
        {
            uint32_t link_sim_ind;
            float center_freq_hz;
            float bandwidth_hz;
            float sc_spacing_hz;
            uint32_t fft_size;
            uint32_t n_prb;
            uint32_t n_prbg;
            uint32_t n_snapshot_per_slot;
            uint32_t run_mode;
            uint32_t internal_memory_mode;
            uint32_t freq_convert_type;
            uint32_t sc_sampling;
            uint32_t proc_sig_freq;
        };

        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(SimConfigRecord));
        H5Tinsert(compoundType, "link_sim_ind", 0 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "center_freq_hz", 1 * 4, H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "bandwidth_hz", 2 * 4, H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "sc_spacing_hz", 3 * 4, H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "fft_size", 4 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "n_prb", 5 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "n_prbg", 6 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "n_snapshot_per_slot", 7 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "run_mode", 8 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "internal_memory_mode", 9 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "freq_convert_type", 10 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "sc_sampling", 11 * 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "proc_sig_freq", 12 * 4, H5T_NATIVE_UINT32);

        SimConfigRecord sc{};
        sc.link_sim_ind = 0; // not available from caller
        sc.center_freq_hz = centerFreqHz;
        sc.bandwidth_hz = bandwidthHz;
        sc.sc_spacing_hz = scSpacingHz;
        sc.fft_size = fftSize;
        sc.n_prb = nPrb;
        sc.n_prbg = nPrbg;
        sc.n_snapshot_per_slot = nSnapshotPerSlot;
        sc.run_mode = 0;             // not available
        sc.internal_memory_mode = 0; // not available
        sc.freq_convert_type = 0;    // not available
        sc.sc_sampling = 0;          // not available
        sc.proc_sig_freq = 0;        // not available

        hsize_t dims = 1;
        hid_t dataspace = H5Screate_simple(1, &dims, nullptr);
        hid_t dataset = H5Dcreate2(file,
                                   "simConfig",
                                   compoundType,
                                   dataspace,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT);
        hid_t memspace = H5Screate_simple(1, &dims, nullptr);
        H5Dwrite(dataset, compoundType, memspace, dataspace, H5P_DEFAULT, &sc);
        H5Sclose(memspace);
        H5Sclose(dataspace);
        H5Tclose(compoundType);
        H5Dclose(dataset);
    }

    // -- systemLevelConfig (required by Python analysis scripts) --
    {
        struct SystemLevelConfigRecord
        {
            uint32_t scenario;
            float isd;
            uint32_t n_site;
            uint32_t n_sector_per_site;
            uint32_t n_ut;
            int32_t optional_pl_ind;
            int32_t o2i_building_penetr_loss_ind;
            int32_t o2i_car_penetr_loss_ind;
            int32_t enable_near_field_effect;
            int32_t enable_non_stationarity;
            float force_los_prob[1];
            float force_ut_speed[1];
            float force_indoor_ratio;
            int32_t disable_pl_shadowing;
            int32_t disable_small_scale_fading;
            int32_t enable_per_tti_lsp;
            int32_t enable_propagation_delay;
            int32_t ut_drop_option;
        };

        hsize_t dim1 = 1;
        hid_t arrType1f = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, &dim1);
        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(SystemLevelConfigRecord));

        H5Tinsert(compoundType, "scenario", 0, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "isd", 4, H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "n_site", 8, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "n_sector_per_site", 12, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "n_ut", 16, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "optional_pl_ind", 20, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "o2i_building_penetr_loss_ind", 24, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "o2i_car_penetr_loss_ind", 28, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "enable_near_field_effect", 32, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "enable_non_stationarity", 36, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "force_los_prob", 40, arrType1f);
        H5Tinsert(compoundType, "force_ut_speed", 44, arrType1f);
        H5Tinsert(compoundType, "force_indoor_ratio", 48, H5T_NATIVE_FLOAT);
        H5Tinsert(compoundType, "disable_pl_shadowing", 52, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "disable_small_scale_fading", 56, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "enable_per_tti_lsp", 60, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "enable_propagation_delay", 64, H5T_NATIVE_INT32);
        H5Tinsert(compoundType, "ut_drop_option", 68, H5T_NATIVE_INT32);

        SystemLevelConfigRecord slc{};
        slc.scenario = 0; // UMa
        slc.isd = isd;
        slc.n_site = nSite;
        slc.n_sector_per_site = nSectorPerSite;
        slc.n_ut = nUT;
        slc.optional_pl_ind = 0;
        slc.o2i_building_penetr_loss_ind = 0;
        slc.o2i_car_penetr_loss_ind = 0;
        slc.enable_near_field_effect = 0;
        slc.enable_non_stationarity = 0;
        slc.force_los_prob[0] = 0.0f;
        slc.force_ut_speed[0] = 0.0f;
        slc.force_indoor_ratio = indoorUtPercent / 100.0f;
        slc.disable_pl_shadowing = 0;
        slc.disable_small_scale_fading = 0;
        slc.enable_per_tti_lsp = 0;
        slc.enable_propagation_delay = 0;
        slc.ut_drop_option = 0;

        hsize_t dims = 1;
        hid_t dataspace = H5Screate_simple(1, &dims, nullptr);
        hid_t dataset = H5Dcreate2(file,
                                   "systemLevelConfig",
                                   compoundType,
                                   dataspace,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT);
        hid_t memspace = H5Screate_simple(1, &dims, nullptr);
        H5Dwrite(dataset, compoundType, memspace, dataspace, H5P_DEFAULT, &slc);
        H5Sclose(memspace);
        H5Sclose(dataspace);
        H5Tclose(compoundType);
        H5Tclose(arrType1f);
        H5Dclose(dataset);
    }

    // -- linkParams (compound dataset for Python compatibility) --
    {
        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(LinkParamsHdf5));
        // Offset 0: cid (4)
        H5Tinsert(compoundType, "cid", 0 * sizeof(uint32_t), H5T_NATIVE_UINT32);
        // Offset 4: d2d (4)
        H5Tinsert(compoundType, "d2d", 1 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 8: d2d_in (4)
        H5Tinsert(compoundType, "d2d_in", 2 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 12: d2d_out (4)
        H5Tinsert(compoundType, "d2d_out", 3 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 16: d3d (4)
        H5Tinsert(compoundType, "d3d", 4 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 20: d3d_in (4)
        H5Tinsert(compoundType, "d3d_in", 5 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 24: d3d_out (4)
        H5Tinsert(compoundType, "d3d_out", 6 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 28: phi_LOS_AOD (4)
        H5Tinsert(compoundType, "phi_LOS_AOD", 7 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 32: theta_LOS_ZOD (4)
        H5Tinsert(compoundType, "theta_LOS_ZOD", 8 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 36: phi_LOS_AOA (4)
        H5Tinsert(compoundType, "phi_LOS_AOA", 9 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 40: theta_LOS_ZOA (4)
        H5Tinsert(compoundType, "theta_LOS_ZOA", 10 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 44: losInd (4)
        H5Tinsert(compoundType, "losInd", 11 * sizeof(float), H5T_NATIVE_UINT32);
        // Offset 48: pathloss (4)
        H5Tinsert(compoundType, "pathloss", 12 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 52: SF (4)
        H5Tinsert(compoundType, "SF", 13 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 56: K (4)
        H5Tinsert(compoundType, "K", 14 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 60: DS (4)
        H5Tinsert(compoundType, "DS", 15 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 64: ASD (4)
        H5Tinsert(compoundType, "ASD", 16 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 68: ASA (4)
        H5Tinsert(compoundType, "ASA", 17 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 72: ZSD (4)
        H5Tinsert(compoundType, "ZSD", 18 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 76: ZSA (4)
        H5Tinsert(compoundType, "ZSA", 19 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 80: mu_lgZSD (4)
        H5Tinsert(compoundType, "mu_lgZSD", 20 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 84: sigma_lgZSD (4)
        H5Tinsert(compoundType, "sigma_lgZSD", 21 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 88: mu_offset_ZOD (4)
        H5Tinsert(compoundType, "mu_offset_ZOD", 22 * sizeof(float), H5T_NATIVE_FLOAT);
        // Offset 92: delta_tau (4)
        H5Tinsert(compoundType, "delta_tau", 23 * sizeof(float), H5T_NATIVE_FLOAT);

        // Cast from LinkParams -> LinkParamsHdf5
        std::vector<LinkParamsHdf5> hdf5Links(nLinks);
        const bool haveActiveLinks = activeLinks.size() >= nLinks;
        for (uint32_t i = 0; i < nLinks; ++i)
        {
            const LinkParams& lk = links[i];
            // LSP-only callers (e.g. the ns-3 batch path) don't populate
            // activeLinks. Fall back to deriving the serving cell ID
            // from the link's site-major index: cid = i / nUT.
            hdf5Links[i].cid = haveActiveLinks ? activeLinks[i].cid : (nUT > 0 ? i / nUT : 0u);
            hdf5Links[i].d2d = lk.d2d;
            hdf5Links[i].d2d_in = lk.d2d_in;
            hdf5Links[i].d2d_out = lk.d2d_out;
            hdf5Links[i].d3d = lk.d3d;
            hdf5Links[i].d3d_in = lk.d3d_in;
            hdf5Links[i].d3d_out = lk.d3d_out;
            hdf5Links[i].phi_LOS_AOD = lk.phi_LOS_AOD;
            hdf5Links[i].theta_LOS_ZOD = lk.theta_LOS_ZOD;
            hdf5Links[i].phi_LOS_AOA = lk.phi_LOS_AOA;
            hdf5Links[i].theta_LOS_ZOA = lk.theta_LOS_ZOA;
            hdf5Links[i].losInd = lk.losInd;
            hdf5Links[i].pathloss = lk.pathloss;
            hdf5Links[i].SF = lk.SF;
            hdf5Links[i].K = lk.K;
            hdf5Links[i].DS = lk.DS;
            hdf5Links[i].ASD = lk.ASD;
            hdf5Links[i].ASA = lk.ASA;
            hdf5Links[i].ZSD = lk.ZSD;
            hdf5Links[i].ZSA = lk.ZSA;
            hdf5Links[i].mu_lgZSD = lk.mu_lgZSD;
            hdf5Links[i].sigma_lgZSD = lk.sigma_lgZSD;
            hdf5Links[i].mu_offset_ZOD = lk.mu_offset_ZOD;
            hdf5Links[i].delta_tau = lk._pad; // delta_tau was 0 in the original code
        }

        hsize_t dims = static_cast<hsize_t>(nLinks);
        hid_t dataspace = H5Screate_simple(1, &dims, nullptr);
        hid_t dataset = H5Dcreate2(file,
                                   "linkParams",
                                   compoundType,
                                   dataspace,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT);
        hid_t memspace = H5Screate_simple(1, &dims, nullptr);
        H5Dwrite(dataset, compoundType, memspace, dataspace, H5P_DEFAULT, hdf5Links.data());
        H5Sclose(memspace);
        H5Sclose(dataspace);
        H5Tclose(compoundType);
        H5Dclose(dataset);
    }

    // -- clusterParams (compound dataset for Python compatibility) --
    {
        // Define compound datatype matching ClusterParamsGpu layout (496 bytes)
        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(ClusterParamsGpu));

        // Scalar fields
        H5Tinsert(compoundType, "nCluster", 0, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "nRayPerCluster", 4, H5T_NATIVE_UINT32);

        // Fixed-size array fields using H5Tarray_create2 (requires hsize_t*)
        hsize_t dim20 = static_cast<hsize_t>(MAX_CLUSTERS);
        hid_t float20 = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, &dim20);
        H5Tinsert(compoundType, "delays", 8, float20);
        H5Tinsert(compoundType, "powers", 88, float20); // delays(80) + 8 = 88

        hsize_t dim2 = 2;
        hid_t uint2 = H5Tarray_create2(H5T_NATIVE_UINT32, 1, &dim2);
        H5Tinsert(compoundType, "strongest2clustersIdx", 168, uint2); // powers(80) + 8 = 168

        H5Tinsert(compoundType, "phi_n_AoA", 176, float20); // strongest2(8) + 168 = 176
        H5Tinsert(compoundType, "phi_n_AoD", 256, float20);
        H5Tinsert(compoundType, "theta_n_ZOA", 336, float20);
        H5Tinsert(compoundType, "theta_n_ZOD", 416, float20);

        H5Tclose(float20);
        H5Tclose(uint2);

        hsize_t dims = nLinks;
        hid_t dataspace = H5Screate_simple(1, &dims, nullptr);
        hid_t memspace = H5Screate_simple(1, &dims, nullptr);
        hid_t dataset = H5Dcreate2(file,
                                   "clusterParams",
                                   compoundType,
                                   dataspace,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT);
        H5Dwrite(dataset, compoundType, memspace, dataspace, H5P_DEFAULT, clusterParams.data());
        H5Sclose(memspace);
        H5Sclose(dataspace);
        H5Tclose(compoundType);
        H5Dclose(dataset);
    }

    // -- Per-ray small-scale parameters (separate datasets for Python compatibility) --
    {
        // xpr, phiNmAoA, phiNmAoD, thetaNmZOA, thetaNmZOD are per-ray arrays
        // size = nLinks * MAX_RAYS where MAX_RAYS = MAX_CLUSTERS * MAX_CLUSTERS = 400
        const uint32_t MAX_RAYS = MAX_CLUSTERS * MAX_CLUSTERS;
        const hsize_t nRayElems = static_cast<hsize_t>(nLinks) * MAX_RAYS;

        hid_t dset = H5Tcopy(H5T_NATIVE_FLOAT);
        hid_t space = H5Screate_simple(1, &nRayElems, nullptr);

        // xpr
        {
            hid_t dsetId =
                H5Dcreate(file, "xpr", dset, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(dsetId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, xpr.data());
            H5Dclose(dsetId);
        }
        // phi_n_m_AoA
        {
            hid_t dsetId =
                H5Dcreate(file, "phi_n_m_AoA", dset, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(dsetId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, phiNmAoA.data());
            H5Dclose(dsetId);
        }
        // phi_n_m_AoD
        {
            hid_t dsetId =
                H5Dcreate(file, "phi_n_m_AoD", dset, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(dsetId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, phiNmAoD.data());
            H5Dclose(dsetId);
        }
        // theta_n_m_ZOA
        {
            hid_t dsetId = H5Dcreate(file,
                                     "theta_n_m_ZOA",
                                     dset,
                                     space,
                                     H5P_DEFAULT,
                                     H5P_DEFAULT,
                                     H5P_DEFAULT);
            H5Dwrite(dsetId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, thetaNmZOA.data());
            H5Dclose(dsetId);
        }
        // theta_n_m_ZOD
        {
            hid_t dsetId = H5Dcreate(file,
                                     "theta_n_m_ZOD",
                                     dset,
                                     space,
                                     H5P_DEFAULT,
                                     H5P_DEFAULT,
                                     H5P_DEFAULT);
            H5Dwrite(dsetId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, thetaNmZOD.data());
            H5Dclose(dsetId);
        }

        H5Sclose(space);
        H5Tclose(dset);
    }

    // -- activeLinkParams (compound dataset for Python compatibility) --
    {
        // Define compound datatype
        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(uint32_t) * 4);
        H5Tinsert(compoundType, "cid", 0 * sizeof(uint32_t), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "uid", 1 * sizeof(uint32_t), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "linkIdx", 2 * sizeof(uint32_t), H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "lspReadIdx", 3 * sizeof(uint32_t), H5T_NATIVE_UINT32);

        struct ActiveLinkRecord
        {
            uint32_t cid;
            uint32_t uid;
            uint32_t linkIdx;
            uint32_t lspReadIdx;
        };

        std::vector<ActiveLinkRecord> activeLinkRecords(nLinks);
        const bool haveActiveLinks2 = activeLinks.size() >= nLinks;
        for (uint32_t i = 0; i < nLinks; ++i)
        {
            if (haveActiveLinks2)
            {
                activeLinkRecords[i].cid = activeLinks[i].cid;
                activeLinkRecords[i].uid = activeLinks[i].uid;
                activeLinkRecords[i].linkIdx = activeLinks[i].linkIdx;
                activeLinkRecords[i].lspReadIdx = activeLinks[i].lspReadIdx;
            }
            else
            {
                // Synthesise records from the site-major flat layout
                // when no GPU CIR pipeline was run.
                activeLinkRecords[i].cid = (nUT > 0) ? i / nUT : 0u;
                activeLinkRecords[i].uid = (nUT > 0) ? i % nUT : 0u;
                activeLinkRecords[i].linkIdx = i;
                activeLinkRecords[i].lspReadIdx = i;
            }
        }

        hsize_t dims = nLinks;

        hid_t dataspace = H5Screate_simple(1, &dims, &dims);
        hid_t dataset = H5Dcreate2(file,
                                   "activeLinkParams",
                                   compoundType,
                                   dataspace,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT);
        hid_t memspace = H5Screate_simple(1, &dims, nullptr);
        H5Dwrite(dataset, compoundType, memspace, dataspace, H5P_DEFAULT, activeLinkRecords.data());
        H5Sclose(memspace);
        H5Sclose(dataspace);
        H5Tclose(compoundType);
        H5Dclose(dataset);
    }

    // -- cirPerCell -- (per-cell complex CIR datasets for Python compatibility)
    createGroup(file, "cirPerCell");
    hid_t grpCir = H5Gopen2(file, "cirPerCell", H5P_DEFAULT);

    // Build per-cell grouping: map cell_id -> list of active link indices
    std::map<uint32_t, std::vector<uint32_t>> cellToLinks;
    for (uint32_t i = 0; i < nLinks; ++i)
    {
        cellToLinks[activeLinks[i].cid].push_back(i);
    }

    // CIR data layout per link: [nSnapshots, nBsAnt, nUeAnt, NMAXTAPS]
    constexpr uint32_t NMAXTAPS = 24;
    const uint32_t nSnapshots = nSnapshotPerSlot;
    const uint32_t nBsAntN = nBsAnt;
    const uint32_t nUeAntN = nUeAnt;
    const uint32_t nTapsPerLink = nBsAntN * nUeAntN * NMAXTAPS;

    // Write per-cell complex datasets matching Python API:
    //   cirPerCell/cirCoe_cell{cell_id}  -> complex dtype shape (nActiveUt, nSnapshots, nUtAnt,
    //   nBsAnt, nTaps) cirPerCell/cirNtaps_cell{cell_id} -> uint32 shape (nActiveUt,)
    for (auto& [cellId, linkIdxs] : cellToLinks)
    {
        const uint32_t nActiveUtForCell = static_cast<uint32_t>(linkIdxs.size());

        // Create complex datatype (real + imag)
        hid_t complexType = H5Tcreate(H5T_COMPOUND, sizeof(float) * 2);
        H5Tinsert(complexType, "real", 0 * sizeof(float), H5T_NATIVE_FLOAT);
        H5Tinsert(complexType, "imag", 1 * sizeof(float), H5T_NATIVE_FLOAT);

        // Dataspace shape: [nActiveUt, nSnapshots, nBsAnt, nUeAnt, NMAXTAPS]
        hsize_t cirDims[5];
        cirDims[0] = nActiveUtForCell;
        cirDims[1] = nSnapshots;
        cirDims[2] = nBsAntN;
        cirDims[3] = nUeAntN;
        cirDims[4] = NMAXTAPS;
        hid_t cirDataspace = H5Screate_simple(5, cirDims, nullptr);

        // Allocate host buffer: [nActiveUt, nSnapshots, nBsAnt, nUeAnt, NMAXTAPS] as complex
        std::vector<std::complex<float>> cellCir(static_cast<size_t>(nActiveUtForCell) *
                                                 nSnapshots * nBsAntN * nUeAntN * NMAXTAPS);

        // Scatter from flat cirCoe buffer into per-cell buffer
        // Flat layout: [link, snap, bs_ant, ue_ant, tap] -> [link * nSnapshots * nBsAnt * nUeAnt *
        // NMAXTAPS
        //                                                     + snap * nBsAnt * nUeAnt * NMAXTAPS
        //                                                     + bs_ant * nUeAnt * NMAXTAPS
        //                                                     + ue_ant * NMAXTAPS
        //                                                     + tap]
        // Per-cell layout: [ueInCell, snap, bs_ant, ue_ant, tap]
        for (uint32_t ueInCell = 0; ueInCell < nActiveUtForCell; ++ueInCell)
        {
            const uint32_t globalLinkIdx = linkIdxs[ueInCell];
            const uint32_t cirOffset = activeLinks[globalLinkIdx].cirCoeOffset;
            for (uint32_t snap = 0; snap < nSnapshots; ++snap)
            {
                for (uint32_t bs_ant = 0; bs_ant < nBsAntN; ++bs_ant)
                {
                    for (uint32_t ue_ant = 0; ue_ant < nUeAntN; ++ue_ant)
                    {
                        for (uint32_t tap = 0; tap < NMAXTAPS; ++tap)
                        {
                            const size_t flatIdx =
                                cirOffset +
                                static_cast<size_t>(snap) * nBsAntN * nUeAntN * NMAXTAPS +
                                static_cast<size_t>(bs_ant) * nUeAntN * NMAXTAPS +
                                static_cast<size_t>(ue_ant) * NMAXTAPS + tap;
                            cellCir[(ueInCell * nSnapshots + snap) * nTapsPerLink +
                                    bs_ant * nUeAntN * NMAXTAPS + ue_ant * NMAXTAPS + tap] =
                                cirCoe[flatIdx];
                        }
                    }
                }
            }
        }

        // Create dataset name
        std::string cirDatasetName = "cirCoe_cell" + std::to_string(cellId);

        // Write CIR data
        hid_t cirDataset = H5Dcreate2(grpCir,
                                      cirDatasetName.c_str(),
                                      complexType,
                                      cirDataspace,
                                      H5P_DEFAULT,
                                      H5P_DEFAULT,
                                      H5P_DEFAULT);
        H5Dwrite(cirDataset, complexType, H5S_ALL, H5S_ALL, H5P_DEFAULT, cellCir.data());
        H5Dclose(cirDataset);
        H5Sclose(cirDataspace);
        H5Tclose(complexType);

        // Write ntaps per active UE for this cell
        {
            std::vector<uint32_t> cellNtaps(nActiveUtForCell);
            for (uint32_t ueInCell = 0; ueInCell < nActiveUtForCell; ++ueInCell)
            {
                const uint32_t globalLinkIdx = linkIdxs[ueInCell];
                cellNtaps[ueInCell] = cirNtaps[activeLinks[globalLinkIdx].cirNtapsOffset];
            }

            std::string ntapsDatasetName = "cirNtaps_cell" + std::to_string(cellId);
            hsize_t ntapsDim = nActiveUtForCell;
            hid_t ntapsDataspace = H5Screate_simple(1, &ntapsDim, nullptr);
            hid_t ntapsDataset = H5Dcreate2(grpCir,
                                            ntapsDatasetName.c_str(),
                                            H5T_NATIVE_UINT32,
                                            ntapsDataspace,
                                            H5P_DEFAULT,
                                            H5P_DEFAULT,
                                            H5P_DEFAULT);
            H5Dwrite(ntapsDataset,
                     H5T_NATIVE_UINT32,
                     H5S_ALL,
                     H5S_ALL,
                     H5P_DEFAULT,
                     cellNtaps.data());
            H5Dclose(ntapsDataset);
            H5Sclose(ntapsDataspace);
        }

        // Write UE-to-row mapping for this cell
        {
            std::vector<uint16_t> ueMapping(nActiveUtForCell);
            for (uint32_t ueInCell = 0; ueInCell < nActiveUtForCell; ++ueInCell)
            {
                const uint32_t globalLinkIdx = linkIdxs[ueInCell];
                ueMapping[ueInCell] = static_cast<uint16_t>(activeLinks[globalLinkIdx].uid);
            }

            std::string mappingName = "ue_mapping_cell" + std::to_string(cellId);
            hsize_t mappingDim = nActiveUtForCell;
            hid_t mappingDataspace = H5Screate_simple(1, &mappingDim, nullptr);
            hid_t mappingDataset = H5Dcreate2(grpCir,
                                              mappingName.c_str(),
                                              H5T_NATIVE_UINT16,
                                              mappingDataspace,
                                              H5P_DEFAULT,
                                              H5P_DEFAULT,
                                              H5P_DEFAULT);
            H5Dwrite(mappingDataset,
                     H5T_NATIVE_UINT16,
                     H5S_ALL,
                     H5S_ALL,
                     H5P_DEFAULT,
                     ueMapping.data());
            H5Dclose(mappingDataset);
            H5Sclose(mappingDataspace);
        }
    }
    H5Gclose(grpCir);

    // -- cfrPrbgPerCell --
    createGroup(file, "cfrPrbgPerCell");
    hid_t grpCfr = H5Gopen2(file, "cfrPrbgPerCell", H5P_DEFAULT);

    std::vector<float> cfrCoeFloat(2 * nCFRComplexElems);
    for (size_t i = 0; i < nCFRComplexElems; ++i)
    {
        cfrCoeFloat[2 * i] = cfrPrbg[i].real();
        cfrCoeFloat[2 * i + 1] = cfrPrbg[i].imag();
    }
    writeDatasetFloat(grpCfr, "CFR_Coeff", cfrCoeFloat.data(), 2 * nCFRComplexElems);
    H5Gclose(grpCfr);

    // -- cfrScPerCell (empty dataset, matches NVIDIA structure) --
    createGroup(file, "cfrScPerCell");
    hid_t grpCfrSc = H5Gopen2(file, "cfrScPerCell", H5P_DEFAULT);
    H5Gclose(grpCfrSc);

    // -- configurationMetadata --
    createGroup(file, "configurationMetadata");
    hid_t grpCfg = H5Gopen2(file, "configurationMetadata", H5P_DEFAULT);

    createGroup(grpCfg, "simulation_config");
    hid_t grpSimCfg = H5Gopen2(grpCfg, "simulation_config", H5P_DEFAULT);
    writeDatasetFloat(grpSimCfg, "scSpacingHz", &scSpacingHz, 1);
    writeDatasetUint32(grpSimCfg, "fftSize", &fftSize, 1);
    writeDatasetUint32(grpSimCfg, "nPrb", &nPrb, 1);
    writeDatasetUint32(grpSimCfg, "nSnapshotPerSlot", &nSnapshotPerSlot, 1);
    writeDatasetFloat(grpSimCfg, "centerFreqHz", &centerFreqHz, 1);
    writeDatasetFloat(grpSimCfg, "bandwidthHz", &bandwidthHz, 1);
    writeDatasetUint32(grpSimCfg, "nUeAnt", &nUeAnt, 1);
    writeDatasetUint32(grpSimCfg, "nBsAnt", &nBsAnt, 1);
    H5Gclose(grpSimCfg);

    createGroup(grpCfg, "system_level_config");
    hid_t grpSysCfg = H5Gopen2(grpCfg, "system_level_config", H5P_DEFAULT);
    writeDatasetFloat(grpSysCfg, "isd", &isd, 1);
    writeDatasetFloat(grpSysCfg, "bsHeight", &bsHeight, 1);
    writeDatasetFloat(grpSysCfg, "minBsUeDist2d", &minBsUeDist2d, 1);
    writeDatasetFloat(grpSysCfg, "maxBsUeDist2dIndoor", &maxBsUeDist2dIndoor, 1);
    writeDatasetFloat(grpSysCfg, "indoorUtPercent", &indoorUtPercent, 1);
    writeDatasetUint32(grpSysCfg, "nSectorPerSite", &nSectorPerSite, 1);
    writeDatasetUint32(grpSysCfg, "nSite", &nSite, 1);
    writeDatasetUint32(grpSysCfg, "nUT", &nUT, 1);
    writeDatasetUint32(grpSysCfg, "nActiveLinks", &nLinks, 1);
    H5Gclose(grpSysCfg);

    createGroup(grpCfg, "ss_common_params");
    hid_t grpSsCfg = H5Gopen2(grpCfg, "ss_common_params", H5P_DEFAULT);
    writeDatasetFloat(grpSsCfg, "lgfc", &ssCmn.lgfc, 1);
    writeDatasetFloat(grpSsCfg, "lambda_0", &ssCmn.lambda_0, 1);
    writeDatasetFloat(grpSsCfg, "r_tao_0", &ssCmn.r_tao[0], 1);
    writeDatasetFloat(grpSsCfg, "r_tao_1", &ssCmn.r_tao[1], 1);
    writeDatasetFloat(grpSsCfg, "r_tao_2", &ssCmn.r_tao[2], 1);
    writeDatasetFloat(grpSsCfg, "mu_XPR_0", &ssCmn.mu_XPR[0], 1);
    writeDatasetFloat(grpSsCfg, "mu_XPR_1", &ssCmn.mu_XPR[1], 1);
    writeDatasetFloat(grpSsCfg, "mu_XPR_2", &ssCmn.mu_XPR[2], 1);
    writeDatasetFloat(grpSsCfg, "sigma_XPR_0", &ssCmn.sigma_XPR[0], 1);
    writeDatasetFloat(grpSsCfg, "sigma_XPR_1", &ssCmn.sigma_XPR[1], 1);
    writeDatasetFloat(grpSsCfg, "sigma_XPR_2", &ssCmn.sigma_XPR[2], 1);
    writeDatasetUint32(grpSsCfg, "nCluster_0", &ssCmn.nCluster[0], 1);
    writeDatasetUint32(grpSsCfg, "nCluster_1", &ssCmn.nCluster[1], 1);
    writeDatasetUint32(grpSsCfg, "nCluster_2", &ssCmn.nCluster[2], 1);
    writeDatasetUint32(grpSsCfg, "nSubCluster", &ssCmn.nSubCluster, 1);
    writeDatasetUint32(grpSsCfg, "nUeAnt", &ssCmn.nUeAnt, 1);
    writeDatasetUint32(grpSsCfg, "nBsAnt", &ssCmn.nBsAnt, 1);
    H5Gclose(grpSsCfg);
    H5Gclose(grpCfg);

    // -- topology --
    createGroup(file, "topology");
    hid_t grpTopo = H5Gopen2(file, "topology", H5P_DEFAULT);

    // -- topology/cellParams (compound dataset for Python compatibility) --
    // Matches the layout expected by analysis_channel_stats.py _parse_cell_params_h5
    {
        // Struct for the compound record
        struct CellParamsRecord
        {
            uint32_t cid;
            uint32_t siteId;
            float loc[3]; // [x, y, z]
            uint32_t antPanelIdx;
            float antPanelOrientation[3]; // [theta_tilt, phi_tilt, zeta_offset]
        };

        // Build compound type
        hsize_t dim3 = 3;
        hid_t locType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, &dim3);
        hid_t antOrType = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, &dim3);

        hid_t compoundType = H5Tcreate(H5T_COMPOUND, sizeof(CellParamsRecord));
        H5Tinsert(compoundType, "cid", 0, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "siteId", 4, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "loc", 8, locType);
        H5Tinsert(compoundType, "antPanelIdx", 20, H5T_NATIVE_UINT32);
        H5Tinsert(compoundType, "antPanelOrientation", 24, antOrType);

        std::vector<CellParamsRecord> records(nCells);
        for (uint32_t i = 0; i < nCells; ++i)
        {
            records[i].cid = i;
            records[i].siteId = i / nSectorPerSite;
            records[i].loc[0] = cells[i].loc[0];
            records[i].loc[1] = cells[i].loc[1];
            records[i].loc[2] = cells[i].loc[2];
            records[i].antPanelIdx = cellsSS[i].antPanelIdx;
            records[i].antPanelOrientation[0] = cellsSS[i].antPanelOrientation[0];
            records[i].antPanelOrientation[1] = cellsSS[i].antPanelOrientation[1];
            records[i].antPanelOrientation[2] = cellsSS[i].antPanelOrientation[2];
        }

        hsize_t dims = static_cast<hsize_t>(nCells);
        hid_t dataspace = H5Screate_simple(1, &dims, &dims);
        hid_t dataset = H5Dcreate2(file,
                                   "cellParams",
                                   compoundType,
                                   dataspace,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT,
                                   H5P_DEFAULT);
        hid_t memspace = H5Screate_simple(1, &dims, nullptr);
        H5Dwrite(dataset, compoundType, memspace, dataspace, H5P_DEFAULT, records.data());
        H5Sclose(memspace);
        H5Sclose(dataspace);
        H5Tclose(compoundType);
        H5Tclose(locType);
        H5Tclose(antOrType);
        H5Dclose(dataset);
    }

    const uint32_t cellFloatsPer = 4; // loc[x,y,z,_p] only
    std::vector<float> cellParamsFlat(nCells * cellFloatsPer, 0.0f);
    for (uint32_t i = 0; i < nCells; ++i)
    {
        uint32_t base = i * cellFloatsPer;
        cellParamsFlat[base + 0] = cells[i].loc[0];
        cellParamsFlat[base + 1] = cells[i].loc[1];
        cellParamsFlat[base + 2] = cells[i].loc[2];
        cellParamsFlat[base + 3] = 0.0f;
    }
    writeDatasetFloat(grpTopo, "cell_params", cellParamsFlat.data(), nCells * cellFloatsPer);

    std::vector<float> siteParamsFlat(nSite * 7, 0.0f);
    for (uint32_t i = 0; i < nSite; ++i)
    {
        uint32_t base = i * 7;
        siteParamsFlat[base + 0] = cells[i * nSectorPerSite].loc[0];
        siteParamsFlat[base + 1] = cells[i * nSectorPerSite].loc[1];
        siteParamsFlat[base + 2] = cells[i * nSectorPerSite].loc[2];
        siteParamsFlat[base + 3] = 0.0f;
        siteParamsFlat[base + 4] = isd;
        siteParamsFlat[base + 5] = 0.0f;
        siteParamsFlat[base + 6] = 0.0f;
    }
    writeDatasetFloat(grpTopo, "site_params", siteParamsFlat.data(), nSite * 7);

    std::vector<float> utParamsFlat(nUT * 7, 0.0f);
    for (uint32_t i = 0; i < nUT; ++i)
    {
        uint32_t base = i * 7;
        utParamsFlat[base + 0] = uts[i].loc.x;
        utParamsFlat[base + 1] = uts[i].loc.y;
        utParamsFlat[base + 2] = uts[i].loc.z;
        utParamsFlat[base + 3] = uts[i].loc._p;
        utParamsFlat[base + 4] = uts[i].d_2d_in;
        utParamsFlat[base + 5] = static_cast<float>(uts[i].outdoor_ind);
        utParamsFlat[base + 6] = uts[i].o2i_penetration_loss;
    }
    writeDatasetFloat(grpTopo, "ut_params", utParamsFlat.data(), nUT * 7);

    // Topology scalars (matches NVIDIA slsChan::saveSlsChanToH5File)
    writeDatasetUint32(grpTopo, "nSite", &nSite, 1);
    writeDatasetUint32(grpTopo, "nSector", &nSectorPerSite, 1);
    writeDatasetUint32(grpTopo, "nUT", &nUT, 1);
    writeDatasetFloat(grpTopo, "isd", &isd, 1);
    writeDatasetFloat(grpTopo, "bsHeight", &bsHeight, 1);
    writeDatasetFloat(grpTopo, "minBsUeDist2d", &minBsUeDist2d, 1);
    writeDatasetFloat(grpTopo, "maxBsUeDist2dIndoor", &maxBsUeDist2dIndoor, 1);
    writeDatasetFloat(grpTopo, "indoorUtPercent", &indoorUtPercent, 1);
    H5Gclose(grpTopo);

    H5Fclose(file);
    SLS_COUT << "Wrote HDF5: " << filename << " (" << nLinks << " links, " << nLinks
             << " active)\n";
}

} // namespace
#endif // SLS_CHAN_HDF5
