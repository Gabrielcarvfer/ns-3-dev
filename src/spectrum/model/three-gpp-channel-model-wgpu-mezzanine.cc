//
// Updated draft with WGPU integration fixes:
// - correct ActiveLink lspReadIdx = cid * nUt + uid
// - correct CIR/CFR flat-buffer offsets based on global BS/UE antenna counts
// - populated runtimeLinks for cache writeback
// - deterministic antenna config ordering: antCfgs[0] = BS, antCfgs[1] = UE
// - guards for the current SlsChanWgpu assumption of one global BS nAnt and one global UE nAnt
//

#include "three-gpp-channel-model-wgpu-mezzanine.h"

#include "sls-phase-timer.h"
#include "three-gpp-channel-model-wgpu.h"
#include "three-gpp-spectrum-propagation-loss-model.h"
#include "wraparound-model.h"

#ifdef NS3_CU3GPPCHAN
// cu3gppchan (NVIDIA Aerial CUDA) channel-generation backend, selected at
// runtime with MEZ_BACKEND=aerial. The adapter header is CUDA-free.
#include "sls-chan-aerial.h"
#include "sls-chan-cuda.h"
#endif

#include "ns3/abort.h"
#include "ns3/double.h"
#include "ns3/log.h"
#include "ns3/mobility-model.h"
#include "ns3/net-device.h"
#include "ns3/node-list.h"
#include "ns3/node.h"
#include "ns3/phased-array-model.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/spectrum-value.h"
#include "ns3/three-gpp-antenna-model.h"
#include "ns3/uinteger.h"
#include "ns3/uniform-planar-array.h"
#include "ns3/vector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if SLS_PROFILE_INSTRUMENT && defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define VC_EXTRA_LEAN
// clang-format off
// windows.h MUST precede psapi.h (it defines DWORD/WINBOOL that psapi.h uses);
// keep clang-format from alphabetising and breaking the build.
#include <windows.h>
#include <psapi.h>
// clang-format on
#pragma comment(lib, "psapi.lib")
// windows.h pollutes GetObject, DeleteObject, etc. via macros -- undo them
// so ns3::Object::GetObject<T>() still compiles below.
#ifdef GetObject
#undef GetObject
#endif
#ifdef DeleteObject
#undef DeleteObject
#endif
namespace
{
static void
mezPrintMem(const char* label)
{
    (void)label;
}
} // namespace
#else
namespace
{
static void
mezPrintMem(const char*)
{
}
} // namespace
#endif

NS_LOG_COMPONENT_DEFINE("ThreeGppChannelModelWgpuMezzanine");

namespace
{
/**
 * Byte-wise FNV-1a over a beam vector, replicating
 * PhasedArrayModel::GetBeamformingVectorHash() EXACTLY.
 *
 * The spectrum cache is keyed with the ANTENNA's hash, while the mezzanine's
 * HashComplexVector walks 8-byte words. FNV-1a mixes per processed unit, so
 * the two disagree on identical data. Anything keyed into the spectrum cache
 * must use THIS function.
 */
uint64_t
HashBeamBytesLikeAntenna(const ns3::PhasedArrayModel::ComplexVector& v)
{
    uint64_t h = 1469598103934665603ull;
    const size_t n = v.GetSize();
    for (size_t i = 0; i < n; ++i)
    {
        const auto c = v[i];
        const double parts[2] = {c.real(), c.imag()};
        const auto* bytes = reinterpret_cast<const unsigned char*>(parts);
        for (size_t b = 0; b < sizeof(parts); ++b)
        {
            h ^= bytes[b];
            h *= 1099511628211ull;
        }
    }
    return h;
}

/// Mix the antenna-pair key with the (sW, uW) beam-pair hashes so the
/// spectrum cache is keyed per (link, beam pair). boost::hash_combine-style.
inline uint64_t
MixBeamKey(uint64_t key, uint64_t sWHash, uint64_t uWHash)
{
    uint64_t h = key * 0x9E3779B97F4A7C15ull;
    h ^= sWHash + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h ^= uWHash + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h;
}
} // namespace

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(ThreeGppChannelModelWgpuMezzanine);

ThreeGppChannelModelWgpuMezzanine* ThreeGppChannelModelWgpuMezzanine::s_activeGpuInstance = nullptr;

// Always use (1,1,numRb) fakeChanSpct shape regardless of antenna count.
// The GPU reducedPow is beamformed power; invNumTx=1.0 + PsdReduction invN=1 gives
// Power = reducedPow correctly. Using the full (numRx,numTx,numRb) shape would
// expand each PRX copy by numRx*numTx*numRb*16B, causing GB-scale memory growth
// in calibration scenarios with many interference evaluations (e.g. DenseA 32x1 arrays).
static constexpr size_t kMaxMimoFakeEntries = 0;
/// Endpoint displacement below which a link did not move [m], as in the
/// base model's ChannelUpdateNeeded.
static constexpr double kNoDisplacementEpsMeters = 1e-6;
/// m_sparseSlotKey entry of a slot that holds no link.
static constexpr uint64_t kFreeSlot = std::numeric_limits<uint64_t>::max();

/**
 * Seed of the device generators for the current ns-3 seed and run. Both are
 * mixed through a 64-bit finalizer, so that (seed, run) pairs that differ in
 * either field give unrelated device seeds, unlike a linear combination such
 * as seed * 1000 + run, under which seed 1 run 1001 equals seed 2 run 1.
 *
 * @return the 32-bit device seed
 */
static uint32_t
DeviceRunSeed()
{
    uint64_t h =
        (static_cast<uint64_t>(RngSeedManager::GetSeed()) << 32) ^ RngSeedManager::GetRun();
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return static_cast<uint32_t>(h ^ (h >> 32));
}

// Lifecycle counters (MEZ_LIFECYCLE=1): diagnose whether the mezzanine (and thus
// its dawn context) is actually destroyed between Simulator runs. If ctor >> dtor,
// a lingering ref keeps it alive -> dawn devices accumulate across runs -> GPU
// state corruption in a multi-run process. No header change (counters are
// file-static; ctor/dtor bodies live here).
namespace
{
uint64_t g_mezCtorCount = 0;
uint64_t g_mezDtorCount = 0;
bool g_mezLifecycleLog = false;

// Golden GPU config as the DEFAULT. When MEZ_USE_GPU=1, apply the measured best-known
// mezzanine knobs unless the user explicitly set them (setenv overwrite=0 preserves an
// explicit MEZ_X=0 opt-out). This removes the need to pass the full flag set on every
// run AND, more importantly, stops a silently-missing flag from changing the physics:
// MEZ_GPU_REGEN unset => frozen channel; MEZ_GPU_ATTACH unset => the slow GPU-attach
// trap. Runs at library load (before any of the function-local getenv reads, which fire
// at first call); libspectrum loads before libnr, so the contrib/nr reads see it too.
const bool g_mezGoldenDefaults = []() {
    const char* useGpu = std::getenv("MEZ_USE_GPU");
    if (!(useGpu && useGpu[0] == '1'))
    {
        return false; // CPU path: leave the GPU knobs untouched
    }
    // setenv is POSIX; the MSVC/MinGW runtime has only _putenv, which always
    // overwrites, so an explicit value in the environment is preserved by hand.
    auto def = [](const char* k, const char* v) {
#ifdef _WIN32
        if (std::getenv(k) == nullptr)
        {
            _putenv_s(k, v);
        }
#else
        setenv(k, v, /*overwrite=*/0);
#endif
    };
    def("MEZ_GPU_REGEN", "1");  // per-UpdatePeriod GPU realization regen (else frozen)
    def("MEZ_GPU_ATTACH", "0"); // CPU attach (unset = the slow GPU-attach trap)
    def("MEZ_ATTACH_CHUNK", "1024");
    def("MEZ_BYPASS_SPEC_CACHE", "1");
    def("MEZ_DEFER_H", "1");
    def("MEZ_H_RESIDENT", "1");
    def("MEZ_LT_RESIDENT", "1");
    def("MEZ_CHANNEL_HOOK", "1");
    def("MEZ_WAVE", "1"); // per-instant wave batching (bit-identical; enables PrepareLinks)
    def("MEZ_PSD_KERNEL", "1");
    def("MEZ_GPU_BEAMSWEEP", "1"); // GPU ideal-beamforming cell scan (Doppler-calibrated)
    def("MEZ_DH_POOL", "3");       // deferred-H target pool (cohort sweep, adaptive)
    def("MEZ_DH_NOZERO", "1");     // recycled targets are not zero-filled (bit-identical, -6%)
    def("MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "1"); // dawn/dzn device pick
    return true;
}();
} // namespace

ThreeGppChannelModelWgpuMezzanine::ThreeGppChannelModelWgpuMezzanine()
{
    static const bool s_init = []() {
        g_mezLifecycleLog = (std::getenv("MEZ_LIFECYCLE") != nullptr);
        return true;
    }();
    (void)s_init;
    // Read per instance rather than once per process, so a test can exercise
    // the device long-term path on one model and the refresh path on the next.
    if (const char* e = std::getenv("MEZ_LT_GEN"))
    {
        m_ltGenOn = (e[0] == '1');
    }
    if (const char* e = std::getenv("MEZ_LT_RAY"))
    {
        m_ltRayOn = (e[0] == '1');
    }
    // Without the channel hook every delivery contracts the host matrix, so
    // the refresh reads the matrices back in one batch rather than on demand,
    // delivery by delivery.
    if (const char* hook = std::getenv("MEZ_CHANNEL_HOOK"); !hook || hook[0] != '1')
    {
        m_hostMatrixAlways = true;
    }
    if (const char* e = std::getenv("MEZ_HOST_MATRIX"))
    {
        m_hostMatrixAlways = (e[0] == '1');
    }
    if (const char* e = std::getenv("MEZ_GRID_ALL"))
    {
        m_gridAll = (e[0] == '1');
    }
    ++g_mezCtorCount;
    if (g_mezLifecycleLog)
    {
        std::fprintf(stderr,
                     "[MEZ_LIFECYCLE] ctor #%llu (live=%llu)\n",
                     (unsigned long long)g_mezCtorCount,
                     (unsigned long long)(g_mezCtorCount - g_mezDtorCount));
    }
    m_wgpuChannel = std::make_unique<SlsChanWgpu>();
    // Fold ns-3's seed and run into the GPU RNG (as for the Aerial backend);
    // otherwise the WebGPU realization is geometry-only and identical for
    // every RngRun.
    m_wgpuChannel->setSeed(DeviceRunSeed());
    s_activeGpuInstance = this;
    // Backend selection: MEZ_BACKEND=aerial swaps the channel-GENERATION
    // stage to NVIDIA's CUDA generator (gpu3GPPChan); everything else -- the
    // wgpu device, the interference-covariance batching, the PRX spectrum
    // consumers -- is unchanged. Default (unset or any other value) is the
    // WGSL backend. Read per instance, so that a test can run one model on
    // each back-end in the same process.
    {
        const char* e = std::getenv("MEZ_BACKEND");
        m_useAerialBackend = e != nullptr && std::strcmp(e, "aerial") == 0;
    }
#ifndef NS3_CU3GPPCHAN
    NS_ABORT_MSG_IF(m_useAerialBackend,
                    "MEZ_BACKEND=aerial requested but the cu3gppchan backend was not compiled "
                    "in. Reconfigure with -DNS3_CU3GPPCHAN=ON (and CU3GPPCHAN_ROOT).");
#endif
    if (m_useAerialBackend)
    {
        std::cerr << "[MEZ_BACKEND=aerial] channel generation via gpu3GPPChan (Aerial CUDA)\n";
#ifdef NS3_CU3GPPCHAN
        // MEZ_CUDA_PLANE=0 keeps the WebGPU data plane behind the Aerial
        // generator (the host round trip the CUDA plane exists to remove).
        const char* e = std::getenv("MEZ_CUDA_PLANE");
        if (!(e && e[0] == '0'))
        {
            auto plane = std::make_shared<SlsChanCuda>();
            if (plane->IsReady())
            {
                m_cudaPlane = plane;
            }
        }
#endif
    }
}

SlsChanDataPlane*
ThreeGppChannelModelWgpuMezzanine::DataPlane() const
{
#ifdef NS3_CU3GPPCHAN
    if (m_cudaPlane)
    {
        return static_cast<SlsChanCuda*>(m_cudaPlane.get());
    }
#endif
    return m_wgpuChannel.get();
}

ThreeGppChannelModelWgpuMezzanine::~ThreeGppChannelModelWgpuMezzanine()
{
    ++g_mezDtorCount;
    if (g_mezLifecycleLog)
    {
        std::fprintf(stderr,
                     "[MEZ_LIFECYCLE] dtor #%llu (live=%llu)\n",
                     (unsigned long long)g_mezDtorCount,
                     (unsigned long long)(g_mezCtorCount - g_mezDtorCount));
    }
    if (s_activeGpuInstance == this)
    {
        s_activeGpuInstance = nullptr;
    }
    m_wgpuChannel = nullptr;
}

ThreeGppChannelModelWgpuMezzanine*
ThreeGppChannelModelWgpuMezzanine::GetActiveGpuInstance()
{
    return s_activeGpuInstance;
}

// hAB faithfulness accumulator, updated in the MEZ_DIAG_H hAB comparator and read
// by the ns-3 GPU-integration regression test. Exposed as FREE FUNCTIONS (not
// class members) so the test can declare them extern without a header change --
// this build's installed headers forward to a peer source tree, so a header
// change would not be seen. Symbols resolve from libspectrum at link time.
uint64_t g_mezHabCount = 0;
double g_mezHabWorstRelFrob = 0.0;
double g_mezHabWorstPwrDb = 0.0;

// Cluster AOD-spread distribution accumulator (angAB audit). Because the GPU and
// CPU draw INDEPENDENT realizations, per-link angle spreads are not comparable;
// but the MEANS over many links estimate E[aodStd] for each generator, so their
// ratio bounds a systematic angle-spread divergence. This caught the C_phi/C_theta
// scaling bug (Table 7.5-4 constants hard-coded to 1.0 -> GPU spread ~1.29x wide
// under UMa NLOS). Read by the nr-gpu-channel-parity regression test.
uint64_t g_mezAngCount = 0;
double g_mezAngSumGpu = 0.0;
double g_mezAngSumCpu = 0.0;

// Cluster-POWER-profile distribution accumulators (GPU=D draw vs CPU=A independent
// ns-3 draw of the SAME geometry). Like g_mezAng* these are means over many links:
// per-link the two generators draw independent realizations, but the MEANS estimate
// E[.] for each generator, so their ratio bounds a systematic PDP-SHAPE divergence.
// concFrac = dominant-cluster power fraction (max/sum); herf = Herfindahl (sum p^2 /
// (sum p)^2); dsRms = realized RMS delay spread (ns). Read by the
// nr-gpu-channel-parity NrGpuClusterPowerDistTestCase. Same formulas as the
// MEZ_PROBE_CSV row so the test and the CDF study agree.
uint64_t g_mezPowCount = 0;
double g_mezConcFracSumGpu = 0.0;
double g_mezConcFracSumCpu = 0.0;
double g_mezHerfSumGpu = 0.0;
double g_mezHerfSumCpu = 0.0;
double g_mezDsRmsSumGpu = 0.0;
double g_mezDsRmsSumCpu = 0.0;

void
MezHabReset()
{
    g_mezHabCount = 0;
    g_mezHabWorstRelFrob = 0.0;
    g_mezHabWorstPwrDb = 0.0;
}

void
MezAngReset()
{
    g_mezAngCount = 0;
    g_mezAngSumGpu = 0.0;
    g_mezAngSumCpu = 0.0;
}

uint64_t
MezAngCount()
{
    return g_mezAngCount;
}

double
MezAngMeanGpuDeg()
{
    return g_mezAngCount ? g_mezAngSumGpu / static_cast<double>(g_mezAngCount) : 0.0;
}

double
MezAngMeanCpuDeg()
{
    return g_mezAngCount ? g_mezAngSumCpu / static_cast<double>(g_mezAngCount) : 0.0;
}

void
MezPowReset()
{
    g_mezPowCount = 0;
    g_mezConcFracSumGpu = 0.0;
    g_mezConcFracSumCpu = 0.0;
    g_mezHerfSumGpu = 0.0;
    g_mezHerfSumCpu = 0.0;
    g_mezDsRmsSumGpu = 0.0;
    g_mezDsRmsSumCpu = 0.0;
}

uint64_t
MezPowCount()
{
    return g_mezPowCount;
}

double
MezConcFracMeanGpu()
{
    return g_mezPowCount ? g_mezConcFracSumGpu / static_cast<double>(g_mezPowCount) : 0.0;
}

double
MezConcFracMeanCpu()
{
    return g_mezPowCount ? g_mezConcFracSumCpu / static_cast<double>(g_mezPowCount) : 0.0;
}

double
MezHerfMeanGpu()
{
    return g_mezPowCount ? g_mezHerfSumGpu / static_cast<double>(g_mezPowCount) : 0.0;
}

double
MezHerfMeanCpu()
{
    return g_mezPowCount ? g_mezHerfSumCpu / static_cast<double>(g_mezPowCount) : 0.0;
}

double
MezDsRmsMeanGpuNs()
{
    return g_mezPowCount ? g_mezDsRmsSumGpu / static_cast<double>(g_mezPowCount) : 0.0;
}

double
MezDsRmsMeanCpuNs()
{
    return g_mezPowCount ? g_mezDsRmsSumCpu / static_cast<double>(g_mezPowCount) : 0.0;
}

// 3GPP TR 38.901 Table 7.5-4 cluster angle-spread scaling constants, keyed by the
// scenario's number of clusters -- the SINGLE source of truth for both the GPU
// upload (RunClusterPipeline) and the deterministic regression guard. Mirrors
// ThreeGppChannelModel::cNlosTablePhi / cNlosTableTheta. These were once hard-coded
// to 1.0 on the GPU, making NLOS cluster angles ~C_phi (1.289 for UMa NLOS) times
// too wide; the guard asserts they are the table values, not 1.0. Free functions so
// the test needs no header change (resolved from libspectrum at link).
double
MezClusterCphi(int numCluster)
{
    static const std::unordered_map<int, double> kCphi = {{2, 0.501},
                                                          {3, 0.680},
                                                          {4, 0.779},
                                                          {5, 0.860},
                                                          {8, 1.018},
                                                          {10, 1.090},
                                                          {11, 1.123},
                                                          {12, 1.146},
                                                          {14, 1.190},
                                                          {15, 1.221},
                                                          {16, 1.226},
                                                          {19, 1.273},
                                                          {20, 1.289}};
    auto it = kCphi.find(numCluster);
    return it != kCphi.end() ? it->second : 1.0;
}

double
MezClusterCtheta(int numCluster)
{
    static const std::unordered_map<int, double> kCtheta = {{2, 0.430},
                                                            {3, 0.594},
                                                            {4, 0.697},
                                                            {8, 0.889},
                                                            {10, 0.957},
                                                            {11, 1.031},
                                                            {12, 1.104},
                                                            {15, 1.1088},
                                                            {19, 1.184},
                                                            {20, 1.178}};
    auto it = kCtheta.find(numCluster);
    return it != kCtheta.end() ? it->second : 1.0;
}

uint64_t
MezHabCount()
{
    return g_mezHabCount;
}

double
MezHabWorstRelFrob()
{
    return g_mezHabWorstRelFrob;
}

double
MezHabWorstPwrDb()
{
    return g_mezHabWorstPwrDb;
}

Ptr<ComplexMatrixArray>
ThreeGppChannelModelWgpuMezzanine::ComputeInterfCovGpu(
    const std::vector<Ptr<const ComplexMatrixArray>>& interferers,
    const std::vector<double>& noisePerRb,
    uint32_t nRxPorts,
    uint32_t nTxPorts)
{
    const uint32_t nRb = static_cast<uint32_t>(noisePerRb.size());
    if (!m_wgpuChannel || interferers.empty() || nRb == 0)
    {
        return nullptr;
    }

    // Flatten interferer matrices to interleaved (re,im) f32 in Complex3DVector
    // column-major (rx fastest) per-RB-page order, in the caller's fixed order
    // (-> deterministic, same accumulation order the CPU loop uses).
    std::vector<float> chanFlat;
    chanFlat.reserve(static_cast<size_t>(interferers.size()) * nRxPorts * nTxPorts * nRb * 2);
    for (const auto& m : interferers)
    {
        if (!m || m->GetNumRows() != nRxPorts || m->GetNumCols() != nTxPorts ||
            m->GetNumPages() != nRb)
        {
            return nullptr; // non-uniform/missing dims -> CPU fallback
        }
        const size_t nDoublesPerPage = static_cast<size_t>(nRxPorts) * nTxPorts * 2;
        for (uint32_t rb = 0; rb < nRb; ++rb)
        {
            const auto* page = reinterpret_cast<const double*>(m->GetPagePtr(rb));
            for (size_t k = 0; k < nDoublesPerPage; ++k)
            {
                chanFlat.push_back(static_cast<float>(page[k]));
            }
        }
    }

    const std::vector<float> noiseF(noisePerRb.begin(), noisePerRb.end());
    const std::vector<float> outF =
        DataPlane()->computeInterfCov(chanFlat,
                                      noiseF,
                                      nRxPorts,
                                      nTxPorts,
                                      nRb,
                                      static_cast<uint32_t>(interferers.size()));
    const size_t expect = static_cast<size_t>(nRxPorts) * nRxPorts * nRb * 2;
    if (outF.size() != expect)
    {
        return nullptr;
    }

    // outF index 2*tid {re,im}, tid = rb*nRx*nRx + col*nRx + row -> matches the
    // covariance ComplexMatrixArray (row, col, page) layout.
    auto cov = Create<ComplexMatrixArray>(nRxPorts, nRxPorts, nRb);
    for (uint32_t rb = 0; rb < nRb; ++rb)
    {
        for (uint32_t col = 0; col < nRxPorts; ++col)
        {
            for (uint32_t row = 0; row < nRxPorts; ++row)
            {
                const size_t tid = (static_cast<size_t>(rb) * nRxPorts + col) * nRxPorts + row;
                (*cov)(row, col, rb) = std::complex<double>(outF[2 * tid], outF[2 * tid + 1]);
            }
        }
    }
    return cov;
}

std::vector<Ptr<ComplexMatrixArray>>
ThreeGppChannelModelWgpuMezzanine::ComputeInterfCovBatchGpu(
    const std::vector<std::vector<Ptr<const ComplexMatrixArray>>>& perChunkInterferers,
    const std::vector<std::vector<double>>& perChunkNoise,
    uint32_t nRxPorts,
    uint32_t nTxPorts)
{
    std::vector<Ptr<ComplexMatrixArray>> result;
    if (!m_wgpuChannel || perChunkInterferers.empty() ||
        perChunkInterferers.size() != perChunkNoise.size())
    {
        return result;
    }
    const uint32_t nChunks = static_cast<uint32_t>(perChunkInterferers.size());
    const uint32_t nRb = static_cast<uint32_t>(perChunkNoise[0].size());
    if (nRb == 0)
    {
        return result;
    }

    // Resident fast path: when every interferer matrix in the batch still has
    // its f32 image inside a pooled deferred-H wave buffer, assemble the kernel
    // input with GPU-to-GPU region copies -- no host packing, no PCIe upload.
    // Any miss (evicted wave, CPU-computed matrix, dim mismatch) falls through
    // to the packing path below unchanged.
    {
        // Gated OFF by default: measured 205 s vs 190 s for the packed path --
        // the per-matrix copyBufferToBuffer command stream (~4200/batch) costs
        // more than the packing it replaces. Next design: gather kernel over a
        // <=128 MB resident ring (see WORK-TRACKER 2026-08-31).
        static const bool s_covResident = []() {
            const char* e = std::getenv("MEZ_COV_RESIDENT");
            const char* h = std::getenv("MEZ_H_RESIDENT");
            return (e && e[0] == '1') || (h && h[0] == '1');
        }();
        bool allResident = s_covResident && !m_residentH.Empty();
        std::vector<SlsChanWgpu::CovCopySpec> copies;
        std::vector<uint32_t> rdesc;
        std::vector<float> rnoise;
        uint64_t dstBytes = 0;
        const uint64_t perMatBytes =
            uint64_t(nRxPorts) * nTxPorts * nRb * sizeof(std::complex<float>);
        for (uint32_t c = 0; allResident && c < nChunks; ++c)
        {
            rdesc.push_back(static_cast<uint32_t>(dstBytes / sizeof(std::complex<float>)));
            rdesc.push_back(static_cast<uint32_t>(perChunkInterferers[c].size()));
            if (perChunkNoise[c].size() != nRb)
            {
                allResident = false;
                break;
            }
            for (double n : perChunkNoise[c])
            {
                rnoise.push_back(static_cast<float>(n));
            }
            for (const auto& m : perChunkInterferers[c])
            {
                const ResidentH* it = m_residentH.Find(PeekPointer(m));
                if (it == nullptr || it->numRb != nRb ||
                    it->rxtx != uint32_t(nRxPorts) * nTxPorts ||
                    !DataPlane()->isWaveAlive(it->waveId))
                {
                    if (it != nullptr && !DataPlane()->isWaveAlive(it->waveId))
                    {
                        m_residentH.Erase(PeekPointer(m)); // lazily drop evicted entries
                    }
                    allResident = false;
                    break;
                }
                copies.push_back({it->waveId, it->byteOffset, dstBytes, perMatBytes});
                dstBytes += perMatBytes;
            }
        }
        if (allResident && !copies.empty())
        {
            const std::vector<float> covFlat = DataPlane()->computeInterfCovBatchResident(copies,
                                                                                          dstBytes,
                                                                                          rdesc,
                                                                                          rnoise,
                                                                                          nChunks,
                                                                                          nRxPorts,
                                                                                          nTxPorts,
                                                                                          nRb);
            const size_t perCovR = static_cast<size_t>(nRxPorts) * nRxPorts * nRb;
            if (covFlat.size() == static_cast<size_t>(nChunks) * perCovR * 2)
            {
                std::vector<Ptr<ComplexMatrixArray>> res;
                res.reserve(nChunks);
                for (uint32_t c = 0; c < nChunks; ++c)
                {
                    auto covM = Create<ComplexMatrixArray>(nRxPorts, nRxPorts, nRb);
                    auto* dst = reinterpret_cast<double*>(covM->GetPagePtr(0));
                    const float* src = covFlat.data() + size_t(c) * perCovR * 2;
                    for (size_t k = 0; k < perCovR * 2; ++k)
                    {
                        dst[k] = static_cast<double>(src[k]);
                    }
                    res.push_back(covM);
                }
                return res;
            }
        }
    }

    // Flatten every chunk's interferers + noise into one workspace. Each chunk
    // contributes a descriptor [complex offset into chanFlat, interferer count].
    std::vector<float> chanFlat;
    std::vector<uint32_t> desc;
    std::vector<float> noiseFlat;
    desc.reserve(static_cast<size_t>(nChunks) * 2);
    noiseFlat.reserve(static_cast<size_t>(nChunks) * nRb);
    const size_t nDoublesPerPage = static_cast<size_t>(nRxPorts) * nTxPorts * 2;

    for (uint32_t c = 0; c < nChunks; ++c)
    {
        const auto& interferers = perChunkInterferers[c];
        desc.push_back(static_cast<uint32_t>(chanFlat.size() / 2)); // complex offset
        desc.push_back(static_cast<uint32_t>(interferers.size()));
        if (perChunkNoise[c].size() != nRb)
        {
            return {}; // non-uniform RB count -> CPU fallback
        }
        for (double n : perChunkNoise[c])
        {
            noiseFlat.push_back(static_cast<float>(n));
        }
        for (const auto& m : interferers)
        {
            if (!m || m->GetNumRows() != nRxPorts || m->GetNumCols() != nTxPorts ||
                m->GetNumPages() != nRb)
            {
                return {}; // non-uniform dims -> CPU fallback
            }
            for (uint32_t rb = 0; rb < nRb; ++rb)
            {
                const auto* page = reinterpret_cast<const double*>(m->GetPagePtr(rb));
                for (size_t k = 0; k < nDoublesPerPage; ++k)
                {
                    chanFlat.push_back(static_cast<float>(page[k]));
                }
            }
        }
    }

    const std::vector<float> covFlat =
        m_wgpuChannel
            ->computeInterfCovBatch(chanFlat, desc, noiseFlat, nChunks, nRxPorts, nTxPorts, nRb);
    const size_t perCov = static_cast<size_t>(nRxPorts) * nRxPorts * nRb;
    if (covFlat.size() != static_cast<size_t>(nChunks) * perCov * 2)
    {
        return {};
    }

    result.reserve(nChunks);
    for (uint32_t c = 0; c < nChunks; ++c)
    {
        auto cov = Create<ComplexMatrixArray>(nRxPorts, nRxPorts, nRb);
        const size_t covBase = static_cast<size_t>(c) * perCov;
        for (uint32_t rb = 0; rb < nRb; ++rb)
        {
            for (uint32_t col = 0; col < nRxPorts; ++col)
            {
                for (uint32_t row = 0; row < nRxPorts; ++row)
                {
                    const size_t local =
                        (static_cast<size_t>(rb) * nRxPorts + col) * nRxPorts + row;
                    const size_t idx = (covBase + local) * 2;
                    (*cov)(row, col, rb) = std::complex<double>(covFlat[idx], covFlat[idx + 1]);
                }
            }
        }
        result.push_back(cov);
    }
    return result;
}

std::vector<Ptr<ComplexMatrixArray>>
ThreeGppChannelModelWgpuMezzanine::ComputeInterfCovPrecodedBatchGpu(
    const std::vector<std::vector<Ptr<const ComplexMatrixArray>>>& perChunkChannels,
    const std::vector<std::vector<Ptr<const ComplexMatrixArray>>>& perChunkPrecoders,
    const std::vector<std::vector<double>>& perChunkNoise,
    uint32_t nRxPorts,
    uint32_t nTxPorts) const
{
    SlsChanDataPlane* gpu = DataPlane();
    const size_t nChunks = perChunkChannels.size();
    if (!gpu || nChunks == 0 || perChunkPrecoders.size() != nChunks ||
        perChunkNoise.size() != nChunks || perChunkNoise[0].empty() || nRxPorts == 0)
    {
        return {};
    }
    const uint32_t nRb = uint32_t(perChunkNoise[0].size());
    const uint64_t perMat = uint64_t(nRxPorts) * nTxPorts * nRb; // complex elements
    std::vector<SlsChanDataPlane::CovCopySpec> copies;
    std::vector<float> hostChan;
    std::vector<uint32_t> chunkDesc;
    std::vector<uint32_t> intfDesc;
    std::vector<bool> onHost; // per interferer: its channel offset is relative to the host part
    std::vector<float> gram;
    std::unordered_map<const ComplexMatrixArray*, uint32_t> gramOf;
    std::vector<float> noise;
    chunkDesc.reserve(nChunks * 2);
    noise.reserve(nChunks * nRb);
    uint64_t residentElems = 0;
    for (size_t c = 0; c < nChunks; ++c)
    {
        const auto& chans = perChunkChannels[c];
        const auto& precs = perChunkPrecoders[c];
        if (precs.size() != chans.size() || perChunkNoise[c].size() != nRb)
        {
            return {};
        }
        chunkDesc.push_back(uint32_t(intfDesc.size() / 2));
        chunkDesc.push_back(uint32_t(chans.size()));
        for (double n : perChunkNoise[c])
        {
            noise.push_back(float(n));
        }
        for (size_t i = 0; i < chans.size(); ++i)
        {
            const auto& h = chans[i];
            if (!h || h->GetNumRows() != nRxPorts || h->GetNumCols() != nTxPorts ||
                h->GetNumPages() != nRb)
            {
                return {};
            }
            uint32_t gramOff = UINT32_MAX;
            if (!precs[i] && nTxPorts > 1)
            {
                // Without precoding the transmit power is split evenly across the
                // ports: the gram of the interferer is I / nTxPorts.
                auto [it, fresh] = gramOf.try_emplace(nullptr, uint32_t(gram.size() / 2));
                if (fresh)
                {
                    for (uint32_t rb = 0; rb < nRb; ++rb)
                    {
                        for (uint32_t tp = 0; tp < nTxPorts; ++tp)
                        {
                            for (uint32_t t = 0; t < nTxPorts; ++t)
                            {
                                gram.push_back(t == tp ? 1.0f / float(nTxPorts) : 0.0f);
                                gram.push_back(0.0f);
                            }
                        }
                    }
                }
                gramOff = it->second;
            }
            else if (const auto& p = precs[i])
            {
                if (p->GetNumRows() != nTxPorts || p->GetNumPages() != nRb)
                {
                    return {};
                }
                auto [it, fresh] = gramOf.try_emplace(PeekPointer(p), uint32_t(gram.size() / 2));
                if (fresh)
                {
                    const size_t rank = p->GetNumCols();
                    for (uint32_t rb = 0; rb < nRb; ++rb)
                    {
                        for (uint32_t tp = 0; tp < nTxPorts; ++tp)
                        {
                            for (uint32_t t = 0; t < nTxPorts; ++t)
                            {
                                std::complex<double> g(0.0, 0.0);
                                for (size_t k = 0; k < rank; ++k)
                                {
                                    g += (*p)(t, k, rb) * std::conj((*p)(tp, k, rb));
                                }
                                gram.push_back(float(g.real()));
                                gram.push_back(float(g.imag()));
                            }
                        }
                    }
                }
                gramOff = it->second;
            }
            if (const ResidentH* r = m_residentH.Find(PeekPointer(h)))
            {
                if (r->numRb != nRb || r->rxtx != nRxPorts * nTxPorts ||
                    !gpu->isWaveAlive(r->waveId))
                {
                    return {}; // the caller reads it back, or reports it lost
                }
                copies.push_back({r->waveId,
                                  r->byteOffset,
                                  residentElems * sizeof(std::complex<float>),
                                  perMat * sizeof(std::complex<float>)});
                intfDesc.push_back(uint32_t(residentElems));
                residentElems += perMat;
                onHost.push_back(false);
            }
            else
            {
                intfDesc.push_back(uint32_t(hostChan.size() / 2));
                const auto* v = reinterpret_cast<const double*>(h->GetPagePtr(0));
                for (uint64_t k = 0; k < perMat * 2; ++k)
                {
                    hostChan.push_back(float(v[k]));
                }
                onHost.push_back(true);
            }
            intfDesc.push_back(gramOff);
        }
    }
    // The host channels follow the resident ones in the input buffer.
    for (size_t i = 0; i < onHost.size(); ++i)
    {
        if (onHost[i])
        {
            intfDesc[i * 2] += uint32_t(residentElems);
        }
    }
    const uint64_t chanBytes = (residentElems + hostChan.size() / 2) * sizeof(std::complex<float>);
    const std::vector<float> covFlat =
        gpu->computeInterfCovPrecoded(copies,
                                      hostChan,
                                      residentElems * sizeof(std::complex<float>),
                                      chanBytes,
                                      chunkDesc,
                                      intfDesc,
                                      gram,
                                      noise,
                                      uint32_t(nChunks),
                                      nRxPorts,
                                      nTxPorts,
                                      nRb);
    const size_t perCov = size_t(nRxPorts) * nRxPorts * nRb;
    if (covFlat.size() != nChunks * perCov * 2)
    {
        return {};
    }
    std::vector<Ptr<ComplexMatrixArray>> res;
    res.reserve(nChunks);
    for (size_t c = 0; c < nChunks; ++c)
    {
        auto cov = Create<ComplexMatrixArray>(nRxPorts, nRxPorts, nRb);
        auto* dst = reinterpret_cast<double*>(cov->GetPagePtr(0));
        const float* src = covFlat.data() + c * perCov * 2;
        for (size_t k = 0; k < perCov * 2; ++k)
        {
            dst[k] = double(src[k]);
        }
        res.push_back(cov);
    }
    return res;
}

TypeId
ThreeGppChannelModelWgpuMezzanine::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::ThreeGppChannelModelWgpuMezzanine")
            .SetGroupName("Spectrum")
            .SetParent<ThreeGppChannelModel>()
            .AddConstructor<ThreeGppChannelModelWgpuMezzanine>()
            // Phase D: periodic refresh schedule for the GPU channel
            // caches. Each UC tick now reuses ChannelMatrix /
            // ChannelParams / longTerm Ptrs in place (PRX captures
            // m_generatedTime by value so identity-stable Ptrs still
            // invalidate correctly), so the per-tick allocation cost
            // is bounded by genuinely-resized links rather than the
            // full link set.
            //
            // Default 100 ms aligns with 3GPP TR 38.901's typical
            // small-scale update granularity AND keeps per-tick UC
            // cost amortised across a slot window: at NR-cali Phase-1
            // scale a full refresh takes ~40 s wall when the link
            // set has grown to ~43k entries (every 10 ms would mean
            // 4000 s wall per second of simulated time). PRX-driven
            // EnsureBatchFresh still triggers UC on every new
            // Simulator::Now() that NR fires events at, so genuine
            // reconfigurations (antenna reshuffle, BWP change) are
            // caught immediately rather than waiting up to 100 ms.
            // The periodic loop just guarantees a refresh happens at
            // least this often.
            // Set 0 to disable the periodic loop entirely.
            .AddAttribute("MezRefreshPeriod",
                          "Period at which mezzanine refreshes the GPU "
                          "channel caches independent of PRX events. "
                          "Positive = fixed cadence (e.g. 100 ms is measured "
                          "best-known for REM and safe for e2e). Negative "
                          "(DEFAULT) = track UpdatePeriod so the GPU refresh "
                          "cadence matches the CPU (A) channel-expiry cadence "
                          "with no second knob to keep in sync -- required for a "
                          "fair A-vs-D comparison (a fixed 100 ms default left D "
                          "refreshing 10x slower than A at UpdatePeriod=10 ms). "
                          "0 disables the loop. Note negative was measured ~3x "
                          "slower for e2e at 10 ms (eager refresh vs lazy CPU "
                          "regen, WORK-TRACKER 2026-08-31); set a positive value "
                          "explicitly to trade parity for speed.",
                          TimeValue(MilliSeconds(-1)),
                          MakeTimeAccessor(&ThreeGppChannelModelWgpuMezzanine::m_refreshPeriod),
                          MakeTimeChecker())
            .AddAttribute("MezUcPeriod",
                          "Run UpdateChannel only once every N EnsureBatchFresh ticks. "
                          "Default 1 = every tick (no reuse). Higher values amortize "
                          "GPU UC cost at the cost of a stale channel for N-1 ticks.",
                          UintegerValue(1),
                          MakeUintegerAccessor(&ThreeGppChannelModelWgpuMezzanine::m_ucPeriod),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("MezBatchSlots",
                          "Number of future NR slots to pre-compute per PeriodicRefresh "
                          "tick. Default 1 = only the current slot (current behaviour). "
                          "M>1 dispatches genSpecBatch M times with Doppler phase "
                          "extrapolated M-1 slots ahead and caches M reducedPow arrays "
                          "per link so that PRX evals for the next M slots return the "
                          "pre-computed result without any GPU dispatch.",
                          UintegerValue(1),
                          MakeUintegerAccessor(&ThreeGppChannelModelWgpuMezzanine::m_batchM),
                          MakeUintegerChecker<uint32_t>(1, 64))
            .AddAttribute("MezSlotDuration",
                          "Duration of one NR slot for MezBatchSlots lookahead. "
                          "Default 0.5 ms matches NR numerology mu=1 (subcarrier "
                          "spacing 30 kHz). Set to 1 ms for mu=0.",
                          TimeValue(MicroSeconds(500)),
                          MakeTimeAccessor(&ThreeGppChannelModelWgpuMezzanine::m_slotDuration),
                          MakeTimeChecker());
    return tid;
}

const ThreeGppChannelModelWgpuMezzanine::LtRingGeometry&
ThreeGppChannelModelWgpuMezzanine::LtRing()
{
    static const LtRingGeometry g = []() {
        auto envU = [](const char* name, long dflt) {
            const char* e = std::getenv(name);
            const long v = e ? std::atol(e) : 0;
            return v > 0 ? v : dflt;
        };
        const uint64_t capBytes = SlsLtCacheBytes();
        const uint64_t wideBytes =
            std::min<uint64_t>(uint64_t(envU("MEZ_LT_WIDE_MB", 32)) << 20, capBytes / 2);
        LtRingGeometry r;
        r.narrowElems = 24u * 64u;
        r.wideElems = 24u * uint32_t(envU("MEZ_LT_WIDE_RXTX", 256));
        r.nNarrow =
            uint32_t((capBytes - wideBytes) / (r.narrowElems * sizeof(std::complex<float>)));
        r.nWide = uint32_t(wideBytes / (r.wideElems * sizeof(std::complex<float>)));
        return r;
    }();
    return g;
}

uint32_t
ThreeGppChannelModelWgpuMezzanine::LtSlotIndexOf(uint32_t offElems)
{
    const LtRingGeometry& g = LtRing();
    const uint32_t narrowTotal = g.nNarrow * g.narrowElems;
    return offElems < narrowTotal ? offElems / g.narrowElems
                                  : g.nNarrow + (offElems - narrowTotal) / g.wideElems;
}

uint32_t
ThreeGppChannelModelWgpuMezzanine::AllocLtSlot(uint64_t key,
                                               Time gen,
                                               uint32_t ltElems,
                                               bool classB) const
{
    const LtRingGeometry& g = LtRing();
    if (m_gpuLtSlotKey.size() < g.nNarrow + g.nWide)
    {
        m_gpuLtSlotKey.resize(g.nNarrow + g.nWide, 0);
        m_ltSlotWaveStamp.resize(g.nNarrow + g.nWide, 0);
    }
    const bool wide = ltElems > g.narrowElems;
    if (wide && ltElems > g.wideElems)
    {
        return UINT32_MAX;
    }
    // Three rings share the slot index space: narrow class A, narrow class B
    // (the top quarter of the narrow slots), and wide.
    uint32_t regionLo;
    uint32_t regionN;
    uint32_t* cursor;
    if (wide)
    {
        regionLo = g.nNarrow;
        regionN = g.nWide;
        cursor = &m_gpuLtCursorW;
    }
    else if (classB)
    {
        regionLo = (g.nNarrow / 4) * 3;
        regionN = g.nNarrow - regionLo;
        cursor = &m_gpuLtCursorB;
    }
    else
    {
        regionLo = 0;
        regionN = (g.nNarrow / 4) * 3;
        cursor = &m_gpuLtCursor;
    }
    if (m_ltRegionCap > 0)
    {
        regionN = std::min(regionN, m_ltRegionCap);
    }
    if (regionN == 0)
    {
        return UINT32_MAX;
    }
    if (const auto& use = m_ltRegionUse[wide ? 2 : (classB ? 1 : 0)];
        use.first == m_ltWaveEpoch && use.second >= regionN)
    {
        return UINT32_MAX; // every slot of the ring is spoken for this wave
    }
    if (*cursor < regionLo || *cursor >= regionLo + regionN)
    {
        *cursor = regionLo;
    }
    uint32_t slot = *cursor;
    uint32_t scanned = 0;
    while (m_ltSlotWaveStamp[slot] == m_ltWaveEpoch && scanned < regionN)
    {
        slot = regionLo + ((slot - regionLo + 1) % regionN);
        ++scanned;
    }
    if (scanned >= regionN)
    {
        return UINT32_MAX; // every slot of the ring is spoken for this wave
    }
    *cursor = regionLo + ((slot - regionLo + 1) % regionN);
    if (m_gpuLtSlotKey[slot] != 0)
    {
        m_gpuLtDir.erase(m_gpuLtSlotKey[slot]); // ring eviction
    }
    m_gpuLtSlotKey[slot] = key;
    GpuLtSlot rec;
    rec.offElems =
        wide ? g.nNarrow * g.narrowElems + (slot - g.nNarrow) * g.wideElems : slot * g.narrowElems;
    rec.gen = gen;
    m_gpuLtDir.insert_or_assign(key, rec);
    StampLtSlot(slot);
    return rec.offElems;
}

void
ThreeGppChannelModelWgpuMezzanine::StampLtSlot(uint32_t slot) const
{
    if (m_ltSlotWaveStamp[slot] == m_ltWaveEpoch)
    {
        return;
    }
    m_ltSlotWaveStamp[slot] = m_ltWaveEpoch;
    const LtRingGeometry& g = LtRing();
    const size_t region = slot >= g.nNarrow ? 2 : (slot >= (g.nNarrow / 4) * 3 ? 1 : 0);
    auto& use = m_ltRegionUse[region];
    if (use.first != m_ltWaveEpoch)
    {
        use = {m_ltWaveEpoch, 0};
    }
    ++use.second;
}

void
ThreeGppChannelModelWgpuMezzanine::StampChanSlot(uint32_t slot) const
{
    if (m_chanSlotWaveStamp[slot] == m_ltWaveEpoch)
    {
        return;
    }
    m_chanSlotWaveStamp[slot] = m_ltWaveEpoch;
    if (m_chanSlotUse.first != m_ltWaveEpoch)
    {
        m_chanSlotUse = {m_ltWaveEpoch, 0};
    }
    ++m_chanSlotUse.second;
}

bool
ThreeGppChannelModelWgpuMezzanine::SplitWave() const
{
    if (m_deferredSpecQueue.empty())
    {
        return false;
    }
    ++m_waveSplits;
    FlushDeferredSpec();
    return true;
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::TryDeferSpectrumChannelMatrixLtGen(
    Ptr<const ChannelMatrix> chanMatrix,
    Ptr<const PhasedArrayModel> sAnt,
    Ptr<const PhasedArrayModel> uAnt,
    bool isReverse,
    const PhasedArrayModel::ComplexVector& sW,
    const PhasedArrayModel::ComplexVector& uW,
    const std::vector<double>& clusterDelays,
    const std::vector<std::complex<double>>& doppler,
    const std::vector<double>& sqrtVit,
    uint32_t numRb,
    uint8_t numRxPorts,
    uint8_t numTxPorts,
    Ptr<SpectrumValue> psd,
    uint64_t ltPairKey,
    uint64_t ltBeamsKey,
    Time ltGeneratedTime) const
{
    static const bool s_ltResident = []() {
        const char* e = std::getenv("MEZ_LT_RESIDENT");
        return e && e[0] == '1';
    }();
    SlsChanDataPlane* gpu = DataPlane();
    if (!m_ltGenOn || !s_ltResident || !gpu || !chanMatrix || ltPairKey == 0)
    {
        return nullptr;
    }
    static uint64_t s_lgCalls = 0;
    ++s_lgCalls;
    const auto& H = chanMatrix->m_channel;
    const uint32_t uE = H.GetNumRows();
    const uint32_t sE = H.GetNumCols();
    const uint32_t nClus = std::min<uint32_t>(H.GetNumPages(), clusterDelays.size());
    const uint32_t uPorts = uAnt->GetNumPorts();
    const uint32_t sPorts = sAnt->GetNumPorts();
    const uint32_t uPE = uAnt->GetNumElemsPerPort();
    const uint32_t sPE = sAnt->GetNumElemsPerPort();
    const uint32_t rxtx = uint32_t(numRxPorts) * numTxPorts;
    constexpr uint32_t kChanSlotElems = 32u * 32u * 24u;
    if (nClus == 0 || nClus > 24 || uE == 0 || sE == 0 || uE * sE * nClus > kChanSlotElems ||
        uPorts * sPorts != rxtx || uPorts * uPE != uE || sPorts * sPE != sE ||
        nClus * rxtx > LtRing().wideElems || sW.GetSize() < uint64_t(sPE) ||
        uW.GetSize() < uint64_t(uPE))
    {
        static uint64_t s_lgDims = 0;
        if (((++s_lgDims) % 20000) == 1)
        {
            std::fprintf(stderr,
                         "[LTGEN] dims-decline #%llu/%llu nClus=%u uE=%u sE=%u uP=%u sP=%u "
                         "uPE=%u sPE=%u rxtx=%u wU=%zu wS=%zu\n",
                         (unsigned long long)s_lgDims,
                         (unsigned long long)s_lgCalls,
                         nClus,
                         uE,
                         sE,
                         uPorts,
                         sPorts,
                         uPE,
                         sPE,
                         rxtx,
                         size_t(uW.GetSize()),
                         size_t(sW.GetSize()));
        }
        return nullptr;
    }
    static uint64_t s_lgOk = 0;
    if (((++s_lgOk) % 20000) == 1)
    {
        std::fprintf(stderr,
                     "[LTGEN] staged #%llu of %llu calls\n",
                     (unsigned long long)s_lgOk,
                     (unsigned long long)s_lgCalls);
    }
    const uint64_t chanCapElems = gpu->chanRingCapElems();
    const uint32_t nChanSlots = uint32_t(chanCapElems / kChanSlotElems);
    if (nChanSlots < 4)
    {
        return nullptr;
    }
    // --- element-channel slot: hit on (pair, gen), else allocate + stage ---
    if (m_gpuChanSlotKey.size() < nChanSlots)
    {
        m_gpuChanSlotKey.resize(nChanSlots, 0);
        m_chanSlotWaveStamp.resize(nChanSlots, 0);
    }
    // The channel slot is staged before the long-term slot, so both rings
    // must have room before either is touched.
    {
        const LtRingGeometry& g = LtRing();
        const bool wide = nClus * rxtx > g.narrowElems;
        const auto& ltUse = m_ltRegionUse[wide ? 2 : 0];
        uint32_t ltSlots = wide ? g.nWide : (g.nNarrow / 4) * 3;
        if (m_ltRegionCap > 0)
        {
            ltSlots = std::min(ltSlots, m_ltRegionCap);
        }
        if ((m_chanSlotUse.first == m_ltWaveEpoch && m_chanSlotUse.second >= nChanSlots) ||
            (ltUse.first == m_ltWaveEpoch && ltUse.second >= ltSlots) ||
            m_ltUpOffsets.size() + 2 >= g.nNarrow + g.nWide)
        {
            SplitWave();
        }
    }
    auto cit = m_gpuChanDir.find(ltPairKey);
    if (cit == m_gpuChanDir.end() || cit->second.gen != ltGeneratedTime)
    {
        if (m_chanSlotUse.first == m_ltWaveEpoch && m_chanSlotUse.second >= nChanSlots)
        {
            return nullptr; // every slot of the ring is spoken for this wave
        }
        uint32_t slot = m_gpuChanCursor;
        uint32_t scanned = 0;
        while (m_chanSlotWaveStamp[slot] == m_ltWaveEpoch && scanned < nChanSlots)
        {
            slot = (slot + 1) % nChanSlots;
            ++scanned;
        }
        if (scanned >= nChanSlots)
        {
            return nullptr;
        }
        m_gpuChanCursor = (slot + 1) % nChanSlots;
        if (m_gpuChanSlotKey[slot] != 0)
        {
            m_gpuChanDir.erase(m_gpuChanSlotKey[slot]);
        }
        m_gpuChanSlotKey[slot] = ltPairKey;
        GpuChanSlot rec;
        rec.offElems = slot * kChanSlotElems;
        rec.gen = ltGeneratedTime;
        cit = m_gpuChanDir.insert_or_assign(ltPairKey, rec).first;
        // A link the generator left on the device is gathered into its slot
        // there (CUDA plane); anything else is uploaded from the host matrix.
        auto ait = m_aerialLinkByPair.end();
        if (gpu->supportsDeviceChanSources())
        {
            ait = m_aerialLinkByPair.find(ltPairKey);
        }
        if (ait != m_aerialLinkByPair.end() && ait->second.nTaps == nClus)
        {
            SlsChanDataPlane::ChanSlotSource src;
            src.dstOffset = uint64_t(rec.offElems) * sizeof(std::complex<float>);
            src.cell = ait->second.cell;
            src.ut = ait->second.ut;
            src.nTaps = nClus;
            src.uE = uE;
            src.sE = sE;
            src.uRows = ait->second.uRows;
            src.uCols = ait->second.uCols;
            src.uPols = ait->second.uPols;
            src.sRows = ait->second.sRows;
            src.sCols = ait->second.sCols;
            src.sPols = ait->second.sPols;
            m_chDevSrc.push_back(src);
        }
        else
        {
            // A resident channel keeps its element values on the device.
            if (!HostMatrixMaterialised(chanMatrix))
            {
                MaterializeHostMatrices(
                    {GetKey(chanMatrix->m_antennaPair.first, chanMatrix->m_antennaPair.second)});
            }
            if (!HostMatrixMaterialised(chanMatrix))
            {
                m_gpuChanDir.erase(ltPairKey);
                m_gpuChanSlotKey[rec.offElems / kChanSlotElems] = 0;
                return nullptr;
            }
            m_chUpOffsets.push_back(uint64_t(rec.offElems) * sizeof(std::complex<float>));
            m_chUpLens.push_back(uE * sE * nClus);
            const size_t base = m_chUpArena.size();
            m_chUpArena.resize(base + size_t(uE) * sE * nClus);
            for (uint32_t c = 0; c < nClus; ++c)
            {
                const auto* page = H.GetPagePtr(c);
                auto* dst = m_chUpArena.data() + base + size_t(c) * uE * sE;
                for (uint32_t i = 0; i < uE * sE; ++i)
                {
                    dst[i] = std::complex<float>(float(page[i].real()), float(page[i].imag()));
                }
            }
        }
    }
    StampChanSlot(cit->second.offElems / kChanSlotElems);

    // --- LT slot: allocate in the deferred LT ring + directory insert ---
    const uint64_t ltKey = (ltPairKey * 1099511628211ull) ^ ltBeamsKey;
    GpuLtSlot lrec;
    lrec.offElems = AllocLtSlot(ltKey, ltGeneratedTime, nClus * rxtx, false);
    if (lrec.offElems == UINT32_MAX)
    {
        return nullptr;
    }
    lrec.gen = ltGeneratedTime;

    // --- stage the lt-gen request (maps + weight templates, wave-local) ---
    const uint32_t mapOff = uint32_t(m_ltGenMaps.size());
    for (uint32_t up = 0; up < uPorts; ++up)
    {
        for (uint32_t k = 0; k < uPE; ++k)
        {
            m_ltGenMaps.push_back(uAnt->ArrayIndexFromPortIndex(up, k));
        }
    }
    for (uint32_t sp = 0; sp < sPorts; ++sp)
    {
        for (uint32_t j = 0; j < sPE; ++j)
        {
            m_ltGenMaps.push_back(sAnt->ArrayIndexFromPortIndex(sp, j));
        }
    }
    const uint32_t wOff = uint32_t(m_ltGenW.size());
    // A port's k-th element takes the beam vector's entry at that element's
    // offset from the port's first element (CalculateLongTermComponent's
    // sW[sIndex - startS]), which is not k once a port spans several rows.
    for (uint32_t k = 0; k < uPE; ++k)
    {
        const auto v = uW[uAnt->ArrayIndexFromPortIndex(0, k)];
        m_ltGenW.emplace_back(float(v.real()), float(v.imag()));
    }
    for (uint32_t j = 0; j < sPE; ++j)
    {
        const auto v = sW[sAnt->ArrayIndexFromPortIndex(0, j)];
        m_ltGenW.emplace_back(float(v.real()), float(v.imag()));
    }
    const uint32_t metaBase = uint32_t(m_ltGenMeta.size());
    const uint32_t metaVals[12] = {cit->second.offElems,
                                   lrec.offElems,
                                   nClus,
                                   uE,
                                   sE,
                                   uPorts,
                                   sPorts,
                                   uPE,
                                   sPE,
                                   isReverse ? 1u : 0u,
                                   mapOff,
                                   wOff};
    m_ltGenMeta.insert(m_ltGenMeta.end(), metaVals, metaVals + 12);
    m_ltGenFb.push_back({chanMatrix, metaBase});

    // --- enqueue the normal deferred request against the fresh slot ---
    return TryDeferSpectrumChannelMatrix(std::vector<std::complex<double>>{},
                                         clusterDelays,
                                         doppler,
                                         sqrtVit,
                                         numRb,
                                         numRxPorts,
                                         numTxPorts,
                                         psd,
                                         ltPairKey,
                                         ltBeamsKey,
                                         ltGeneratedTime,
                                         nClus * rxtx);
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::TryDeferSpectrumChannelMatrixLtRay(
    Ptr<const ChannelMatrix> chanMatrix,
    Ptr<const PhasedArrayModel> sAnt,
    Ptr<const PhasedArrayModel> uAnt,
    bool isReverse,
    const PhasedArrayModel::ComplexVector& sW,
    const PhasedArrayModel::ComplexVector& uW,
    const std::vector<double>& clusterDelays,
    const std::vector<std::complex<double>>& doppler,
    const std::vector<double>& sqrtVit,
    uint32_t numRb,
    uint8_t numRxPorts,
    uint8_t numTxPorts,
    Ptr<SpectrumValue> psd,
    uint64_t ltPairKey,
    uint64_t ltBeamsKey,
    Time ltGeneratedTime) const
{
    static const bool s_ltResident = []() {
        const char* e = std::getenv("MEZ_LT_RESIDENT");
        return e && e[0] == '1';
    }();
    SlsChanDataPlane* gpu = DataPlane();
    // Per-ray Doppler audit: how many evaluations the ray path serves and why it
    // declines the rest (MEZ_RAY_DOPPLER set; one line per 200k calls).
    static uint64_t s_rdCalls = 0;
    static uint64_t s_rdDecl[4] = {0, 0, 0, 0}; // gate, no slot, shape, ring
    auto rdAudit = [&](int why) {
        if (why >= 0)
        {
            ++s_rdDecl[why];
        }
        if (RayDopplerOn() && (++s_rdCalls % 200000) == 1)
        {
            std::fprintf(
                stderr,
                "[RAYDOP] ltray calls=%llu declined gate=%llu slot=%llu shape=%llu ring=%llu\n",
                (unsigned long long)s_rdCalls,
                (unsigned long long)s_rdDecl[0],
                (unsigned long long)s_rdDecl[1],
                (unsigned long long)s_rdDecl[2],
                (unsigned long long)s_rdDecl[3]);
        }
    };
    if (!m_ltRayOn || !s_ltResident || !gpu || !chanMatrix || ltPairKey == 0 ||
        ltGeneratedTime != m_rayGridGen)
    {
        rdAudit(0);
        return nullptr;
    }
    const auto slotIt =
        m_rayLinkSlot.find(GetKey(chanMatrix->m_nodeIds.first, chanMatrix->m_nodeIds.second));
    if (slotIt == m_rayLinkSlot.end())
    {
        rdAudit(1);
        return nullptr;
    }
    const auto& H = chanMatrix->m_channel;
    const uint32_t uE = H.GetNumRows();
    const uint32_t sE = H.GetNumCols();
    const uint32_t nClus = std::min<uint32_t>(H.GetNumPages(), clusterDelays.size());
    const uint32_t uPorts = uAnt->GetNumPorts();
    const uint32_t sPorts = sAnt->GetNumPorts();
    const uint32_t uPE = uAnt->GetNumElemsPerPort();
    const uint32_t sPE = sAnt->GetNumElemsPerPort();
    const uint32_t rxtx = uint32_t(numRxPorts) * numTxPorts;
    if (nClus == 0 || nClus > 24 || uE == 0 || sE == 0 || uPorts * sPorts != rxtx ||
        uPorts * uPE != uE || sPorts * sPE != sE || nClus * rxtx > LtRing().wideElems ||
        sW.GetSize() < uint64_t(sPE) || uW.GetSize() < uint64_t(uPE))
    {
        rdAudit(2);
        return nullptr;
    }

    // --- LT slot: allocate in the deferred LT ring + directory insert ---
    const uint64_t ltKey = (ltPairKey * 1099511628211ull) ^ ltBeamsKey;
    GpuLtSlot lrec;
    lrec.offElems = AllocLtSlot(ltKey, ltGeneratedTime, nClus * rxtx, false);
    if (lrec.offElems == UINT32_MAX && SplitWave())
    {
        lrec.offElems = AllocLtSlot(ltKey, ltGeneratedTime, nClus * rxtx, false);
    }
    if (lrec.offElems == UINT32_MAX)
    {
        rdAudit(3);
        return nullptr;
    }
    lrec.gen = ltGeneratedTime;
    rdAudit(-1);

    // --- stage the lt-ray request (maps + weight templates, wave-local) ---
    // A panel's port-element map is fixed, so it is written once per wave per
    // antenna and shared by every request that uses that antenna.
    auto mapOffsetOf =
        [&](const Ptr<const PhasedArrayModel>& ant, uint32_t ports, uint32_t perPort) {
            auto [it, fresh] =
                m_ltRayMapOffByAnt.try_emplace(ant->GetId(), uint32_t(m_ltRayMaps.size()));
            if (fresh)
            {
                for (uint32_t p = 0; p < ports; ++p)
                {
                    for (uint32_t k = 0; k < perPort; ++k)
                    {
                        m_ltRayMaps.push_back(ant->ArrayIndexFromPortIndex(p, k));
                    }
                }
            }
            return it->second;
        };
    const uint32_t uMapOff = mapOffsetOf(uAnt, uPorts, uPE);
    const uint32_t sMapOff = mapOffsetOf(sAnt, sPorts, sPE);
    const uint32_t wOff = uint32_t(m_ltRayW.size());
    // A port's k-th element takes the beam vector's entry at that element's
    // offset from the port's first element (CalculateLongTermComponent's
    // sW[sIndex - startS]), which is not k once a port spans several rows.
    for (uint32_t k = 0; k < uPE; ++k)
    {
        const auto v = uW[m_ltRayMaps[uMapOff + k]];
        m_ltRayW.emplace_back(float(v.real()), float(v.imag()));
    }
    for (uint32_t j = 0; j < sPE; ++j)
    {
        const auto v = sW[m_ltRayMaps[sMapOff + j]];
        m_ltRayW.emplace_back(float(v.real()), float(v.imag()));
    }
    // Distinct links of the wave, for the per-link field pass.
    auto [wlIt, wlNew] =
        m_ltRayLinkIdx.try_emplace(slotIt->second.lspReadIdx, uint32_t(m_ltRayLinks.size() / 4));
    if (wlNew)
    {
        m_ltRayLinks.insert(
            m_ltRayLinks.end(),
            {slotIt->second.lspReadIdx, slotIt->second.cid, slotIt->second.uid, 0u});
    }
    const uint32_t metaBase = uint32_t(m_ltRayMeta.size());
    const uint32_t metaVals[16] = {slotIt->second.lspReadIdx,
                                   slotIt->second.cid,
                                   slotIt->second.uid,
                                   lrec.offElems,
                                   uPorts,
                                   sPorts,
                                   uPE,
                                   sPE,
                                   isReverse ? 1u : 0u,
                                   uMapOff,
                                   wOff,
                                   nClus,
                                   uE,
                                   sE,
                                   wlIt->second,
                                   sMapOff};
    m_ltRayMeta.insert(m_ltRayMeta.end(), metaVals, metaVals + 16);
    m_ltRayFb.push_back({chanMatrix, metaBase});

    // With per-ray Doppler the long term already carries the phase of every ray
    static const std::vector<std::complex<double>> kUnity(64, {1.0, 0.0});
    return TryDeferSpectrumChannelMatrix(
        std::vector<std::complex<double>>{},
        clusterDelays,
        RayDopplerPhaseOn()
            ? std::vector<std::complex<double>>(kUnity.begin(), kUnity.begin() + nClus)
            : doppler,
        sqrtVit,
        numRb,
        numRxPorts,
        numTxPorts,
        psd,
        ltPairKey,
        ltBeamsKey,
        ltGeneratedTime,
        nClus * rxtx);
}

bool
ThreeGppChannelModelWgpuMezzanine::HostMatrixMaterialised(Ptr<const ChannelMatrix> matrix) const
{
    if (!matrix)
    {
        return false;
    }
    const uint64_t key = GetKey(matrix->m_antennaPair.first, matrix->m_antennaPair.second);
    // Links the grid does not carry are generated on the host and always hold
    // their values; grid links hold them once a refresh copied them.
    if (!m_deviceLinkKeys.contains(key))
    {
        return true;
    }
    const auto it = m_matValuesFilled.find(key);
    return it != m_matValuesFilled.end() && it->second == matrix->m_generatedTime;
}

std::string
ThreeGppChannelModelWgpuMezzanine::RayDeclineReason(Ptr<const ChannelMatrix> matrix,
                                                    Ptr<const PhasedArrayModel> sAnt,
                                                    Ptr<const PhasedArrayModel> uAnt) const
{
    std::ostringstream o;
    if (!m_ltRayOn)
    {
        o << "ray off; ";
    }
    if (!DataPlane())
    {
        o << "no plane; ";
    }
    if (!ThreeGppSpectrumPropagationLossModel::InChannelDeliveryContext())
    {
        o << "not in delivery context; ";
    }
    if (matrix && matrix->m_generatedTime != m_rayGridGen)
    {
        o << "matrix gen " << matrix->m_generatedTime.GetSeconds() << " != grid gen "
          << m_rayGridGen.GetSeconds() << "; ";
    }
    if (matrix && !m_rayLinkSlot.count(GetKey(matrix->m_nodeIds.first, matrix->m_nodeIds.second)))
    {
        o << "no grid slot; ";
    }
    if (matrix && !m_deviceLinkKeys.contains(
                      GetKey(matrix->m_antennaPair.first, matrix->m_antennaPair.second)))
    {
        o << "not a device link; ";
    }
    if (sAnt && uAnt && matrix)
    {
        const uint32_t rxtx = sAnt->GetNumPorts() * uAnt->GetNumPorts();
        if (uint64_t(matrix->m_channel.GetNumPages()) * rxtx > LtRing().wideElems)
        {
            o << "long term too wide for the ring; ";
        }
        if (sAnt->GetBeamformingVectorRef().GetSize() < sAnt->GetNumElemsPerPort() ||
            uAnt->GetBeamformingVectorRef().GetSize() < uAnt->GetNumElemsPerPort())
        {
            o << "beam shorter than a port; ";
        }
    }
    if (m_batchRbFreqs.empty())
    {
        o << "no RB frequencies captured; ";
    }
    const std::string r = o.str();
    return r.empty() ? "no decline" : r;
}

bool
ThreeGppChannelModelWgpuMezzanine::RayDopplerOn()
{
    // MEZ_RAY_DOPPLER=1: the ray long terms carry the per-ray Doppler phase of
    // TR 38.901 7.6.6, so every evaluation regenerates them at its own time.
    // MEZ_RAY_DOPPLER=2 regenerates them the same way without the phase (a
    // plumbing check: it must reproduce the cached long terms).
    static const bool on = []() {
        const char* e = std::getenv("MEZ_RAY_DOPPLER");
        return e && (e[0] == '1' || e[0] == '2');
    }();
    return on;
}

bool
ThreeGppChannelModelWgpuMezzanine::RayDopplerPhaseOn()
{
    static const bool on = []() {
        const char* e = std::getenv("MEZ_RAY_DOPPLER");
        return e && e[0] == '1';
    }();
    return on;
}

bool
ThreeGppChannelModelWgpuMezzanine::DeferLtProbe(uint64_t ltPairKey,
                                                uint64_t ltBeamsKey,
                                                Time ltGeneratedTime) const
{
    if (RayDopplerOn())
    {
        return false; // a resident long term is stale at any later time
    }
    static const bool s_ltResident = []() {
        const char* e = std::getenv("MEZ_LT_RESIDENT");
        return e && e[0] == '1';
    }();
    if (!s_ltResident || ltPairKey == 0 || !DataPlane())
    {
        return false;
    }
    const uint64_t key = (ltPairKey * 1099511628211ull) ^ ltBeamsKey;
    auto it = m_gpuLtDir.find(key);
    return it != m_gpuLtDir.end() && it->second.gen == ltGeneratedTime;
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::TryDeferSpectrumChannelMatrix(
    const std::vector<std::complex<double>>& longTermT,
    const std::vector<double>& clusterDelays,
    const std::vector<std::complex<double>>& doppler,
    const std::vector<double>& sqrtVit,
    uint32_t numRb,
    uint8_t numRxPorts,
    uint8_t numTxPorts,
    Ptr<SpectrumValue> psd,
    uint64_t ltPairKey,
    uint64_t ltBeamsKey,
    Time ltGeneratedTime,
    uint32_t ltLenOverride) const
{
    const size_t ltElems = longTermT.empty() ? size_t(ltLenOverride) : longTermT.size();
    static const bool s_deferH = []() {
        const char* e = std::getenv("MEZ_DEFER_H");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    if (!s_deferH || !psd)
    {
        return nullptr;
    }
    // Only a link the device models can have its deferral filled in later.
    // gNB-gNB and UE-UE pairs are kept off the device on purpose, so deferring
    // one leaves the reduction returning the input power untouched and the
    // signal arrives with no channel applied. Bit 63 marks the port-collapsed
    // class, which salts the key, so it is cleared before the lookup.
    if (!m_deviceLinkKeys.empty() && !m_deviceLinkKeys.contains(ltPairKey & ~(1ull << 63)))
    {
        return nullptr; // synchronous CPU path, which does fill the PSD
    }
    // The initial-attachment sweep runs at t=0 and reads the PSD SYNCHRONOUSLY
    // in the same call chain (ComputeRxPsd right after DoCalc) -- deferral
    // would hand it the input values. Traffic-path consumers are all
    // event-separated, and a delivery at t=0 of a link the host holds no
    // matrix for (ray-served, port-rich) has nowhere else to go, so only the
    // synchronous callers are refused at the first instant.
    if (Simulator::Now().IsZero() &&
        !ThreeGppSpectrumPropagationLossModel::InChannelDeliveryContext())
    {
        return nullptr;
    }
    // The kernel builds the delay phasors from the shared RB frequencies; in
    // bypass mode nothing else captures them, so do it here (idempotent).
    // The table follows the layout of the current wave. A terminal whose PHY
    // is not configured yet receives on a default narrow model at t=0; if that
    // delivery captured the table for good, every full-band delivery after it
    // would be refused, and a narrower PSD served from a wider table would get
    // the wrong delay phases.
    auto self = const_cast<ThreeGppChannelModelWgpuMezzanine*>(this);
    if (!m_batchRbFreqs.empty() && !RbLayoutMatches(psd))
    {
        if (!m_deferredSpecQueue.empty())
        {
            return nullptr; // the pending wave is built on the captured layout
        }
        self->m_batchRbFreqs.clear();
        self->m_batchRbFreqsD.clear();
    }
    self->CaptureRbFreqs(psd);
    if (m_batchRbFreqs.size() != numRb)
    {
        return nullptr; // cannot serve without RB freqs -> synchronous path
    }

    // Acquire the target matrix from the recycle pool: probe a bounded window
    // from the ring cursor for an entry only the pool still references, with
    // matching dims. The GPU flush overwrites every element, so no zero-init;
    // the CPU fallback zeroes explicitly before accumulating.
    Ptr<Complex3DVector> h;
    bool hPooled = false;
    // Gated OFF by default: measured 213 s vs 190 s -- consumers hold the
    // matrices across slots, so the bounded ring probe found ~no recyclable
    // entries and paid pure scan overhead (read [MEZ_DH_POOL] counters before
    // retrying; a proper fix needs release-hooked freelisting or shorter
    // consumer holds).
    // Cohort-sweep pool (MEZ_DH_POOL=2) -- FALSIFIED, keep OFF. The sweep
    // finds plenty of recyclable targets (76% hit rate), but reuse WITHOUT
    // zero-fill changed simulation output (something does read unconsumed
    // H targets) and the wall regressed 427 -> 533 s regardless. Retained
    // only as the measured record; see WORK-TRACKER 2026-09-02 before any
    // re-enable attempt.
    // MEZ_DH_POOL=3 (2026-09-19): the cohort pool with its two defects fixed.
    // (a) ZERO-FILL on recycle: a fresh Create<> is zero-initialised and
    // pending targets ARE read before the flush overwrites them, so a
    // recycled matrix must not carry its previous life's contents (this is
    // what "changed simulation output" under =2). (b) ADAPTIVE sweep: retire
    // only about as many oldest targets per flush as were issued since the
    // last sweep (the steady-state release rate) instead of scanning 4096,
    // so the bookkeeping stays far below the malloc+free it replaces.
    static const int s_poolMode = []() {
        const char* e = std::getenv("MEZ_DH_POOL");
        return e ? std::atoi(e) : 0;
    }();
    const bool s_poolOn = (s_poolMode >= 2);
    if (s_poolOn)
    {
        const uint64_t dimsKey =
            uint64_t(numRxPorts) | (uint64_t(numTxPorts) << 16) | (uint64_t(numRb) << 32);
        auto fit = m_hFree.find(dimsKey);
        if (fit != m_hFree.end() && !fit->second.empty())
        {
            h = fit->second.back();
            fit->second.pop_back();
            ++m_poolHits;
            // MEZ_DH_NOZERO=1: skip the recycle zero-fill. A GPU-served target
            // is never read on the CPU before it is materialized, and the CPU
            // fallback assigns every element it computes.
            static const bool s_noZero = []() {
                const char* e = std::getenv("MEZ_DH_NOZERO");
                return e && e[0] == '1';
            }();
            if (s_poolMode >= 3 && !s_noZero)
            {
                std::fill_n(h->GetPagePtr(0), h->GetSize(), std::complex<double>(0.0, 0.0));
            }
        }
    }
    if (!h)
    {
        h = Create<Complex3DVector>(numRxPorts, numTxPorts, static_cast<uint16_t>(numRb));
        ++m_poolMisses;
    }
    if (s_poolOn)
    {
        ++m_hIssuedSinceSweep;
        if (m_hIssued.size() < kHIssuedCap)
        {
            m_hIssued.push_back(h);
            hPooled = true;
        }
        if ((m_poolMisses + m_poolHits) % 200000 == 0)
        {
            std::fprintf(stderr,
                         "[MEZ_DH_POOL2] hits=%llu misses=%llu issued=%zu\n",
                         (unsigned long long)m_poolHits,
                         (unsigned long long)m_poolMisses,
                         m_hIssued.size());
        }
    }
    // A recycled matrix may still be registered as GPU-resident under its old
    // life; that registration is now stale.
    m_residentH.Erase(PeekPointer(h));
    DeferredSpecReq req;
    static const bool s_ltResident = []() {
        const char* e = std::getenv("MEZ_LT_RESIDENT");
        return e && e[0] == '1';
    }();
    // 24 = TR 38.901 cluster count including the sub-cluster split. A request
    // that exceeds the slot MUST NOT silently take the arena branch: under
    // MEZ_LT_RESIDENT the flush interprets every ltOff as a slot offset, so a
    // mixed wave reads garbage LT (this was exactly the bug: 22-24-cluster
    // links fell into the arena branch and their offsets aliased slots 0..N).
    // 24 clusters x 64 rxtx. NOTE (measured 2026-09-02): raising this to
    // 4096 to admit the gNB-gNB class (16 clusters x 256 rxtx) REGRESSED
    // the data leg 456 -> 519 s: those evals' H matrices are never consumed
    // (a gNB in TX state runs no MIMO SINR on DL-ctrl arrivals), and
    // computing them on GPU costs more in wave H-buffer traffic than the
    // CPU contraction they replaced. The right shape for that class is a
    // psd-only defer (collapse over tx first, no H output).
    const uint32_t kLtSlotMax = LtRing().wideElems;
    if (s_ltResident && (ltElems > kLtSlotMax || ltPairKey == 0))
    {
        return nullptr; // decline: synchronous CPU eval, never a mixed wave
    }
    if (s_ltResident && ltElems > 0 && ltElems <= kLtSlotMax && ltPairKey != 0)
    {
        // M4: LT lives in the persistent GPU cache keyed by
        // (pair, beam pair, matrix generation). Hit: the request carries only
        // the slot offset. Miss: stage a one-time f32 upload for this flush.
        const uint64_t key = (ltPairKey * 1099511628211ull) ^ ltBeamsKey;
        auto it = m_gpuLtDir.find(key);
        if ((it == m_gpuLtDir.end() || it->second.gen != ltGeneratedTime) && longTermT.empty())
        {
            return nullptr; // probe raced a directory change: caller re-runs with content
        }
        if (it == m_gpuLtDir.end() || it->second.gen != ltGeneratedTime)
        {
            // Intra-wave ring-wrap guard: a wave with more NEW entries than
            // slots would reuse a slot before its first user is flushed.
            // Decline instead (this eval computes synchronously).
            if (m_ltUpOffsets.size() + 2 >= LtRing().nNarrow + LtRing().nWide && !SplitWave())
            {
                return nullptr;
            }
            const bool classB = (ltPairKey >> 63) != 0;
            uint32_t off = AllocLtSlot(key, ltGeneratedTime, uint32_t(ltElems), classB);
            if (off == UINT32_MAX && SplitWave())
            {
                off = AllocLtSlot(key, ltGeneratedTime, uint32_t(ltElems), classB);
            }
            if (off == UINT32_MAX)
            {
                return nullptr;
            }
            it = m_gpuLtDir.find(key);
            GpuLtSlot rec = it->second;
            req.ltFresh = true;
            m_ltUpOffsets.push_back(uint64_t(rec.offElems) * sizeof(std::complex<float>));
            m_ltUpLens.push_back(static_cast<uint32_t>(longTermT.size()));
            const size_t base = m_ltUpArena.size();
            m_ltUpArena.resize(base + longTermT.size());
            const auto* src = reinterpret_cast<const double*>(longTermT.data());
            auto* dst = reinterpret_cast<float*>(m_ltUpArena.data() + base);
            const size_t n2 = longTermT.size() * 2;
            for (size_t i = 0; i < n2; ++i)
            {
                dst[i] = static_cast<float>(src[i]);
            }
        }
        req.ltOff = it->second.offElems;
        req.ltLen = static_cast<uint32_t>(ltElems);
        if (!m_ltSlotWaveStamp.empty())
        {
            StampLtSlot(LtSlotIndexOf(it->second.offElems));
        }
        static const bool s_ltAudit = []() {
            const char* e = std::getenv("MEZ_PSD_AUDIT");
            return e && e[0] == '2';
        }();
        if (s_ltAudit)
        {
            req.auditLtOff = static_cast<uint32_t>(m_deferredLtArena.size());
            const size_t base = m_deferredLtArena.size();
            m_deferredLtArena.resize(base + longTermT.size());
            for (size_t i = 0; i < longTermT.size(); ++i)
            {
                m_deferredLtArena[base + i] =
                    std::complex<float>(float(longTermT[i].real()), float(longTermT[i].imag()));
            }
        }
    }
    else
    {
        // Arena path (LT shipped per wave).
        req.ltOff = static_cast<uint32_t>(m_deferredLtArena.size());
        req.ltLen = static_cast<uint32_t>(longTermT.size());
        m_deferredLtArena.resize(m_deferredLtArena.size() + longTermT.size());
        const auto* src = reinterpret_cast<const double*>(longTermT.data());
        auto* dst = reinterpret_cast<float*>(m_deferredLtArena.data() + req.ltOff);
        const size_t n2 = longTermT.size() * 2;
        for (size_t i = 0; i < n2; ++i)
        {
            dst[i] = static_cast<float>(src[i]);
        }
    }
    // Slot reuse: adopt a retired request object so its vector fills below
    // reuse existing capacity instead of allocating (assign/copy-assign keep
    // capacity; the old push_back(move) pattern allocated 3 fresh vectors
    // per request, ~1M mallocs per data leg).
    if (!m_deferredSpecSpare.empty())
    {
        DeferredSpecReq& spare = m_deferredSpecSpare.back();
        std::swap(req.delays, spare.delays);
        std::swap(req.dop, spare.dop);
        std::swap(req.sqrtVit, spare.sqrtVit);
        m_deferredSpecSpare.pop_back();
    }
    const size_t nClus = clusterDelays.size();
    req.delays.resize(nClus);
    req.dop.resize(nClus);
    for (size_t c = 0; c < nClus; ++c)
    {
        req.delays[c] = clusterDelays[c];
        req.dop[c] = std::complex<float>(static_cast<float>(doppler[c].real()),
                                         static_cast<float>(doppler[c].imag()));
    }
    req.sqrtVit.assign(sqrtVit.begin(), sqrtVit.end());
    req.numRb = numRb;
    req.numRxPorts = numRxPorts;
    req.numTxPorts = numTxPorts;
    req.h = h;
    req.pooled = hPooled;
    req.psd = psd;
    {
        static const bool s_dbg = []() {
            const char* e = std::getenv("MEZ_PSD_DBLDBG");
            return e && e[0] == '1';
        }();
        if (s_dbg && psd)
        {
            static uint64_t s_dbl = 0;
            static uint64_t s_tot = 0;
            ++s_tot;
            for (const auto& q : m_deferredSpecQueue)
            {
                if (PeekPointer(q.psd) == PeekPointer(psd))
                {
                    if (((++s_dbl) % 500) == 1)
                    {
                        std::fprintf(stderr,
                                     "[PSD_DBL] same-psd re-defer #%llu/%llu psd=%p t=%.6f\n",
                                     (unsigned long long)s_dbl,
                                     (unsigned long long)s_tot,
                                     (void*)PeekPointer(psd),
                                     ns3::Simulator::Now().GetSeconds());
                    }
                    break;
                }
            }
        }
    }
    m_deferredSpecQueue.push_back(std::move(req));
    m_deferredPending.Insert(PeekPointer(h));
    if (!m_deferredFlushScheduled)
    {
        // Same-timestamp FIFO event: runs after every already-queued event of
        // this instant (the StartRx fan-out that enqueues) and before any event
        // at a later time (the value-sensitive consumers). Enqueues arriving
        // after this flush ran re-arm a new same-timestamp flush.
        m_deferredFlushScheduled = true;
        Simulator::ScheduleNow(&ThreeGppChannelModelWgpuMezzanine::FlushDeferredSpec, this);
    }
    if (m_deferredSpecQueue.size() >= m_subWaveRequests && HResidentEnabled() && s_ltResident)
    {
        // Start what the instant queued so far; the flush reads it back.
        ++m_subWavesStarted;
        SubmitDeferredWave();
    }
    return h;
}

bool
ThreeGppChannelModelWgpuMezzanine::IsDeferredSpecPending(const void* mat) const
{
    return !m_deferredPending.Empty() && m_deferredPending.Contains(mat);
}

void
ThreeGppChannelModelWgpuMezzanine::SaveEvictedTargets(const std::vector<uint64_t>& victims) const
{
    std::vector<Ptr<const Complex3DVector>> live;
    for (uint64_t v : victims)
    {
        auto it = m_waveTargets.find(v);
        if (it == m_waveTargets.end())
        {
            continue;
        }
        for (const auto& t : it->second)
        {
            // Still this wave's, not yet read, and held by someone other than
            // this list and the target pool: a receiver will read it.
            const ResidentH* r = m_residentH.Find(PeekPointer(t.h));
            if (r != nullptr && r->waveId == v &&
                t.h->GetReferenceCount() > 1u + (t.pooled ? 1u : 0u))
            {
                live.emplace_back(t.h);
            }
        }
    }
    if (!live.empty())
    {
        m_evictionReadbacks += live.size();
        MaterializeResidentHBatch(live);
    }
    for (uint64_t v : victims)
    {
        m_waveTargets.erase(v);
    }
}

void
ThreeGppChannelModelWgpuMezzanine::ReleaseIdleWaves() const
{
    SlsChanDataPlane* gpu = DataPlane();
    if (!gpu || m_waveTargets.empty())
    {
        m_waveTargetsAdded = 0;
        return;
    }
    // Twice the targets registered since the last sweep, so the lists shrink
    // faster than they grow without a flush rechecking every held target; the
    // floor lets a quiet period finish the work.
    constexpr size_t kMinChecks = 1024;
    size_t budget = std::max(2 * m_waveTargetsAdded, kMinChecks);
    m_waveTargetsAdded = 0;
    auto it = m_waveTargets.find(m_releaseCursor);
    for (size_t visited = 0, n = m_waveTargets.size(); visited < n && budget > 0; ++visited)
    {
        if (it == m_waveTargets.end())
        {
            it = m_waveTargets.begin();
        }
        const uint64_t id = it->first;
        auto& list = it->second;
        bool drop = !gpu->isWaveAlive(id); // evicted by the pool ceiling
        // One pass over the list at most: idle targets leave it, held ones go
        // to the back, so the next sweep resumes with the unchecked ones.
        for (size_t k = list.size(); !drop && k > 0 && budget > 0; --k, --budget)
        {
            WaveTarget t = std::move(list.front());
            list.pop_front();
            // Held by someone other than this list and the target pool, and
            // not yet read back or reissued to another wave.
            const bool held = t.h->GetReferenceCount() > 1u + (t.pooled ? 1u : 0u);
            const ResidentH* r = m_residentH.Find(PeekPointer(t.h));
            const bool here = r != nullptr && r->waveId == id;
            if (held && here)
            {
                list.push_back(std::move(t));
            }
            else if (here)
            {
                m_residentH.Erase(PeekPointer(t.h));
            }
        }
        if (!drop && list.empty())
        {
            gpu->releaseWave(id);
            ++m_idleWaveReleases;
            drop = true;
        }
        it = drop ? m_waveTargets.erase(it) : std::next(it);
    }
    m_releaseCursor = (it == m_waveTargets.end()) ? 0 : it->first;
}

bool
ThreeGppChannelModelWgpuMezzanine::MaterializeResidentHBatch(
    const std::vector<Ptr<const Complex3DVector>>& mats) const
{
    SlsChanDataPlane* gpu = DataPlane();
    if (!gpu)
    {
        return true; // nothing resident without a device
    }
    std::vector<SlsChanWgpu::SlabReadSpec> slabs;
    std::vector<const void*> keys;
    std::vector<Ptr<const Complex3DVector>> targets;
    std::vector<std::pair<uint32_t, uint32_t>> dims; // (numRb, rxtx) per target
    // The batch may reference the same channel matrix from several signals
    // (PDSCH chunks/streams share one H); materialize each matrix once. The
    // first data-plane batch of a run crashed here before the dedupe: the
    // second occurrence re-found an entry the first had already erased.
    std::unordered_set<const void*> seen;
    for (const auto& m : mats)
    {
        if (!m)
        {
            continue;
        }
        if (!seen.insert(PeekPointer(m)).second)
        {
            continue; // duplicate within this batch
        }
        const ResidentH* it = m_residentH.Find(PeekPointer(m));
        if (it == nullptr)
        {
            continue; // already materialized or CPU-filled
        }
        const ResidentH& r = *it;
        if (!gpu->isWaveAlive(r.waveId))
        {
            // Evicted unsaved: the device copy is gone. It must not fail the
            // read of the rest of the batch, whose receivers would then use
            // whatever their targets held before.
            ++m_deadResidentH;
            m_residentH.Erase(PeekPointer(m));
            continue;
        }
        slabs.push_back(
            {r.waveId, r.byteOffset, uint64_t(r.numRb) * r.rxtx * sizeof(std::complex<float>)});
        keys.push_back(PeekPointer(m));
        targets.push_back(m);
        dims.emplace_back(r.numRb, r.rxtx);
    }
    if (slabs.empty())
    {
        return true;
    }
    bool sizeOk = true;
    auto convert = [&](const std::complex<float>* flat, uint64_t count) {
        uint64_t off = 0;
        for (size_t k = 0; k < targets.size(); ++k)
        {
            const uint32_t numRb = dims[k].first;
            const uint32_t rxtx = dims[k].second;
            if (off + uint64_t(numRb) * rxtx > count)
            {
                sizeOk = false;
                return;
            }
            auto* mat = const_cast<Complex3DVector*>(PeekPointer(targets[k]));
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                auto* outRow = reinterpret_cast<double*>(mat->GetPagePtr(rb));
                const std::complex<float>* row = flat + off + size_t(rb) * rxtx;
                for (uint32_t i = 0; i < rxtx; ++i)
                {
                    outRow[i * 2] = row[i].real();
                    outRow[i * 2 + 1] = row[i].imag();
                }
            }
            off += uint64_t(numRb) * rxtx;
        }
    };
    if (!gpu->readWaveSlabs(slabs, convert) || !sizeOk)
    {
        static uint64_t s_lost = 0;
        if (((++s_lost) % 100) == 1)
        {
            std::fprintf(stderr,
                         "[MEZ_M5] LOST %llu materializations (wave evicted before "
                         "consumption -- raise MEZ_DH_POOL_MB)\n",
                         (unsigned long long)s_lost);
        }
        return false;
    }
    for (const void* k : keys)
    {
        m_residentH.Erase(k);
    }
    return true;
}

void
ThreeGppChannelModelWgpuMezzanine::FinishDeferredChunk(std::vector<DeferredSpecReq>& work,
                                                       const std::vector<size_t>& idxs,
                                                       const std::vector<uint32_t>& hOffs,
                                                       uint32_t numRb,
                                                       uint64_t waveId,
                                                       const std::vector<std::complex<float>>& hOut,
                                                       const std::vector<float>& psdRows,
                                                       bool registerResident,
                                                       std::vector<size_t>& served) const
{
    static const bool s_ltResident = []() {
        const char* e = std::getenv("MEZ_LT_RESIDENT");
        return e && e[0] == '1';
    }();
    static const bool s_kernelPsd = []() {
        const char* e = std::getenv("MEZ_PSD_KERNEL");
        return e && e[0] == '1';
    }();
    const bool hResident = HResidentEnabled();
    SlsChanDataPlane* gpu = DataPlane();
    for (size_t k = 0; k < idxs.size(); ++k)
    {
        auto& req = work[idxs[k]];
        if (s_kernelPsd)
        {
            static uint64_t s_psdWb = 0;
            if (((++s_psdWb) % 20000) == 1)
            {
                std::fprintf(stderr,
                             "[MEZ_PSD] wb#%llu psd=%p rows=%zu need=%zu v0=%g\n",
                             (unsigned long long)s_psdWb,
                             (void*)PeekPointer(req.psd),
                             psdRows.size(),
                             (k + 1) * size_t(numRb),
                             psdRows.empty() ? -1.0 : double(psdRows[k * size_t(numRb)]));
            }
        }
        static const int s_psdAudit = []() {
            const char* e = std::getenv("MEZ_PSD_AUDIT");
            return e ? std::atoi(e) : 0;
        }();
        if (s_psdAudit == 2 && req.psd && psdRows.size() >= (k + 1) * size_t(numRb))
        {
            // Mode 2: req.psd currently holds the CPU psdOut (the
            // hooked skip is disabled by the audit); compare the
            // kernel row against it BEFORE the overwrite below.
            const float* kout = psdRows.data() + k * size_t(numRb);
            double worst = 0.0;
            uint32_t worstRb = 0;
            double worstRef = 0.0;
            double worstK = 0.0;
            // Signed bias of the kernel PSD against the CPU one: per-RB mean of
            // 10*log10(k/ref), and the per-band ratio sum(k)/sum(ref); plus a
            // log-binned histogram of the per-RB relative error for quantiles.
            static double s_sumDb = 0.0;
            static double s_sumBandDb = 0.0;
            static uint64_t s_nRb = 0;
            static uint64_t s_nBand = 0;
            static uint64_t s_hist[64] = {};
            double sumK = 0.0;
            double sumRef = 0.0;
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                const double ref = (*req.psd)[rb];
                const double kv = double(kout[rb]);
                if (ref <= 0.0)
                {
                    continue;
                }
                const double rerr = std::abs(kv - ref) / ref;
                if (kv > 0.0)
                {
                    s_sumDb += 10.0 * std::log10(kv / ref);
                    ++s_nRb;
                }
                sumK += kv;
                sumRef += ref;
                const int bin =
                    rerr <= 0.0 ? 0
                                : std::clamp(int(std::floor(4.0 * std::log10(rerr))) + 64, 0, 63);
                ++s_hist[bin];
                if (rerr > worst)
                {
                    worst = rerr;
                    worstRb = rb;
                    worstRef = ref;
                    worstK = kv;
                }
            }
            static uint64_t s_n2 = 0;
            static uint64_t s_b2 = 0;
            static double s_worstEver = 0.0;
            s_worstEver = std::max(s_worstEver, worst);
            if (worst > 0.05)
            {
                ++s_b2;
                if (s_b2 <= 6 && req.auditLtOff != UINT32_MAX)
                {
                    std::vector<std::complex<float>> slotBuf;
                    if (gpu->readLtSlots({uint64_t(req.ltOff) * sizeof(std::complex<float>)},
                                         {req.ltLen},
                                         slotBuf) &&
                        slotBuf.size() >= req.ltLen)
                    {
                        const auto* truth = m_deferredLtArena.data() + req.auditLtOff;
                        const size_t nRxA = req.numRxPorts;
                        const size_t nTxA = req.numTxPorts;
                        const size_t rt = nRxA * nTxA;
                        const size_t nC = rt ? req.ltLen / rt : 0;
                        double dEq = 0.0;
                        double dTr = 0.0;
                        double nrm = 0.0;
                        bool allZero = true;
                        for (size_t c = 0; c < nC; ++c)
                        {
                            for (size_t rx = 0; rx < nRxA; ++rx)
                            {
                                for (size_t tx = 0; tx < nTxA; ++tx)
                                {
                                    const auto g = slotBuf[c * rt + rx + nRxA * tx];
                                    const auto t = truth[c * rt + rx + nRxA * tx];
                                    const auto tt = truth[c * rt + tx + nTxA * rx];
                                    dEq += std::norm(g - t);
                                    dTr += std::norm(g - tt);
                                    nrm += std::norm(t);
                                    if (g != std::complex<float>(0.0f, 0.0f))
                                    {
                                        allZero = false;
                                    }
                                }
                            }
                        }
                        std::fprintf(stderr,
                                     "[LT_DUMP] bad#%llu fresh=%d eq=%.3g tr=%.3g "
                                     "zero=%d nrm=%.3g off=%u len=%u\n",
                                     (unsigned long long)s_b2,
                                     int(req.ltFresh),
                                     nrm > 0 ? dEq / nrm : -1.0,
                                     nrm > 0 ? dTr / nrm : -1.0,
                                     int(allZero),
                                     nrm,
                                     req.ltOff,
                                     req.ltLen);
                    }
                }
                if (s_b2 <= 20)
                {
                    std::fprintf(stderr,
                                 "[PSD_AUDIT2] BAD relerr=%.3g rb=%u ref=%.6g k=%.6g "
                                 "nRx=%u nTx=%u nClus=%zu\n",
                                 worst,
                                 worstRb,
                                 worstRef,
                                 worstK,
                                 unsigned(req.numRxPorts),
                                 unsigned(req.numTxPorts),
                                 req.delays.size());
                }
            }
            if (sumK > 0.0 && sumRef > 0.0)
            {
                s_sumBandDb += 10.0 * std::log10(sumK / sumRef);
                ++s_nBand;
            }
            if (((++s_n2) % 2000) == 1)
            {
                uint64_t tot = 0;
                for (uint64_t h : s_hist)
                {
                    tot += h;
                }
                // Upper edge of the bin holding each quantile: bin b covers
                // [10^((b-64)/4), 10^((b-63)/4)).
                auto quant = [&](double q) {
                    uint64_t acc = 0;
                    for (int b = 0; b < 64; ++b)
                    {
                        acc += s_hist[b];
                        if (acc >= q * tot)
                        {
                            return std::pow(10.0, (b - 63) / 4.0);
                        }
                    }
                    return 1.0;
                };
                std::fprintf(stderr,
                             "[PSD_AUDIT2] n=%llu bad(>5%%)=%llu rbs=%llu meanDb=%.3e "
                             "bandMeanDb=%.3e relerr_p50<%.2g p99<%.2g p999<%.2g max=%.3g\n",
                             (unsigned long long)s_n2,
                             (unsigned long long)s_b2,
                             (unsigned long long)s_nRb,
                             s_nRb ? s_sumDb / s_nRb : 0.0,
                             s_nBand ? s_sumBandDb / s_nBand : 0.0,
                             tot ? quant(0.5) : 0.0,
                             tot ? quant(0.99) : 0.0,
                             tot ? quant(0.999) : 0.0,
                             s_worstEver);
            }
        }
        if (s_psdAudit == 1 && !s_ltResident && req.psd &&
            psdRows.size() >= (k + 1) * size_t(numRb))
        {
            // f64 reference from the same f32 inputs the kernel saw.
            const size_t nClus = req.delays.size();
            const size_t nRx = req.numRxPorts;
            const size_t nTx = req.numTxPorts;
            const size_t rt = nRx * nTx;
            const std::complex<float>* lt = m_deferredLtArena.data() + req.ltOff;
            const float* kout = psdRows.data() + k * size_t(numRb);
            double worst = 0.0;
            uint32_t worstRb = 0;
            double worstRef = 0.0;
            double worstK = 0.0;
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                const double sv = req.sqrtVit[rb];
                double acc = 0.0;
                for (size_t rx = 0; rx < nRx; ++rx)
                {
                    std::complex<double> hsum{0.0, 0.0};
                    for (size_t c = 0; c < nClus; ++c)
                    {
                        const double ph = -2.0 * M_PI * m_batchRbFreqsD[rb] * double(req.delays[c]);
                        const std::complex<double> ds{std::cos(ph), std::sin(ph)};
                        const std::complex<double> dp{double(req.dop[c].real()),
                                                      double(req.dop[c].imag())};
                        std::complex<double> u{0.0, 0.0};
                        for (size_t tx = 0; tx < nTx; ++tx)
                        {
                            const auto& l = lt[c * rt + (rx + nRx * tx)];
                            u += std::complex<double>(l.real(), l.imag());
                        }
                        hsum += u * ds * dp;
                    }
                    acc += std::norm(hsum);
                }
                const double ref = acc * sv * sv / std::max<size_t>(nTx, 1);
                const double kv = double(kout[rb]);
                const double denom = std::max(ref, 1e-300);
                const double rerr = std::abs(kv - ref) / denom;
                if (rerr > worst && ref > 0.0)
                {
                    worst = rerr;
                    worstRb = rb;
                    worstRef = ref;
                    worstK = kv;
                }
            }
            static uint64_t s_nAudit = 0;
            static uint64_t s_nBad = 0;
            if (worst > 0.05)
            {
                ++s_nBad;
                if (s_nBad <= 20)
                {
                    std::fprintf(stderr,
                                 "[PSD_AUDIT] BAD relerr=%.3g rb=%u ref=%.6g k=%.6g "
                                 "nRx=%zu nTx=%zu nClus=%zu numRb=%u\n",
                                 worst,
                                 worstRb,
                                 worstRef,
                                 worstK,
                                 nRx,
                                 nTx,
                                 nClus,
                                 numRb);
                }
            }
            if (((++s_nAudit) % 20000) == 1 || (s_nAudit == 200000))
            {
                std::fprintf(stderr,
                             "[PSD_AUDIT] n=%llu bad(>5%%)=%llu\n",
                             (unsigned long long)s_nAudit,
                             (unsigned long long)s_nBad);
            }
        }
        if (s_kernelPsd && req.psd && psdRows.size() >= (k + 1) * size_t(numRb))
        {
            // Channel-hook mode: the kernel produced the no-precoding
            // PSD; deliveries run in a LATER event, so writing here is
            // race-free by construction.
            const float* row = psdRows.data() + k * size_t(numRb);
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                (*req.psd)[rb] = static_cast<double>(row[rb]);
            }
        }
        const uint32_t rq = uint32_t(req.numRxPorts) * req.numTxPorts;
        if (!hResident)
        {
            const std::complex<float>* src = hOut.data() + hOffs[k];
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                auto* outRow = reinterpret_cast<double*>(req.h->GetPagePtr(rb));
                const std::complex<float>* row = src + size_t(rb) * rq;
                for (uint32_t i = 0; i < rq; ++i)
                {
                    outRow[i * 2] = row[i].real();
                    outRow[i * 2 + 1] = row[i].imag();
                }
            }
        }
        m_deferredPending.Erase(PeekPointer(req.h));
        // Record GPU residency so the covariance batch can consume this
        // matrix without re-uploading it.
        if (registerResident)
        {
            m_residentH.Assign(
                PeekPointer(req.h),
                ResidentH{waveId, uint64_t(hOffs[k]) * sizeof(std::complex<float>), numRb, rq});
            m_waveTargets[waveId].push_back({req.h, req.pooled});
            ++m_waveTargetsAdded;
        }
        req.h = nullptr; // mark served for the CPU loop below
        served.push_back(idxs[k]);
    }
}

void
ThreeGppChannelModelWgpuMezzanine::FlushDeferredSpec() const
{
    m_deferredFlushScheduled = false;
    SubmitDeferredWave();
    CompleteDeferredWaves();
}

void
ThreeGppChannelModelWgpuMezzanine::SubmitDeferredWave() const
{
    if (HResidentEnabled())
    {
        ReleaseIdleWaves();
    }
    {
        // Cohort sweep for the H-target pool: retire released targets from
        // the oldest end of the issue queue into per-dims freelists. Bounded
        // work per flush; unreleased targets rotate to the back for a later
        // sweep.
        static const int s_poolMode2 = []() {
            const char* e = std::getenv("MEZ_DH_POOL");
            return e ? std::atoi(e) : 0;
        }();
        if (s_poolMode2 >= 2)
        {
            // =3: adaptive -- sweep about the number issued since the last
            // sweep, i.e. the release rate, so a large topology's queue does
            // not fill and leave targets untracked; =2: the historical 4096.
            const size_t want =
                (s_poolMode2 >= 3) ? std::max<size_t>(m_hIssuedSinceSweep, 64) : 4096;
            m_hIssuedSinceSweep = 0;
            const size_t sweep = std::min<size_t>(m_hIssued.size(), want);
            for (size_t i = 0; i < sweep; ++i)
            {
                Ptr<Complex3DVector> cand = m_hIssued.front();
                m_hIssued.pop_front();
                if (cand->GetReferenceCount() == 1) // only our local Ptr holds it
                {
                    const uint64_t dimsKey = uint64_t(cand->GetNumRows()) |
                                             (uint64_t(cand->GetNumCols()) << 16) |
                                             (uint64_t(cand->GetNumPages()) << 32);
                    auto& fl = m_hFree[dimsKey];
                    if (fl.size() < kHIssuedCap)
                    {
                        fl.push_back(cand);
                    }
                }
                else
                {
                    m_hIssued.push_back(cand);
                }
            }
        }
    }
    // v1: CPU execution of the queued wave -- bit-identical math to the
    // synchronous PRX path (contraction, sqrtVit scale, no-precoding PSD
    // reduction), just moved to one place per timestamp. This validates the
    // deferral plumbing exactly; v2 swaps this loop for one batched GPU
    // dispatch (the whole point: one dispatch per timestamp, per-eval-time
    // Doppler already baked into delayT by the caller).
    SLS_PHASE_SCOPE("Mez::FlushDeferredSpec");
    std::vector<DeferredSpecReq> work;
    work.swap(m_deferredSpecQueue);
    std::vector<PendingDeferredChunk> pendingChunks;

    // v2: one GPU dispatch per (numRb, rxtx) group -- in practice one group per
    // timestamp. Requests the GPU cannot serve fall through to the CPU loop.
    if (SlsChanDataPlane* gpu = DataPlane())
    {
        static const bool s_ltResident = []() {
            const char* e = std::getenv("MEZ_LT_RESIDENT");
            return e && e[0] == '1';
        }();
        if (s_ltResident && !m_ltUpOffsets.empty())
        {
            // M4: publish this wave's NEW long-term entries into the GPU LT
            // cache before the contraction dispatches consume them.
            gpu->uploadLtSlotsFlat(m_ltUpOffsets, m_ltUpLens, m_ltUpArena);
            m_ltUpOffsets.clear();
            m_ltUpLens.clear();
            m_ltUpArena.clear();
        }
        // GPU-LT-on-miss: one lt_gen dispatch materializes every staged LT
        // slot from the resident element channels, queue-ordered before the
        // spectrum contracts below. On dispatch failure, compute the same
        // f32 contraction on the CPU and upload the slots (and drop the
        // channel-directory entries staged this wave, whose ring content
        // never made it to the GPU).
        // Ray long terms: one lt_ray dispatch per wave writes every staged slot
        // from the grid's resident ray parameters. If the dispatch cannot run,
        // contract the host matrices instead and upload the slots.
        if (s_ltResident && !m_ltRayMeta.empty())
        {
            const uint32_t nRay = uint32_t(m_ltRayMeta.size() / 16);
            const uint32_t nWaveLinks = uint32_t(m_ltRayLinks.size() / 4);
            // The field table is bound whole, so a wave with more distinct
            // links than one binding holds is dispatched in link ranges.
            const uint32_t linkCap = std::max<uint32_t>(gpu->ltRayMaxLinks(), 1u);
            bool rayOk = true;
            for (uint32_t lo = 0; lo < nWaveLinks && rayOk; lo += linkCap)
            {
                const uint32_t hi = std::min(nWaveLinks, lo + linkCap);
                std::vector<uint32_t> metaMaps;
                metaMaps.reserve(m_ltRayMeta.size() + m_ltRayMaps.size());
                uint32_t nSub = 0;
                uint32_t maxPages = 0;
                uint32_t maxPp = 0;
                for (uint32_t r = 0; r < nRay; ++r)
                {
                    const uint32_t* m = m_ltRayMeta.data() + r * 16;
                    if (m[14] < lo || m[14] >= hi)
                    {
                        continue;
                    }
                    metaMaps.insert(metaMaps.end(), m, m + 16);
                    metaMaps[metaMaps.size() - 2] = m[14] - lo;
                    maxPages = std::max(maxPages, m[11]);
                    maxPp = std::max(maxPp, m[5]); // threads per (request, page): transmit ports
                    ++nSub;
                }
                if (nSub == 0)
                {
                    continue;
                }
                metaMaps.insert(metaMaps.end(), m_ltRayMaps.begin(), m_ltRayMaps.end());
                const std::vector<uint32_t> links(m_ltRayLinks.begin() + size_t(lo) * 4,
                                                  m_ltRayLinks.begin() + size_t(hi) * 4);
                rayOk = gpu->ltRayDispatch(metaMaps,
                                           m_ltRayW,
                                           links,
                                           nSub,
                                           maxPages,
                                           maxPp,
                                           m_rayNRays,
                                           RayDopplerPhaseOn(),
                                           float(Simulator::Now().GetSeconds()));
            }
            if (!rayOk)
            {
                static uint64_t s_rayFb = 0;
                if (((++s_rayFb) % 1000) == 1)
                {
                    std::fprintf(stderr,
                                 "[LTRAY] dispatch declined (#%llu): host contraction\n",
                                 (unsigned long long)s_rayFb);
                }
                std::vector<uint64_t> fbOffs;
                std::vector<uint32_t> fbLens;
                std::vector<std::complex<float>> fbArena;
                {
                    std::vector<uint64_t> keys;
                    for (uint32_t r = 0; r < nRay; ++r)
                    {
                        const auto& ch = m_ltRayFb[r].chan;
                        keys.push_back(GetKey(ch->m_antennaPair.first, ch->m_antennaPair.second));
                    }
                    MaterializeHostMatrices(keys);
                }
                for (uint32_t r = 0; r < nRay; ++r)
                {
                    const uint32_t* m = m_ltRayMeta.data() + r * 16;
                    const auto& fbChan = m_ltRayFb[r].chan;
                    NS_ABORT_MSG_IF(!HostMatrixMaterialised(fbChan),
                                    "ray long-term dispatch failed on a link whose element "
                                    "matrix was never materialised on the host");
                    const auto& H = fbChan->m_channel;
                    const uint32_t uPorts = m[4];
                    const uint32_t sPorts = m[5];
                    const uint32_t uPE = m[6];
                    const uint32_t sPE = m[7];
                    const bool rev = m[8] != 0;
                    const uint32_t nClus = m[11];
                    const uint32_t uE = m[12];
                    const uint32_t* uMap = m_ltRayMaps.data() + m[9];
                    const uint32_t* sMap = m_ltRayMaps.data() + m[15];
                    const std::complex<float>* cu = m_ltRayW.data() + m[10];
                    const std::complex<float>* sw = cu + uPE;
                    fbOffs.push_back(uint64_t(m[3]) * sizeof(std::complex<float>));
                    fbLens.push_back(nClus * uPorts * sPorts);
                    const size_t base = fbArena.size();
                    fbArena.resize(base + size_t(nClus) * uPorts * sPorts);
                    for (uint32_t c = 0; c < nClus; ++c)
                    {
                        const auto* page = H.GetPagePtr(c);
                        for (uint32_t up = 0; up < uPorts; ++up)
                        {
                            for (uint32_t sp = 0; sp < sPorts; ++sp)
                            {
                                std::complex<float> acc{0.0f, 0.0f};
                                for (uint32_t k = 0; k < uPE; ++k)
                                {
                                    std::complex<float> hs{0.0f, 0.0f};
                                    for (uint32_t j = 0; j < sPE; ++j)
                                    {
                                        const auto& h =
                                            page[uMap[up * uPE + k] + uE * sMap[sp * sPE + j]];
                                        hs +=
                                            std::complex<float>(float(h.real()), float(h.imag())) *
                                            sw[j];
                                    }
                                    acc += cu[k] * hs;
                                }
                                const uint32_t outIdx = rev ? sp + sPorts * up : up + uPorts * sp;
                                fbArena[base + size_t(c) * uPorts * sPorts + outIdx] = acc;
                            }
                        }
                    }
                }
                gpu->uploadLtSlotsFlat(fbOffs, fbLens, fbArena);
            }
            m_ltRayMeta.clear();
            m_ltRayMaps.clear();
            m_ltRayW.clear();
            m_ltRayFb.clear();
            m_ltRayLinks.clear();
            m_ltRayLinkIdx.clear();
            m_ltRayMapOffByAnt.clear();
        }
        if (s_ltResident && !m_ltGenMeta.empty())
        {
            const uint32_t nGen = uint32_t(m_ltGenMeta.size() / 12);
            uint32_t maxClus = 0;
            for (uint32_t r = 0; r < nGen; ++r)
            {
                maxClus = std::max(maxClus, m_ltGenMeta[r * 12 + 2]);
            }
            if (!gpu->ltGenDispatch(m_chUpOffsets,
                                    m_chUpLens,
                                    m_chUpArena,
                                    m_ltGenMeta,
                                    m_ltGenMaps,
                                    m_ltGenW,
                                    nGen,
                                    maxClus,
                                    m_chDevSrc.empty() ? nullptr : &m_chDevSrc))
            {
                constexpr uint32_t kChanSlotElemsFb = 32u * 32u * 24u;
                auto dropSlot = [&](uint64_t off) {
                    const size_t slot = off / sizeof(std::complex<float>) / kChanSlotElemsFb;
                    if (slot < m_gpuChanSlotKey.size() && m_gpuChanSlotKey[slot] != 0)
                    {
                        m_gpuChanDir.erase(m_gpuChanSlotKey[slot]);
                        m_gpuChanSlotKey[slot] = 0;
                    }
                };
                for (uint64_t off : m_chUpOffsets)
                {
                    dropSlot(off);
                }
                for (const auto& src : m_chDevSrc)
                {
                    dropSlot(src.dstOffset);
                }
                std::vector<uint64_t> fbOffs;
                std::vector<uint32_t> fbLens;
                std::vector<std::complex<float>> fbArena;
                for (uint32_t r = 0; r < nGen; ++r)
                {
                    const uint32_t* m = m_ltGenMeta.data() + r * 12;
                    const auto& H = m_ltGenFb[r].chan->m_channel;
                    const uint32_t nClus = m[2];
                    const uint32_t uE = m[3];
                    const uint32_t uPorts = m[5];
                    const uint32_t sPorts = m[6];
                    const uint32_t uPE = m[7];
                    const uint32_t sPE = m[8];
                    const bool rev = m[9] != 0;
                    const uint32_t* uMap = m_ltGenMaps.data() + m[10];
                    const uint32_t* sMap = uMap + uPorts * uPE;
                    const std::complex<float>* cu = m_ltGenW.data() + m[11];
                    const std::complex<float>* sw = cu + uPE;
                    fbOffs.push_back(uint64_t(m[1]) * sizeof(std::complex<float>));
                    fbLens.push_back(nClus * uPorts * sPorts);
                    const size_t base = fbArena.size();
                    fbArena.resize(base + size_t(nClus) * uPorts * sPorts);
                    for (uint32_t c = 0; c < nClus; ++c)
                    {
                        const auto* page = H.GetPagePtr(c);
                        for (uint32_t up = 0; up < uPorts; ++up)
                        {
                            for (uint32_t sp = 0; sp < sPorts; ++sp)
                            {
                                std::complex<float> acc{0.0f, 0.0f};
                                for (uint32_t k = 0; k < uPE; ++k)
                                {
                                    std::complex<float> hs{0.0f, 0.0f};
                                    for (uint32_t j = 0; j < sPE; ++j)
                                    {
                                        const auto& h =
                                            page[uMap[up * uPE + k] + uE * sMap[sp * sPE + j]];
                                        hs +=
                                            std::complex<float>(float(h.real()), float(h.imag())) *
                                            sw[j];
                                    }
                                    acc += cu[k] * hs;
                                }
                                const uint32_t outIdx = rev ? sp + sPorts * up : up + uPorts * sp;
                                fbArena[base + size_t(c) * uPorts * sPorts + outIdx] = acc;
                            }
                        }
                    }
                }
                gpu->uploadLtSlotsFlat(fbOffs, fbLens, fbArena);
            }
            m_chUpOffsets.clear();
            m_chUpLens.clear();
            m_chUpArena.clear();
            m_chDevSrc.clear();
            m_ltGenMeta.clear();
            m_ltGenMaps.clear();
            m_ltGenW.clear();
            m_ltGenFb.clear();
        }

        std::vector<size_t> gpuServed;
        // Group by (numRb, rxtx).
        std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> groups;
        for (size_t qi = 0; qi < work.size(); ++qi)
        {
            const auto& r = work[qi];
            const uint32_t rxtx = uint32_t(r.numRxPorts) * r.numTxPorts;
            if (rxtx == 0)
            {
                continue;
            }
            // One dispatch per RB count: the kernel reads each request's port
            // shape from its meta, so port-rich and ordinary links share a wave.
            groups[{r.numRb, 0u}].push_back(qi);
        }
        // Bind-group limit: chunk every group so the largest buffer (delayT,
        // ~c*numRb*8B per request) stays under the device cap. The first
        // unchunked attempt bound 262 MB and Dawn invalidated the whole
        // submit -- silently, since the staging readback still maps at the
        // right size. Sentinel-validate below instead of trusting sizes.
        const uint64_t bindCap = gpu->getMaxStorageBufferBindingSize();
        const uint64_t safeCap = (bindCap ? bindCap : (128ull << 20)) - (1ull << 20);
        static const bool s_dhDiag = []() {
            const char* e = std::getenv("MEZ_DEFER_DIAG");
            return e && e[0] == '1';
        }();
        static uint64_t s_waves = 0;
        static uint64_t s_reqsGpu = 0;
        static uint64_t s_reqsTot = 0;
        s_waves++;
        s_reqsTot += work.size();
        for (const auto& [dims, allIdxs] : groups)
        {
            const uint32_t numRb = dims.first;
            auto rxtxOf = [&](size_t qi) {
                return uint32_t(work[qi].numRxPorts) * work[qi].numTxPorts;
            };
            // Split allIdxs into chunks whose dtFlat stays under safeCap.
            std::vector<std::vector<size_t>> chunks;
            {
                uint64_t bytes = 0;
                uint64_t spanLo = UINT64_MAX;
                uint64_t spanHi = 0;
                chunks.emplace_back();
                for (size_t qi : allIdxs)
                {
                    // The largest binding decides: per-request footprints AND
                    // the LT arena SLICE this chunk will bind (its span --
                    // an unsplit 234 MB arena binding broke every dispatch).
                    const uint64_t b = std::max<uint64_t>(
                        {uint64_t(work[qi].ltLen) * sizeof(std::complex<float>),
                         uint64_t(numRb) * rxtxOf(qi) * sizeof(std::complex<float>)});
                    const uint64_t lo = std::min<uint64_t>(spanLo, work[qi].ltOff);
                    const uint64_t hi =
                        std::max<uint64_t>(spanHi, uint64_t(work[qi].ltOff) + work[qi].ltLen);
                    const bool spanBreaks =
                        !s_ltResident && (hi - lo) * sizeof(std::complex<float>) > safeCap;
                    if ((bytes + b > safeCap || spanBreaks) && !chunks.back().empty())
                    {
                        chunks.emplace_back();
                        bytes = 0;
                        spanLo = UINT64_MAX;
                        spanHi = 0;
                    }
                    chunks.back().push_back(qi);
                    bytes += b;
                    spanLo = std::min<uint64_t>(spanLo, work[qi].ltOff);
                    spanHi = std::max<uint64_t>(spanHi, uint64_t(work[qi].ltOff) + work[qi].ltLen);
                }
            }
            for (const auto& idxs : chunks)
            {
                std::vector<std::array<uint32_t, 4>> meta;
                meta.reserve(idxs.size());
                size_t dtTot = 0; // cluster count total (delays/doppler entries)
                for (size_t qi : idxs)
                {
                    dtTot += work[qi].delays.size();
                }
                // Persistent scratch: the per-element emplace_back version of this
                // packing was 58% of the deferred-config steady state (allocator
                // churn dominating), so size once and convert with tight loops.
                static thread_local std::vector<float> delaysFlat;
                static thread_local std::vector<std::complex<float>> dopFlat;
                static thread_local std::vector<float> svitFlat;
                // LT source: the persistent GPU cache (M4 -- absolute slot
                // offsets, nothing shipped) or the wave arena (chunk slice,
                // offsets rebased).
                uint32_t ltBase = 0;
                static thread_local std::vector<std::complex<float>> ltFlat;
                if (s_ltResident)
                {
                    ltFlat.clear();
                }
                else
                {
                    ltBase = UINT32_MAX;
                    uint32_t ltEnd = 0;
                    for (size_t qi : idxs)
                    {
                        ltBase = std::min(ltBase, work[qi].ltOff);
                        ltEnd = std::max(ltEnd, work[qi].ltOff + work[qi].ltLen);
                    }
                    ltFlat.assign(m_deferredLtArena.begin() + ltBase,
                                  m_deferredLtArena.begin() + ltEnd);
                }
                // Phase-precision packing: the kernel must not form -2*pi*f_rb*d
                // directly (7e4 rad; f32 costs ~4e-3 rad/cluster => up to 0.16 dB
                // per PSD row). Ship per-cluster vec2(frac(f0*d), d) reduced in
                // f64 here, plus rb freqs as offsets from f0 (see rbfRel below),
                // so every in-kernel angle stays O(100) rad.
                const double f0 = m_batchRbFreqsD.empty() ? 0.0 : m_batchRbFreqsD[0];
                delaysFlat.resize(2 * dtTot);
                dopFlat.resize(dtTot);
                svitFlat.resize(idxs.size() * numRb);
                size_t dtOff = 0;
                size_t svOff = 0;
                uint32_t hOff = 0;
                uint32_t rxtx = 0; // widest shape in the chunk, for the dispatch
                for (size_t qi : idxs)
                {
                    const auto& r = work[qi];
                    const uint32_t rq = rxtxOf(qi);
                    rxtx = std::max(rxtx, rq);
                    meta.push_back({r.ltOff - ltBase,
                                    uint32_t(dtOff),
                                    uint32_t(rq ? r.ltLen / rq : 0) |
                                        (uint32_t(r.numRxPorts) << 8) |
                                        (uint32_t(r.numTxPorts) << 16),
                                    hOff});
                    hOff += numRb * rq;
                    for (size_t k = 0; k < r.delays.size(); ++k)
                    {
                        const double d = double(r.delays[k]);
                        const double t = f0 * d;
                        delaysFlat[2 * (dtOff + k)] = float(t - std::floor(t));
                        delaysFlat[2 * (dtOff + k) + 1] = float(r.delays[k]);
                    }
                    std::copy(r.dop.begin(), r.dop.end(), dopFlat.begin() + dtOff);
                    dtOff += r.delays.size();
                    for (uint32_t rb = 0; rb < numRb; ++rb)
                    {
                        svitFlat[svOff + rb] = static_cast<float>(r.sqrtVit[rb]);
                    }
                    svOff += numRb;
                }
                static thread_local std::vector<float> rbfRel;
                rbfRel.resize(m_batchRbFreqsD.size());
                for (size_t rb = 0; rb < m_batchRbFreqsD.size(); ++rb)
                {
                    rbfRel[rb] = float(m_batchRbFreqsD[rb] - f0);
                }
                std::vector<std::complex<float>> hOut;
                uint64_t waveId = 0;
                const bool hResident = HResidentEnabled();
                static const bool s_kernelPsd = []() {
                    const char* e = std::getenv("MEZ_PSD_KERNEL");
                    return e && e[0] == '1';
                }();
                static thread_local std::vector<float> psdRows;
                if (hResident)
                {
                    // The wave pool evicts its oldest waves to make room for this
                    // one; whatever a receiver has not read yet from them is read
                    // back now, or it would be lost (zero channels, missing
                    // interferers).
                    SaveEvictedTargets(
                        gpu->wavesEvictedBy(uint64_t(hOff) * sizeof(std::complex<float>)));
                }
                if (hResident && s_ltResident)
                {
                    PendingDeferredChunk pc;
                    if (!gpu->deferredContractStart(uint32_t(idxs.size()),
                                                    numRb,
                                                    rxtx,
                                                    meta,
                                                    ltFlat,
                                                    delaysFlat,
                                                    dopFlat,
                                                    rbfRel,
                                                    svitFlat,
                                                    &waveId,
                                                    s_ltResident,
                                                    s_kernelPsd,
                                                    pc.ticket))
                    {
                        continue; // whole chunk falls back to CPU below
                    }
                    // Recorded now, so a readback or an eviction of this wave
                    // before its completion is queued after its contraction.
                    pc.idxs = idxs;
                    pc.hOffs.resize(idxs.size());
                    pc.numRb = numRb;
                    pc.waveId = waveId;
                    for (size_t k = 0; k < idxs.size(); ++k)
                    {
                        auto& req = work[idxs[k]];
                        pc.hOffs[k] = meta[k][3];
                        m_residentH.Assign(
                            PeekPointer(req.h),
                            ResidentH{waveId,
                                      uint64_t(meta[k][3]) * sizeof(std::complex<float>),
                                      numRb,
                                      uint32_t(req.numRxPorts) * req.numTxPorts});
                        m_waveTargets[waveId].push_back({req.h, req.pooled});
                        ++m_waveTargetsAdded;
                    }
                    pendingChunks.push_back(std::move(pc));
                    continue;
                }
                if (!gpu->deferredContract(uint32_t(idxs.size()),
                                           numRb,
                                           rxtx,
                                           meta,
                                           ltFlat,
                                           delaysFlat,
                                           dopFlat,
                                           rbfRel,
                                           svitFlat,
                                           hOut,
                                           &waveId,
                                           /*skipReadback=*/hResident,
                                           /*ltResident=*/s_ltResident,
                                           s_kernelPsd ? &psdRows : nullptr))
                {
                    continue; // whole chunk falls back to CPU below
                }
                // Sentinel validation: a silently-invalidated submit maps back
                // stale/zero staging content at the right size. A wave of real
                // channels cannot be all-zero.
                bool anyNonZero = false;
                for (size_t zi = 0; zi < hOut.size() && !anyNonZero; zi += 97)
                {
                    anyNonZero = hOut[zi] != std::complex<float>(0.0f, 0.0f);
                }
                if (!anyNonZero)
                {
                    static uint64_t s_zeroChunks = 0;
                    if (((++s_zeroChunks) % 50) == 1)
                    {
                        std::fprintf(stderr,
                                     "[MEZ_DEFER] ZERO-READBACK chunk #%llu (%zu reqs)\n",
                                     (unsigned long long)s_zeroChunks,
                                     idxs.size());
                    }
                    continue; // CPU fallback for this chunk
                }
                std::vector<uint32_t> hOffs(idxs.size());
                for (size_t k = 0; k < idxs.size(); ++k)
                {
                    hOffs[k] = meta[k][3];
                }
                FinishDeferredChunk(work,
                                    idxs,
                                    hOffs,
                                    numRb,
                                    waveId,
                                    hOut,
                                    psdRows,
                                    /*registerResident=*/true,
                                    gpuServed);
            } // chunk loop
        }
        s_reqsGpu += gpuServed.size();
        if (s_dhDiag && s_waves == 1 || (s_waves % 200) == 0)
        {
            std::fprintf(stderr,
                         "[MEZ_DEFER] waves=%llu reqs=%llu gpuServed=%llu (%.1f%%) avgWave=%.1f\n",
                         (unsigned long long)s_waves,
                         (unsigned long long)s_reqsTot,
                         (unsigned long long)s_reqsGpu,
                         s_reqsTot ? 100.0 * double(s_reqsGpu) / double(s_reqsTot) : 0.0,
                         s_waves ? double(s_reqsTot) / double(s_waves) : 0.0);
        }
    }

    if (pendingChunks.empty())
    {
        FinishDeferredWaveOnHost(work);
        // Arena content was consumed by the GPU upload (and any CPU fallback);
        // reset for the next wave, keeping capacity.
        m_deferredLtArena.clear();
        ++m_ltWaveEpoch; // slots referenced by the finished wave become evictable
        return;
    }
    // The device runs the waves in order, so a later wave may reuse this
    // wave's long-term slots before it is read back.
    ++m_ltWaveEpoch;
    m_pendingWaves.push_back({std::move(work), std::move(pendingChunks)});
}

void
ThreeGppChannelModelWgpuMezzanine::CompleteDeferredWaves() const
{
    static const bool s_kernelPsd = []() {
        const char* e = std::getenv("MEZ_PSD_KERNEL");
        return e && e[0] == '1';
    }();
    while (!m_pendingWaves.empty())
    {
        PendingDeferredWave pw = std::move(m_pendingWaves.front());
        m_pendingWaves.pop_front();
        SlsChanDataPlane* gpu = DataPlane();
        std::vector<size_t> served;
        for (auto& c : pw.chunks)
        {
            std::vector<std::complex<float>> probe;
            std::vector<float> psd;
            const bool ok =
                gpu && gpu->deferredContractFinish(c.ticket, probe, s_kernelPsd ? &psd : nullptr);
            // Sentinel validation: a silently-invalidated submit maps back
            // stale/zero staging content. A wave of real channels cannot be
            // all-zero.
            bool anyNonZero = false;
            for (size_t zi = 0; ok && zi < probe.size() && !anyNonZero; zi += 97)
            {
                anyNonZero = probe[zi] != std::complex<float>(0.0f, 0.0f);
            }
            if (!anyNonZero)
            {
                std::fprintf(stderr,
                             "[MEZ_DEFER] started contraction failed (%zu reqs): host fallback\n",
                             c.idxs.size());
                for (size_t qi : c.idxs)
                {
                    m_residentH.Erase(PeekPointer(pw.work[qi].h));
                }
                continue;
            }
            FinishDeferredChunk(pw.work,
                                c.idxs,
                                c.hOffs,
                                c.numRb,
                                c.waveId,
                                probe,
                                psd,
                                /*registerResident=*/false,
                                served);
        }
        FinishDeferredWaveOnHost(pw.work);
    }
}

void
ThreeGppChannelModelWgpuMezzanine::FinishDeferredWaveOnHost(
    std::vector<DeferredSpecReq>& work) const
{
    for (auto& req : work)
    {
        if (!req.h)
        {
            continue; // served by the GPU batch
        }
        {
            // Pooled targets carry a previous life's values; the accumulation
            // below requires a zeroed matrix.
            auto& vals = const_cast<std::valarray<std::complex<double>>&>(req.h->GetValues());
            std::fill(std::begin(vals), std::end(vals), std::complex<double>(0.0, 0.0));
        }
        const size_t rxtx = static_cast<size_t>(req.numRxPorts) * req.numTxPorts;
        const size_t numCluster = rxtx ? size_t(req.ltLen) / rxtx : 0;
        // Fallback-only: widen the f32 LT back to f64 -- from the wave arena,
        // or (M4) via a rare-path readback of the GPU LT cache slot.
        static const bool s_ltResidentFb = []() {
            const char* e = std::getenv("MEZ_LT_RESIDENT");
            return e && e[0] == '1';
        }();
        std::vector<std::complex<double>> ltWide(req.ltLen);
        if (s_ltResidentFb)
        {
            std::vector<std::complex<float>> slot;
            if (m_wgpuChannel &&
                DataPlane()->readLtSlots({uint64_t(req.ltOff) * sizeof(std::complex<float>)},
                                         {uint64_t(req.ltLen) * sizeof(std::complex<float>)},
                                         slot) &&
                slot.size() == req.ltLen)
            {
                for (size_t i = 0; i < ltWide.size(); ++i)
                {
                    ltWide[i] = std::complex<double>(slot[i].real(), slot[i].imag());
                }
            }
        }
        else
        {
            for (size_t i = 0; i < ltWide.size(); ++i)
            {
                const auto v = m_deferredLtArena[req.ltOff + i];
                ltWide[i] = std::complex<double>(v.real(), v.imag());
            }
        }
        auto* ltd = reinterpret_cast<const double*>(ltWide.data());
        // Fallback-only: rebuild the delay-Doppler phasors the kernel would
        // have built in-thread.
        std::vector<std::complex<double>> dtRebuild(numCluster * req.numRb);
        for (size_t c = 0; c < numCluster; ++c)
        {
            const std::complex<double> dop(req.dop[c].real(), req.dop[c].imag());
            for (size_t rb = 0; rb < req.numRb; ++rb)
            {
                const double ph = -2.0 * M_PI * m_batchRbFreqsD[rb] * double(req.delays[c]);
                dtRebuild[c * req.numRb + rb] =
                    std::complex<double>(std::cos(ph), std::sin(ph)) * dop;
            }
        }
        auto* dtd = reinterpret_cast<const double*>(dtRebuild.data());
        for (size_t c = 0; c < numCluster; ++c)
        {
            const double* aRow = ltd + c * rxtx * 2;
            const double* bRow = dtd + c * req.numRb * 2;
            for (size_t rb = 0; rb < req.numRb; ++rb)
            {
                const double bRe = bRow[rb * 2];
                const double bIm = bRow[rb * 2 + 1];
                auto* outRow = reinterpret_cast<double*>(req.h->GetPagePtr(rb));
                for (size_t i = 0; i < rxtx; ++i)
                {
                    const double aRe = aRow[i * 2];
                    const double aIm = aRow[i * 2 + 1];
                    outRow[i * 2] += aRe * bRe - aIm * bIm;
                    outRow[i * 2 + 1] += aRe * bIm + aIm * bRe;
                }
            }
        }
        for (size_t rb = 0; rb < req.numRb; ++rb)
        {
            const double sc = req.sqrtVit[rb];
            auto* outRow = reinterpret_cast<double*>(req.h->GetPagePtr(rb));
            if (sc == 0.0)
            {
                continue;
            }
            for (size_t i = 0; i < rxtx * 2; ++i)
            {
                outRow[i] *= sc;
            }
        }
        {
            static const bool s_kernelPsdFb = []() {
                const char* e = std::getenv("MEZ_PSD_KERNEL");
                return e && e[0] == '1';
            }();
            if (s_kernelPsdFb && req.psd)
            {
                // Channel-hook mode skipped the synchronous PSD; reduce it
                // here from the just-computed H (no-precoding form).
                const double invN = 1.0 / std::max<double>(1.0, double(req.numTxPorts));
                for (size_t rb = 0; rb < req.numRb; ++rb)
                {
                    const std::complex<double>* page = req.h->GetPagePtr(rb);
                    double acc = 0.0;
                    for (size_t i = 0; i < size_t(req.numRxPorts) * req.numTxPorts; ++i)
                    {
                        acc += std::norm(page[i]);
                    }
                    (*req.psd)[rb] = acc * invN;
                }
            }
        }
        m_deferredPending.Erase(PeekPointer(req.h));
    }
    // Retire the request objects (with their vector capacities) for reuse by
    // the next wave's enqueues; drop Ptrs so nothing is kept alive.
    for (auto& r : work)
    {
        r.h = nullptr;
        r.psd = nullptr;
    }
    if (m_deferredSpecSpare.empty())
    {
        m_deferredSpecSpare.swap(work);
    }
    else if (m_deferredSpecSpare.size() < 65536)
    {
        m_deferredSpecSpare.insert(m_deferredSpecSpare.end(),
                                   std::make_move_iterator(work.begin()),
                                   std::make_move_iterator(work.end()));
    }
}

bool
ThreeGppChannelModelWgpuMezzanine::SlotDrivenEnabled()
{
    static const bool s_on = []() {
        const char* e = std::getenv("MEZ_SLOT_DRIVEN");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return s_on;
}

void
ThreeGppChannelModelWgpuMezzanine::RegisterSlotBeam(uint32_t antId,
                                                    const PhasedArrayModel::ComplexVector& w)
{
    if (!SlotDrivenEnabled() || !w.GetSize())
    {
        return;
    }
    // Hash here, not at the call site: CanonicalBeamHash is the one function the
    // cache keys on, and routing every producer through it is what stopped the
    // byte-wise/word-wise FNV-1a mismatches that previously served wrong data.
    const uint64_t h = CanonicalBeamHash(w);
    auto& beams = m_slotBeams[antId];
    for (const auto& [bw, bh] : beams)
    {
        if (bh == h)
        {
            return; // this antenna already published this beam for this slot
        }
    }
    if (beams.size() >= m_ltMaxPasses)
    {
        return; // sweep cannot carry more passes for one link anyway
    }
    beams.emplace_back(w, h);
    ++m_slotRegCount;
}

void
ThreeGppChannelModelWgpuMezzanine::PreregisterLink(Ptr<const MobilityModel> sMob,
                                                   Ptr<const MobilityModel> uMob,
                                                   Ptr<const PhasedArrayModel> sAnt,
                                                   Ptr<const PhasedArrayModel> uAnt)
{
    if (!sMob || !uMob || !sAnt || !uAnt)
    {
        return;
    }
    Ptr<Node> sNode = sMob->GetObject<Node>();
    Ptr<Node> uNode = uMob->GetObject<Node>();
    if (!sNode || !uNode)
    {
        return;
    }
    const uint32_t sId = sNode->GetId();
    const uint32_t uId = uNode->GetId();
    const uint64_t matrixKey = MatrixBasedChannelModel::GetKey(sAnt->GetId(), uAnt->GetId());
    const uint64_t paramsKey = MatrixBasedChannelModel::GetKey(sId, uId);
    m_antennaIdToObjectMap[sAnt->GetId()] = sAnt;
    m_antennaIdToObjectMap[uAnt->GetId()] = uAnt;
    // Record the models this link was registered with, as an evaluation would.
    // A refresh triggered from here runs before any evaluation, and under
    // wraparound these are the only handles carrying the virtual, receiver
    // relative transmitter position: without them the refresh resolves the
    // mobility from the node list and models the unwrapped layout instead.
    m_linkEndpoints[paramsKey] = {sMob, uMob, sAnt, uAnt};
    if (m_channelParamsMap.find(paramsKey) == m_channelParamsMap.end())
    {
        Ptr<ThreeGppChannelParams> p = Create<ThreeGppChannelParams>();
        p->m_nodeIds = std::make_pair(sId, uId);
        p->m_txSpeed = sMob->GetVelocity();
        p->m_rxSpeed = uMob->GetVelocity();
        p->m_generatedTime = Seconds(-1.0);
        m_channelParamsMap[paramsKey] = p;
    }
    if (m_channelMatrixMap.find(matrixKey) == m_channelMatrixMap.end())
    {
        Ptr<ChannelMatrix> m = Create<ChannelMatrix>();
        m->m_nodeIds = std::make_pair(sId, uId);
        m->m_antennaPair = std::make_pair(sAnt->GetId(), uAnt->GetId());
        m->m_generatedTime = Seconds(-1.0);
        m_channelMatrixMap[matrixKey] = m;
    }
}

void
ThreeGppChannelModelWgpuMezzanine::PregenerateRegistered()
{
    if (m_channelMatrixMap.empty() || !m_wgpuChannel)
    {
        return;
    }
    const Time now = Simulator::Now();
    // An explicit batch at the caller's instant: the same-instant guard of
    // EnsureBatchFresh is not consulted (the attach sweep at this instant has
    // already consumed it while the maps were empty).
    std::fprintf(stderr,
                 "[MEZ_PREGEN] t=%.4f generating %zu registered links on the GPU\n",
                 now.GetSeconds(),
                 m_channelMatrixMap.size());
    m_lastMezBatchTime = now;
    UpdateChannel();
    m_lastUCSimTime = now;
}

void
ThreeGppChannelModelWgpuMezzanine::SetWraparoundModel(Ptr<WraparoundModel> wraparound)
{
    m_wraparound = wraparound;
}

void
ThreeGppChannelModelWgpuMezzanine::PrepareLinks(const std::vector<LinkSpec>& links)
{
    if (!m_wgpuChannel || links.empty())
    {
        return;
    }
    size_t registered = 0;
    for (const auto& l : links)
    {
        if (!l.a || !l.b || !l.aAntenna || !l.bAntenna)
        {
            continue;
        }
        const uint64_t matrixKey =
            MatrixBasedChannelModel::GetKey(l.aAntenna->GetId(), l.bAntenna->GetId());
        auto it = m_channelMatrixMap.find(matrixKey);
        bool fits = false;
        if (it != m_channelMatrixMap.end() && it->second->m_generatedTime >= Time(0))
        {
            const auto& m = it->second->m_channel;
            const bool rev = it->second->IsReverse(l.aAntenna->GetId(), l.bAntenna->GetId());
            const size_t sElems = (rev ? l.bAntenna : l.aAntenna)->GetNumElems();
            const size_t uElems = (rev ? l.aAntenna : l.bAntenna)->GetNumElems();
            fits = m.GetNumPages() > 0 && m.GetNumCols() == sElems && m.GetNumRows() == uElems;
        }
        if (fits)
        {
            continue;
        }
        // Register at the wave's geometry: the antenna registry is what the
        // refresh resolves ids through, so this overrides any reduced copy
        // that shares the id; a missing entry gets a placeholder.
        PreregisterLink(l.a, l.b, l.aAntenna, l.bAntenna);
        if (Ptr<Node> aNode = l.a->GetObject<Node>(); aNode && aNode->GetNDevices() == 0)
        {
            m_deviceFreeTxNodes.insert(aNode->GetId());
        }
        m_antennaIdToObjectMap[l.aAntenna->GetId()] = l.aAntenna;
        m_antennaIdToObjectMap[l.bAntenna->GetId()] = l.bAntenna;
        ++registered;
    }
    if (registered == 0)
    {
        return;
    }
    static const bool s_log = []() {
        const char* e = std::getenv("MEZ_UC_LOG");
        return e && e[0] == '1';
    }();
    if (s_log)
    {
        std::fprintf(stderr,
                     "[MEZ_PREPARE] t=%.4f wave=%zu links, %zu unprepared -> batch over %zu\n",
                     Simulator::Now().GetSeconds(),
                     links.size(),
                     registered,
                     m_channelMatrixMap.size());
    }
    // One batch over the whole registered link set at this instant (the
    // refresh pipeline has no subset mode; new links appear at attachment).
    m_lastMezBatchTime = Simulator::Now();
    UpdateChannel();
    m_lastUCSimTime = Simulator::Now();
}

void
ThreeGppChannelModelWgpuMezzanine::PeriodicRefresh()
{
    // Drive a channel-state update on our own clock. We stamp
    // m_lastMezBatchTime before calling UpdateChannel so that any
    // EnsureBatchFresh call at the same simulator time (e.g. the
    // RunAllLinks lambda firing at the same tick as this PR event)
    // recognises the work is already done and skips its own UC call.
    // Without this stamp, both PR and EBF would run UC at the same sim
    // time, doubling GPU work. The update is skipped only if one already
    // ran at this instant: an EnsureBatchFresh call earlier in the instant
    // stamps m_lastMezBatchTime without updating, since the loop owns the
    // updates once it is armed.
    const Time now = Simulator::Now();
    if (!m_channelMatrixMap.empty() && m_lastUCSimTime != now)
    {
        m_lastMezBatchTime = now;
        UpdateChannel();
        m_lastUCSimTime = now;
    }
    if (!RefreshPeriod().IsZero())
    {
        Simulator::Schedule(RefreshPeriod(),
                            &ThreeGppChannelModelWgpuMezzanine::PeriodicRefresh,
                            this);
    }
    else
    {
        m_periodicRefreshScheduled = false;
    }
}

namespace
{

struct RuntimeLinkCtx
{
    uint64_t paramsKey{};
    uint64_t matrixKey{};

    uint32_t sNodeId{};
    uint32_t uNodeId{};
    uint32_t sAntId{};
    uint32_t uAntId{};

    uint32_t cid{};
    uint32_t uid{};
    uint32_t lspReadIdx{};
    /// Position of this link's descriptor in the caller's input vector. The
    /// runtime links are ordered by (BS node id, UE node id) for stable GPU
    /// slots, so the uncached batches map their result rows back through it.
    size_t inputIdx{};

    Ptr<MobilityModel> sMob;
    Ptr<MobilityModel> uMob;
    Ptr<PhasedArrayModel> sAnt;
    Ptr<PhasedArrayModel> uAnt;
    Ptr<ChannelCondition> condition;
    /// Transmitter position for THIS link, when it differs from the node's
    /// own. Wraparound gives each link a transmitter at a virtual,
    /// receiver-relative position, which the per-node cell table cannot hold.
    Vector sLocPerLink{};
    bool sLocPerLinkValid{false};
    /// s-side beam override (maxRSRP sweep): when non-empty, the GPU pipeline
    /// uses this beam instead of sAnt->GetBeamformingVectorRef(), so the sweep
    /// can share one sAnt object across beams. Empty => read sAnt's own beam.
    PhasedArrayModel::ComplexVector sBeamVec;
    /// u-side beam override, mirroring sBeamVec. Used by the A1 multi-beam
    /// longTerm batch so one uAnt object can be evaluated against several
    /// beams in a single dispatch. Empty => read uAnt's own beam.
    PhasedArrayModel::ComplexVector uBeamVec;
    /// Non-zero marks a VIRTUAL link appended for the A1 multi-beam longTerm
    /// batch: it shares a real link's channel/cluster state but carries a
    /// different (sW, uW) pair. Its longTerm lands in m_gpuLongTermMultiMap
    /// under this key, and it must NOT re-populate the link's channel matrix
    /// or LT snapshot entry -- the real link already did that.
    uint64_t multiBeamKey{0};
};

struct NodeInfo
{
    uint32_t nodeId = 0;
    Ptr<MobilityModel> mob;
    Vector pos;
    Vector vel;
};

struct PanelInfo
{
    uint32_t antennaId = 0;
    Ptr<const UniformPlanarArray> antenna;
    bool isBsSide = false;
    uint32_t panelIdx = 0;
    uint32_t nAnt = 0;
    std::array<uint32_t, 5> antSize{1, 1, 1, 1, 1};
    std::array<float, 4> antSpacing{0.f, 0.f, 0.5f, 0.5f};
    std::array<float, 2> polarAnglesDeg{45.f, -45.f};
    std::array<float, 3> panelOrientation{0.f, 0.f, 0.f};
    uint32_t antModel = 0;
    std::vector<float> thetaDeg;
    std::vector<float> phiDeg;
    float gMax = 8.f;          ///< element boresight gain (dBi); OUTDOOR default
    float aMaxCombined = 30.f; ///< combined-attenuation clamp (dB); OUTDOOR default
};

struct SiteRec
{
    uint32_t nodeId = 0;
    uint32_t panelIdx = 0;
    uint32_t cellIdx = 0;
};

struct UtRec
{
    uint32_t nodeId = 0;
    uint32_t panelIdx = 0;
    uint32_t utIdx = 0;
};

inline uint32_t
FlatClusterRayIndex(uint32_t linkIdx, uint32_t c, uint32_t r)
{
    return linkIdx * MAX_CLUSTERS * MAX_RAYS + c * MAX_RAYS + r;
}

inline bool
SameDims(const MatrixBasedChannelModel::Double3DVector& v, uint32_t nCluster, uint32_t nRay)
{
    if (v.size() != nCluster)
    {
        return false;
    }
    for (uint32_t c = 0; c < nCluster; ++c)
    {
        if (v[c].size() != nRay)
        {
            return false;
        }
        for (uint32_t r = 0; r < nRay; ++r)
        {
            if (v[c][r].size() != 4u)
            {
                return false;
            }
        }
    }
    return true;
}

/// Per-thread scratch accumulators shared by the per-bucket
/// UpdateChannel stage methods. They are sized to the largest bucket
/// seen so far; .resize just touches already-allocated pages on repeat
/// calls. (Formerly function-local `static thread_local` vectors in
/// UpdateChannel; lifetime/reuse semantics are identical. In
/// particular bucketDelaysFlat/bucketSpatialProj persist across
/// refreshes so Path B's DelayProj fast path can reuse the previous
/// full Populate's values.)
struct MezThreadScratch
{
    std::vector<ActiveLink> bktChunkLinks;
    std::vector<std::complex<float>> matFlat;
    std::vector<std::complex<float>> longTermFlat;
    std::vector<float> chunkDelays;
    std::vector<std::complex<float>> chunkDoppler;
    std::vector<std::complex<float>> chunkBatchH;
    std::vector<float> chunkBatchPow;
    // Flat delay + spatial-projection cache built in Populate, consumed in
    // DelayProj. Indexed [bi * numClusters + c] within the current bucket.
    // Avoids pointer-chasing through m_channelParamsMap in the hot GenSpec path.
    std::vector<float> bucketDelaysFlat;   // seconds
    std::vector<double> bucketSpatialProj; // unitless
};

thread_local MezThreadScratch g_mezScratch;

} // namespace

/// Per-refresh state that flows between the UpdateChannel stage
/// methods. Constructed fresh at the top of every UpdateChannel call.
struct ThreeGppChannelModelWgpuMezzanine::RefreshWorkspace
{
    /// Non-owning GPU back-end handle (m_wgpuChannel.get()).
    SlsChanWgpu* gpu{nullptr};

    // -- Topology (CollectRefreshTopology) ----------------------------
    std::vector<CellParam> cells;
    std::vector<UtParam> uts;
    std::vector<CellParamSS> cellsSS;
    std::vector<UtParamSS> utsSS;
    std::vector<AntPanelConfigGPU> antCfgs;
    std::vector<float> antThetaFlat;
    std::vector<float> antPhiFlat;
    std::vector<RuntimeLinkCtx> runtimeLinks;
    /// runtimeLinks indices grouped by (sNAnt, uNAnt); each bucket runs
    /// the matrix/LT/spec pipeline independently.
    std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> bucketMap;
    uint32_t nSite{0};
    uint32_t nUt{0};
    /// The links ride a sparse link table (slots) instead of the dense
    /// nSite x nUt grid; set by CollectRefreshTopology for MEZ_GRID_ALL.
    bool sparse{false};
    /// Slots the per-link kernels run over (nSite * nUt for the dense grid).
    uint32_t nSlots{0};
    /// Sites that have a correlated random field (sparse table only).
    uint32_t nCrnSites{0};
    /// The sparse link table (AssignSparseSlots).
    std::vector<SlotDescGpu> slots;
    uint32_t globalBsAnt{0};
    uint32_t globalUeAnt{0};
    /// CRN grid bounds (+margin), consumed by RunLspPipeline and the
    /// MEZ_DIAG_H crnBounds audit.
    float maxXf{1000.f};
    float minXf{-1000.f};
    float maxYf{1000.f};
    float minYf{-1000.f};

    /// Static fast-path verdict (RunStaticFastPaths): true on Path B,
    /// i.e. skip the CRN/LSP/clusterRay/ReadParams/Populate stages.
    bool skipLspCluster{false};
    /// Procedure A state per grid slot this refresh: 0 drawn, 1 drifted, 2 static.
    std::vector<uint32_t> scSkipMask;

    /// Uncached-batch (REM / attachment) mode. When true the consumer reads
    /// the per-link power straight out of m_specPowFlat, so PopulateChannelMaps
    /// skips the (large, otherwise-discarded) float->double ns-3 ChannelMatrix
    /// and longTerm copies, and GenerateMatricesAndLongTerm skips the matrix
    /// GPU->CPU readback. Only the delay / spatial-projection arrays the
    /// spectrum batch needs are still produced.
    bool liteUncached{false};
    /// Read every element matrix back (host materialisation on demand).
    bool forceMatReadback{false};
    /// Never read the element matrices back (they are consumed on the device).
    bool suppressMatReadback{false};

    /// Scenario tables fetched in RunLspPipeline from the CPU-side
    /// GetThreeGppTable, consumed again by RunClusterPipeline.
    Ptr<const ParamsTable> tLos;
    Ptr<const ParamsTable> tNlos;
    Ptr<const ParamsTable> tO2i;

    // -- GPU readbacks (ReadbackClusterParams) ------------------------
    // Declared at workspace scope so the bucket loop's Populate
    // else-branch (Path C) can access them; empty in Path B.
    std::vector<LinkParams> linkParams;
    std::vector<ClusterParamsGpu> clusterParams;
    std::vector<float> xprFlat;
    std::vector<float> phiNmAoaFlat;
    std::vector<float> phiNmAodFlat;
    std::vector<float> thetaNmZoaFlat;
    std::vector<float> thetaNmZodFlat;
    // Per-ray initial phases (4 per ray, degrees), diag-only: lets the hAB
    // audit rebuild the matrix from the COMPLETE GPU draw via the CPU's
    // GetNewChannel and diff element-wise (zero statistical noise).
    std::vector<float> rndpFlat;

    // -- Device-level constants for chunk sizing (orchestrator) -------
    uint64_t effectiveBufCap{1ull << 31};
    uint32_t sbNumRb{0};
    uint64_t rbFreqsHash{0};
};

/// Per-(sNAnt, uNAnt)-bucket state for the matrix / longTerm / spec
/// stages. Constructed fresh for every bucket of the per-bucket loop.
struct ThreeGppChannelModelWgpuMezzanine::BucketWorkspace
{
    uint32_t bSSize{0};       ///< BS elements
    uint32_t bUSize{0};       ///< UE elements
    uint32_t nBucketLinks{0}; ///< number of links in this bucket
    /// Indices into RefreshWorkspace::runtimeLinks (owned by bucketMap).
    const std::vector<size_t>* bucketLinkIdxs{nullptr};
    /// Called once a chunk's element matrices are on the device, before the
    /// next chunk overwrites them: (first bucket link, link count).
    std::function<void(uint32_t, uint32_t)> afterChunkMatrices;
    /// bucket-local sequential index (0..nBucketLinks-1) maps to
    /// matFlat/longTermFlat; lspReadIdx maps to LSP/cluster grid.
    std::vector<ActiveLink> bucketActiveLinks;

    // -- LongTerm setup (PrepareBucket) -------------------------------
    // Port geometry of the bucket's reference antenna pair plus the
    // hop-relative pre-gathered beam-weight staging arrays.
    uint32_t ltSPorts{0};
    uint32_t ltUPorts{0};
    uint32_t ltSPortElems{0};
    uint32_t ltUPortElems{0};
    uint32_t ltSElemsPerPort{0};
    uint32_t ltUElemsPerPort{0};
    uint32_t ltSIncVal{0};
    uint32_t ltUIncVal{0};
    std::vector<uint32_t> ltStartS;
    std::vector<uint32_t> ltStartU;
    std::vector<std::complex<float>> ltSWFlat;
    std::vector<std::complex<float>> ltUWFlat;
    bool ltCanDispatch{false};

    // -- Chunk sizes / per-link strides (PrepareBucket) ---------------
    uint32_t chunkSize{0};     ///< matrix/LT chunk size (links)
    uint32_t chunkSizeSpec{0}; ///< genSpecBatch chunk size (links)
    size_t perLinkMatLen{0};   ///< complex elements per link in matFlat
    size_t perLinkLT{0};       ///< complex elements per link in longTermFlat
};

/// One BS->UE link for the topology-agnostic workspace builder. Carries
/// everything the GPU pipeline needs without any prior CPU channel draw.
struct ThreeGppChannelModelWgpuMezzanine::LinkDescriptor
{
    Ptr<const MobilityModel> sMob;    ///< BS / site / transmitter mobility
    Ptr<const MobilityModel> uMob;    ///< UE / UT / receiver mobility
    Ptr<const PhasedArrayModel> sAnt; ///< BS antenna (beam already set)
    Ptr<const PhasedArrayModel> uAnt; ///< UE antenna (beam already set)
    Ptr<ChannelCondition> condition;  ///< LOS/NLOS/O2I verdict for this link
    Vector uVelocity{0, 0, 0};        ///< UT velocity (m/s) for Doppler
    /// Per-beam sweep override (see UncachedBatchLink): empty/0 => use sAnt's
    /// own beam + id.
    PhasedArrayModel::ComplexVector sBeamOverride;
    uint32_t sKeyOverride{0};
    /// See RuntimeLinkCtx::sLocPerLink.
    Vector sLocPerLink{};
    bool sLocPerLinkValid{false};
    /// The transmitter is a terminal (a terminal-to-terminal link).
    bool sIsTerminal{false};
};

void
ThreeGppChannelModelWgpuMezzanine::BuildElementPatternTables(const ThreeGppAntennaModel& elem,
                                                             std::vector<float>& thetaDb,
                                                             std::vector<float>& phiDb,
                                                             float& geMaxDb,
                                                             float& aMaxDb)
{
    // Mirror ThreeGppAntennaModel::GetGainDb (TR 38.901 Table 7.3-1) exactly so
    // the GPU per-element pattern equals the CPU model for any radiation pattern
    // (OUTDOOR / INDOOR / custom). The kernel reconstructs the 3D pattern as
    //   A_db = geMax - min(aMax, -(A_v + A_h))
    // from these per-degree vertical (A_v) and horizontal (A_h) cuts.
    const double bwV = elem.GetVerticalBeamwidth();
    const double bwH = elem.GetHorizontalBeamwidth();
    const double slaV = elem.GetSlaV();
    const double aMax = elem.GetMaxAttenuation();
    geMaxDb = static_cast<float>(elem.GetAntennaElementGain());
    aMaxDb = static_cast<float>(aMax);

    thetaDb.assign(181, 0.f);
    phiDb.assign(360, 0.f);
    for (int t = 0; t <= 180; ++t)
    {
        // A_v(theta) = -min(SLA_V, 12 ((theta - 90) / bw_v)^2)
        thetaDb[t] = static_cast<float>(-std::min(slaV, 12.0 * std::pow((t - 90.0) / bwV, 2.0)));
    }
    for (int f = 0; f < 360; ++f)
    {
        // A_h(phi) = -min(A_max, 12 (phi / bw_h)^2), phi in [-180, 180)
        const double sf = (f > 180) ? f - 360.0 : f;
        phiDb[f] = static_cast<float>(-std::min(aMax, 12.0 * std::pow(sf / bwH, 2.0)));
    }
}

bool
ThreeGppChannelModelWgpuMezzanine::BuildWorkspaceFromDescriptors(
    RefreshWorkspace& ws,
    const std::vector<LinkDescriptor>& links)
{
    std::unordered_map<uint32_t, NodeInfo> nodeInfoById;
    std::unordered_map<uint32_t, PanelInfo> panelInfoByAntId;
    std::unordered_map<uint32_t, SiteRec> siteByNodeId;
    // Cells whose transmitter is a terminal (no correlated random field).
    std::vector<bool> terminalCells;
    std::unordered_map<uint32_t, UtRec> utByNodeId;

    auto& cells = ws.cells;
    auto& uts = ws.uts;
    auto& cellsSS = ws.cellsSS;
    auto& utsSS = ws.utsSS;
    auto& antCfgs = ws.antCfgs;
    auto& antThetaFlat = ws.antThetaFlat;
    auto& antPhiFlat = ws.antPhiFlat;
    auto& runtimeLinks = ws.runtimeLinks;

    antCfgs.reserve(8);
    runtimeLinks.reserve(links.size());

    double minX = std::numeric_limits<double>::infinity();
    double minY = std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();

    bool haveBsReference = false;
    bool haveUtReference = false;
    uint32_t bsReferencePanelIdx = 0;
    uint32_t& globalBsAnt = ws.globalBsAnt;
    uint32_t& globalUeAnt = ws.globalUeAnt;

    auto updateBounds = [&](const Vector& p) {
        minX = std::min(minX, p.x);
        minY = std::min(minY, p.y);
        maxX = std::max(maxX, p.x);
        maxY = std::max(maxY, p.y);
    };

    auto getVelocity = [](const Ptr<const MobilityModel>& mob) -> Vector {
        return mob ? mob->GetVelocity() : Vector{0.0, 0.0, 0.0};
    };

    auto resolveAntennaFromAntennaId = [&](uint32_t antennaId) -> Ptr<const UniformPlanarArray> {
        auto it = m_antennaIdToObjectMap.find(antennaId);
        NS_ABORT_MSG_IF(it == m_antennaIdToObjectMap.end(),
                        "Antenna object not registered for antennaId=" << antennaId);
        Ptr<const PhasedArrayModel> antP = it->second;
        Ptr<const UniformPlanarArray> ant = DynamicCast<const UniformPlanarArray>(antP);
        NS_ABORT_MSG_IF(ant == nullptr, "UniformPlanarArray not found for antennaId=" << antennaId);
        return ant;
    };

    // Position/velocity come from the DESCRIPTOR's mobility object, NOT from a
    // NodeList re-resolution by node id. This is essential for wraparound:
    // WraparoundModel::GetVirtualMobilityModel returns a Copy() carrying the
    // WRAPPED (UE-relative) position while unidirectionally aggregating the
    // real tx Node -- so GetObject<Node>()->GetId() still yields the real node
    // id (used for cluster-realization keying via cid*nUt+uid) but
    // GetPosition() is the virtual position the channel geometry must use.
    // Re-resolving via NodeList would recover the UNWRAPPED position and break
    // wraparound. For non-wraparound callers (live sim, REM) the descriptor
    // mobility IS the NodeList mobility, so this is behavior-preserving.
    auto buildNodeInfo = [&](uint32_t nodeId,
                             const Ptr<const MobilityModel>& mob) -> const NodeInfo& {
        auto it = nodeInfoById.find(nodeId);
        if (it != nodeInfoById.end())
        {
            return it->second;
        }

        NS_ABORT_MSG_IF(mob == nullptr, "buildNodeInfo: null mobility for nodeId=" << nodeId);
        NodeInfo info;
        info.nodeId = nodeId;
        // NodeInfo.mob is non-const (feeds RuntimeLinkCtx); the descriptor hands
        // us a const handle to a non-const object, so ConstCast is safe here.
        info.mob = ConstCast<MobilityModel>(mob);
        info.pos = mob->GetPosition();
        info.vel = getVelocity(mob);
        updateBounds(info.pos);

        auto [insIt, inserted] = nodeInfoById.emplace(nodeId, info);
        (void)inserted;
        return insIt->second;
    };

    auto makeCfg = [](const PanelInfo& p) {
        AntPanelConfigGPU cfg{};
        cfg.nAnt = p.nAnt;
        cfg.antModel = p.antModel;
        for (size_t i = 0; i < 5; ++i)
        {
            cfg.antSize[i] = p.antSize[i];
        }
        for (size_t i = 0; i < 4; ++i)
        {
            cfg.antSpacing[i] = p.antSpacing[i];
        }
        cfg.antPolarAngles[0] = p.polarAnglesDeg[0];
        cfg.antPolarAngles[1] = p.polarAnglesDeg[1];
        // Panel bearing (alpha) in degrees: the kernels rotate the azimuth
        // into the panel's local frame before the directional pattern
        // lookup. Without it all three sectors of a site evaluated the
        // pattern in the global frame.
        cfg.bearingDeg = p.panelOrientation[0] * 180.0f / static_cast<float>(M_PI);
        // Panel downtilt (beta) in degrees. mat_elem_pos applies the full
        // TR 38.901 7.1-4 rotation (incl. beta) to element positions; without
        // it a downtilted array (e.g. DenseAmimoIntel gNB at 10 deg) placed
        // every non-row-0 element with the wrong z projection.
        cfg.downtiltDeg = p.panelOrientation[1] * 180.0f / static_cast<float>(M_PI);
        // Per-panel element gain + combined-attenuation clamp (TR 38.901
        // Table 7.3-1). These replace the WGSL's previously hardcoded GMAX=8
        // and A_max=30, so INDOOR (5 dBi / 25 dB) and custom elements are
        // rendered with their own parameters instead of OUTDOOR's.
        cfg.gMax = p.gMax;
        cfg.aMaxCombined = p.aMaxCombined;
        return cfg;
    };

    auto appendPanelConfig = [&](PanelInfo& p) {
        AntPanelConfigGPU cfg = makeCfg(p);
        cfg.thetaOffset = static_cast<uint32_t>(antThetaFlat.size());
        cfg.phiOffset = static_cast<uint32_t>(antPhiFlat.size());
        p.panelIdx = static_cast<uint32_t>(antCfgs.size());
        antThetaFlat.insert(antThetaFlat.end(), p.thetaDeg.begin(), p.thetaDeg.end());
        antPhiFlat.insert(antPhiFlat.end(), p.phiDeg.begin(), p.phiDeg.end());
        antCfgs.push_back(cfg);
    };

    // A config is shared only by panels the kernels cannot tell apart: the
    // element count alone also matches a 1x1 isotropic terminal against a 1x1
    // directional site, which then took the site's pattern.
    auto findPanelConfig = [&](const PanelInfo& p) -> int {
        const AntPanelConfigGPU want = makeCfg(p);
        for (size_t ci = 0; ci < antCfgs.size(); ++ci)
        {
            const AntPanelConfigGPU& c = antCfgs[ci];
            if (c.nAnt != want.nAnt || c.antModel != want.antModel ||
                !std::equal(std::begin(c.antSize), std::end(c.antSize), std::begin(want.antSize)) ||
                !std::equal(std::begin(c.antSpacing),
                            std::end(c.antSpacing),
                            std::begin(want.antSpacing)) ||
                !std::equal(std::begin(c.antPolarAngles),
                            std::end(c.antPolarAngles),
                            std::begin(want.antPolarAngles)) ||
                std::abs(c.bearingDeg - want.bearingDeg) >= 0.01f ||
                std::abs(c.downtiltDeg - want.downtiltDeg) >= 0.01f || c.gMax != want.gMax ||
                c.aMaxCombined != want.aMaxCombined ||
                !std::equal(p.thetaDeg.begin(),
                            p.thetaDeg.end(),
                            antThetaFlat.begin() + c.thetaOffset) ||
                !std::equal(p.phiDeg.begin(), p.phiDeg.end(), antPhiFlat.begin() + c.phiOffset))
            {
                continue;
            }
            return static_cast<int>(ci);
        }
        return -1;
    };

    auto buildPanelInfo = [&](uint32_t antennaId, bool isBsSide) -> const PanelInfo& {
        auto it = panelInfoByAntId.find(antennaId);
        if (it != panelInfoByAntId.end())
        {
            return it->second;
        }

        Ptr<const UniformPlanarArray> ant = resolveAntennaFromAntennaId(antennaId);

        PanelInfo p;
        p.antennaId = antennaId;
        p.antenna = ant;
        p.isBsSide = isBsSide;
        p.nAnt = ant->GetNumElems();
        // antSize layout per AntPanelConfig comment: [Mg, Ng, M, N, P]
        //   Mg, Ng = number of panels (= 1 for a single panel)
        //   M, N   = rows, columns within a panel
        //   P      = polarisations (1 or 2)
        // The previous version flattened the whole array into a 1xN
        // column with P=1, which made mat_elem_pos / mat_pol_idx put
        // every element at row=0 along a single line and assign all
        // of them to polarisation 0 -- coherent gain on the 8x8 BS
        // collapsed because the row*d_v dimension vanished and the
        // two physical polarisations were not separated.
        const uint32_t M = static_cast<uint32_t>(ant->GetNumRows());
        const uint32_t N = static_cast<uint32_t>(ant->GetNumColumns());
        const uint32_t P = static_cast<uint32_t>(ant->GetNumPols());
        p.antSize = {1, 1, M, N, P};
        // Actual element spacings in wavelengths. These were hardcoded to
        // 0.5/0.5, silently misplacing every element of arrays with
        // non-default spacing (e.g. the DenseA gNB uses d_v = 0.8) and
        // distorting the spatial correlation / steering structure.
        p.antSpacing = {0.f,
                        0.f,
                        static_cast<float>(ant->GetAntennaHorizontalSpacing()),
                        static_cast<float>(ant->GetAntennaVerticalSpacing())};
        // Polarisation slant angles. CPU UPA stores ONE PolSlantAngle
        // attribute in radians; the dual-polarised second pol is
        // slant MINUS 90 degrees (UniformPlanarArray::SetDualPol:
        // m_cosPolSlant[1] = cos(m_polSlant - pi/2)). The sign matters:
        // +90 gives the exact NEGATION of the CPU's second-pol field
        // components (cos(z+90) = -sin z = -cos(z-90) etc.), flipping
        // the sign of half the matrix elements -- per-element energy
        // unchanged but port/beam contractions against CPU-computed
        // weights decorrelate (found element-exactly by the hAB audit:
        // first-pol block matched, overall relFrob ~1.4).
        const double polSlantRad = ant->GetPolSlant();
        const double polSlantDeg = polSlantRad * 180.0 / M_PI;
        p.polarAnglesDeg = ant->IsDualPol()
                               ? std::array<float, 2>{static_cast<float>(polSlantDeg),
                                                      static_cast<float>(polSlantDeg - 90.0)}
                               : std::array<float, 2>{static_cast<float>(polSlantDeg), 0.f};
        p.panelOrientation = {static_cast<float>(ant->GetAlpha()),
                              static_cast<float>(ant->GetBeta()),
                              0.f};
        // Element field-pattern tables (per-degree dB attenuation). The kernel
        // computes A_db = -min(-(A_v + A_h), aMaxCombined) + (antModel==1 ?
        // gMax : 0). These were previously left at ZERO with antModel=0 -- i.e.
        // every element forced isotropic -- while the CPU model applied the 3GPP
        // directive element. Serving in-sector links lost ~8 dB of element gain
        // and off-boresight interference gained relatively, collapsing the
        // serving-vs-interference separation (measured 4.0 dB vs the CPU's
        // 20.6 dB) and producing the 16-19 dB SINR deficit.
        const auto threeGppElem = DynamicCast<const ThreeGppAntennaModel>(ant->GetAntennaElement());
        const bool is3gppElem = (threeGppElem != nullptr);
        p.antModel = is3gppElem ? 1u : 0u;
        if (is3gppElem)
        {
            // Read the element's ACTUAL TR 38.901 Table 7.3-1 parameters
            // (OUTDOOR 65deg/65deg, SLA_V 30, A_max 30, 8 dBi vs INDOOR
            // 90deg/90deg, 25, 25, 5 dBi) instead of hardcoding OUTDOOR, so
            // INDOOR and custom elements match ThreeGppAntennaModel::GetGainDb.
            BuildElementPatternTables(*threeGppElem, p.thetaDeg, p.phiDeg, p.gMax, p.aMaxCombined);
        }
        else
        {
            p.thetaDeg.assign(181, 0.f);
            p.phiDeg.assign(360, 0.f);
        }

        // Bucket-by-dominant-geometry: the GPU pipeline dispatches the
        // matrix / longTerm / spec kernels with a single (uSize, sSize)
        // per call. NR mixes antenna geometries across bands (a 32-
        // element NR panel + a 1-element LENA calibration antenna on
        // the same gNB), so we can't just abort on the first mismatch.
        // Instead: defer the decision -- record every panel's nAnt
        // here, then after the link sweep keep only the bucket whose
        // (sNAnt, uNAnt) pair has the most links. Links in other
        // buckets are dropped from runtimeLinks and PRX falls through
        // to CPU for them. A future refactor can loop the pipeline
        // per-bucket; this single-bucket short-cut is enough to
        // unblock the calibration runs.
        if (isBsSide)
        {
            if (!haveBsReference)
            {
                appendPanelConfig(p);
                bsReferencePanelIdx = p.panelIdx;
                globalBsAnt = p.nAnt;
                haveBsReference = true;
            }
            else if (p.nAnt == globalBsAnt)
            {
                // Same element count as the reference, but the sectors of a
                // site differ in bearing; a new panel slot keeps the same nAnt,
                // so it stays in the same bucket.
                const int found = findPanelConfig(p);
                if (found >= 0)
                {
                    p.panelIdx = static_cast<uint32_t>(found);
                }
                else
                {
                    appendPanelConfig(p);
                }
            }
            else
            {
                // Different geometry from the reference -- give it
                // its own panel slot so we still know what to drop
                // later. The dominant-bucket filter below decides
                // whether this link survives.
                appendPanelConfig(p);
            }
        }
        else
        {
            if (!haveUtReference)
            {
                NS_ABORT_MSG_IF(!haveBsReference,
                                "BS reference panel must be created before UE reference panel");
                appendPanelConfig(p);
                globalUeAnt = p.nAnt;
                haveUtReference = true;
            }
            else
            {
                const int found = findPanelConfig(p);
                if (found >= 0)
                {
                    p.panelIdx = static_cast<uint32_t>(found);
                }
                else
                {
                    appendPanelConfig(p);
                }
            }
        }

        auto [insIt, inserted] = panelInfoByAntId.emplace(antennaId, p);
        (void)inserted;
        return insIt->second;
    };

    auto getOrCreateSite = [&](uint32_t nodeId,
                               uint32_t antId,
                               const Ptr<const MobilityModel>& mob) -> const SiteRec& {
        auto it = siteByNodeId.find(nodeId);
        if (it != siteByNodeId.end())
        {
            return it->second;
        }

        const NodeInfo& ni = buildNodeInfo(nodeId, mob);
        const PanelInfo& pi = buildPanelInfo(antId, true);

        CellParam cell{};
        // CellParam.loc is now float[3] (was Vec3f) to match WGSL's
        // vec3<f32> size-12-align-16 layout exactly.
        cell.loc[0] = static_cast<float>(ni.pos.x);
        cell.loc[1] = static_cast<float>(ni.pos.y);
        cell.loc[2] = static_cast<float>(ni.pos.z);

        CellParamSS cellSs{};
        cellSs.antPanelIdx = pi.panelIdx;
        cellSs.antPanelOrientation[0] = pi.panelOrientation[0];
        cellSs.antPanelOrientation[1] = pi.panelOrientation[1];
        cellSs.antPanelOrientation[2] = pi.panelOrientation[2];
        cellSs._pad0 = 0;

        SiteRec rec;
        rec.nodeId = nodeId;
        rec.panelIdx = pi.panelIdx;
        rec.cellIdx = static_cast<uint32_t>(cells.size());

        cells.push_back(cell);
        cellsSS.push_back(cellSs);

        auto [insIt, inserted] = siteByNodeId.emplace(nodeId, rec);
        (void)inserted;
        return insIt->second;
    };

    auto getOrCreateUt = [&](uint32_t nodeId,
                             uint32_t antId,
                             const Ptr<ChannelCondition>& condition,
                             const Vector& uVel,
                             const Ptr<const MobilityModel>& mob) -> const UtRec& {
        auto it = utByNodeId.find(nodeId);
        if (it != utByNodeId.end())
        {
            return it->second;
        }

        const NodeInfo& ni = buildNodeInfo(nodeId, mob);
        const PanelInfo& pi = buildPanelInfo(antId, false);

        // O2I verdict from the link's ChannelCondition (not from a
        // pre-existing CPU params draw), so the workspace can be built
        // with no prior CPU channel generation.
        const bool isOutdoor =
            condition->GetO2iCondition() == ChannelCondition::O2iConditionValue::O2O;
        // The device's own path loss is exported to the HDF5 dump and never
        // consumed by the simulation, which takes its path loss from
        // ThreeGppPropagationLossModel. The O2I penetration loss is therefore
        // left out rather than duplicated here; the dumped path loss of an O2I
        // link reads low by that term and is not the one the run used.
        const float o2iLoss = 0.f;
        const Vector vel = uVel;

        UtParam ut{};
        ut.loc = Vec3f{static_cast<float>(ni.pos.x),
                       static_cast<float>(ni.pos.y),
                       static_cast<float>(ni.pos.z),
                       0.f};
        ut.d_2d_in = 0.f;
        ut.outdoor_ind = isOutdoor ? 1u : 0u;
        ut.o2i_penetration_loss = o2iLoss;
        ut._p = 0.f;

        UtParamSS utSs{};
        utSs.antPanelIdx = pi.panelIdx;
        utSs.outdoor_ind = ut.outdoor_ind;
        utSs.antPanelOrientation[0] = pi.panelOrientation[0];
        utSs.antPanelOrientation[1] = pi.panelOrientation[1];
        utSs.antPanelOrientation[2] = pi.panelOrientation[2];
        utSs.velocity[0] = static_cast<float>(vel.x);
        utSs.velocity[1] = static_cast<float>(vel.y);
        utSs.velocity[2] = static_cast<float>(vel.z);
        utSs._pad0 = 0;
        utSs.scX = static_cast<float>(ni.pos.x);
        utSs.scY = static_cast<float>(ni.pos.y);
        utSs.scRegion = m_channelConditionModel->GetSpatialConsistencyRegion(mob, condition);

        UtRec rec;
        rec.nodeId = nodeId;
        rec.panelIdx = pi.panelIdx;
        rec.utIdx = static_cast<uint32_t>(uts.size());

        uts.push_back(ut);
        utsSS.push_back(utSs);

        auto [insIt, inserted] = utByNodeId.emplace(nodeId, rec);
        (void)inserted;
        return insIt->second;
    };

    // Build runtimeLinks from the explicit descriptor list. Each
    // descriptor is already a BS(s)->UE(u) link with the role assigned
    // by the caller, so there is no NetDevice classification here -- the
    // gNB->UE filtering is the caller's responsibility (the sim adapter
    // CollectRefreshTopology does it; REM only ever supplies RTD->point
    // links).
    //
    // Deterministic, stable cell/UT indexing: the caller enumerates links
    // from an unordered_map whose iteration order changes whenever a link
    // is inserted, so encounter-order indices reshuffled between refreshes
    // and every link then failed the procedure-A slot-alignment check and
    // was REDRAWN (6 of 11 refreshes in a 1 s run: the GPU channel
    // decorrelated on refreshes where the CPU model drifts). Index nodes by
    // ascending (BS node id, UE node id) instead, so a fixed node set keeps
    // its slots for the whole run.
    std::vector<const LinkDescriptor*> orderedLinks;
    orderedLinks.reserve(links.size());
    for (const auto& d : links)
    {
        orderedLinks.push_back(&d);
    }
    auto nodeIdOf = [](const Ptr<const MobilityModel>& m) -> uint32_t {
        Ptr<Node> n = m ? m->GetObject<Node>() : nullptr;
        return n ? n->GetId() : std::numeric_limits<uint32_t>::max();
    };
    std::stable_sort(orderedLinks.begin(),
                     orderedLinks.end(),
                     [&](const LinkDescriptor* a, const LinkDescriptor* b) {
                         const uint32_t sa = nodeIdOf(a->sMob);
                         const uint32_t sb = nodeIdOf(b->sMob);
                         if (sa != sb)
                         {
                             return sa < sb;
                         }
                         return nodeIdOf(a->uMob) < nodeIdOf(b->uMob);
                     });
    for (const LinkDescriptor* pd : orderedLinks)
    {
        const LinkDescriptor& d = *pd;
        if (!d.sMob || !d.uMob || !d.sAnt || !d.uAnt)
        {
            continue;
        }
        const size_t inputIdx = static_cast<size_t>(pd - links.data());

        const uint32_t txNodeId = d.sMob->GetObject<Node>()->GetId();
        const uint32_t rxNodeId = d.uMob->GetObject<Node>()->GetId();
        // sKeyOverride (maxRSRP sweep) keys the per-beam slab without a fresh
        // antenna object; it shares geometry with d.sAnt but stands in for its
        // id everywhere a distinct id would otherwise be required. Synthetic
        // keys live in the high id range so they never alias a real antenna id.
        const uint32_t txAntId = d.sKeyOverride ? d.sKeyOverride : d.sAnt->GetId();
        const uint32_t rxAntId = d.uAnt->GetId();

        // Register the antennas so buildPanelInfo's resolveAntennaFromAntennaId
        // finds them. The sim path registers in GetNewChannel; explicit
        // callers (e.g. REM) may supply antennas GetChannel never saw.
        m_antennaIdToObjectMap[txAntId] = d.sAnt;
        m_antennaIdToObjectMap[rxAntId] = d.uAnt;

        const NodeInfo& sNodeInfo = buildNodeInfo(txNodeId, d.sMob);
        const NodeInfo& uNodeInfo = buildNodeInfo(rxNodeId, d.uMob);

        const SiteRec& site = getOrCreateSite(txNodeId, txAntId, d.sMob);
        if (d.sIsTerminal)
        {
            if (terminalCells.size() <= site.cellIdx)
            {
                terminalCells.resize(site.cellIdx + 1, false);
            }
            terminalCells[site.cellIdx] = true;
        }
        const UtRec& ut = getOrCreateUt(rxNodeId, rxAntId, d.condition, d.uVelocity, d.uMob);

        const PanelInfo& bsPanel = buildPanelInfo(txAntId, true);
        const PanelInfo& uePanel = buildPanelInfo(rxAntId, false);

        RuntimeLinkCtx ctx{};
        ctx.paramsKey = GetKey(txNodeId, rxNodeId);
        ctx.matrixKey = GetKey(txAntId, rxAntId);
        ctx.sNodeId = txNodeId;
        ctx.uNodeId = rxNodeId;
        ctx.sAntId = txAntId;
        ctx.uAntId = rxAntId;
        ctx.cid = site.cellIdx;
        ctx.uid = ut.utIdx;
        ctx.sMob = sNodeInfo.mob;
        ctx.uMob = uNodeInfo.mob;
        ctx.sLocPerLink = d.sLocPerLink;
        ctx.sLocPerLinkValid = d.sLocPerLinkValid;
        ctx.sAnt =
            ConstCast<PhasedArrayModel>(DynamicCast<const PhasedArrayModel>(bsPanel.antenna));
        ctx.uAnt =
            ConstCast<PhasedArrayModel>(DynamicCast<const PhasedArrayModel>(uePanel.antenna));
        ctx.condition = d.condition;
        ctx.sBeamVec = d.sBeamOverride; // empty for normal links => read sAnt's beam
        ctx.inputIdx = inputIdx;
        runtimeLinks.push_back(ctx);
    }

    if (!haveBsReference || !haveUtReference)
    {
        // Nothing in this batch told the generator which side is the base
        // station and which the terminal, which happens when no link reached
        // it. There is nothing to generate, and the links are served by the
        // host path as usual, so this is not a failure.
        NS_LOG_INFO("No base-station and terminal reference panels in this batch; "
                    "leaving these links to the host");
        return false;
    }
    NS_ABORT_MSG_IF(antCfgs.size() < 2, "Need at least two antenna configs: [0]=BS, [1]=UE");

    // Evict stale m_gpuChanSpctMap entries for antenna pairs that are no
    // longer in runtimeLinks. The primary source of stale entries is the
    // maxRSRP initial-attachment phase, which uses temporary
    // Copy<UniformPlanarArray> objects (1x1 ports) with different antenna
    // IDs from the user-configured antennas used in real traffic. Without
    // eviction those entries accumulate indefinitely and waste memory.
    // This sweep is O(N) in the map size and runs at most once per
    // UpdateChannel call -- cheap compared to the GPU dispatch that follows.
    if (!m_gpuChanSpctMap.empty())
    {
        std::unordered_set<uint64_t> activeKeys;
        activeKeys.reserve(runtimeLinks.size());
        for (const auto& ctx : runtimeLinks)
        {
            activeKeys.insert(ctx.matrixKey);
        }
        // The map is keyed by MixBeamKey(matrixKey, beams); evict by the
        // plain matrixKey stored in each entry.
        for (auto it = m_gpuChanSpctMap.begin(); it != m_gpuChanSpctMap.end();)
        {
            it =
                activeKeys.count(it->second.matrixKey) ? std::next(it) : m_gpuChanSpctMap.erase(it);
        }
    }

    // Group runtimeLinks by (sNAnt, uNAnt). Every bucket runs the full
    // matrix/LT/spec pipeline independently; CRN/LSP/cluster kernels run
    // once for the whole grid and are shared across all buckets.
    if (runtimeLinks.empty())
    {
        return false;
    }
    // -- A1: group the hot recorded beams BY LINK for the K-pass LT-only
    // sweep. Superseded the earlier "virtual link" approach, which pushed each
    // extra beam through the FUSED path and so paid ~81 us/link of channel-
    // matrix regeneration it did not need (measured net regression, 886 s vs
    // 834 s). The sweep instead reuses the matrix already in channelMatrixBuf_
    // at ~5.1 us/link.
    // Capture each link's antennas so the eval-time miss site can read the
    // beam vectors it is actually keyed on.
    for (const auto& rl : runtimeLinks)
    {
        if (rl.sAnt && rl.uAnt)
        {
            m_antennasByKey[rl.matrixKey] = {rl.sAnt, rl.uAnt};
        }
    }

    // Cap knobs, read once. Per-entry variant cost measured at ~5 us against
    // ~80 us saved per avoided miss, so coverage -- not cost -- is the limiter.
    static const uint32_t s_capEnv = []() {
        const char* e = std::getenv("MEZ_LT_MULTIBEAM_CAP");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 0u;
    }();
    static const uint32_t s_passEnv = []() {
        const char* e = std::getenv("MEZ_LT_MAX_PASSES");
        return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 0u;
    }();
    if (s_capEnv)
    {
        m_ltMultiBeamCap = s_capEnv;
    }
    if (s_passEnv)
    {
        // Bounded by SB_MAX_BEAMS in three-gpp-channel-model-wgpu.wgsl (the per-thread accumulator
        // array). Links need ~20 beams per 10 ms refresh (the scheduler moves
        // the beam every slot, 20 slots per period); capping below that left
        // most beams un-refreshed and they were then rejected on AGE, which is
        // the measured -12 ms mean staleness.
        m_ltMaxPasses = std::min<uint32_t>(s_passEnv, 32u);
    }

    m_wantedByLink.clear();
    m_ltVariantIndex.clear();
    ++m_slotBuildCount;
    if (std::getenv("MEZ_SLOT_DIAG"))
    {
        std::fprintf(stderr,
                     "[slot-diag] build#%llu slotAnts=%zu specPending=%zu reg=%llu sel=%llu\n",
                     (unsigned long long)m_slotBuildCount,
                     m_slotBeams.size(),
                     m_wantedBeams.size(),
                     (unsigned long long)m_slotRegCount,
                     (unsigned long long)m_slotSelCount);
    }
    if (m_forceBeamVariants && !m_uncachedBeamVariants.empty())
    {
        // Uncached multi-beam sweep (attach): the caller supplied the exact
        // beam set per link; nothing to rank, nothing to top up.
        m_wantedByLink = std::move(m_uncachedBeamVariants);
        m_uncachedBeamVariants.clear();
    }
    else if (SlotDrivenEnabled() && !m_slotBeams.empty())
    {
        // Expand per-antenna intent over the link set. Pairing every published
        // gNB beam with every published UE beam on a real link yields the
        // INTERFERING gNB->UE pairs as well as the serving one, which is what a
        // per-link publish from a single gNB structurally cannot reach.
        for (const auto& ctx : runtimeLinks)
        {
            const auto si = m_slotBeams.find(ctx.sAntId);
            const auto ui = m_slotBeams.find(ctx.uAntId);
            if (si == m_slotBeams.end() || ui == m_slotBeams.end())
            {
                continue;
            }
            auto& perLink = m_wantedByLink[ctx.matrixKey];
            for (const auto& [sW, sH] : si->second)
            {
                for (const auto& [uW, uH] : ui->second)
                {
                    if (perLink.size() >= m_ltMaxPasses)
                    {
                        break;
                    }
                    WantedBeam wb;
                    wb.linkKey = ctx.matrixKey;
                    wb.sW = sW;
                    wb.uW = uW;
                    wb.sWHash = sH;
                    wb.uWHash = uH;
                    perLink.push_back(std::move(wb));
                }
            }
        }
        ++m_slotSelCount;
        m_slotBeams.clear();
    }
    // NOT else-if: the speculative hot set tops up whatever passes the scheduler
    // list left unused, so this can only ever widen coverage, never narrow it.
    // (Skipped for the forced uncached sweep, whose beam set is exact.)
    if (!m_forceBeamVariants && !m_wantedBeams.empty())
    {
        // Rank candidates by use count; a pair asked for only once before the
        // next refresh saves about what it costs, so require >= 2.
        std::vector<std::pair<uint32_t, uint64_t>> ranked;
        ranked.reserve(m_wantedBeams.size());
        for (const auto& [k, wbv] : m_wantedBeams)
        {
            const auto uc = m_beamUseCount.find(k);
            ranked.emplace_back(uc == m_beamUseCount.end() ? 0u : uc->second, k);
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        size_t taken = 0;
        for (const auto& [useCount, mbKey] : ranked)
        {
            if (taken >= m_ltMultiBeamCap)
            {
                break;
            }
            auto wit = m_wantedBeams.find(mbKey);
            if (wit == m_wantedBeams.end())
            {
                continue;
            }
            auto& perLink = m_wantedByLink[wit->second.linkKey];
            if (perLink.size() >= m_ltMaxPasses)
            {
                continue; // this link already has all the passes it can use
            }
            perLink.push_back(wit->second);
            ++taken;
        }
        static const bool s_a1Diag = []() {
            const char* e = std::getenv("MEZ_LT_MULTIBEAM_DIAG");
            return e && e[0] == '1';
        }();
        if (s_a1Diag)
        {
            size_t deepest = 0;
            for (const auto& [lk, v] : m_wantedByLink)
            {
                deepest = std::max(deepest, v.size());
            }
            std::fprintf(stderr,
                         "[MEZ_PRED] registered=%llu used=%llu (%.1f%% precision) "
                         "hits=%llu (%.2f hits per used entry)\n",
                         (unsigned long long)m_varRegistered,
                         (unsigned long long)m_varUsed,
                         m_varRegistered ? 100.0 * double(m_varUsed) / double(m_varRegistered)
                                         : 0.0,
                         (unsigned long long)m_varHits,
                         m_varUsed ? double(m_varHits) / double(m_varUsed) : 0.0);
            std::fprintf(stderr,
                         "[MEZ_A1] candidates=%zu grouped=%zu links, %zu beams, deepest=%zu\n",
                         m_wantedBeams.size(),
                         m_wantedByLink.size(),
                         taken,
                         deepest);
        }
        // Cool the counters; drop candidates that have gone cold.
        for (auto it2 = m_beamUseCount.begin(); it2 != m_beamUseCount.end();)
        {
            it2->second /= 2;
            it2 = (it2->second == 0) ? m_beamUseCount.erase(it2) : std::next(it2);
        }
        for (auto it2 = m_wantedBeams.begin(); it2 != m_wantedBeams.end();)
        {
            it2 = m_beamUseCount.count(it2->first) ? std::next(it2) : m_wantedBeams.erase(it2);
        }
    }

    auto& bucketMap = ws.bucketMap;
    {
        for (size_t i = 0; i < runtimeLinks.size(); ++i)
        {
            const auto& ctx = runtimeLinks[i];
            if (!ctx.sAnt || !ctx.uAnt)
            {
                continue;
            }
            const auto sN = static_cast<uint32_t>(ctx.sAnt->GetNumElems());
            const auto uN = static_cast<uint32_t>(ctx.uAnt->GetNumElems());
            bucketMap[{sN, uN}].push_back(i);
        }
    }
    // -- Sparse variant batching: order each bucket so the links needing the
    // MOST extra beams come first. The links needing variant k are then
    // exactly the prefix [0, count>k), so a variant pass runs a shorter chunk
    // range instead of a dense batch over every link -- no compaction and no
    // index remapping, because all downstream indexing is by position within
    // the bucket. v7 measured the dense form costing ~107 s to serve ~45k
    // evals precisely because it batched all 3747 links to reach ~960.
    if (!m_wantedByLink.empty())
    {
        for (auto& [dims, idxs] : bucketMap)
        {
            std::stable_sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                const auto ia = m_wantedByLink.find(runtimeLinks[a].matrixKey);
                const auto ib = m_wantedByLink.find(runtimeLinks[b].matrixKey);
                const size_t na = (ia == m_wantedByLink.end()) ? 0 : ia->second.size();
                const size_t nb = (ib == m_wantedByLink.end()) ? 0 : ib->second.size();
                return na > nb;
            });
        }
    }

    if (bucketMap.empty())
    {
        return false;
    }

    NS_ABORT_MSG_IF(globalBsAnt == 0 || globalUeAnt == 0,
                    "Global BS/UE antenna counts must be non-zero");
    NS_ABORT_MSG_IF(cells.empty(), "No BS-side cells inferred from cached matrices");
    NS_ABORT_MSG_IF(uts.empty(), "No UT-side terminals inferred from cached matrices");

    ws.nSite = static_cast<uint32_t>(cells.size());
    ws.nUt = static_cast<uint32_t>(uts.size());

    // Assign lspReadIdx for ALL runtimeLinks (used by cluster kernel indexing).
    if (ws.sparse)
    {
        terminalCells.resize(ws.nSite, false);
        AssignSparseSlots(ws, terminalCells);
    }
    else
    {
        ws.nSlots = ws.nSite * ws.nUt;
        for (auto& ctx : runtimeLinks)
        {
            ctx.lspReadIdx = ctx.cid * ws.nUt + ctx.uid;
        }
    }

    if (m_fieldExtent)
    {
        const auto& [eMinX, eMaxX, eMinY, eMaxY] = *m_fieldExtent;
        minX = std::min(minX, eMinX);
        maxX = std::max(maxX, eMaxX);
        minY = std::min(minY, eMinY);
        maxY = std::max(maxY, eMaxY);
    }
    // CRN grid bounds with a margin around the node positions seen above.
    const float margin = 50.f;
    ws.maxXf = std::isfinite(maxX) ? static_cast<float>(maxX + margin) : 1000.f;
    ws.minXf = std::isfinite(minX) ? static_cast<float>(minX - margin) : -1000.f;
    ws.maxYf = std::isfinite(maxY) ? static_cast<float>(maxY + margin) : 1000.f;
    ws.minYf = std::isfinite(minY) ? static_cast<float>(minY - margin) : -1000.f;

    return true;
}

bool
ThreeGppChannelModelWgpuMezzanine::CollectRefreshTopology(RefreshWorkspace& ws)
{
    // Sim-topology adapter over BuildWorkspaceFromDescriptors: sweep the
    // cached channel matrices, classify each node BS/UE by NetDevice type,
    // and resolve every gNB->UE link into a LinkDescriptor. The UT velocity
    // is taken from the cached params (snapshot at params-generation time)
    // to preserve the exact pre-refactor behaviour.

    // Base-station classifier, cached per node id. A node is BS-side when
    // any of its NetDevices' type names mention Gnb/Enb (NR/LTE); works
    // regardless of UE heights (indoor UEs sit at per-floor z).
    std::unordered_map<uint32_t, bool> bsByNodeId;
    auto nodeIsBs = [this, &bsByNodeId](uint32_t nodeId) {
        auto it = bsByNodeId.find(nodeId);
        if (it != bsByNodeId.end())
        {
            return it->second;
        }
        bool isBs = false;
        Ptr<Node> node = NodeList::GetNode(nodeId);
        if (node)
        {
            for (uint32_t d = 0; d < node->GetNDevices() && !isBs; ++d)
            {
                const std::string tn = node->GetDevice(d)->GetInstanceTypeId().GetName();
                isBs = tn.find("Gnb") != std::string::npos || tn.find("Enb") != std::string::npos;
            }
            if (node->GetNDevices() == 0)
            {
                isBs = m_deviceFreeTxNodes.contains(nodeId);
            }
        }
        bsByNodeId.emplace(nodeId, isBs);
        return isBs;
    };

    std::vector<LinkDescriptor> descriptors;
    descriptors.reserve(m_channelMatrixMap.size());

    for (const auto& kv : m_channelMatrixMap)
    {
        const Ptr<ChannelMatrix>& ch = kv.second;
        NS_ABORT_MSG_IF(ch == nullptr, "Null ChannelMatrix in m_channelMatrixMap");

        const uint32_t txNodeId = ch->m_nodeIds.first;
        const uint32_t rxNodeId = ch->m_nodeIds.second;
        const uint32_t txAntId = ch->m_antennaPair.first;
        const uint32_t rxAntId = ch->m_antennaPair.second;

        // The GPU (site, ut) topology models gNB->UE links only. UE-UE and
        // gNB-gNB matrices (e.g. from cross-link or attachment evals) must
        // NOT enter the grid: a UE registered as a "site" corrupts the CRN
        // dimensions and the cid*nUt+uid LSP indexing for every real link.
        // Classify by NetDevice type name rather than height: indoor UEs
        // sit at per-floor heights and defeat a z comparison. Excluded
        // links keep working through the PRX CPU fallbacks.
        // A base station receiving from another base station rides the grid as
        // a terminal of its own: its panel keeps its bearing, its height its
        // own, and the link goes to the port-rich bucket. The parameter tables
        // take the two heights as the CPU does, so the grid draws the same
        // statistics for the link as the host would. The Aerial plane models
        // one base-station panel and one terminal panel only, so it keeps the
        // base-station-to-terminal links alone.
        // A transmitting terminal rides the device as a site of its own when
        // MEZ_GRID_ALL=1; its links go on a sparse link table (see
        // AssignSparseSlots). Otherwise terminal-to-terminal links take the
        // host path.
        const bool rxIsBs = nodeIsBs(rxNodeId);
        if (!nodeIsBs(txNodeId) ? !m_gridAll || m_useAerialBackend : rxIsBs && m_useAerialBackend)
        {
            continue;
        }

        const uint64_t paramsKey = GetKey(txNodeId, rxNodeId);
        auto pit = m_channelParamsMap.find(paramsKey);
        NS_ABORT_MSG_IF(pit == m_channelParamsMap.end(),
                        "Missing channel params for matrix node pair (" << txNodeId << ","
                                                                        << rxNodeId << ")");
        const Ptr<ThreeGppChannelParams> params = DynamicCast<ThreeGppChannelParams>(pit->second);
        NS_ABORT_MSG_IF(params == nullptr, "Cached params are not ThreeGppChannelParams");

        const bool paramsSameDirection =
            params->m_nodeIds.first == txNodeId && params->m_nodeIds.second == rxNodeId;
        const bool paramsReverseDirection =
            params->m_nodeIds.first == rxNodeId && params->m_nodeIds.second == txNodeId;
        NS_ABORT_MSG_IF(!paramsSameDirection && !paramsReverseDirection,
                        "Matrix direction and params direction disagree");

        Ptr<Node> sNode = NodeList::GetNode(txNodeId);
        Ptr<Node> uNode = NodeList::GetNode(rxNodeId);
        NS_ABORT_MSG_IF(sNode == nullptr || uNode == nullptr,
                        "Node not found for cached matrix node pair");
        Ptr<MobilityModel> sMob = sNode->GetObject<MobilityModel>();
        Ptr<MobilityModel> uMob = uNode->GetObject<MobilityModel>();
        NS_ABORT_MSG_IF(sMob == nullptr || uMob == nullptr, "MobilityModel not found");

        auto sAntIt = m_antennaIdToObjectMap.find(txAntId);
        auto uAntIt = m_antennaIdToObjectMap.find(rxAntId);
        NS_ABORT_MSG_IF(sAntIt == m_antennaIdToObjectMap.end() ||
                            uAntIt == m_antennaIdToObjectMap.end(),
                        "Antenna object not registered for cached matrix");

        LinkDescriptor d;
        d.sMob = sMob;
        d.uMob = uMob;
        d.sAnt = sAntIt->second;
        d.uAnt = uAntIt->second;
        d.sIsTerminal = !nodeIsBs(txNodeId);
        d.condition = m_channelConditionModel->GetChannelCondition(sMob, uMob);
        d.uVelocity = paramsSameDirection ? params->m_rxSpeed : params->m_txSpeed;
        // Under wraparound the model hands the channel a copy of the
        // transmitter placed at a virtual, receiver-relative position, and that
        // copy still reports the real node id, so the position cannot be
        // recovered from NodeList. Record it per link. The node table keeps the
        // real position, which is what the shared grid bounds and the antenna
        // orientation want; only the link geometry follows the wrapped one.
        if (m_wraparound)
        {
            // The wrapping is a property of the pair, so ask for this
            // receiver's view of the transmitter instead of reading a position
            // off the node or off whichever handles were recorded last.
            if (auto virt = m_wraparound->GetVirtualMobilityModel(sMob, uMob))
            {
                const Vector wrapped = virt->GetPosition();
                const Vector own = sMob->GetPosition();
                if (std::hypot(wrapped.x - own.x, wrapped.y - own.y) > 1e-6)
                {
                    d.sLocPerLink = wrapped;
                    d.sLocPerLinkValid = true;
                }
            }
        }
        else if (auto epIt = m_linkEndpoints.find(paramsKey); epIt != m_linkEndpoints.end())
        {
            const auto& ep = epIt->second;
            Ptr<const MobilityModel> txMob;
            if (ep.aMob && ep.aMob->GetObject<Node>() &&
                ep.aMob->GetObject<Node>()->GetId() == txNodeId)
            {
                txMob = ep.aMob;
            }
            else if (ep.bMob && ep.bMob->GetObject<Node>() &&
                     ep.bMob->GetObject<Node>()->GetId() == txNodeId)
            {
                txMob = ep.bMob;
            }
            if (txMob)
            {
                const Vector wrapped = txMob->GetPosition();
                const Vector own = sMob->GetPosition();
                if (std::hypot(wrapped.x - own.x, wrapped.y - own.y) > 1e-6)
                {
                    d.sLocPerLink = wrapped;
                    d.sLocPerLinkValid = true;
                }
            }
        }
        m_deviceLinkKeys.insert(MatrixBasedChannelModel::GetKey(txAntId, rxAntId));
        descriptors.push_back(std::move(d));
    }

    // Terminal pairs leave most of a dense site x terminal grid empty and grow
    // it with every terminal that starts transmitting, so they ride a sparse
    // link table instead.
    ws.sparse = m_gridAll && !m_useAerialBackend;
    return BuildWorkspaceFromDescriptors(ws, descriptors);
}

void
ThreeGppChannelModelWgpuMezzanine::AssignSparseSlots(RefreshWorkspace& ws,
                                                     const std::vector<bool>& terminalCells)
{
    auto pairKey = [](const RuntimeLinkCtx& ctx) {
        return (static_cast<uint64_t>(ctx.sNodeId) << 32) | ctx.uNodeId;
    };
    std::unordered_set<uint64_t> live;
    live.reserve(ws.runtimeLinks.size());
    for (const auto& ctx : ws.runtimeLinks)
    {
        live.insert(pairKey(ctx));
    }
    for (auto it = m_sparseSlotOf.begin(); it != m_sparseSlotOf.end();)
    {
        if (live.contains(it->first))
        {
            ++it;
            continue;
        }
        m_sparseSlotKey[it->second] = kFreeSlot;
        it = m_sparseSlotOf.erase(it);
    }
    std::vector<uint32_t> freeSlots;
    for (uint32_t i = 0; i < m_sparseSlotKey.size(); ++i)
    {
        if (m_sparseSlotKey[i] == kFreeSlot)
        {
            freeSlots.push_back(i);
        }
    }
    auto nextFree = freeSlots.begin();
    // runtimeLinks is ordered by (site node, terminal node), so new links take
    // the free slots in a reproducible order.
    for (auto& ctx : ws.runtimeLinks)
    {
        const uint64_t key = pairKey(ctx);
        auto [it, inserted] = m_sparseSlotOf.emplace(key, 0u);
        if (inserted)
        {
            if (nextFree != freeSlots.end())
            {
                it->second = *nextFree++;
            }
            else
            {
                it->second = static_cast<uint32_t>(m_sparseSlotKey.size());
                m_sparseSlotKey.push_back(kFreeSlot);
            }
            m_sparseSlotKey[it->second] = key;
        }
        ctx.lspReadIdx = it->second;
    }

    // Grow the table in steps, so the device buffers are not reallocated (and
    // copied) for every terminal that starts transmitting.
    constexpr uint32_t kSlotStep = 1024;
    const auto used = static_cast<uint32_t>(m_sparseSlotKey.size());
    ws.nSlots = std::max<uint32_t>(kSlotStep, (used + kSlotStep - 1) / kSlotStep * kSlotStep);

    // A base station draws its large-scale parameters from the correlated
    // random fields of its site; a transmitting terminal has none, and its
    // links draw them per link (see slot_normal), as the CPU model does
    // without inter-UE spatial consistency.
    std::vector<uint32_t> crnOf(ws.nSite, kCrnNone);
    ws.nCrnSites = 0;
    for (uint32_t c = 0; c < ws.nSite; ++c)
    {
        if (!terminalCells[c])
        {
            crnOf[c] = ws.nCrnSites++;
        }
    }

    const uint64_t runMix =
        (static_cast<uint64_t>(RngSeedManager::GetSeed()) << 32) ^ RngSeedManager::GetRun();
    ws.slots.assign(ws.nSlots, SlotDescGpu{});
    for (const auto& ctx : ws.runtimeLinks)
    {
        SlotDescGpu& sd = ws.slots[ctx.lspReadIdx];
        sd.site = ctx.cid;
        sd.ut = ctx.uid;
        sd.crn = crnOf[ctx.cid];
        uint64_t h = (pairKey(ctx) ^ (runMix * 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
        sd.seed = static_cast<uint32_t>(h ^ (h >> 32)) | 1u;
        if (ctx.sLocPerLinkValid)
        {
            sd.txLoc[0] = static_cast<float>(ctx.sLocPerLink.x);
            sd.txLoc[1] = static_cast<float>(ctx.sLocPerLink.y);
            sd.txLoc[2] = static_cast<float>(ctx.sLocPerLink.z);
            sd.txLoc[3] = 1.0f;
        }
        if (terminalCells[ctx.cid] && ctx.sMob)
        {
            const Vector v = ctx.sMob->GetVelocity();
            sd.vTx[0] = static_cast<float>(v.x);
            sd.vTx[1] = static_cast<float>(v.y);
            sd.vTx[2] = static_cast<float>(v.z);
        }
        else
        {
            sd.vTx[3] = AppliedShadowingVariate(ctx.condition, ctx.sMob, ctx.uMob);
        }
    }
}

float
ThreeGppChannelModelWgpuMezzanine::AppliedShadowingVariate(Ptr<const ChannelCondition> condition,
                                                           Ptr<const MobilityModel> siteMob,
                                                           Ptr<const MobilityModel> termMob) const
{
    if (!m_channelConditionModel->IsInterUeSpatialConsistencyEnabled() || !condition || !siteMob ||
        !termMob)
    {
        return kNoSfVariate;
    }
    return static_cast<float>(GetAppliedShadowingVariate(condition, siteMob, termMob));
}

bool
ThreeGppChannelModelWgpuMezzanine::RunStaticFastPaths(RefreshWorkspace& ws)
{
    auto& runtimeLinks = ws.runtimeLinks;

    // -- Static-channel fast paths -----------------------------------------
    // For m_updatePeriod=0 (static channel) the cluster parameters (delays,
    // powers, cluster/ray angles) are drawn ONCE and never change.  Re-running
    // the full CRN->LSP->clusterRay->ReadParams pipeline (including an 8+ MB
    // GPU->CPU readback) on every periodic refresh tick is pure waste.
    //
    // Path A -- no beams changed: nothing in the GPU caches is stale. Just
    //   extend the generatedTime stamps on all existing cache entries so
    //   TryGenSpectrumChannelMatrix and GetCachedLongTerm keep returning hits.
    //   Zero GPU work. Return immediately.
    //
    // Path B -- beams changed: skip CRN/LSP/clusterRay/ReadParams/Populate.
    //   Re-run only genChannelMatrixAndLongTermFused (which reads the still-
    //   valid GPU cluster-params buffers from the last full run) and
    //   genSpecBatch to produce fresh reducedPow with the new LT.
    //   Saves the ~8.5 MB readback and the sequential CPU Populate loop on
    //   every UC call where only beam weights have changed.
    const bool clusterParamsFresh = m_gpuClusterParamsFresh && m_updatePeriod.IsZero() &&
                                    runtimeLinks.size() == m_lastRuntimeLinksCount;

    bool anyBeamChanged = false;
    if (clusterParamsFresh)
    {
        for (const auto& rtCtx : runtimeLinks)
        {
            const auto ltIt = m_gpuLongTermMap.find(rtCtx.matrixKey);
            if (ltIt == m_gpuLongTermMap.end())
            {
                anyBeamChanged = true;
                break;
            }
            if (rtCtx.sAnt && rtCtx.uAnt)
            {
                const auto& sBV = rtCtx.sBeamVec.GetSize() ? rtCtx.sBeamVec
                                                           : rtCtx.sAnt->GetBeamformingVectorRef();
                const auto& uBV = rtCtx.uAnt->GetBeamformingVectorRef();
                if (CanonicalBeamHash(*rtCtx.sAnt, rtCtx.sBeamVec) != ltIt->second.sWHash ||
                    CanonicalBeamHash(*rtCtx.uAnt, rtCtx.uBeamVec) != ltIt->second.uWHash ||
                    sBV.GetSize() != ltIt->second.sWSize || uBV.GetSize() != ltIt->second.uWSize)
                {
                    anyBeamChanged = true;
                    break;
                }
            }
        }

        if (!anyBeamChanged)
        {
            // Path A: extend all cache lifetimes, zero GPU work.
            SLS_PHASE_SCOPE("Mez::FastPath_A");
            const Time t = Simulator::Now();
            for (auto& [k, e] : m_gpuChanSpctMap)
            {
                e.generatedTime = t;
            }
            for (auto& [k, e] : m_gpuLongTermMap)
            {
                e.generatedTime = t;
            }
            for (auto& [k, m] : m_channelMatrixMap)
            {
                if (m)
                {
                    m->m_generatedTime = t;
                }
            }
            return true;
        }
        // Path B: fall through -- skipLspCluster=true guards the expensive blocks below.
    }
    ws.skipLspCluster = clusterParamsFresh && anyBeamChanged;
    return false;
}

void
ThreeGppChannelModelWgpuMezzanine::RunLspPipeline(RefreshWorkspace& ws)
{
    auto* gpu = ws.gpu;
    auto& runtimeLinks = ws.runtimeLinks;
    auto& cells = ws.cells;
    auto& uts = ws.uts;
    const uint32_t nSite = ws.nSite;
    const uint32_t nUt = ws.nUt;
    const float maxXf = ws.maxXf;
    const float minXf = ws.minXf;
    const float maxYf = ws.maxYf;
    const float minYf = ws.minYf;
    Ptr<const ParamsTable>& tLos = ws.tLos;
    Ptr<const ParamsTable>& tNlos = ws.tNlos;
    Ptr<const ParamsTable>& tO2i = ws.tO2i;

    // uploadCellParams default nSectorPerSite=3 (for the Phase-1
    // calibration deployment). The ns-3 batch path treats every cell
    // as its own site, so we pass 1 explicitly. Without this nSite_
    // would be set to cells.size()/3, dispatching the LSP kernel over
    // a wrongly-sized grid and writing zeros into the LinkParams buffer.
    gpu->uploadCellParams(cells, /*nSectorPerSite=*/1);
    gpu->uploadUtParams(uts);

    // Force the GPU LOS state to agree with the CPU's ChannelCondition
    // verdict. Without this the GPU samples its own LOS probability via
    // cal_los_prob() and writes whatever it gets into LinkParams.losInd
    // -- which then makes calClusterRay read LSPs from the wrong slot
    // (NLOS instead of LOS) and the threshold filter at the end of the
    // kernel zeros out the cluster set. Mirror the base class's
    // gpuScenario + per-link agreement logic so we only force when the
    // condition is unambiguous.
    uint32_t gpuScenario = 0;
    if (m_scenario == "UMi-StreetCanyon" || m_scenario == "UMi")
    {
        gpuScenario = 1;
    }
    else if (m_scenario == "RMa")
    {
        gpuScenario = 2;
    }
    else if (m_scenario == "InH-OfficeMixed")
    {
        gpuScenario = 3;
    }
    else if (m_scenario == "InH-OfficeOpen")
    {
        gpuScenario = 4;
    }
    int losAgreed = 0;
    int nlosAgreed = 0;
    for (const auto& ctx : runtimeLinks)
    {
        if (ctx.condition->GetLosCondition() == ChannelCondition::LOS)
        {
            ++losAgreed;
        }
        else if (ctx.condition->GetLosCondition() == ChannelCondition::NLOS)
        {
            ++nlosAgreed;
        }
    }
    float forceLosOutdoor = -1.0f;
    if (losAgreed == static_cast<int>(runtimeLinks.size()))
    {
        forceLosOutdoor = 1.0f;
    }
    else if (nlosAgreed == static_cast<int>(runtimeLinks.size()))
    {
        forceLosOutdoor = 0.0f;
    }
    gpu->setSystemLevelConfig(gpuScenario,
                              /*enablePropagationDelay=*/1,
                              /*o2iBldg=*/0,
                              /*o2iCar=*/0,
                              /*forceLosIndoor=*/forceLosOutdoor,
                              forceLosOutdoor);
    gpu->setCenterFrequencyHz(static_cast<float>(m_frequency));

    // -- Scenario-correct LSP-draw parameters --------------------------
    // cal_link_param draws each LSP as cv*sigma + mu. Fill mu/sigma and
    // the sqrt cross-correlation matrices from the CPU-side
    // GetThreeGppTable (which evaluates TR 38.901 Table 7.5-6 for the
    // active scenario, frequency and geometry) instead of relying on
    // SlsChanWgpu's lazy defaults (UMa@3.5GHz marginals + IDENTITY
    // cross-correlation). Slot order in CmnLinkParamsGPU: [0]=LOS,
    // [1]=NLOS, [2]=O2I. Terrestrial Table 7.5-6 entries depend only on
    // scenario + frequency, so one representative link suffices.
    // (tLos/tNlos/tO2i live in the workspace: RunClusterPipeline
    // consumes them again for the small-scale parameter tables.)
    if (!runtimeLinks.empty())
    {
        SelectParamTables(ws);

        CmnLinkParamsGPU clp{};
        // The frequency-dependent ZSD and ZOD terms, evaluated on the device,
        // take the same lower bound on fc as the tables (TR 38.901 Tables
        // 7.5-6 to 7.5-10 notes): 6 GHz for UMa and InH, 2 GHz for UMi.
        double fcLspGHz = m_frequency / 1e9;
        if (m_scenario == "UMa" || m_scenario == "InH-OfficeMixed" ||
            m_scenario == "InH-OfficeOpen")
        {
            fcLspGHz = std::max(fcLspGHz, 6.0);
        }
        else if (m_scenario == "UMi-StreetCanyon" || m_scenario == "UMi")
        {
            fcLspGHz = std::max(fcLspGHz, 2.0);
        }
        clp.lgfc = static_cast<float>(std::log10(fcLspGHz));
        const auto fillSlot = [&clp](uint32_t s, const Ptr<const ParamsTable>& t) {
            clp.mu_lgDS[s] = static_cast<float>(t->m_uLgDS);
            clp.sigma_lgDS[s] = static_cast<float>(t->m_sigLgDS);
            clp.mu_lgASD[s] = static_cast<float>(t->m_uLgASD);
            clp.sigma_lgASD[s] = static_cast<float>(t->m_sigLgASD);
            clp.mu_lgASA[s] = static_cast<float>(t->m_uLgASA);
            clp.sigma_lgASA[s] = static_cast<float>(t->m_sigLgASA);
            clp.mu_lgZSA[s] = static_cast<float>(t->m_uLgZSA);
            clp.sigma_lgZSA[s] = static_cast<float>(t->m_sigLgZSA);
            clp.mu_K[s] = static_cast<float>(t->m_uK);
            clp.sigma_K[s] = static_cast<float>(t->m_sigK);
        };
        fillSlot(0, tLos);
        fillSlot(1, tNlos);
        fillSlot(2, tO2i);
        for (int i = 0; i < 7; ++i)
        {
            for (int j = 0; j < 7; ++j)
            {
                clp.sqrtCorrMatLos[i * 7 + j] = static_cast<float>(tLos->m_sqrtC[i][j]);
            }
        }
        // The tables hold every correlation matrix in the 7-parameter order
        // [SF,K,DS,ASD,ASA,ZSD,ZSA]; the NLOS and O2I ones, which have no
        // K-factor, go to the device without the K row and column.
        constexpr int kNoK[6] = {0, 2, 3, 4, 5, 6};
        for (int i = 0; i < 6; ++i)
        {
            for (int j = 0; j < 6; ++j)
            {
                clp.sqrtCorrMatNlos[i * 6 + j] =
                    static_cast<float>(tNlos->m_sqrtC[kNoK[i]][kNoK[j]]);
                clp.sqrtCorrMatO2i[i * 6 + j] = static_cast<float>(tO2i->m_sqrtC[kNoK[i]][kNoK[j]]);
            }
        }
        gpu->uploadCmnLinkParams(clp);
    }

    // TR 38.901 Table 7.5-6 correlation distances (m) for the CRN grids,
    // per scenario. Order: LOS [SF,K,DS,ASD,ASA,ZSD,ZSA,DT],
    // NLOS/O2I [SF,DS,ASD,ASA,ZSD,ZSA,DT]. Unlisted scenarios (V2V, NTN)
    // currently fall back to UMa distances.
    float corrLos[8] = {37.f, 12.f, 30.f, 18.f, 15.f, 15.f, 15.f, 20.f};
    float corrNlos[7] = {50.f, 40.f, 50.f, 50.f, 50.f, 50.f, 25.f};
    float corrO2i[7] = {7.f, 10.f, 11.f, 17.f, 25.f, 25.f, 20.f};
    if (m_scenario == "UMi-StreetCanyon" || m_scenario == "UMi")
    {
        const float l[8] = {10.f, 15.f, 7.f, 8.f, 8.f, 12.f, 12.f, 12.f};
        const float n[7] = {13.f, 10.f, 10.f, 9.f, 10.f, 10.f, 15.f};
        const float o[7] = {7.f, 10.f, 11.f, 17.f, 25.f, 25.f, 15.f};
        std::copy(std::begin(l), std::end(l), corrLos);
        std::copy(std::begin(n), std::end(n), corrNlos);
        std::copy(std::begin(o), std::end(o), corrO2i);
    }
    else if (m_scenario == "RMa")
    {
        const float l[8] = {37.f, 40.f, 50.f, 25.f, 35.f, 15.f, 15.f, 40.f};
        const float n[7] = {120.f, 36.f, 30.f, 40.f, 50.f, 50.f, 40.f};
        std::copy(std::begin(l), std::end(l), corrLos);
        std::copy(std::begin(n), std::end(n), corrNlos);
        std::copy(std::begin(n), std::end(n), corrO2i);
    }
    else if (m_scenario == "InH-OfficeMixed" || m_scenario == "InH-OfficeOpen")
    {
        const float l[8] = {10.f, 4.f, 8.f, 7.f, 5.f, 4.f, 4.f, 10.f};
        const float n[7] = {6.f, 5.f, 3.f, 3.f, 4.f, 4.f, 10.f};
        std::copy(std::begin(l), std::end(l), corrLos);
        std::copy(std::begin(n), std::end(n), corrNlos);
        std::copy(std::begin(n), std::end(n), corrO2i);
    }

    // InterUeSpatialConsistency=false (the CPU model's default): draw the LSP
    // normals independently per link instead of from the spatially correlated
    // random fields. A zero correlation distance makes the CRN fill kernel skip
    // the smoothing, so every grid pixel (>= 1 m) carries an independent draw.
    gpu->setIndependentLsp(!m_channelConditionModel->IsInterUeSpatialConsistencyEnabled());
    gpu->setSmallScaleFields(
        m_channelConditionModel->IsInterUeSpatialConsistencyEnabled(),
        static_cast<float>(GetClusterCorrelationDistance(ChannelCondition::LOS, false)),
        static_cast<float>(GetClusterCorrelationDistance(ChannelCondition::NLOS, false)),
        static_cast<float>(GetClusterCorrelationDistance(ChannelCondition::NLOS, true)));
    if (!m_channelConditionModel->IsInterUeSpatialConsistencyEnabled())
    {
        std::fill(std::begin(corrLos), std::end(corrLos), 0.0f);
        std::fill(std::begin(corrNlos), std::end(corrNlos), 0.0f);
        std::fill(std::begin(corrO2i), std::end(corrO2i), 0.0f);
    }
    gpu->setCrnSiteCount(ws.sparse ? std::max<uint32_t>(ws.nCrnSites, 1u) : 0u);
    // With inter-UE spatial consistency the CPU model draws the large-scale
    // parameters of a site's links from fields keyed by the channel condition
    // model, which gives co-located cells one key (SiteConsistentLargeScale):
    // their links to a terminal then share the parameters. Give such cells one
    // device field as well. Independent draws (consistency off) share nothing.
    {
        std::vector<uint32_t> fieldOf;
        if (m_channelConditionModel->IsInterUeSpatialConsistencyEnabled())
        {
            const uint32_t nLogical = ws.sparse ? ws.nCrnSites : ws.nSite;
            fieldOf.assign(nLogical, 0u);
            std::vector<bool> seen(nLogical, false);
            std::unordered_map<uint32_t, uint32_t> fieldOfKey;
            for (const auto& ctx : runtimeLinks)
            {
                const uint32_t logical = ws.sparse ? ws.slots[ctx.lspReadIdx].crn : ctx.cid;
                if (logical >= nLogical || seen[logical] || !ctx.sMob)
                {
                    continue;
                }
                seen[logical] = true;
                const uint32_t key = m_channelConditionModel->GetSiteFieldKey(ctx.sMob);
                fieldOf[logical] =
                    fieldOfKey.try_emplace(key, static_cast<uint32_t>(fieldOfKey.size()))
                        .first->second;
            }
            // A site no link reached keeps a field of its own.
            for (uint32_t l = 0; l < nLogical; ++l)
            {
                if (!seen[l])
                {
                    fieldOf[l] = static_cast<uint32_t>(fieldOfKey.size());
                    fieldOfKey.emplace(0x80000000u | l, fieldOf[l]);
                }
            }
        }
        gpu->setCrnFieldMap(std::move(fieldOf));
    }
    mezPrintMem("pre-CRN");
    {
        SLS_PHASE_SCOPE("Mez::GenerateCRN");
        gpu->generateCRN(maxXf, minXf, maxYf, minYf, corrLos, corrNlos, corrO2i);
    }
    mezPrintMem("post-CRN");
    {
        SLS_PHASE_SCOPE("Mez::CalLinkParam");
        // LOS-condition sync: the ns-3 channel-condition model already
        // decided LOS/NLOS per link (and the CPU pathloss uses it). Write
        // those states into LinkParams.losInd and disable the kernel's own
        // independent draw -- otherwise ~2P(1-P) of links get LOS pathloss
        // with NLOS fading (or vice versa), which cost outdoor serving
        // links their boresight LOS ray (~-10 dB median, heavy left tail).
        // Opt out with MEZ_LOSSYNC=0.
        static const bool losSync = []() {
            const char* e = std::getenv("MEZ_LOSSYNC");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (losSync)
        {
            std::vector<uint32_t> losInd(ws.nSlots, 0u);
            for (const auto& ctx : runtimeLinks)
            {
                if (ctx.condition &&
                    ctx.condition->GetLosCondition() == ChannelCondition::LosConditionValue::LOS)
                {
                    losInd[ctx.lspReadIdx] = 1u;
                }
            }
            gpu->uploadLosOverride(losInd);
        }
        // The link table. The dense grid needs one only for per-link
        // transmitter positions and, with inter-UE spatial consistency, for
        // the shadow fading variate of each link; otherwise nothing is
        // uploaded and the kernel keeps using the cell's own position and its
        // own SF field.
        if (ws.sparse)
        {
            gpu->setSlotTable(ws.slots, true);
        }
        else
        {
            std::vector<SlotDescGpu> table;
            for (const auto& ctx : runtimeLinks)
            {
                const float sf = AppliedShadowingVariate(ctx.condition, ctx.sMob, ctx.uMob);
                if (!ctx.sLocPerLinkValid && sf == kNoSfVariate)
                {
                    continue;
                }
                if (table.empty())
                {
                    table.resize(ws.nSlots);
                }
                SlotDescGpu& sd = table.at(ctx.lspReadIdx);
                sd.vTx[3] = sf;
                if (ctx.sLocPerLinkValid)
                {
                    sd.txLoc[0] = static_cast<float>(ctx.sLocPerLink.x);
                    sd.txLoc[1] = static_cast<float>(ctx.sLocPerLink.y);
                    sd.txLoc[2] = static_cast<float>(ctx.sLocPerLink.z);
                    sd.txLoc[3] = 1.0f;
                }
            }
            gpu->setSlotTable(table, false);
        }
        gpu->calLinkParam(nSite,
                          nUt,
                          1,
                          maxXf,
                          minXf,
                          maxYf,
                          minYf,
                          /*updatePL=*/true,
                          /*updateAllLSPs=*/true,
                          /*updateLos=*/!losSync,
                          /*updateOptionalPL=*/false,
                          gpu->nX(),
                          gpu->nY());
    }
}

void
ThreeGppChannelModelWgpuMezzanine::SelectParamTables(RefreshWorkspace& ws) const
{
    if (ws.runtimeLinks.empty())
    {
        return;
    }
    const auto& repCtx = ws.runtimeLinks.front();
    auto condLos = CreateObject<ChannelCondition>();
    condLos->SetLosCondition(ChannelCondition::LOS);
    auto condNlos = CreateObject<ChannelCondition>();
    condNlos->SetLosCondition(ChannelCondition::NLOS);

    ws.tLos = GetThreeGppTable(repCtx.sMob, repCtx.uMob, condLos);
    ws.tNlos = GetThreeGppTable(repCtx.sMob, repCtx.uMob, condNlos);
    // The O2I column only exists for UMa/UMi/RMa (InH asserts on o2i;
    // V2V/NTN have no O2I table). Reuse NLOS for the others -- the
    // O2I slot is only read for links the condition model marked O2I,
    // which cannot happen in those scenarios.
    ws.tO2i = ws.tNlos;
    if (m_scenario == "UMa" || m_scenario == "UMi-StreetCanyon" || m_scenario == "RMa")
    {
        auto condO2i = CreateObject<ChannelCondition>();
        condO2i->SetLosCondition(ChannelCondition::NLOS);
        condO2i->SetO2iCondition(ChannelCondition::O2I);
        ws.tO2i = GetThreeGppTable(repCtx.sMob, repCtx.uMob, condO2i);
    }
}

void
ThreeGppChannelModelWgpuMezzanine::UploadSmallScaleInputs(RefreshWorkspace& ws) const
{
    auto* gpu = ws.gpu;
    auto& antCfgs = ws.antCfgs;
    auto& antThetaFlat = ws.antThetaFlat;
    auto& antPhiFlat = ws.antPhiFlat;
    auto& cellsSS = ws.cellsSS;
    auto& utsSS = ws.utsSS;
    const uint32_t globalBsAnt = ws.globalBsAnt;
    const uint32_t globalUeAnt = ws.globalUeAnt;
    const Ptr<const ParamsTable>& tLos = ws.tLos;
    const Ptr<const ParamsTable>& tNlos = ws.tNlos;
    const Ptr<const ParamsTable>& tO2i = ws.tO2i;
    // OFDM-grid config (subcarrier spacing, FFT size, PRB/PRBG count, snapshots
    // per slot). These parameters ONLY feed generateCIR/generateCFR/
    // generateCFRBatched/readFreqChanPrbg (the standalone CFR-export + HDF5-dump
    // tooling in three-gpp-channel-model-wgpu.cc) and the corresponding CIR/CFR WGSL kernels --
    // NONE of which the mezzanine data plane dispatches. The LIVE per-RB channel
    // grid is derived per request from the ns-3 spectrum model (m_batchRbFreqs, the
    // actual subcarrier frequencies for the current bandwidth/numerology) and fed to
    // the batch PSD kernel; it does NOT read these. So they carry no bandwidth/
    // numerology dependence in normal operation -- they are representative defaults
    // (20 MHz, 15 kHz SCS grid) kept only for the CFR-export tool. lambda0 (below)
    // and the three disable flags DO reach the live kernels and are set correctly.
    constexpr float kCfrExportScSpacingHz = 15000.0f; // 15 kHz base SCS (export only)
    constexpr uint32_t kCfrExportFftSize = 4096;      // export only
    constexpr uint32_t kCfrExportNPrb = 106;          // 20 MHz @ 15 kHz (export only)
    const uint32_t nSnapshots = 14;                   // symbols/slot (export only)
    const uint32_t nPrbg = 53;                        // PRB groups (export only)

    gpu->uploadSmallScaleConfig(
        kCfrExportScSpacingHz,
        kCfrExportFftSize,
        kCfrExportNPrb,
        nPrbg,
        nSnapshots,
        0,
        0,
        0,
        0,
        static_cast<float>(3.0e8 / m_frequency /* 3e8 matches the CPU model's lambda */));

    gpu->uploadAntPanelConfigs(antCfgs, antThetaFlat, antPhiFlat);

    SsCmnParams ss{};
    ss.lambda_0 = static_cast<float>(3.0e8 / m_frequency /* 3e8 matches the CPU model's lambda */);
    ss.lgfc = static_cast<float>(std::log10(m_frequency / 1e9));

    // -- Table-driven small-scale parameters ---------------------------
    // Fill every per-condition Table 7.5-6 field from the CPU-side
    // ParamsTable fetched above (tLos/tNlos/tO2i), replacing the previous
    // hand-coded UMa/UMi/RMa branches. This makes every scenario the CPU
    // model supports (incl. InH-Office*, V2V, NTN) flow through to the
    // GPU small-scale pipeline without per-scenario code here.
    // Slot order here is the mezzanine's pre-swap convention
    // [0]=NLOS, [1]=LOS, [2]=O2I; the swapLN() below converts to the
    // kernel's [0]=LOS, [1]=NLOS, [2]=O2I.
    NS_ABORT_MSG_UNLESS(tLos && tNlos && tO2i,
                        "UpdateChannel ran with no runtime links; cannot derive "
                        "scenario tables");
    const auto fillSs = [&ss](uint32_t s, const Ptr<const ParamsTable>& t) {
        ss.mu_lgDS[s] = static_cast<float>(t->m_uLgDS);
        ss.sigma_lgDS[s] = static_cast<float>(t->m_sigLgDS);
        ss.mu_lgASD[s] = static_cast<float>(t->m_uLgASD);
        ss.sigma_lgASD[s] = static_cast<float>(t->m_sigLgASD);
        ss.mu_lgASA[s] = static_cast<float>(t->m_uLgASA);
        ss.sigma_lgASA[s] = static_cast<float>(t->m_sigLgASA);
        ss.mu_lgZSA[s] = static_cast<float>(t->m_uLgZSA);
        ss.sigma_lgZSA[s] = static_cast<float>(t->m_sigLgZSA);
        ss.mu_K[s] = static_cast<float>(t->m_uK);
        ss.sigma_K[s] = static_cast<float>(t->m_sigK);
        ss.nCluster[s] = t->m_numOfCluster;
        ss.nRayPerCluster[s] = t->m_raysPerCluster;
        ss.r_tao[s] = static_cast<float>(t->m_rTau);
        // ParamsTable stores cDS in seconds; the kernel expects nanoseconds.
        ss.C_DS[s] = static_cast<float>(t->m_cDS * 1e9);
        ss.C_ASD[s] = static_cast<float>(t->m_cASD);
        ss.C_ASA[s] = static_cast<float>(t->m_cASA);
        ss.C_ZSA[s] = static_cast<float>(t->m_cZSA);
        ss.xi[s] = static_cast<float>(t->m_perClusterShadowingStd);
        ss.mu_XPR[s] = static_cast<float>(t->m_uXpr);
        ss.sigma_XPR[s] = static_cast<float>(t->m_sigXpr);
    };
    fillSs(0, tNlos);
    fillSs(1, tLos);
    fillSs(2, tO2i);

    // delta_tau (excess-delay) lognormal mu/sigma, 3GPP TR 38.901 Table 7.6.9-1,
    // selected by the ACTIVE scenario. delta_tau is a per-SCENARIO parameter, not
    // per-condition, so ALL condition slots get the same value. The previous code
    // filled the array in a fixed [UMi,UMa,RMa] SCENARIO order while the WGSL reads
    // it by CONDITION index (lsp_idx) and swapLN() reorders slots [0]<->[1] -- so a
    // UMa NLOS link read UMi's delta_tau. Filling every condition slot with the
    // active scenario's value makes the read correct for LOS/NLOS/O2I and turns the
    // swapLN below into a harmless no-op. Only NLOS/O2I actually use it (LOS
    // delta_tau = 0 per Eq. 7.6-44). NOTE: delta_tau is an ABSOLUTE excess delay --
    // the per-link minimum delay is subtracted before the channel matrix, so this
    // does not change the CFR shape / MIMO SINR; the fix is indexing correctness.
    float muDT = -7.4f; // UMa
    float sigDT = 0.2f;
    if (m_scenario == "UMi-StreetCanyon" || m_scenario == "UMi")
    {
        muDT = -7.5f;
        sigDT = 0.5f;
    }
    else if (m_scenario == "RMa")
    {
        muDT = -8.33f;
        sigDT = 0.26f;
    }
    // InH / others keep the UMa default (delta_tau is normalized out regardless).
    for (int s = 0; s < 3; ++s)
    {
        ss.mu_lgDT[s] = muDT;
        ss.sigma_lgDT[s] = sigDT;
    }

    // 3GPP TR 38.901 Table 7.5-4 scaling constants C_phi / C_theta, keyed by the
    // scenario's number of clusters (mirrors ThreeGppChannelModel::cNlosTablePhi /
    // cNlosTableTheta and CalculateCphi/CalculateCtheta). These were hard-coded to
    // 1.0, which made the GPU cluster azimuth/zenith spread ~C_phi times TOO WIDE
    // (UMa NLOS: 1.289x) -- measured as a robust +20..30% AOD-spread excess vs the
    // CPU over 11k forced-NLOS links (angAB) and a +1.86 dB NLOS SINR gap. The
    // uploaded values are the UNSCALED base; the WGSL applies the LOS Rician
    // K-factor (Eq 7.5-10 / 7.5-15) on top for LOS links, so these stay base
    // (NLOS-table) values -- O2I, like the CPU, takes the base with no K-scaling.
    ss.C_phi_NLOS = static_cast<float>(MezClusterCphi(tNlos->m_numOfCluster));
    ss.C_phi_LOS = static_cast<float>(MezClusterCphi(tLos->m_numOfCluster));
    ss.C_phi_O2I = static_cast<float>(MezClusterCphi(tO2i->m_numOfCluster));
    ss.C_theta_NLOS = static_cast<float>(MezClusterCtheta(tNlos->m_numOfCluster));
    ss.C_theta_LOS = static_cast<float>(MezClusterCtheta(tLos->m_numOfCluster));
    ss.C_theta_O2I = static_cast<float>(MezClusterCtheta(tO2i->m_numOfCluster));

    // nSubCluster + subcluster ray indices (from CUDA reference)
    ss.nSubCluster = 3;
    ss.nUeAnt = globalUeAnt;
    ss.nBsAnt = globalBsAnt;
    // 3GPP TR 38.901 Table 7.5-5 subcluster ray indices (per-cluster)
    // Cluster 0: 10 subclusters {0..7, 18, 19}, Cluster 1: 6 subclusters {8..11, 16, 17},
    // Cluster 2: 4 subclusters {12..15}
    static constexpr unsigned short sub0[10] = {0, 1, 2, 3, 4, 5, 6, 7, 18, 19};
    static constexpr unsigned short sub1[6] = {8, 9, 10, 11, 16, 17};
    static constexpr unsigned short sub2[4] = {12, 13, 14, 15};
    std::copy(std::begin(sub0), std::end(sub0), ss.raysInSubCluster0);
    std::copy(std::begin(sub1), std::end(sub1), ss.raysInSubCluster1);
    std::copy(std::begin(sub2), std::end(sub2), ss.raysInSubCluster2);
    ss.raysInSubClusterSizes[0] = 10;
    ss.raysInSubClusterSizes[1] = 6;
    ss.raysInSubClusterSizes[2] = 4;

    static constexpr float rayOffsets[20] = {0.0447f,  -0.0447f, 0.1413f,  -0.1413f, 0.2492f,
                                             -0.2492f, 0.3715f,  -0.3715f, 0.5129f,  -0.5129f,
                                             0.6797f,  -0.6797f, 0.8844f,  -0.8844f, 1.1481f,
                                             -1.1481f, 1.5195f,  -1.5195f, 2.1551f,  -2.1551f};
    std::copy(std::begin(rayOffsets), std::end(rayOffsets), ss.RayOffsetAngles);

    // The mezzanine populates per-condition fields in [NLOS, LOS, O2I]
    // order (see comment at line ~593 "[0]=NLOS, [1]=LOS, [2]=O2I").
    // The WGSL kernel however indexes via
    //   lsp_idx = select(select(1u, 0u, lk.losInd != 0u), 2u, isO2i)
    // which maps LOS=0, NLOS=1, O2I=2 -- i.e. slot 0 and slot 1 are
    // swapped relative to the mezzanine's intent. Without this fix, LOS
    // links read NLOS LSP parameters and vice versa; for the
    // AlwaysLosChannelConditionModel bench that meant the kernel ran
    // with totally wrong DS/K-factor priors and produced nCluster=0
    // for every link, tripping a downstream vector[0] assertion in
    // ThreeGppChannelModel.
    // Swap slots [0]<->[1] for every per-condition array so the WGSL
    // sees the right value for each lsp_idx.
    auto swapLN = [](auto& arr) { std::swap(arr[0], arr[1]); };
    swapLN(ss.mu_lgDS);
    swapLN(ss.sigma_lgDS);
    swapLN(ss.mu_lgASD);
    swapLN(ss.sigma_lgASD);
    swapLN(ss.mu_lgASA);
    swapLN(ss.sigma_lgASA);
    swapLN(ss.mu_lgZSA);
    swapLN(ss.sigma_lgZSA);
    swapLN(ss.mu_K);
    swapLN(ss.sigma_K);
    swapLN(ss.mu_XPR);
    swapLN(ss.sigma_XPR);
    swapLN(ss.mu_lgDT);
    swapLN(ss.sigma_lgDT);
    swapLN(ss.nCluster);
    swapLN(ss.nRayPerCluster);
    swapLN(ss.r_tao);
    swapLN(ss.C_DS);
    swapLN(ss.C_ASD);
    swapLN(ss.C_ASA);
    swapLN(ss.C_ZSA);
    swapLN(ss.xi);

    gpu->uploadCmnLinkParamsSmallScale(ss);
    gpu->uploadCellParamsSS(cellsSS);
    gpu->uploadUtParamsSS(utsSS);
}

void
ThreeGppChannelModelWgpuMezzanine::RunClusterPipeline(RefreshWorkspace& ws)
{
    auto* gpu = ws.gpu;
    auto& runtimeLinks = ws.runtimeLinks;
    auto& antCfgs = ws.antCfgs;
    auto& bucketMap = ws.bucketMap;
    const uint32_t nSite = ws.nSite;
    const uint32_t nUt = ws.nUt;
    UploadSmallScaleInputs(ws);

    // -- Spatial consistency (TR 38.901 7.6.3.2 procedure A) -------------
    // Links that moved less than the consistency threshold since their
    // params were generated keep their cluster/ray realization: the
    // cluster kernel skips them (preserving packed per-ray XPR / coupling
    // / phases that exist only on-GPU), and after the kernel the host
    // drifts their cluster-level delays/powers/angles via the base-class
    // procedure-A update and shifts the per-ray angles by the per-cluster
    // deltas. Opt out with MEZ_SC=0.
    static const bool scEnv = []() {
        const char* e = std::getenv("MEZ_SC");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    // Procedure A: an update evolves the existing realization rather than
    // redrawing it, as the base model does, so this follows unconditionally
    // and only the environment switch turns it off.
    const bool scEnabled = scEnv;
    std::vector<uint32_t> scSkipMask(ws.nSlots, 0u);
    std::vector<const RuntimeLinkCtx*> scDriftLinks;
    // MEZ_SC_LOG=1: per refresh, why links were NOT drifted (regenerated).
    static const bool s_scLog = []() {
        const char* e = std::getenv("MEZ_SC_LOG");
        return e && e[0] == '1';
    }();
    size_t scNoParams = 0;
    size_t scIdxMismatch = 0;
    size_t scCondChanged = 0;
    size_t scMoved = 0;
    size_t scKept = 0;
    size_t scStatic = 0;
    if (scEnabled)
    {
        std::unordered_set<uint64_t> seenParams;
        for (const auto& ctx : runtimeLinks)
        {
            if (!ctx.condition || !ctx.sMob || !ctx.uMob)
            {
                continue;
            }
            auto pit = m_channelParamsMap.find(ctx.paramsKey);
            if (pit == m_channelParamsMap.end())
            {
                ++scNoParams;
                continue;
            }
            auto prev = DynamicCast<ThreeGppChannelParams>(pit->second);
            if (!prev || prev->m_reducedClusterNumber == 0)
            {
                ++scNoParams;
                continue;
            }
            // The preserved GPU slot must be the same one that produced
            // these params; a topology change invalidates the alignment.
            auto idxIt = m_prevLspReadIdx.find(ctx.paramsKey);
            if (idxIt == m_prevLspReadIdx.end() || idxIt->second != ctx.lspReadIdx)
            {
                ++scIdxMismatch;
                continue;
            }
            if (prev->m_losCondition != ctx.condition->GetLosCondition() ||
                prev->m_o2iCondition != ctx.condition->GetO2iCondition())
            {
                ++scCondChanged;
                continue;
            }
            // Endpoint displacement below the procedure-A threshold (the
            // canonical ordering matches Populate: min node id first).
            Ptr<MobilityModel> aMob = ctx.sMob;
            Ptr<MobilityModel> bMob = ctx.uMob;
            if (ctx.sNodeId > ctx.uNodeId)
            {
                std::swap(aMob, bMob);
            }
            const Vector pa = aMob->GetPosition();
            const Vector pb = bMob->GetPosition();
            const double da =
                std::hypot(pa.x - prev->m_lastPositionFirst.x, pa.y - prev->m_lastPositionFirst.y);
            const double db = std::hypot(pb.x - prev->m_lastPositionSecond.x,
                                         pb.y - prev->m_lastPositionSecond.y);
            if (std::max(da, db) > 1.0)
            {
                ++scMoved;
                continue;
            }
            ++scKept;
            // Endpoints that did not move keep their realization unchanged, as
            // in ThreeGppChannelModel::ChannelUpdateNeeded; a terminal that only
            // reports a velocity (fast fading of a static terminal) fades
            // through the Doppler term, not through the procedure A drift.
            if (std::max(da, db) < kNoDisplacementEpsMeters)
            {
                ++scStatic;
                scSkipMask[ctx.lspReadIdx] = 2u;
                continue;
            }
            scSkipMask[ctx.lspReadIdx] = 1u;
            if (seenParams.insert(ctx.paramsKey).second)
            {
                scDriftLinks.push_back(&ctx);
            }
        }
        if (s_scLog)
        {
            std::fprintf(stderr,
                         "[MEZ_SC] t=%.4f links=%zu grid=%ux%u kept=%zu (static=%zu) regen: "
                         "noParams=%zu slotMismatch=%zu condChanged=%zu moved>1m=%zu\n",
                         Simulator::Now().GetSeconds(),
                         runtimeLinks.size(),
                         unsigned(nSite),
                         unsigned(nUt),
                         scKept,
                         scStatic,
                         scNoParams,
                         scIdxMismatch,
                         scCondChanged,
                         scMoved);
        }
    }
    // A slot no link uses is never read: leave it alone rather than drawing it
    // afresh at every refresh, which with the spatial fields costs thousands
    // of field samples per slot.
    {
        std::vector<bool> used(ws.nSlots, false);
        for (const auto& ctx : runtimeLinks)
        {
            if (ctx.lspReadIdx < ws.nSlots)
            {
                used[ctx.lspReadIdx] = true;
            }
        }
        for (uint32_t i = 0; i < ws.nSlots; ++i)
        {
            if (!used[i])
            {
                scSkipMask[i] = 3u;
            }
        }
    }
    m_lastClusterDraws =
        static_cast<uint32_t>(std::count(scSkipMask.begin(), scSkipMask.end(), 0u));
    gpu->uploadClusterSkipMask(scSkipMask);
    ws.scSkipMask = std::move(scSkipMask);

    // Run calClusterRay once for the full grid (antenna-independent).
    {
        SLS_PHASE_SCOPE("Mez::SmallScaleKernels");
        {
            SLS_PHASE_SCOPE("Mez::CalClusterRay");
            gpu->calClusterRay(nSite, nUt, static_cast<float>(Simulator::Now().GetSeconds()));
        }
    }
    mezPrintMem("post-SSKernels");

    // Apply the host-side procedure-A drift for preserved links, then
    // push the drifted cluster data back to the GPU (the subsequent
    // ReadParams sees the drifted values, so Populate adopts them).
    // MEZ_SC_GPU (default 1): the procedure-A update runs on the GPU from the
    // resident per-link state (drift_cluster_kernel + on-device ray shift);
    // no per-link host work or write-back. MEZ_SC_GPU=0 keeps the host
    // reference path below. MEZ_SC_AUDIT=<n>: run the host update on a copy
    // of the first n drifted links and compare with the GPU result at
    // read-back (max |delta| of delays, powers, angles).
    static const bool s_scGpu = []() {
        const char* e = std::getenv("MEZ_SC_GPU");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    static const int s_scAudit = []() {
        const char* e = std::getenv("MEZ_SC_AUDIT");
        return e ? std::atoi(e) : 0;
    }();
    if (!scDriftLinks.empty() && s_scGpu)
    {
        SLS_PHASE_SCOPE("Mez::ScDriftGpu");
        if (s_scAudit > 0)
        {
            int n = 0;
            for (const auto* pctx : scDriftLinks)
            {
                if (n++ >= s_scAudit)
                {
                    break;
                }
                auto params =
                    DynamicCast<ThreeGppChannelParams>(m_channelParamsMap[pctx->paramsKey]);
                if (!params)
                {
                    continue;
                }
                // Host reference on the live params object (it is rebuilt from
                // the GPU read-back afterwards); keep plain copies of the
                // drifted vectors for the comparison.
                Ptr<MobilityModel> aMob = pctx->sMob;
                Ptr<MobilityModel> bMob = pctx->uMob;
                if (pctx->sNodeId > pctx->uNodeId)
                {
                    std::swap(aMob, bMob);
                }
                UpdateChannelParameters(params, pctx->condition, aMob, bMob);
                ScAuditRef ref;
                ref.nClus = params->m_reducedClusterNumber;
                ref.delay = params->m_delay;
                ref.power = params->m_clusterPower;
                ref.angle = params->m_angle;
                m_scAuditRef[pctx->paramsKey] = std::move(ref);
            }
        }
        auto dcorOf = [](const Ptr<const ParamsTable>& t) {
            return t ? static_cast<float>(t->m_perClusterRayDcorDistance) : 1.0f;
        };
        gpu->driftClustersGpu(static_cast<float>(Simulator::Now().GetSeconds()),
                              nSite,
                              nUt,
                              dcorOf(ws.tLos),
                              dcorOf(ws.tNlos),
                              dcorOf(ws.tO2i));
    }
    else if (!scDriftLinks.empty())
    {
        SLS_PHASE_SCOPE("Mez::ScDrift");
        std::vector<DriftEntryGpu> driftEntries;
        driftEntries.reserve(scDriftLinks.size());
        auto wrapDelta = [](double d) {
            while (d > 180.0)
            {
                d -= 360.0;
            }
            while (d < -180.0)
            {
                d += 360.0;
            }
            return static_cast<float>(d);
        };
        for (const auto* pctx : scDriftLinks)
        {
            auto params = DynamicCast<ThreeGppChannelParams>(m_channelParamsMap[pctx->paramsKey]);
            if (!params)
            {
                continue;
            }
            const Double2DVector oldAngles = params->m_angle;
            Ptr<MobilityModel> aMob = pctx->sMob;
            Ptr<MobilityModel> bMob = pctx->uMob;
            if (pctx->sNodeId > pctx->uNodeId)
            {
                std::swap(aMob, bMob);
            }
            UpdateChannelParameters(params, pctx->condition, aMob, bMob);

            const uint32_t nc = std::min<uint32_t>(params->m_reducedClusterNumber, MAX_CLUSTERS);
            DriftEntryGpu de{};
            de.linkIdx = pctx->lspReadIdx;
            ClusterParamsGpu cp{};
            cp.nCluster = nc;
            cp.nRayPerCluster = 20u; // all supported scenarios use 20 rays
            cp.strongest2clustersIdx[0] = params->m_cluster1st;
            cp.strongest2clustersIdx[1] = params->m_cluster2nd;
            for (uint32_t c = 0; c < nc; ++c)
            {
                de.dAOA[c] = wrapDelta(params->m_angle[AOA_INDEX][c] - oldAngles[AOA_INDEX][c]);
                de.dAOD[c] = wrapDelta(params->m_angle[AOD_INDEX][c] - oldAngles[AOD_INDEX][c]);
                de.dZOA[c] = wrapDelta(params->m_angle[ZOA_INDEX][c] - oldAngles[ZOA_INDEX][c]);
                de.dZOD[c] = wrapDelta(params->m_angle[ZOD_INDEX][c] - oldAngles[ZOD_INDEX][c]);
                cp.delays[c] = static_cast<float>(params->m_delay[c] * 1e9); // s -> ns
                cp.powers[c] = static_cast<float>(params->m_clusterPower[c]);
                cp.phinAoA[c] = static_cast<float>(params->m_angle[AOA_INDEX][c]);
                cp.phinAoD[c] = static_cast<float>(params->m_angle[AOD_INDEX][c]);
                cp.thetanZOA[c] = static_cast<float>(params->m_angle[ZOA_INDEX][c]);
                cp.thetanZOD[c] = static_cast<float>(params->m_angle[ZOD_INDEX][c]);
            }
            gpu->writeClusterParams(pctx->lspReadIdx, cp);
            driftEntries.push_back(de);
        }
        gpu->driftPackedAngles(driftEntries);
    }

    NS_LOG_DEBUG("UpdateChannel uploaded "
                 << nSite << " cells, " << nUt << " UEs, " << antCfgs.size() << " antenna panels, "
                 << runtimeLinks.size() << " total links across " << bucketMap.size()
                 << " buckets");
}

void
ThreeGppChannelModelWgpuMezzanine::ReadbackClusterParams(RefreshWorkspace& ws)
{
    auto* gpu = ws.gpu;
    const uint32_t nSite = ws.nSite;
    const uint32_t nUt = ws.nUt;
    auto& linkParams = ws.linkParams;
    auto& clusterParams = ws.clusterParams;
    auto& xprFlat = ws.xprFlat;
    auto& phiNmAoaFlat = ws.phiNmAoaFlat;
    auto& phiNmAodFlat = ws.phiNmAodFlat;
    auto& thetaNmZoaFlat = ws.thetaNmZoaFlat;
    auto& thetaNmZodFlat = ws.thetaNmZodFlat;
    auto& rndpFlat = ws.rndpFlat;

    // Read antenna-independent params once (full [nSite x nUt] grid).
    // (The readback vectors live in the workspace so Path B can skip this
    //  section while the Populate else-branch can still reference them.)
    //
    // Compact read: only transfer clusterParamsBuf_ (282 KB for ring-3),
    // not clusterOutputsBuf_ (8.2 MB packed per-ray angles/XPR).
    // The per-ray arrays (m_rayAoaRadian etc.) are not needed because:
    //   - DelayProj spatial projections use cluster-level angles already
    //     present in ClusterParamsGpu (phinAoA, thetanZOA, etc.)
    //   - CPU fallback (0.35% of evals) uses GPU-cached longTerm + m_delay
    //     which does not require per-ray angles.
    {
        SLS_PHASE_SCOPE("Mez::ReadParams");
        // A sparse table reads as one row of nSlots slots.
        linkParams = gpu->readLinkParams(ws.sparse ? 1u : nSite, ws.sparse ? ws.nSlots : nUt);
        clusterParams = gpu->readClusterParams(ws.sparse ? 1u : nSite, ws.sparse ? ws.nSlots : nUt);

        // MEZ_CRNVAR=<path>: recover the drawn LSP normal cv = (log10(LSP)-mu)/sigma
        // per link and dump it. var(cv) should be 1; a value > 1 means the
        // spatially-correlated CRN grid feeding that LSP is over-dispersed. If ALL
        // LSPs are > 1 it's a global normalize_crn variance bug; if only DS it is
        // DS-specific. Clamped LSPs (ASD/ASA>=104, ZSD/ZSA>=52) are marked 999 (skip).
        static const char* s_crnvar = std::getenv("MEZ_CRNVAR");
        if (s_crnvar)
        {
            static std::ofstream s_cv(s_crnvar, std::ios::out | std::ios::trunc);
            static bool s_cvh = [] {
                s_cv << "losInd,cv_DS,cv_ASD,cv_ASA,cv_ZSD,cv_ZSA\n";
                return true;
            }();
            (void)s_cvh;
            const Ptr<const ParamsTable>& tN = ws.tNlos;
            const Ptr<const ParamsTable>& tL = ws.tLos;
            for (const auto& lp : linkParams)
            {
                const Ptr<const ParamsTable>& t = lp.losInd ? tL : tN;
                if (!t || t->m_sigLgDS <= 0)
                {
                    continue;
                }
                const double cvDS =
                    (std::log10(std::max(lp.DS, 1e-30f)) - 9.0 - t->m_uLgDS) / t->m_sigLgDS;
                const double cvASD =
                    (lp.ASD < 104.0f)
                        ? (std::log10(std::max(lp.ASD, 1e-30f)) - t->m_uLgASD) / t->m_sigLgASD
                        : 999.0;
                const double cvASA =
                    (lp.ASA < 104.0f)
                        ? (std::log10(std::max(lp.ASA, 1e-30f)) - t->m_uLgASA) / t->m_sigLgASA
                        : 999.0;
                const double cvZSD =
                    (lp.ZSD < 52.0f && lp.sigma_lgZSD > 0.0f)
                        ? (std::log10(std::max(lp.ZSD, 1e-30f)) - lp.mu_lgZSD) / lp.sigma_lgZSD
                        : 999.0;
                const double cvZSA =
                    (lp.ZSA < 52.0f)
                        ? (std::log10(std::max(lp.ZSA, 1e-30f)) - t->m_uLgZSA) / t->m_sigLgZSA
                        : 999.0;
                s_cv << lp.losInd << ',' << cvDS << ',' << cvASD << ',' << cvASA << ',' << cvZSD
                     << ',' << cvZSA << '\n';
            }
        }
        // xprFlat, phiNmAoaFlat etc. remain empty in normal runs -- per-ray
        // data is not needed and the readback costs ~8 MB. Under MEZ_DIAG_H
        // they ARE fetched so Populate can feed the COMPLETE GPU draw (ray
        // angles, XPR, initial phases) into the channel params: the hAB
        // audit then rebuilds the matrix with the CPU's GetNewChannel from
        // the SAME realization and diffs element-wise -- a deterministic
        // math comparison with zero statistical noise.
        // MEZ_PUBLISH_RAYS=1 fetches them too, without the audits and the
        // synchronous evaluation MEZ_DIAG_H forces: a test that rebuilds a
        // device realization on the CPU needs the rays, not a different route.
        // A calibration trace (MEZ_PARAM_CSV) reports the per-ray XPR, so it needs them too.
        static const bool diagRays = []() {
            const char* e = std::getenv("MEZ_DIAG_H");
            const char* p = std::getenv("MEZ_PUBLISH_RAYS");
#ifdef NS3_3GPP_CALIBRATION_TRACE
            const char* c = std::getenv("MEZ_PARAM_CSV");
            if (c && c[0] != '\0')
            {
                return true;
            }
#endif
            return (e && e[0] == '1') || (p && p[0] == '1');
        }();
        if (diagRays)
        {
            const std::vector<float> packed = gpu->downloadClusterOutputsPacked();
            const size_t nLinks = ws.nSlots;
            constexpr size_t kCr = size_t(MAX_CLUSTERS) * MAX_RAYS; // 400
            xprFlat.resize(nLinks * kCr);
            phiNmAoaFlat.resize(nLinks * kCr);
            phiNmAodFlat.resize(nLinks * kCr);
            thetaNmZoaFlat.resize(nLinks * kCr);
            thetaNmZodFlat.resize(nLinks * kCr);
            rndpFlat.resize(nLinks * kCr * 4);
            for (size_t l = 0; l < nLinks; ++l)
            {
                const float* base = packed.data() + l * SlsChanWgpu::kPackedLinkStride;
                std::copy_n(base + SlsChanWgpu::kPackedOffXpr, kCr, xprFlat.data() + l * kCr);
                std::copy_n(base + SlsChanWgpu::kPackedOffAoA, kCr, phiNmAoaFlat.data() + l * kCr);
                std::copy_n(base + SlsChanWgpu::kPackedOffAoD, kCr, phiNmAodFlat.data() + l * kCr);
                std::copy_n(base + SlsChanWgpu::kPackedOffZoA,
                            kCr,
                            thetaNmZoaFlat.data() + l * kCr);
                std::copy_n(base + SlsChanWgpu::kPackedOffZoD,
                            kCr,
                            thetaNmZodFlat.data() + l * kCr);
                std::copy_n(base + SlsChanWgpu::kPackedOffRndp,
                            kCr * 4,
                            rndpFlat.data() + l * kCr * 4);
            }
        }
    }
    mezPrintMem("post-ReadParams");

    // Mark cluster params as stable after a successful full run.
    // On subsequent calls for static channels (m_updatePeriod=0) the
    // expensive CRN/LSP/cluster pipeline is skipped (Path B / Path A).
    if (!ws.skipLspCluster && m_updatePeriod.IsZero())
    {
        m_gpuClusterParamsFresh = true;
        m_lastRuntimeLinksCount = static_cast<uint32_t>(ws.runtimeLinks.size());
    }
}

void
ThreeGppChannelModelWgpuMezzanine::PrepareBucket(RefreshWorkspace& ws, BucketWorkspace& bw)
{
    auto& runtimeLinks = ws.runtimeLinks;
    const std::vector<size_t>& bucketLinkIdxs = *bw.bucketLinkIdxs;
    const uint32_t bSSize = bw.bSSize;
    const uint32_t bUSize = bw.bUSize;
    const uint32_t nBucketLinks = bw.nBucketLinks;
    const uint64_t kWgPerDimCap = 65535ull;
    const uint64_t effectiveBufCap = ws.effectiveBufCap;
    const uint32_t sbNumRb = ws.sbNumRb;
    auto& matFlat = g_mezScratch.matFlat;
    auto& longTermFlat = g_mezScratch.longTermFlat;
    // LongTerm staging state assembled into the bucket workspace.
    uint32_t& ltSPorts = bw.ltSPorts;
    uint32_t& ltUPorts = bw.ltUPorts;
    uint32_t& ltSPortElems = bw.ltSPortElems;
    uint32_t& ltUPortElems = bw.ltUPortElems;
    uint32_t& ltSElemsPerPort = bw.ltSElemsPerPort;
    uint32_t& ltUElemsPerPort = bw.ltUElemsPerPort;
    uint32_t& ltSIncVal = bw.ltSIncVal;
    uint32_t& ltUIncVal = bw.ltUIncVal;
    std::vector<uint32_t>& ltStartS = bw.ltStartS;
    std::vector<uint32_t>& ltStartU = bw.ltStartU;
    std::vector<std::complex<float>>& ltSWFlat = bw.ltSWFlat;
    std::vector<std::complex<float>>& ltUWFlat = bw.ltUWFlat;
    bool& ltCanDispatch = bw.ltCanDispatch;

    // ltEnabled is stable across UpdateChannel calls (read once from env).
    static const bool ltEnabled = []() {
        const char* e = std::getenv("MEZ_GPU_LT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();

    // -- Build activeLinks for this bucket ----------------------------
    // bucket-local sequential index (0..nBucketLinks-1) maps to
    // matFlat/longTermFlat; lspReadIdx maps to LSP/cluster grid.
    std::vector<ActiveLink>& bucketActiveLinks = bw.bucketActiveLinks;
    bucketActiveLinks.resize(nBucketLinks);
    for (uint32_t bi = 0; bi < nBucketLinks; ++bi)
    {
        const auto& ctx = runtimeLinks[bucketLinkIdxs[bi]];
        ActiveLink al{};
        al.cid = ctx.cid;
        al.uid = ctx.uid;
        al.linkIdx = bi;
        al.lspReadIdx = ctx.lspReadIdx;
        bucketActiveLinks[bi] = al;
    }

    // -- LongTerm setup for this bucket -------------------------------
    // Use the first link in the bucket as reference antenna.
    // (State lives in the bucket workspace; references declared above.)
    if (ltEnabled)
    {
        const auto& refCtx = runtimeLinks[bucketLinkIdxs[0]];
        if (refCtx.sAnt && refCtx.uAnt)
        {
            ltSPorts = static_cast<uint32_t>(refCtx.sAnt->GetNumPorts());
            ltUPorts = static_cast<uint32_t>(refCtx.uAnt->GetNumPorts());
            ltSPortElems = static_cast<uint32_t>(refCtx.sAnt->GetNumElemsPerPort());
            ltUPortElems = static_cast<uint32_t>(refCtx.uAnt->GetNumElemsPerPort());
            ltSElemsPerPort = static_cast<uint32_t>(refCtx.sAnt->GetHElemsPerPort());
            ltUElemsPerPort = static_cast<uint32_t>(refCtx.uAnt->GetHElemsPerPort());
            ltSIncVal = (ltSElemsPerPort > 0)
                            ? static_cast<uint32_t>(refCtx.sAnt->GetNumColumns()) - ltSElemsPerPort
                            : 0u;
            ltUIncVal = (ltUElemsPerPort > 0)
                            ? static_cast<uint32_t>(refCtx.uAnt->GetNumColumns()) - ltUElemsPerPort
                            : 0u;
            ltStartS.resize(ltSPorts);
            for (uint32_t p = 0; p < ltSPorts; ++p)
            {
                ltStartS[p] = static_cast<uint32_t>(refCtx.sAnt->ArrayIndexFromPortIndex(p, 0));
            }
            ltStartU.resize(ltUPorts);
            for (uint32_t p = 0; p < ltUPorts; ++p)
            {
                ltStartU[p] = static_cast<uint32_t>(refCtx.uAnt->ArrayIndexFromPortIndex(p, 0));
            }
            static const bool ltDbg = []() {
                const char* e = std::getenv("MEZ_ANT_DBG");
                return e != nullptr && e[0] == '1';
            }();
            if (ltDbg)
            {
                static bool once = false;
                if (!once)
                {
                    once = true;
                    std::fprintf(stderr,
                                 "MEZ_LT bucket sSize=%u uSize=%u | gNB sPorts=%u sPortElems=%u "
                                 "sElemsPerPort=%u sIncVal=%u sCols=%u startS=[",
                                 bSSize,
                                 bUSize,
                                 ltSPorts,
                                 ltSPortElems,
                                 ltSElemsPerPort,
                                 ltSIncVal,
                                 static_cast<uint32_t>(refCtx.sAnt->GetNumColumns()));
                    for (uint32_t p = 0; p < ltSPorts; ++p)
                    {
                        std::fprintf(stderr, "%u%s", ltStartS[p], p + 1 < ltSPorts ? "," : "");
                    }
                    std::fprintf(stderr,
                                 "] | UE uPorts=%u uPortElems=%u uElemsPerPort=%u uIncVal=%u "
                                 "uCols=%u startU=[",
                                 ltUPorts,
                                 ltUPortElems,
                                 ltUElemsPerPort,
                                 ltUIncVal,
                                 static_cast<uint32_t>(refCtx.uAnt->GetNumColumns()));
                    for (uint32_t p = 0; p < ltUPorts; ++p)
                    {
                        std::fprintf(stderr, "%u%s", ltStartU[p], p + 1 < ltUPorts ? "," : "");
                    }
                    std::fprintf(stderr, "]\n");
                    std::fflush(stderr);
                }
            }
            ltSWFlat.resize(size_t(nBucketLinks) * ltSPortElems);
            ltUWFlat.resize(size_t(nBucketLinks) * ltUPortElems);
            bool assembleOk = true;
            for (uint32_t bi = 0; bi < nBucketLinks; ++bi)
            {
                const auto& ctx = runtimeLinks[bucketLinkIdxs[bi]];
                if (!ctx.sAnt || !ctx.uAnt)
                {
                    assembleOk = false;
                    break;
                }
                const auto& sBV =
                    ctx.sBeamVec.GetSize() ? ctx.sBeamVec : ctx.sAnt->GetBeamformingVectorRef();
                const auto& uBV =
                    ctx.uBeamVec.GetSize() ? ctx.uBeamVec : ctx.uAnt->GetBeamformingVectorRef();
                const size_t sBase = bi * ltSPortElems;
                const size_t uBase = bi * ltUPortElems;
                // Hop-relative gather can reach
                // ((portElems/elemsPerPort - 1) * numColumns + elemsPerPort - 1).
                const uint32_t sMaxRel =
                    (ltSElemsPerPort > 0 && ltSPortElems > 0)
                        ? ((ltSPortElems - 1) / ltSElemsPerPort) *
                                  static_cast<uint32_t>(ctx.sAnt->GetNumColumns()) +
                              ((ltSPortElems - 1) % ltSElemsPerPort)
                        : (ltSPortElems > 0 ? ltSPortElems - 1 : 0);
                const uint32_t uMaxRel =
                    (ltUElemsPerPort > 0 && ltUPortElems > 0)
                        ? ((ltUPortElems - 1) / ltUElemsPerPort) *
                                  static_cast<uint32_t>(ctx.uAnt->GetNumColumns()) +
                              ((ltUPortElems - 1) % ltUElemsPerPort)
                        : (ltUPortElems > 0 ? ltUPortElems - 1 : 0);
                NS_ASSERT_MSG(sBV.GetSize() > sMaxRel,
                              "Mez::genLongTerm: sBV[" << ctx.sAntId << "].size()=" << sBV.GetSize()
                                                       << " <= max rel offset " << sMaxRel);
                NS_ASSERT_MSG(uBV.GetSize() > uMaxRel,
                              "Mez::genLongTerm: uBV[" << ctx.uAntId << "].size()=" << uBV.GetSize()
                                                       << " <= max rel offset " << uMaxRel);
                // PRX::CalculateLongTermComponent indexes the beam
                // vector at HOP-RELATIVE offsets within the port
                // (sW[sIndex - startS], where sIndex walks elemsPerPort
                // contiguous columns then jumps to the next row):
                //   rel(k) = (k / elemsPerPort) * numColumns + (k % elemsPerPort).
                // The kernel uses a contiguous t_index, so the weights
                // must be pre-gathered at those offsets here. Packing
                // sBV[0..portElems) verbatim applied the WRONG phase
                // ramp to rows past the first -- every per-link longTerm
                // decohered, which surfaced as ~15-20 dB per-link gain
                // over-dispersion and a 16-19 dB SINR deficit.
                const uint32_t sCols = static_cast<uint32_t>(ctx.sAnt->GetNumColumns());
                const uint32_t uCols = static_cast<uint32_t>(ctx.uAnt->GetNumColumns());
                for (uint32_t k = 0; k < ltSPortElems; ++k)
                {
                    const uint32_t rel = (ltSElemsPerPort > 0)
                                             ? (k / ltSElemsPerPort) * sCols + (k % ltSElemsPerPort)
                                             : k;
                    const auto v = sBV[rel];
                    ltSWFlat[sBase + k] = std::complex<float>(static_cast<float>(v.real()),
                                                              static_cast<float>(v.imag()));
                }
                for (uint32_t k = 0; k < ltUPortElems; ++k)
                {
                    const uint32_t rel = (ltUElemsPerPort > 0)
                                             ? (k / ltUElemsPerPort) * uCols + (k % ltUElemsPerPort)
                                             : k;
                    const auto v = uBV[rel];
                    ltUWFlat[uBase + k] = std::complex<float>(static_cast<float>(v.real()),
                                                              static_cast<float>(v.imag()));
                }
            }
            ltCanDispatch =
                assembleOk && ltSPortElems > 0 && ltUPortElems > 0 && ltSPorts > 0 && ltUPorts > 0;
            static const bool diagLt = []() {
                const char* e = std::getenv("MEZ_DIAG_H");
                return e && e[0] == '1';
            }();
            if (diagLt)
            {
                std::fprintf(stderr,
                             "[MEZ_DIAG_H] ltGate bucket(s=%u,u=%u) nLinks=%u "
                             "assembleOk=%d sPorts=%u uPorts=%u sPortElems=%u "
                             "uPortElems=%u -> ltCanDispatch=%d\n",
                             bSSize,
                             bUSize,
                             nBucketLinks,
                             assembleOk ? 1 : 0,
                             ltSPorts,
                             ltUPorts,
                             ltSPortElems,
                             ltUPortElems,
                             ltCanDispatch ? 1 : 0);
            }
        }
    }

    // -- Chunk sizes for this bucket ----------------------------------
    const uint64_t cmBytesPerLink =
        uint64_t(bUSize) * bSSize * SlsChanWgpu::kMatMaxPages * 2u * sizeof(float);
    const uint64_t ltBytesPerLink =
        ltCanDispatch
            ? uint64_t(ltSPorts) * ltUPorts * SlsChanWgpu::kMatMaxPages * 2u * sizeof(float)
            : 0u;
    // The per-(link, ray) field table of the matrix kernel is bound whole too.
    const uint64_t fieldBytesPerLink = 481ull * 11ull * 2u * sizeof(float);
    const uint64_t maxBytesPerLinkMain =
        std::max({cmBytesPerLink, ltBytesPerLink, fieldBytesPerLink, uint64_t(1)});
    const uint64_t ltWgPerLink =
        ltCanDispatch ? (uint64_t(ltSPorts) * ltUPorts * SlsChanWgpu::kMatMaxPages + 63u) / 64u
                      : 0u;
    const uint64_t maxWgPerLinkMain = std::max({uint64_t(1), ltWgPerLink});
    const uint64_t chunkByBufMain = std::max<uint64_t>(
        1ull,
        (effectiveBufCap * 9ull) / 10ull / std::max<uint64_t>(maxBytesPerLinkMain, 1ull));
    const uint64_t chunkByWgMain =
        std::max<uint64_t>(1ull, kWgPerDimCap / std::max<uint64_t>(maxWgPerLinkMain, 1ull));
    uint32_t chunkSize = static_cast<uint32_t>(std::clamp<uint64_t>(
        std::min<uint64_t>({uint64_t(nBucketLinks), chunkByBufMain, chunkByWgMain}),
        1ull,
        uint64_t(nBucketLinks)));
    // No hard cap: chunkByBufMain and chunkByWgMain already prevent buffer
    // overflows. A 256-link cap was too conservative for small topologies
    // (e.g. ring-3 570 links -> 3 GPU dispatches instead of 1, harming
    // GPU occupancy). Use 4096 as a generous safety ceiling only.
    chunkSize = std::min<uint32_t>(chunkSize, 4096u);

    // gen_spec_pow_kernel output is the complex per-port matrix
    // H[rx,tx,rb]: rxtx complex floats per (link, rb).
    const uint64_t sbBytesPerLink =
        (ltCanDispatch && sbNumRb > 0)
            ? uint64_t(sbNumRb) * ltUPorts * ltSPorts * sizeof(std::complex<float>)
            : 0u;
    // 1D dispatch: ceil(nLinks * nRb / 64) workgroups in x.
    const uint64_t sbWgPerLink =
        (ltCanDispatch && sbNumRb > 0) ? std::max<uint64_t>(1ull, (sbNumRb + 63u) / 64u) : 0ull;
    // Cap staging readback size at 768 KB per chunk to keep MapAsync fast
    // (D3D12/Dawn readback latency grows super-linearly above ~1 MB:
    // observed 2MB -> 20ms vs 768KB -> 1ms, 20x cost for 3x data).
    static constexpr uint64_t kMaxStagingReadbackBytes = 786432ull; // 768 KB
    const uint64_t chunkByReadback = std::max<uint64_t>(
        1ull,
        (sbBytesPerLink > 0) ? kMaxStagingReadbackBytes / sbBytesPerLink : uint64_t(nBucketLinks));
    const uint64_t chunkByBufSpec = std::max<uint64_t>(
        1ull,
        (effectiveBufCap * 9ull) / 10ull / std::max<uint64_t>(sbBytesPerLink, 1ull));
    const uint64_t chunkByWgSpec =
        std::max<uint64_t>(1ull, kWgPerDimCap / std::max<uint64_t>(sbWgPerLink, 1ull));
    const uint32_t chunkSizeSpec = static_cast<uint32_t>(std::clamp<uint64_t>(
        std::min<uint64_t>(
            {uint64_t(nBucketLinks), chunkByBufSpec, chunkByWgSpec, chunkByReadback}),
        1ull,
        uint64_t(nBucketLinks)));
    NS_LOG_INFO("Mez::UpdateChannel bucket (s="
                << bSSize << ",u=" << bUSize << ") nLinks=" << nBucketLinks
                << " chunkMain=" << chunkSize << " chunkSpec=" << chunkSizeSpec
                << " ltSPorts=" << ltSPorts << " ltUPorts=" << ltUPorts << " sbNumRb=" << sbNumRb);

    bw.chunkSize = chunkSize;
    bw.chunkSizeSpec = chunkSizeSpec;

    // -- Accumulators -------------------------------------------------
    bw.perLinkMatLen = size_t(bUSize) * bSSize * SlsChanWgpu::kMatMaxPages;
    bw.perLinkLT = ltCanDispatch ? size_t(ltSPorts) * ltUPorts * SlsChanWgpu::kMatMaxPages : 0;
    // The host reads the element matrices only when they are copied into the
    // channel matrices (see PopulateChannelMaps); otherwise they stay on the
    // device and a bucket-sized buffer would only be zero-filled for nothing.
    const bool wideBucket = m_ltRayOn && !m_hostMatrixAlways &&
                            uint64_t(bw.ltSPorts) * bw.ltUPorts * 24u > LtRing().narrowElems;
    const bool deviceOnly = HResidentEnabled() && m_ltRayOn && !m_hostMatrixAlways;
    if (ws.forceMatReadback || (!ws.liteUncached && !wideBucket && !deviceOnly))
    {
        // Grow only: every value read is first written by the readback, and a
        // vector that grows back after shrinking zero-fills the difference.
        const size_t need = size_t(nBucketLinks) * bw.perLinkMatLen;
        if (matFlat.size() < need)
        {
            matFlat.resize(need);
        }
    }
    longTermFlat.clear();
    if (ltCanDispatch)
    {
        longTermFlat.resize(size_t(nBucketLinks) * bw.perLinkLT);
    }
}

void
ThreeGppChannelModelWgpuMezzanine::GenerateMatricesAndLongTerm(RefreshWorkspace& ws,
                                                               BucketWorkspace& bw)
{
    auto* gpu = ws.gpu;
    const uint32_t bSSize = bw.bSSize;
    const uint32_t bUSize = bw.bUSize;
    const uint32_t nBucketLinks = bw.nBucketLinks;
    const uint32_t chunkSize = bw.chunkSize;
    const size_t perLinkMatLen = bw.perLinkMatLen;
    const size_t perLinkLT = bw.perLinkLT;
    const bool ltCanDispatch = bw.ltCanDispatch;
    const uint32_t ltSPorts = bw.ltSPorts;
    const uint32_t ltUPorts = bw.ltUPorts;
    const uint32_t ltSPortElems = bw.ltSPortElems;
    const uint32_t ltUPortElems = bw.ltUPortElems;
    const uint32_t ltSElemsPerPort = bw.ltSElemsPerPort;
    const uint32_t ltUElemsPerPort = bw.ltUElemsPerPort;
    const uint32_t ltSIncVal = bw.ltSIncVal;
    const uint32_t ltUIncVal = bw.ltUIncVal;
    const std::vector<uint32_t>& ltStartS = bw.ltStartS;
    const std::vector<uint32_t>& ltStartU = bw.ltStartU;
    const std::vector<std::complex<float>>& ltSWFlat = bw.ltSWFlat;
    const std::vector<std::complex<float>>& ltUWFlat = bw.ltUWFlat;
    const std::vector<ActiveLink>& bucketActiveLinks = bw.bucketActiveLinks;
    auto& bktChunkLinks = g_mezScratch.bktChunkLinks;
    auto& matFlat = g_mezScratch.matFlat;
    auto& longTermFlat = g_mezScratch.longTermFlat;

    // -- Chunk loop: matrix + longTerm --------------------------------
    {
        SLS_PHASE_SCOPE("Mez::MatrixKernels");
        for (uint32_t chunkStart = 0; chunkStart < nBucketLinks; chunkStart += chunkSize)
        {
            const uint32_t chunkLen = std::min(chunkSize, nBucketLinks - chunkStart);
            {
                SLS_PHASE_SCOPE("Mez::ChunkPrep");
                bktChunkLinks.resize(chunkLen);
                for (uint32_t i = 0; i < chunkLen; ++i)
                {
                    ActiveLink al = bucketActiveLinks[chunkStart + i];
                    al.linkIdx = i;
                    bktChunkLinks[i] = al;
                }
            }
            {
                SLS_PHASE_SCOPE("Mez::UploadActiveLinks");
                gpu->uploadActiveLinkBuf(bktChunkLinks);
            }
            // Decide whether this chunk needs the per-element matrix on the
            // host. Two cases skip the GPU->CPU matrix readback:
            //  - REM/uncached lite path (ws.liteUncached): power comes from
            //    m_specPowFlat, the matrix is never read.
            //  - Live sim under MEZ_SKIP_MATCOPY once every link in the chunk
            //    has been materialised at least once: Populate will skip the
            //    float->double copy anyway (PRX reuses the first realisation),
            //    so the readback that feeds it is pure waste. genLongTerm still
            //    reads channelMatrixBuf_ on the GPU, so longTerm is unaffected.
            static const bool s_skipMatCopy = []() {
                const char* e = std::getenv("MEZ_SKIP_MATCOPY");
                return (e && e[0] == '1' && e[1] == '\0');
            }();
            // A port-rich bucket (site to site) is served by the ray long-term
            // kernel from the grid buffers; its element matrix is never read on
            // the host, so neither the readback nor the copy is made.
            const bool wideBucket =
                m_ltRayOn && !m_hostMatrixAlways &&
                uint64_t(bw.ltSPorts) * bw.ltUPorts * 24u > LtRing().narrowElems;
            // With resident H the element matrices stay on the device: the
            // spectrum kernels read them there, and the ray long-term kernel or
            // MaterializeHostMatrices serves the host. Only the host long-term
            // route (ray off) needs them on the host at every refresh.
            const bool deviceOnly = HResidentEnabled() && m_ltRayOn && !m_hostMatrixAlways;
            bool skipMatReadback = !ws.forceMatReadback && (ws.liteUncached || wideBucket ||
                                                            deviceOnly || ws.suppressMatReadback);
            if (!skipMatReadback && !ws.forceMatReadback && s_skipMatCopy && bw.bucketLinkIdxs)
            {
                skipMatReadback = true;
                for (uint32_t i = 0; i < chunkLen; ++i)
                {
                    const size_t rl = (*bw.bucketLinkIdxs)[chunkStart + i];
                    if (!m_matValuesFilled.contains(ws.runtimeLinks[rl].matrixKey))
                    {
                        skipMatReadback = false; // a first-fill link still needs it
                        break;
                    }
                }
            }
            if (ltCanDispatch)
            {
                // Opt E: fuse genChannelMatrix + readChannelMatrix +
                // genLongTerm + readLongTerm into a single encoder submission
                // (4 WaitIdle per chunk -> 1).
                //
                // NOTE: a no-matrix fused variant (genChanLongTermFusedNoMatrix /
                // gen_chan_lt_fused_kernel) that computes the longTerm from
                // inline H and never writes the per-element matrix was tried for
                // the REM/lite path to cut the ~800 MB/chunk matrix traffic. It
                // is correct (bit-parity REM) but ~14x SLOWER on this GPU: the
                // matrix kernel's 100M small threads hide the write latency,
                // whereas the fused kernel collapses to ~one big serial thread
                // per output port (nLinks*pages) and loses that latency hiding.
                // So the matrix path is kept for ALL configs; the fused kernel
                // is left in place (unused) for hardware where the trade-off may
                // flip (abundant cores + scarce memory BW).
                const size_t chunkSWLen = size_t(chunkLen) * ltSPortElems;
                const size_t chunkUWLen = size_t(chunkLen) * ltUPortElems;
                SLS_PHASE_SCOPE("Mez::MatrixAndLTFused");
                gpu->genChannelMatrixAndLongTermFused(
                    chunkLen,
                    /*uSize=*/bUSize,
                    /*sSize=*/bSSize,
                    /*numOverallCluster=*/SlsChanWgpu::kMatMaxPages,
                    /*nRays=*/20u,
                    ltSPorts,
                    ltUPorts,
                    ltSPortElems,
                    ltUPortElems,
                    ltSElemsPerPort,
                    ltUElemsPerPort,
                    ltSIncVal,
                    ltUIncVal,
                    ltSWFlat.data() + size_t(chunkStart) * ltSPortElems,
                    chunkSWLen,
                    ltUWFlat.data() + size_t(chunkStart) * ltUPortElems,
                    chunkUWLen,
                    ltStartS,
                    ltStartU,
                    skipMatReadback ? nullptr : matFlat.data() + size_t(chunkStart) * perLinkMatLen,
                    longTermFlat.data() + size_t(chunkStart) * perLinkLT);

                // -- K-pass multi-beam longTerm (MEZ_LT_MULTIBEAM=1) --------
                // Extra beams do NOT need a new channel matrix: the matrix for
                // this link is already resident in channelMatrixBuf_. Measured
                // (MEZ_LT_ONLY_PROBE): an LT-only pass costs ~5.1 us/link vs
                // ~81 us/link for the fused matrix+LT call and ~54 us for the
                // CPU CalcLongTerm it replaces -- a ~10x win per covered beam.
                //
                // Pass k gives every link in the chunk its k-th recorded beam
                // (links with fewer simply repeat their snapshot beam, which
                // recomputes an identical value and is discarded). One
                // genLongTerm + one readback per pass.
                static const bool s_ltMultiBeamOn = []() {
                    const char* e = std::getenv("MEZ_LT_MULTIBEAM");
                    return e && e[0] == '1' && e[1] == '\0';
                }();
                if (s_ltMultiBeamOn && !m_wantedByLink.empty())
                {
                    SLS_PHASE_SCOPE("Mez::LTMultiPass");
                    std::vector<std::complex<float>> passSW(size_t(chunkLen) * ltSPortElems);
                    std::vector<std::complex<float>> passUW(size_t(chunkLen) * ltUPortElems);
                    std::vector<std::complex<float>> passLT(size_t(chunkLen) * perLinkLT);
                    // Deepest recorded beam list across this chunk bounds K.
                    uint32_t maxK = 0;
                    for (uint32_t i = 0; i < chunkLen; ++i)
                    {
                        const auto& c = ws.runtimeLinks[(*bw.bucketLinkIdxs)[chunkStart + i]];
                        auto wit = m_wantedByLink.find(c.matrixKey);
                        if (wit != m_wantedByLink.end())
                        {
                            maxK = std::max<uint32_t>(maxK, uint32_t(wit->second.size()));
                        }
                    }
                    maxK = std::min<uint32_t>(maxK, m_ltMaxPasses);
                    for (uint32_t k = 0; k < maxK; ++k)
                    {
                        // Build this pass's beam slabs.
                        std::vector<uint64_t> passKey(chunkLen, 0);
                        for (uint32_t i = 0; i < chunkLen; ++i)
                        {
                            const auto& c = ws.runtimeLinks[(*bw.bucketLinkIdxs)[chunkStart + i]];
                            const size_t sB = size_t(i) * ltSPortElems;
                            const size_t uB = size_t(i) * ltUPortElems;
                            auto wit = m_wantedByLink.find(c.matrixKey);
                            const PhasedArrayModel::ComplexVector* sV = nullptr;
                            const PhasedArrayModel::ComplexVector* uV = nullptr;
                            if (wit != m_wantedByLink.end() && k < wit->second.size())
                            {
                                sV = &wit->second[k].sW;
                                uV = &wit->second[k].uW;
                                passKey[i] = MixBeamKey(c.matrixKey,
                                                        wit->second[k].sWHash,
                                                        wit->second[k].uWHash);
                            }
                            // Fall back to the beam already packed for the
                            // fused call (recomputes the same value; ignored).
                            const auto& sSrc =
                                sV ? *sV
                                   : (c.sBeamVec.GetSize() ? c.sBeamVec
                                                           : c.sAnt->GetBeamformingVectorRef());
                            const auto& uSrc =
                                uV ? *uV
                                   : (c.uBeamVec.GetSize() ? c.uBeamVec
                                                           : c.uAnt->GetBeamformingVectorRef());
                            const uint32_t sCols2 = static_cast<uint32_t>(c.sAnt->GetNumColumns());
                            const uint32_t uCols2 = static_cast<uint32_t>(c.uAnt->GetNumColumns());
                            for (uint32_t q = 0; q < ltSPortElems; ++q)
                            {
                                const uint32_t rel =
                                    (ltSElemsPerPort > 0)
                                        ? (q / ltSElemsPerPort) * sCols2 + (q % ltSElemsPerPort)
                                        : q;
                                const auto v = sSrc[rel];
                                passSW[sB + q] =
                                    std::complex<float>(float(v.real()), float(v.imag()));
                            }
                            for (uint32_t q = 0; q < ltUPortElems; ++q)
                            {
                                const uint32_t rel =
                                    (ltUElemsPerPort > 0)
                                        ? (q / ltUElemsPerPort) * uCols2 + (q % ltUElemsPerPort)
                                        : q;
                                const auto v = uSrc[rel];
                                passUW[uB + q] =
                                    std::complex<float>(float(v.real()), float(v.imag()));
                            }
                        }
                        gpu->genLongTerm(chunkLen,
                                         /*uSize=*/bUSize,
                                         /*sSize=*/bSSize,
                                         ltSPorts,
                                         ltUPorts,
                                         ltSPortElems,
                                         ltUPortElems,
                                         ltSElemsPerPort,
                                         ltUElemsPerPort,
                                         ltSIncVal,
                                         ltUIncVal,
                                         passSW.data(),
                                         passSW.size(),
                                         passUW.data(),
                                         passUW.size(),
                                         ltStartS,
                                         ltStartU);
                        if (!gpu->readLongTermInto(chunkLen, ltSPorts, ltUPorts, passLT.data()))
                        {
                            break;
                        }
                        // Cache each covered (link, beam) result.
                        const Time nowT = Simulator::Now();
                        for (uint32_t i = 0; i < chunkLen; ++i)
                        {
                            if (!passKey[i])
                            {
                                continue; // padding entry, value already known
                            }
                            const auto& c = ws.runtimeLinks[(*bw.bucketLinkIdxs)[chunkStart + i]];
                            auto matIt2 = m_channelMatrixMap.find(c.matrixKey);
                            if (matIt2 == m_channelMatrixMap.end() || !matIt2->second)
                            {
                                continue;
                            }
                            const size_t numOC2 = matIt2->second->m_channel.GetNumPages();
                            const size_t ltPerPage2 = size_t(ltUPorts) * ltSPorts;
                            const size_t cells2 = ltPerPage2 * numOC2;
                            const size_t base2 = size_t(i) * perLinkLT;
                            if (base2 + cells2 > passLT.size())
                            {
                                continue;
                            }
                            auto lt = Create<Complex3DVector>(uint16_t(ltUPorts),
                                                              uint16_t(ltSPorts),
                                                              uint16_t(numOC2));
                            const std::complex<float>* src2 = passLT.data() + base2;
                            std::complex<double>* dst2 = lt->GetPagePtr(0);
                            for (size_t q = 0; q < cells2; ++q)
                            {
                                dst2[q] = std::complex<double>(src2[q].real(), src2[q].imag());
                            }
                            auto wit2 = m_wantedByLink.find(c.matrixKey);
                            GpuLongTermEntry& e2 = m_gpuLongTermMultiMap[passKey[i]];
                            e2.longTerm = lt;
                            e2.generatedTime = nowT;
                            if (wit2 != m_wantedByLink.end() && k < wit2->second.size())
                            {
                                e2.sWHash = wit2->second[k].sWHash;
                                e2.uWHash = wit2->second[k].uWHash;
                                e2.sWSize = wit2->second[k].sW.GetSize();
                                e2.uWSize = wit2->second[k].uW.GetSize();
                            }
                        }
                    }
                    // RESTORE the snapshot longTerm into longTermOutBuf_.
                    // genSpecBatch later in this refresh reads that buffer
                    // ("genSpecBatch requires genLongTerm to have run first"),
                    // so leaving the last pass's beams resident would silently
                    // build the spectrum cache from the WRONG longTerm. One
                    // extra ~5.1 us/link pass is cheap insurance.
                    if (maxK > 0)
                    {
                        SLS_PHASE_SCOPE("Mez::LTMultiPassRestore");
                        gpu->genLongTerm(chunkLen,
                                         /*uSize=*/bUSize,
                                         /*sSize=*/bSSize,
                                         ltSPorts,
                                         ltUPorts,
                                         ltSPortElems,
                                         ltUPortElems,
                                         ltSElemsPerPort,
                                         ltUElemsPerPort,
                                         ltSIncVal,
                                         ltUIncVal,
                                         ltSWFlat.data() + size_t(chunkStart) * ltSPortElems,
                                         chunkSWLen,
                                         ltUWFlat.data() + size_t(chunkStart) * ltUPortElems,
                                         chunkUWLen,
                                         ltStartS,
                                         ltStartU);
                    }
                }

                // -- Variant longTerm, computed HERE (matrix resident) ------
                // gen_long_term reads lt_chan_in == mat_buf_out, which holds
                // THIS chunk's matrices only during the matrix region. Issuing
                // it from the spectrum region computed longTerm from whichever
                // chunk happened to be resident (-0.27 dB, 2026-08-26). Results
                // are read back in bulk into m_ltVariantFlat and uploaded again
                // in the spectrum region.
                static const bool s_ltVariants = []() {
                    const char* e = std::getenv("MEZ_LT_MULTIBEAM");
                    return e && e[0] == '1' && e[1] == '\0';
                }();
                if ((s_ltVariants || m_forceBeamVariants) && !m_wantedByLink.empty() &&
                    perLinkLT > 0)
                {
                    SLS_PHASE_SCOPE("Mez::VarLTProduce");
                    uint32_t maxK = 0;
                    for (uint32_t i = 0; i < chunkLen; ++i)
                    {
                        const auto& c = ws.runtimeLinks[(*bw.bucketLinkIdxs)[chunkStart + i]];
                        auto wit = m_wantedByLink.find(c.matrixKey);
                        if (wit != m_wantedByLink.end())
                        {
                            maxK = std::max<uint32_t>(maxK, uint32_t(wit->second.size()));
                        }
                    }
                    maxK = std::min<uint32_t>(maxK, m_ltMaxPasses);
                    if (m_ltVariantFlat.size() < maxK)
                    {
                        m_ltVariantFlat.resize(maxK);
                    }
                    std::vector<std::complex<float>> vSW(size_t(chunkLen) * ltSPortElems);
                    std::vector<std::complex<float>> vUW(size_t(chunkLen) * ltUPortElems);
                    for (uint32_t k = 0; k < maxK; ++k)
                    {
                        if (m_ltVariantFlat[k].size() < size_t(nBucketLinks) * perLinkLT)
                        {
                            m_ltVariantFlat[k].assign(size_t(nBucketLinks) * perLinkLT, {});
                        }
                        for (uint32_t i = 0; i < chunkLen; ++i)
                        {
                            const auto& c = ws.runtimeLinks[(*bw.bucketLinkIdxs)[chunkStart + i]];
                            auto wit = m_wantedByLink.find(c.matrixKey);
                            const bool have =
                                (wit != m_wantedByLink.end() && k < wit->second.size());
                            const auto& sSrc =
                                have ? wit->second[k].sW : c.sAnt->GetBeamformingVectorRef();
                            const auto& uSrc =
                                have ? wit->second[k].uW : c.uAnt->GetBeamformingVectorRef();
                            const uint32_t sC = static_cast<uint32_t>(c.sAnt->GetNumColumns());
                            const uint32_t uC = static_cast<uint32_t>(c.uAnt->GetNumColumns());
                            for (uint32_t q = 0; q < ltSPortElems; ++q)
                            {
                                const uint32_t rel =
                                    (ltSElemsPerPort > 0)
                                        ? (q / ltSElemsPerPort) * sC + (q % ltSElemsPerPort)
                                        : q;
                                const auto vv = sSrc[rel];
                                vSW[size_t(i) * ltSPortElems + q] =
                                    std::complex<float>(float(vv.real()), float(vv.imag()));
                            }
                            for (uint32_t q = 0; q < ltUPortElems; ++q)
                            {
                                const uint32_t rel =
                                    (ltUElemsPerPort > 0)
                                        ? (q / ltUElemsPerPort) * uC + (q % ltUElemsPerPort)
                                        : q;
                                const auto vv = uSrc[rel];
                                vUW[size_t(i) * ltUPortElems + q] =
                                    std::complex<float>(float(vv.real()), float(vv.imag()));
                            }
                        }
                        gpu->genLongTerm(chunkLen,
                                         /*uSize=*/bUSize,
                                         /*sSize=*/bSSize,
                                         ltSPorts,
                                         ltUPorts,
                                         ltSPortElems,
                                         ltUPortElems,
                                         ltSElemsPerPort,
                                         ltUElemsPerPort,
                                         ltSIncVal,
                                         ltUIncVal,
                                         vSW.data(),
                                         vSW.size(),
                                         vUW.data(),
                                         vUW.size(),
                                         ltStartS,
                                         ltStartU);
                        gpu->readLongTermInto(chunkLen,
                                              ltSPorts,
                                              ltUPorts,
                                              m_ltVariantFlat[k].data() +
                                                  size_t(chunkStart) * perLinkLT);
                        // Index this pass's (link, beam) pairs so
                        // GetCachedLongTerm can serve them straight out of the
                        // flat readback (no eager per-pair allocation).
                        for (uint32_t i = 0; i < chunkLen; ++i)
                        {
                            const auto& cc = ws.runtimeLinks[(*bw.bucketLinkIdxs)[chunkStart + i]];
                            auto wit2 = m_wantedByLink.find(cc.matrixKey);
                            if (wit2 == m_wantedByLink.end() || k >= wit2->second.size())
                            {
                                continue;
                            }
                            LtVariantLoc loc;
                            loc.variant = k;
                            loc.bucketLink = chunkStart + i;
                            loc.uPorts = static_cast<uint16_t>(ltUPorts);
                            loc.sPorts = static_cast<uint16_t>(ltSPorts);
                            loc.pages = static_cast<uint16_t>(SlsChanWgpu::kMatMaxPages);
                            loc.perLink = perLinkLT;
                            m_ltVariantIndex[MixBeamKey(cc.matrixKey,
                                                        wit2->second[k].sWHash,
                                                        wit2->second[k].uWHash)] = loc;
                        }
                    }
                    // Restore the snapshot longTerm: Populate below reads
                    // longTermFlat, and the spec region's first pass uploads it.
                    gpu->genLongTerm(chunkLen,
                                     /*uSize=*/bUSize,
                                     /*sSize=*/bSSize,
                                     ltSPorts,
                                     ltUPorts,
                                     ltSPortElems,
                                     ltUPortElems,
                                     ltSElemsPerPort,
                                     ltUElemsPerPort,
                                     ltSIncVal,
                                     ltUIncVal,
                                     ltSWFlat.data() + size_t(chunkStart) * ltSPortElems,
                                     chunkSWLen,
                                     ltUWFlat.data() + size_t(chunkStart) * ltUPortElems,
                                     chunkUWLen,
                                     ltStartS,
                                     ltStartU);
                }

                // MEZ_LT_ONLY_PROBE=1: measure the cost of an LT-ONLY pass
                // (genLongTerm against the channel matrix already resident in
                // channelMatrixBuf_) versus the fused matrix+LT call above.
                // This decides whether covering extra beams via K extra
                // LT-only passes is viable: the fused path costs ~75 us/link,
                // nearly all of it matrix regeneration that extra beams do not
                // need. Re-runs with the SAME beams, so the recomputed values
                // are identical and nothing downstream changes.
                static const bool s_ltOnlyProbe = []() {
                    const char* e = std::getenv("MEZ_LT_ONLY_PROBE");
                    return e && e[0] == '1';
                }();
                if (s_ltOnlyProbe)
                {
                    SLS_PHASE_SCOPE("Mez::LTOnlyProbe");
                    gpu->genLongTerm(chunkLen,
                                     /*uSize=*/bUSize,
                                     /*sSize=*/bSSize,
                                     ltSPorts,
                                     ltUPorts,
                                     ltSPortElems,
                                     ltUPortElems,
                                     ltSElemsPerPort,
                                     ltUElemsPerPort,
                                     ltSIncVal,
                                     ltUIncVal,
                                     ltSWFlat.data() + size_t(chunkStart) * ltSPortElems,
                                     chunkSWLen,
                                     ltUWFlat.data() + size_t(chunkStart) * ltUPortElems,
                                     chunkUWLen,
                                     ltStartS,
                                     ltStartU);
                }
            }
            else
            {
                // No beamforming: only genChannelMatrix + readChannelMatrix.
                {
                    SLS_PHASE_SCOPE("Mez::GenChannelMatrix");
                    gpu->genChannelMatrix(bktChunkLinks,
                                          chunkLen,
                                          /*uSize=*/bUSize,
                                          /*sSize=*/bSSize,
                                          /*numOverallCluster=*/SlsChanWgpu::kMatMaxPages,
                                          /*numReducedCluster=*/0u,
                                          /*nRays=*/20u,
                                          /*cluster1st=*/0u,
                                          /*cluster2nd=*/0u);
                }
                if (chunkStart == 0)
                {
                    mezPrintMem("c0-post-genMat");
                }
                if (!skipMatReadback)
                {
                    SLS_PHASE_SCOPE("Mez::ReadChannelMatrix");
                    gpu->readChannelMatrixInto(chunkLen,
                                               bUSize,
                                               bSSize,
                                               matFlat.data() + size_t(chunkStart) * perLinkMatLen);
                }
                if (chunkStart == 0)
                {
                    mezPrintMem("c0-post-readMat");
                }
            }
            if (bw.afterChunkMatrices)
            {
                bw.afterChunkMatrices(chunkStart, chunkLen);
            }
        }
    }
    mezPrintMem("post-MatrixLT");
}

void
ThreeGppChannelModelWgpuMezzanine::PopulateChannelMaps(RefreshWorkspace& ws, BucketWorkspace& bw)
{
    auto& runtimeLinks = ws.runtimeLinks;
    const std::vector<size_t>& bucketLinkIdxs = *bw.bucketLinkIdxs;
    const uint32_t bSSize = bw.bSSize;
    const uint32_t bUSize = bw.bUSize;
    const uint32_t nBucketLinks = bw.nBucketLinks;
    const bool skipLspCluster = ws.skipLspCluster;
    const auto& linkParams = ws.linkParams;
    const auto& clusterParams = ws.clusterParams;
    const auto& xprFlat = ws.xprFlat;
    const auto& phiNmAoaFlat = ws.phiNmAoaFlat;
    const auto& phiNmAodFlat = ws.phiNmAodFlat;
    const auto& thetaNmZoaFlat = ws.thetaNmZoaFlat;
    const auto& thetaNmZodFlat = ws.thetaNmZodFlat;
    const auto& rndpFlat = ws.rndpFlat;
    const uint32_t ltSPorts = bw.ltSPorts;
    const uint32_t ltUPorts = bw.ltUPorts;
    const size_t perLinkMatLen = bw.perLinkMatLen;
    auto& matFlat = g_mezScratch.matFlat;
    auto& longTermFlat = g_mezScratch.longTermFlat;
    auto& bucketDelaysFlat = g_mezScratch.bucketDelaysFlat;
    auto& bucketSpatialProj = g_mezScratch.bucketSpatialProj;
    // Parameter sets this fill rewrites in place, and the matrices it writes:
    // a CPU matrix still built from a rewritten set is dropped at the end.
    std::unordered_set<const ThreeGppChannelParams*> rewrittenParams;
    std::unordered_set<uint64_t> writtenMatrices;

    // -- Populate: write GPU results into ns-3 channel caches --------
    // Path B (skipLspCluster=true): cluster/link params are unchanged;
    // only update channelMatrix timestamps + rebuild LT entries from the
    // new longTermFlat (beam weights may have changed).  Skip the heavy
    // m_channelParamsMap rebuild (vector allocs, FindStrongestClusters,
    // PrecomputeAnglesSinCos, ray angle copies).
    {
        static const bool diagPop = []() {
            const char* e = std::getenv("MEZ_DIAG_H");
            return e && e[0] == '1';
        }();
        if (diagPop)
        {
            uint32_t nonZero = 0;
            int firstNzIdx = -1;
            for (uint32_t bi = 0; bi < nBucketLinks; ++bi)
            {
                const auto& c = runtimeLinks[bucketLinkIdxs[bi]];
                if (c.lspReadIdx < clusterParams.size() && clusterParams[c.lspReadIdx].nCluster > 0)
                {
                    ++nonZero;
                    if (firstNzIdx < 0)
                    {
                        firstNzIdx = static_cast<int>(bi);
                    }
                }
            }
            std::fprintf(stderr,
                         "[MEZ_DIAG_H] populate bucket(s=%u,u=%u): nLinks=%u "
                         "nonZeroClusters=%u firstNz=%d clusterParams=%zu\n",
                         bSSize,
                         bUSize,
                         nBucketLinks,
                         nonZero,
                         firstNzIdx,
                         clusterParams.size());
        }
    }
    if (skipLspCluster)
    {
        SLS_PHASE_SCOPE("Mez::Populate_LightB");
        const Time now_t = Simulator::Now();
        for (uint32_t bi = 0; bi < nBucketLinks; ++bi)
        {
            const auto& ctx = runtimeLinks[bucketLinkIdxs[bi]];
            // Update channelMatrix timestamp so TryGenSpecHit passes.
            auto matIt = m_channelMatrixMap.find(ctx.matrixKey);
            if (matIt != m_channelMatrixMap.end() && matIt->second)
            {
                matIt->second->m_generatedTime = now_t;
            }
            // Rebuild LT entry from new GPU longTermFlat output.
            if (!longTermFlat.empty() && ctx.sAnt && ctx.uAnt)
            {
                auto& existMat = matIt->second;
                if (!existMat)
                {
                    continue;
                }
                const size_t numOC = existMat->m_channel.GetNumPages();
                const size_t ltPerPage = size_t(ltUPorts) * ltSPorts;
                const size_t ltPerLink = ltPerPage * SlsChanWgpu::kMatMaxPages;
                const size_t ltLinkBase = static_cast<size_t>(bi) * ltPerLink;
                const size_t ltCells = ltPerPage * numOC;
                if (ltLinkBase + ltCells > longTermFlat.size())
                {
                    continue;
                }
                // A1: a virtual multi-beam entry shares the link's channel state but
                // carries a different (sW,uW); its result belongs in the multi-beam
                // cache, never in the single-beam snapshot entry.
                GpuLongTermEntry& entryRef = ctx.multiBeamKey
                                                 ? m_gpuLongTermMultiMap[ctx.multiBeamKey]
                                                 : m_gpuLongTermMap[ctx.matrixKey];
                Ptr<Complex3DVector> longTerm;
                if (entryRef.longTerm && entryRef.longTerm->GetNumRows() == ltUPorts &&
                    entryRef.longTerm->GetNumCols() == ltSPorts &&
                    entryRef.longTerm->GetNumPages() == static_cast<uint16_t>(numOC))
                {
                    longTerm = ConstCast<Complex3DVector>(entryRef.longTerm);
                }
                else
                {
                    longTerm = Create<Complex3DVector>(static_cast<uint16_t>(ltUPorts),
                                                       static_cast<uint16_t>(ltSPorts),
                                                       static_cast<uint16_t>(numOC));
                }
                const std::complex<float>* ltSrc = longTermFlat.data() + ltLinkBase;
                std::complex<double>* ltDst = longTerm->GetPagePtr(0);
                for (size_t k = 0; k < ltCells; ++k)
                {
                    const auto* sr = reinterpret_cast<const float*>(ltSrc + k);
                    auto* dr = reinterpret_cast<double*>(ltDst + k);
                    dr[0] = static_cast<double>(sr[0]);
                    dr[1] = static_cast<double>(sr[1]);
                }
                const auto& sBV =
                    ctx.sBeamVec.GetSize() ? ctx.sBeamVec : ctx.sAnt->GetBeamformingVectorRef();
                // Must mirror the beam actually packed into ltUWFlat, or a virtual
                // multi-beam entry would be cached under a hash nobody looks up.
                const auto& uBV =
                    ctx.uBeamVec.GetSize() ? ctx.uBeamVec : ctx.uAnt->GetBeamformingVectorRef();
                entryRef.longTerm = longTerm;
                entryRef.sWHash = CanonicalBeamHash(*ctx.sAnt, ctx.sBeamVec);
                entryRef.uWHash = CanonicalBeamHash(*ctx.uAnt, ctx.uBeamVec);
                entryRef.sWSize = sBV.GetSize();
                entryRef.uWSize = uBV.GetSize();
                entryRef.generatedTime = now_t;
                entryRef.gpuLinkIdx = static_cast<uint32_t>(ctx.lspReadIdx);
                entryRef.ltUPorts = ltUPorts;
                entryRef.ltSPorts = ltSPorts;
            }
        }
    }
    else
    {
        SLS_PHASE_SCOPE("Mez::Populate");
        constexpr uint32_t numClusters_pop = SlsChanWgpu::kMatMaxPages;
        bucketDelaysFlat.assign(size_t(nBucketLinks) * numClusters_pop, 0.0f);
        bucketSpatialProj.assign(size_t(nBucketLinks) * numClusters_pop, 0.0);
        for (uint32_t bi = 0; bi < nBucketLinks; ++bi)
        {
            const auto& ctx = runtimeLinks[bucketLinkIdxs[bi]];
            const LinkParams& lk = linkParams.at(ctx.lspReadIdx);
            const ClusterParamsGpu& cp = clusterParams.at(ctx.lspReadIdx);

            if (cp.nCluster == 0)
            {
                continue;
            }

            NS_ABORT_MSG_IF(cp.nCluster > MAX_CLUSTERS, "GPU cluster count out of range.");
            NS_ABORT_MSG_IF(cp.nRayPerCluster > MAX_RAYS, "GPU ray count out of range.");

            Ptr<ThreeGppChannelParams> prev;
            if (auto it = m_channelParamsMap.find(ctx.paramsKey); it != m_channelParamsMap.end())
            {
                prev = it->second;
            }

            Ptr<ThreeGppChannelParams>& paramsRef = m_channelParamsMap[ctx.paramsKey];
            if (!paramsRef)
            {
                paramsRef = Create<ThreeGppChannelParams>();
            }
            else
            {
                rewrittenParams.insert(PeekPointer(paramsRef));
            }

            Ptr<ThreeGppChannelParams> params = paramsRef;
            params->m_generatedTime = Simulator::Now();

            // The device draws every link from the site: the departure angles
            // and the first endpoint are the site's whichever node id is
            // smaller, and a reader orients the parameters by this pair.
            Ptr<MobilityModel> aMobOrdered = ctx.sMob;
            Ptr<MobilityModel> bMobOrdered = ctx.uMob;

            params->m_nodeIds = std::make_pair(ctx.sNodeId, ctx.uNodeId);
            params->m_losCondition = lk.losInd ? ChannelCondition::LOS : ChannelCondition::NLOS;
            params->m_o2iCondition = ctx.condition->GetO2iCondition();

            UpdateLinkGeometry(aMobOrdered,
                               bMobOrdered,
                               &params->m_dis2D,
                               &params->m_dis3D,
                               &params->m_endpointDisplacement2D,
                               &params->m_relativeDisplacement2D,
                               &params->m_lastPositionFirst,
                               &params->m_lastPositionSecond,
                               &params->m_lastRelativePosition2D);

            // UpdateLinkGeometry measures between the nodes' own positions. When
            // wraparound moved this link's transmitter, the device evaluated the
            // virtual one, so report that distance instead: a trace that trails
            // the geometry the channel was actually drawn from is worse than no
            // trace, because it reads as a disagreement between the two.
            if (ctx.sLocPerLinkValid && ctx.uMob)
            {
                const Vector rx = ctx.uMob->GetPosition();
                const double dx = ctx.sLocPerLink.x - rx.x;
                const double dy = ctx.sLocPerLink.y - rx.y;
                const double dz = ctx.sLocPerLink.z - rx.z;
                params->m_dis2D = std::sqrt(dx * dx + dy * dy);
                params->m_dis3D = std::sqrt(dx * dx + dy * dy + dz * dz);
            }
            // A drifted or static link keeps the LOS phase distance of its draw,
            // as the device does.
            if (ctx.lspReadIdx >= ws.scSkipMask.size() || ws.scSkipMask[ctx.lspReadIdx] == 0u)
            {
                params->m_losPhaseDistance3D = lk.d3d;
            }

            params->m_txSpeed = aMobOrdered->GetVelocity();
            params->m_rxSpeed = bMobOrdered->GetVelocity();
            // lk.DS is in nanoseconds; m_DS expects seconds.
            params->m_DS = lk.DS * 1e-9;
            // lk.K is linear; m_K_factor expects dB.
            params->m_K_factor = (lk.K > 0.0f) ? 10.0 * std::log10(static_cast<double>(lk.K)) : 0.0;
            params->m_ASD = lk.ASD;
            params->m_ASA = lk.ASA;
            params->m_ZSD = lk.ZSD;
            params->m_ZSA = lk.ZSA;
            params->m_reducedClusterNumber = static_cast<uint8_t>(cp.nCluster);
            // cp.delays are in nanoseconds (lk.DS stored as log10(ns));
            // m_delay must be in seconds for PRX and gen_spec_pow_kernel.
            params->m_delay.resize(cp.nCluster);
            for (uint32_t c = 0; c < cp.nCluster; ++c)
            {
                params->m_delay[c] = static_cast<double>(cp.delays[c]) * 1e-9;
            }
            // The PRX delay-sincos cache is keyed on dims only; this object
            // is REUSED across realizations, so stale phasors survive a
            // delay rewrite unless we invalidate here.
            params->m_cachedDelaySincos = ComplexMatrixArray();
            params->m_cachedRbWidth = 0.0;

            params->m_clusterPower.assign(cp.powers, cp.powers + cp.nCluster);
            params->m_cluster1st = static_cast<uint8_t>(cp.strongest2clustersIdx[0]);
            params->m_cluster2nd = static_cast<uint8_t>(cp.strongest2clustersIdx[1]);

            params->m_angle.resize(4);
            params->m_angle[AOA_INDEX].assign(cp.phinAoA, cp.phinAoA + cp.nCluster);
            params->m_angle[AOD_INDEX].assign(cp.phinAoD, cp.phinAoD + cp.nCluster);
            params->m_angle[ZOA_INDEX].assign(cp.thetanZOA, cp.thetanZOA + cp.nCluster);
            params->m_angle[ZOD_INDEX].assign(cp.thetanZOD, cp.thetanZOD + cp.nCluster);

            // Zero-fill in place: the params object is reused across refreshes,
            // so resizing the existing rows keeps their capacity (assigning a
            // fresh row per cluster allocated ~100 small vectors per link per
            // refresh).
            auto zeroFill2D = [](Double2DVector& v, size_t n, size_t m) {
                v.resize(n);
                for (auto& row : v)
                {
                    row.assign(m, 0.0);
                }
            };
            zeroFill2D(params->m_rayAoaRadian, cp.nCluster, cp.nRayPerCluster);
            zeroFill2D(params->m_rayAodRadian, cp.nCluster, cp.nRayPerCluster);
            zeroFill2D(params->m_rayZoaRadian, cp.nCluster, cp.nRayPerCluster);
            zeroFill2D(params->m_rayZodRadian, cp.nCluster, cp.nRayPerCluster);
            zeroFill2D(params->m_crossPolarizationPowerRatios, cp.nCluster, cp.nRayPerCluster);
            auto zeroFill3D = [](Double3DVector& v, size_t n, size_t m, size_t k) {
                v.resize(n);
                for (auto& page : v)
                {
                    page.resize(m);
                    for (auto& row : page)
                    {
                        row.assign(k, 0.0);
                    }
                }
            };

            // Per-ray angle data is only populated when packedOutputs were
            // transferred. Normal path skips to save 8.2 MB GPU->CPU read.
            constexpr double kDeg2Rad = M_PI / 180.0;
            if (!phiNmAoaFlat.empty())
            {
                for (uint32_t c = 0; c < cp.nCluster; ++c)
                {
                    for (uint32_t r = 0; r < cp.nRayPerCluster; ++r)
                    {
                        const uint32_t flat = FlatClusterRayIndex(ctx.lspReadIdx, c, r);
                        params->m_rayAoaRadian[c][r] = phiNmAoaFlat.at(flat) * kDeg2Rad;
                        params->m_rayAodRadian[c][r] = phiNmAodFlat.at(flat) * kDeg2Rad;
                        params->m_rayZoaRadian[c][r] = thetaNmZoaFlat.at(flat) * kDeg2Rad;
                        params->m_rayZodRadian[c][r] = thetaNmZodFlat.at(flat) * kDeg2Rad;
                        params->m_crossPolarizationPowerRatios[c][r] = xprFlat.at(flat);
                    }
                }
            }

            if (!rndpFlat.empty())
            {
                // Diag path: carry the GPU's per-ray initial phases
                // (4 per ray, degrees in the packed buffer; the CPU's
                // GetNewChannel expects radians). With angles, XPR and
                // phases all from the SAME GPU draw, the CPU builder
                // reproduces the GPU matrix exactly up to assembly-math
                // differences -- which is precisely what the hAB audit
                // measures.
                zeroFill3D(params->m_clusterPhase, cp.nCluster, cp.nRayPerCluster, 4u);
                for (uint32_t c = 0; c < cp.nCluster; ++c)
                {
                    for (uint32_t r = 0; r < cp.nRayPerCluster; ++r)
                    {
                        const uint32_t flat = FlatClusterRayIndex(ctx.lspReadIdx, c, r);
                        for (uint32_t p = 0; p < 4u; ++p)
                        {
                            params->m_clusterPhase[c][r][p] =
                                rndpFlat.at(size_t(flat) * 4u + p) * kDeg2Rad;
                        }
                    }
                }
            }
            else if (prev == params)
            {
                // The set is rewritten in place and keeps its phases when their
                // shape fits; a phase table is built row by row with one shape.
                const auto& ph = params->m_clusterPhase;
                if (ph.size() != cp.nCluster || ph.front().size() != cp.nRayPerCluster ||
                    ph.back().size() != cp.nRayPerCluster || ph.front().front().size() != 4u ||
                    ph.back().back().size() != 4u)
                {
                    zeroFill3D(params->m_clusterPhase, cp.nCluster, cp.nRayPerCluster, 4u);
                }
            }
            else if (prev && SameDims(prev->m_clusterPhase, cp.nCluster, cp.nRayPerCluster))
            {
                params->m_clusterPhase = prev->m_clusterPhase;
            }
            else
            {
                zeroFill3D(params->m_clusterPhase, cp.nCluster, cp.nRayPerCluster, 4u);
            }

            // Per-cluster shadowing Z_n (7.5-5): the GPU cluster kernel drew
            // it and folded it into cp.powers, but the CPU procedure-A update
            // (UpdateChannelParameters -> GenerateClusterPowers) recomputes
            // the powers from the drifted delays and THIS vector. Zeros here
            // made every drifted link lose its per-cluster shadowing on the
            // first update (a smoother, less concentrated power profile than
            // the CPU model's -> the mobility-only MIMO-SINR loss). Recover
            // Z_n from the generated powers: Z_n = -10 log10(P_n / e^{-tau_n
            // (r-1)/(r DS)}) up to one common constant, which the
            // normalization in GenerateClusterPowers cancels exactly.
            // r_tau, the cluster count and the cluster delay spread depend on the
            // scenario and the condition only, so the refresh's three tables
            // serve every link.
            const Ptr<const ParamsTable>& tbl =
                params->m_o2iCondition == ChannelCondition::O2I
                    ? ws.tO2i
                    : (params->m_losCondition == ChannelCondition::LOS ? ws.tLos : ws.tNlos);
            NS_ABORT_MSG_IF(!tbl, "No parameter table for a device-filled link");
            {
                // The host procedure A walks one shadowing term per cluster of
                // the table, pruned clusters included, as the CPU model draws
                // them; the pruned ones stay at zero.
                params->m_clusterShadowing.assign(
                    std::max<size_t>(cp.nCluster, tbl->m_numOfCluster),
                    0.0);
                const double ds = params->m_DS;
                if (ds > 0.0)
                {
                    const double rTau = tbl->m_rTau;
                    // The powers were drawn from the delays before the LOS scaling.
                    const double cTau =
                        params->HasLosRay() ? LosDelayScaling(params->m_K_factor) : 1.0;
                    for (uint32_t c = 0; c < cp.nCluster; ++c)
                    {
                        const double p = params->m_clusterPower[c];
                        const double base =
                            std::exp(-params->m_delay[c] * cTau * (rTau - 1.0) / rTau / ds);
                        if (p > 0.0 && base > 0.0)
                        {
                            params->m_clusterShadowing[c] = -10.0 * std::log10(p / base);
                        }
                    }
                }
            }
            params->m_attenuation_dB.assign(cp.nCluster, 0.0);
            params->m_nonSelfBlocking.clear();
            params->m_norRvAngles.clear();
            params->m_alpha.assign(cp.nCluster, 0.0);
            params->m_D.assign(cp.nCluster, 0.0);

            if (prev && prev->m_clusterXnNlosSign.size() == cp.nCluster)
            {
                params->m_clusterXnNlosSign = prev->m_clusterXnNlosSign;
            }
            else
            {
                // Random +-1 per cluster for the NLOS angle update (7.6-12);
                // the CPU model draws them at generation. All +1 drifted every
                // cluster's angles in the same direction. Derive them from the
                // link key so they are reproducible and consume no RNG stream.
                params->m_clusterXnNlosSign.resize(cp.nCluster);
                for (uint32_t c = 0; c < cp.nCluster; ++c)
                {
                    uint64_t h = (ctx.paramsKey ^ (uint64_t(c + 1) * 0x9E3779B97F4A7C15ull)) *
                                 1099511628211ull;
                    h ^= h >> 29;
                    params->m_clusterXnNlosSign[c] = (h & 1ull) ? 1 : -1;
                }
            }

            params->m_delayConsistency = params->m_delay;
            for (auto& d : params->m_delayConsistency)
            {
                d += params->m_dis3D / 3e8;
            }

            // The two strongest clusters split into three sub-clusters each,
            // delayed by 0, 1.28 and 2.56 times the cluster delay spread of
            // the link's table (TR 38.901 Table 7.5-5), as the device's own
            // CIR kernel and the CPU model place them; the device spectrum
            // kernels take these delays from here.
            FindStrongestClusters(params,
                                  tbl,
                                  &params->m_cluster1st,
                                  &params->m_cluster2nd,
                                  &params->m_delay,
                                  &params->m_angle,
                                  &params->m_alpha,
                                  &params->m_D,
                                  &params->m_clusterPower);

            params->m_cachedAngleSincos.clear();
            PrecomputeAnglesSinCos(params, &params->m_cachedAngleSincos);
#ifdef NS3_3GPP_CALIBRATION_TRACE
            LogParamRow("gpu", ctx.condition, ctx.sNodeId, ctx.uNodeId, params);
#endif

            if (auto ait = m_scAuditRef.find(ctx.paramsKey); ait != m_scAuditRef.end())
            {
                const auto& ref = ait->second;
                const uint32_t n = std::min<uint32_t>(cp.nCluster, ref.nClus);
                double dDel = 0.0;
                double dPow = 0.0;
                double dAng = 0.0;
                for (uint32_t c = 0; c < n && c < ref.delay.size() && c < ref.power.size(); ++c)
                {
                    dDel = std::max(dDel, std::abs(params->m_delay[c] - ref.delay[c]) * 1e9);
                    dPow = std::max(dPow, std::abs(params->m_clusterPower[c] - ref.power[c]));
                    for (auto dir : {AOA_INDEX, AOD_INDEX, ZOA_INDEX, ZOD_INDEX})
                    {
                        double d = std::abs(params->m_angle[dir][c] - ref.angle[dir][c]);
                        while (d > 180.0)
                        {
                            d = std::abs(d - 360.0);
                        }
                        dAng = std::max(dAng, d);
                    }
                }
                static int s_auditDetail = 0;
                if (s_auditDetail++ < 2)
                {
                    for (uint32_t c = 0; c < n && c < ref.delay.size(); ++c)
                    {
                        std::fprintf(
                            stderr,
                            "[MEZ_SC_AUDIT_C] key=%llu c=%u gpu: d=%.3f ns p=%.5f aoa=%.3f "
                            "aod=%.3f zoa=%.3f zod=%.3f | cpu: d=%.3f p=%.5f aoa=%.3f "
                            "aod=%.3f zoa=%.3f zod=%.3f | Zcpu=%.3f\n",
                            (unsigned long long)ctx.paramsKey,
                            c,
                            params->m_delay[c] * 1e9,
                            params->m_clusterPower[c],
                            params->m_angle[AOA_INDEX][c],
                            params->m_angle[AOD_INDEX][c],
                            params->m_angle[ZOA_INDEX][c],
                            params->m_angle[ZOD_INDEX][c],
                            ref.delay[c] * 1e9,
                            ref.power[c],
                            ref.angle[AOA_INDEX][c],
                            ref.angle[AOD_INDEX][c],
                            ref.angle[ZOA_INDEX][c],
                            ref.angle[ZOD_INDEX][c],
                            c < params->m_clusterShadowing.size() ? params->m_clusterShadowing[c]
                                                                  : 0.0);
                    }
                }
                std::fprintf(stderr,
                             "[MEZ_SC_AUDIT] t=%.4f key=%llu nClus=%u/%u maxd: delay=%.4g ns "
                             "power=%.4g angle=%.4g deg\n",
                             Simulator::Now().GetSeconds(),
                             (unsigned long long)ctx.paramsKey,
                             unsigned(cp.nCluster),
                             unsigned(ref.nClus),
                             dDel,
                             dPow,
                             dAng);
                m_scAuditRef.erase(ait);
            }

            // -- MEZ_PROBE_ASM=N: generator draw-distribution probe ----------
            // Assembly-vs-RNG localizer that IS reachable in the data-plane
            // (unlike the dead RunDiagnosticAudits, which needs the legacy
            // m_channelMatrixMap the GPU-native path never fills). `params`
            // now carries the COMPLETE GPU draw. Assemble it in f64
            // (GetNewChannel) and compare against an INDEPENDENT ns-3 CPU draw
            // of the SAME link/geometry. Equal K-factor / delay-spread / total
            // power distributions => the two PRNGs (GPU xoshiro128**+f32
            // Box-Muller vs ns-3 RandomVariableStream) are statistically
            // equivalent, so the throughput gap is realization noise or f32
            // assembly (arithmetic already audited clean); a systematic GPU
            // shift localizes the gap to the GPU draw distribution. Diag-only:
            // the extra draw advances the CPU RNG stream, so use dedicated
            // probe runs, never the paper campaign. N caps the sampled links.
            static const int s_probeAsm = []() {
                const char* e = std::getenv("MEZ_PROBE_ASM");
                return e ? std::atoi(e) : 0;
            }();
            if (s_probeAsm > 0)
            {
                static uint64_t s_probeN = 0;
                if (s_probeN < static_cast<uint64_t>(s_probeAsm))
                {
                    ++s_probeN;
                    auto tbl = GetThreeGppTable(aMobOrdered, bMobOrdered, ctx.condition);
                    auto gpuMat = ThreeGppChannelModel::GetNewChannel(params,
                                                                      tbl,
                                                                      ctx.sMob,
                                                                      ctx.uMob,
                                                                      ctx.sAnt,
                                                                      ctx.uAnt);
                    auto cpuPar =
                        GenerateChannelParameters(ctx.condition, tbl, aMobOrdered, bMobOrdered);
                    auto cpuMat = ThreeGppChannelModel::GetNewChannel(cpuPar,
                                                                      tbl,
                                                                      ctx.sMob,
                                                                      ctx.uMob,
                                                                      ctx.sAnt,
                                                                      ctx.uAnt);
                    auto totPow = [](const Ptr<ChannelMatrix>& m) -> double {
                        if (!m)
                        {
                            return -1.0;
                        }
                        const auto& v = m->m_channel.GetValues();
                        double a = 0.0;
                        for (const auto& z : v)
                        {
                            a += std::norm(z);
                        }
                        return a;
                    };
                    const double pg = totPow(gpuMat);
                    const double pc = totPow(cpuMat);
                    const double maxCPg = params->m_clusterPower.empty()
                                              ? -1.0
                                              : *std::max_element(params->m_clusterPower.begin(),
                                                                  params->m_clusterPower.end());
                    const double maxCPc = (cpuPar && !cpuPar->m_clusterPower.empty())
                                              ? *std::max_element(cpuPar->m_clusterPower.begin(),
                                                                  cpuPar->m_clusterPower.end())
                                              : -1.0;
                    std::fprintf(stderr,
                                 "[MEZ_PROBE] cid=%u uid=%u cond=%c K_gpu=%.2f K_cpu=%.2f "
                                 "DS_gpu=%.1f DS_cpu=%.1f nClus_gpu=%u nClus_cpu=%u "
                                 "maxCP_gpu=%.3f maxCP_cpu=%.3f totPowGpu=%.4f totPowCpu=%.4f "
                                 "ratioDb=%.3f\n",
                                 ctx.cid,
                                 ctx.uid,
                                 (params->m_losCondition == ChannelCondition::LOS) ? 'L' : 'N',
                                 params->m_K_factor,
                                 cpuPar ? cpuPar->m_K_factor : -99.0,
                                 params->m_DS * 1e9,
                                 cpuPar ? cpuPar->m_DS * 1e9 : -1.0,
                                 unsigned(params->m_reducedClusterNumber),
                                 cpuPar ? unsigned(cpuPar->m_reducedClusterNumber) : 0u,
                                 maxCPg,
                                 maxCPc,
                                 pg,
                                 pc,
                                 (pg > 0 && pc > 0) ? 10.0 * std::log10(pg / pc) : -99.0);
                }
            }

            // Fill flat delay + spatial-projection arrays for fast DelayProj.
            {
                const size_t bBase = size_t(bi) * numClusters_pop;
                const size_t nc = std::min(params->m_delay.size(), size_t(numClusters_pop));
                for (size_t c = 0; c < nc; ++c)
                {
                    bucketDelaysFlat[bBase + c] = static_cast<float>(params->m_delay[c]);
                }
                const auto& cas = params->m_cachedAngleSincos;
                if (cas.size() > ZOD_INDEX)
                {
                    const size_t ncD = std::min({nc,
                                                 cas[ZOA_INDEX].size(),
                                                 cas[ZOD_INDEX].size(),
                                                 cas[AOA_INDEX].size(),
                                                 cas[AOD_INDEX].size()});
                    const Vector sSpd = ctx.sMob ? ctx.sMob->GetVelocity() : Vector(0, 0, 0);
                    const Vector uSpd = ctx.uMob ? ctx.uMob->GetVelocity() : Vector(0, 0, 0);
                    for (size_t c = 0; c < ncD; ++c)
                    {
                        bucketSpatialProj[bBase + c] =
                            cas[ZOA_INDEX][c].first * cas[AOA_INDEX][c].second * uSpd.x +
                            cas[ZOA_INDEX][c].first * cas[AOA_INDEX][c].first * uSpd.y +
                            cas[ZOA_INDEX][c].second * uSpd.z +
                            cas[ZOD_INDEX][c].first * cas[AOD_INDEX][c].second * sSpd.x +
                            cas[ZOD_INDEX][c].first * cas[AOD_INDEX][c].first * sSpd.y +
                            cas[ZOD_INDEX][c].second * sSpd.z;
                    }
                }
            }

            // Lite uncached (REM / attachment) path: the per-link power is
            // read straight from m_specPowFlat, so skip the otherwise-
            // discarded ns-3 ChannelMatrix + longTerm float->double copies
            // (the single largest CPU cost, and the source of the per-chunk
            // heap churn). The delay / spatial-projection arrays the spectrum
            // batch needs were already filled above.
            if (ws.liteUncached)
            {
                continue;
            }

            // Build ChannelMatrix from GPU matrix output.
            const uint8_t numOverallCluster =
                params->m_cluster1st != params->m_cluster2nd
                    ? static_cast<uint8_t>(params->m_reducedClusterNumber + 4)
                    : static_cast<uint8_t>(params->m_reducedClusterNumber + 2);

            writtenMatrices.insert(ctx.matrixKey);
            m_matrixSourceParams[ctx.matrixKey] = params;
            Ptr<ChannelMatrix>& matrixRef = m_channelMatrixMap[ctx.matrixKey];
            if (!matrixRef)
            {
                matrixRef = Create<ChannelMatrix>();
                matrixRef->m_channel =
                    MatrixBasedChannelModel::Complex3DVector(bUSize, bSSize, numOverallCluster);
            }
            else if (matrixRef->m_channel.GetNumRows() != bUSize ||
                     matrixRef->m_channel.GetNumCols() != bSSize ||
                     matrixRef->m_channel.GetNumPages() != numOverallCluster)
            {
                matrixRef->m_channel =
                    MatrixBasedChannelModel::Complex3DVector(bUSize, bSSize, numOverallCluster);
            }
            ChannelMatrix* matrix = PeekPointer(matrixRef);
            matrix->m_generatedTime = Simulator::Now();
            matrix->m_nodeIds = std::make_pair(ctx.sNodeId, ctx.uNodeId);
            matrix->m_antennaPair = std::make_pair(ctx.sAntId, ctx.uAntId);
            const size_t perPage = size_t(bUSize) * bSSize;
            const size_t linkBase = bi * perLinkMatLen;
            const size_t linkCells = perPage * size_t(numOverallCluster);
            // Element-matrix value copy (float GPU output -> the ns-3
            // double ChannelMatrix). In steady state these VALUES are
            // rarely consumed: PRX evals are served from the spec/lt
            // caches and only the entry's m_generatedTime (refreshed
            // above) gates hit freshness. The copy is however the
            // single largest CPU cost of a MIMO refresh (~4 GB of
            // converted writes per refresh at 630 links x 128x4 x 24
            // pages). MEZ_SKIP_MATCOPY=1 skips it after the entry's
            // FIRST fill; consumers that DO read values element-wise
            // (PRX CalcLongTerm fallback on a beam change, the
            // MEZ_DIAG_H audits) then see the previous refresh's
            // realization -- acceptable when beams are static (the
            // calibration scenarios) but wrong for beam-sweeping
            // configs, hence opt-in.
            static const bool skipMatCopy = []() {
                const char* e = std::getenv("MEZ_SKIP_MATCOPY");
                return (e && e[0] == '1' && e[1] == '\0');
            }();
            const bool wideBucket =
                m_ltRayOn && !m_hostMatrixAlways &&
                uint64_t(bw.ltSPorts) * bw.ltUPorts * 24u > LtRing().narrowElems;
            const bool firstFill = !wideBucket &&
                                   matrix->m_channel.GetValues().size() == linkCells &&
                                   matrix->m_channel(0, 0, 0) == std::complex<double>{};
            const bool deviceOnly = HResidentEnabled() && m_ltRayOn && !m_hostMatrixAlways;
            if (!wideBucket && !deviceOnly && (!skipMatCopy || firstFill))
            {
                NS_ASSERT_MSG(linkBase + linkCells <= matFlat.size(),
                              "Mez::Populate: matFlat OOB: linkBase="
                                  << linkBase << " linkCells=" << linkCells << " matFlat.size()="
                                  << matFlat.size() << " (lspReadIdx=" << ctx.lspReadIdx
                                  << " perLinkMatLen=" << perLinkMatLen << ")");
                const std::complex<float>* __restrict__ src = matFlat.data() + linkBase;
                std::complex<double>* __restrict__ dst = matrix->m_channel.GetPagePtr(0);
                for (size_t k = 0; k < linkCells; ++k)
                {
                    const auto* sr = reinterpret_cast<const float*>(src + k);
                    auto* dr = reinterpret_cast<double*>(dst + k);
                    dr[0] = static_cast<double>(sr[0]);
                    dr[1] = static_cast<double>(sr[1]);
                }
                // This link's matrix values are now materialised. Once every
                // link of a chunk is recorded here, GenerateMatricesAndLongTerm
                // stops reading the matrix back from the GPU under
                // MEZ_SKIP_MATCOPY (see m_matValuesFilled).
                m_matValuesFilled[ctx.matrixKey] = matrix->m_generatedTime;
                if (auto pit = m_channelParamsMap.find(ctx.paramsKey);
                    pit != m_channelParamsMap.end() && pit->second)
                {
                }
            }
            else if (wideBucket || deviceOnly)
            {
                // The values stay on the device: whatever the host array holds is
                // an earlier realization (or zeros after a resize), so it must be
                // read back before a host evaluation uses it. The generation time
                // alone cannot tell them apart when the update period is zero.
                m_matValuesFilled.erase(ctx.matrixKey);
            }

            // Build per-link LongTerm from GPU output.
            {
                static const bool diagLt3 = []() {
                    const char* e = std::getenv("MEZ_DIAG_H");
                    return e && e[0] == '1';
                }();
                if (diagLt3 && bi == 0)
                {
                    std::fprintf(stderr,
                                 "[MEZ_DIAG_H] Populate lt-write probe bucket(s=%u,u=%u): "
                                 "ltFlatEmpty=%d sAnt=%d uAnt=%d\n",
                                 bSSize,
                                 bUSize,
                                 longTermFlat.empty() ? 1 : 0,
                                 ctx.sAnt != nullptr,
                                 ctx.uAnt != nullptr);
                }
            }
            if (!longTermFlat.empty() && ctx.sAnt && ctx.uAnt)
            {
                const size_t ltPerPage = size_t(ltUPorts) * ltSPorts;
                const size_t ltPerLink = ltPerPage * SlsChanWgpu::kMatMaxPages;
                const size_t ltLinkBase = bi * ltPerLink;
                const size_t ltCells = ltPerPage * size_t(numOverallCluster);
                NS_ASSERT_MSG(ltLinkBase + ltCells <= longTermFlat.size(),
                              "Mez::Populate: longTermFlat OOB: ltLinkBase="
                                  << ltLinkBase << " ltCells=" << ltCells << " longTermFlat.size()="
                                  << longTermFlat.size() << " (lspReadIdx=" << ctx.lspReadIdx
                                  << " ltPerLink=" << ltPerLink << ")");
                // A1: a virtual multi-beam entry shares the link's channel state but
                // carries a different (sW,uW); its result belongs in the multi-beam
                // cache, never in the single-beam snapshot entry.
                GpuLongTermEntry& entryRef = ctx.multiBeamKey
                                                 ? m_gpuLongTermMultiMap[ctx.multiBeamKey]
                                                 : m_gpuLongTermMap[ctx.matrixKey];
                Ptr<Complex3DVector> longTerm;
                if (entryRef.longTerm && entryRef.longTerm->GetNumRows() == ltUPorts &&
                    entryRef.longTerm->GetNumCols() == ltSPorts &&
                    entryRef.longTerm->GetNumPages() == numOverallCluster)
                {
                    longTerm = ConstCast<Complex3DVector>(entryRef.longTerm);
                }
                else
                {
                    longTerm = Create<Complex3DVector>(static_cast<uint16_t>(ltUPorts),
                                                       static_cast<uint16_t>(ltSPorts),
                                                       numOverallCluster);
                }
                const std::complex<float>* ltSrc = longTermFlat.data() + ltLinkBase;
                std::complex<double>* ltDst = longTerm->GetPagePtr(0);
                for (size_t k = 0; k < ltCells; ++k)
                {
                    const auto* sr = reinterpret_cast<const float*>(ltSrc + k);
                    auto* dr = reinterpret_cast<double*>(ltDst + k);
                    dr[0] = static_cast<double>(sr[0]);
                    dr[1] = static_cast<double>(sr[1]);
                }
                const auto& sBV =
                    ctx.sBeamVec.GetSize() ? ctx.sBeamVec : ctx.sAnt->GetBeamformingVectorRef();
                // Must mirror the beam actually packed into ltUWFlat, or a virtual
                // multi-beam entry would be cached under a hash nobody looks up.
                const auto& uBV =
                    ctx.uBeamVec.GetSize() ? ctx.uBeamVec : ctx.uAnt->GetBeamformingVectorRef();
                entryRef.longTerm = longTerm;
                entryRef.sWHash = CanonicalBeamHash(*ctx.sAnt, ctx.sBeamVec);
                entryRef.uWHash = CanonicalBeamHash(*ctx.uAnt, ctx.uBeamVec);
                entryRef.sWSize = sBV.GetSize();
                entryRef.uWSize = uBV.GetSize();
                entryRef.generatedTime = matrix->m_generatedTime;
                entryRef.gpuLinkIdx = static_cast<uint32_t>(ctx.lspReadIdx);
                entryRef.ltUPorts = ltUPorts;
                entryRef.ltSPorts = ltSPorts;
            }
        }
    }

    // Every matrix is registered with the parameters it came from (the base
    // model's CPU builds and this fill alike). A set rewritten in place keeps
    // its identity and, within one instant, its stamp, so a matrix built from
    // its previous contents and not rebuilt by this pass no longer belongs to
    // it. Drop it, and void its stamp so that evaluation caches holding it
    // miss as well.
    if (!rewrittenParams.empty())
    {
        for (auto it = m_matrixSourceParams.begin(); it != m_matrixSourceParams.end();)
        {
            if (!rewrittenParams.contains(PeekPointer(it->second)) ||
                writtenMatrices.contains(it->first))
            {
                ++it;
                continue;
            }
            if (auto matIt = m_channelMatrixMap.find(it->first); matIt != m_channelMatrixMap.end())
            {
                matIt->second->m_generatedTime = Time::Min();
                m_channelMatrixMap.erase(matIt);
            }
            it = m_matrixSourceParams.erase(it);
        }
    }

    mezPrintMem("post-Populate");
}

void
ThreeGppChannelModelWgpuMezzanine::RunSpectrumBatch(RefreshWorkspace& ws, BucketWorkspace& bw)
{
    auto* gpu = ws.gpu;
    auto& runtimeLinks = ws.runtimeLinks;
    const std::vector<size_t>& bucketLinkIdxs = *bw.bucketLinkIdxs;
    const uint32_t bSSize = bw.bSSize;
    const uint32_t bUSize = bw.bUSize;
    const uint32_t nBucketLinks = bw.nBucketLinks;
    const bool ltCanDispatch = bw.ltCanDispatch;
    const uint32_t ltSPorts = bw.ltSPorts;
    const uint32_t ltUPorts = bw.ltUPorts;
    const uint32_t chunkSizeSpec = bw.chunkSizeSpec;
    const size_t perLinkLT = bw.perLinkLT;
    const uint32_t sbNumRb = ws.sbNumRb;
    const uint64_t rbFreqsHash = ws.rbFreqsHash;
    auto& longTermFlat = g_mezScratch.longTermFlat;
    auto& chunkDelays = g_mezScratch.chunkDelays;
    auto& chunkDoppler = g_mezScratch.chunkDoppler;
    auto& chunkBatchH = g_mezScratch.chunkBatchH;
    auto& chunkBatchPow = g_mezScratch.chunkBatchPow;
    auto& bucketDelaysFlat = g_mezScratch.bucketDelaysFlat;
    auto& bucketSpatialProj = g_mezScratch.bucketSpatialProj;

    // -- GenSpec batch for this bucket --------------------------------
    const bool wideBucket = m_ltRayOn && !m_hostMatrixAlways &&
                            uint64_t(ltSPorts) * ltUPorts * 24u > LtRing().narrowElems;
    // Under the spectrum-cache bypass the batch's rows are read by nobody but
    // the forced beam sweep (attachment) and the uncached lite path.
    const bool batchUnread = m_bypassGpuBatch && !m_forceBeamVariants && !ws.liteUncached;
    if (!m_batchRbFreqs.empty() && ltCanDispatch && !wideBucket && !batchUnread)
    {
        SLS_PHASE_SCOPE("Mez::GenSpecBatch");
        const uint32_t numClusters = SlsChanWgpu::kMatMaxPages;
        const uint32_t numRb = sbNumRb;
        const uint32_t numRxPorts = ltUPorts;
        const uint32_t numTxPorts = ltSPorts;

        // M>1 slot lookahead: pre-compute the per-port H for M future
        // slots. Layout: slot s, link bi ->
        // m_specHFlat[s*nBucketLinks*numRb*rxtx + bi*numRb*rxtx].
        const uint32_t batchM = m_batchM;
        const double slotDurationSec = m_slotDuration.GetSeconds();
        const double slotTime = Simulator::Now().GetSeconds();

        m_reducedPowNumRb = numRb;
        // Grow the flat H buffer to hold M slots of complex per-port
        // matrices. CPU-miss (D-3b) entries live in m_specHCpuFlat,
        // so this array is exclusively batch-owned.
        //
        // Each BUCKET gets its own region starting at m_specHBucketBase
        // (a per-refresh running offset). The previous layout started
        // every bucket at offset 0, so with more than one antenna
        // bucket the later bucket silently clobbered the earlier
        // bucket's slabs while both buckets' entries carried fresh
        // generatedTime stamps -- evals on earlier-bucket links then
        // HIT and consumed another bucket's channel.
        const size_t rxtxSb = size_t(numRxPorts) * numTxPorts;
        // One flat-buffer region per beam variant. Variant longTerm was
        // produced in the MATRIX region (m_ltVariantFlat) and is uploaded
        // below; recomputing it here would read a stale channel matrix.
        static const bool s_specMultiBeam = []() {
            const char* e = std::getenv("MEZ_LT_MULTIBEAM");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        uint32_t nSpecVariants = 0;
        // MEZ_SPEC_VARIANTS=1 re-enables pre-computing the SPECTRUM for
        // predicted beams. Measured a net loss at every cap (~160 us/entry
        // against the ~80 us miss it avoids), so it is OFF by default. The
        // longTerm prediction (served lazily from m_ltVariantFlat) is the part
        // with a favourable ratio: 5.1 us GPU vs ~54 us CPU CalcLongTerm.
        static const bool s_specVariantsOn = []() {
            const char* e = std::getenv("MEZ_SPEC_VARIANTS");
            return e && e[0] == '1';
        }();
        if ((s_specMultiBeam && s_specVariantsOn) || m_forceBeamVariants)
        {
            nSpecVariants = std::min<uint32_t>(uint32_t(m_ltVariantFlat.size()), m_ltMaxPasses);
        }
        const size_t bucketBase = m_specHBucketBase;
        const size_t bucketRegionOne = size_t(batchM) * nBucketLinks * numRb * rxtxSb;
        const size_t bucketRegion = bucketRegionOne * (size_t(nSpecVariants) + 1);
        m_specHBucketBase += bucketRegion;
        if (m_specHFlat.size() < bucketBase + bucketRegion)
        {
            m_specHFlat.resize(bucketBase + bucketRegion);
        }
        // Scalar power arrays mirror the H layout without the rxtx factor.
        const size_t powBucketBase = m_powBucketBase;
        const size_t powBucketRegionOne = size_t(batchM) * nBucketLinks * numRb;
        const size_t powBucketRegion = powBucketRegionOne * (size_t(nSpecVariants) + 1);
        m_powBucketBase += powBucketRegion;
        if (m_specPowFlat.size() < powBucketBase + powBucketRegion)
        {
            m_specPowFlat.resize(powBucketBase + powBucketRegion);
            m_specPowRevFlat.resize(powBucketBase + powBucketRegion);
        }

        // ONE dispatch carries every beam variant: dt (phase * Doppler) is
        // beam-independent, so gen_spec_pow_kernel computes it once per thread
        // and loops beams internally. Previously each variant was a separate
        // dispatch that recomputed dt and re-read the whole link set.
        const uint32_t nBeamsAll = nSpecVariants + 1;
        std::vector<std::complex<float>> ltMulti;
        for (uint32_t chunkStart = 0; chunkStart < nBucketLinks; chunkStart += chunkSizeSpec)
        {
            const uint32_t chunkLen = std::min(chunkSizeSpec, nBucketLinks - chunkStart);

            {
                SLS_PHASE_SCOPE("Mez::SB::UploadLT");
                // Long-term vectors are the same for all M slots; upload once.
                // Slab 0 = snapshot beam; slabs 1..K = predicted beams from
                // m_ltVariantFlat (built in the matrix region, indexed by BUCKET
                // link so the two regions' chunkings need not match). One
                // upload feeds the single multi-beam dispatch below.
                if (nBeamsAll > 1)
                {
                    ltMulti.resize(size_t(nBeamsAll) * chunkLen * perLinkLT);
                    std::memcpy(ltMulti.data(),
                                longTermFlat.data() + size_t(chunkStart) * perLinkLT,
                                size_t(chunkLen) * perLinkLT * sizeof(std::complex<float>));
                    for (uint32_t kb = 1; kb < nBeamsAll; ++kb)
                    {
                        std::memcpy(ltMulti.data() + size_t(kb) * chunkLen * perLinkLT,
                                    m_ltVariantFlat[kb - 1].data() + size_t(chunkStart) * perLinkLT,
                                    size_t(chunkLen) * perLinkLT * sizeof(std::complex<float>));
                    }
                    gpu->uploadLongTermBatch(ltMulti.data(),
                                             chunkLen,
                                             ltSPorts,
                                             ltUPorts,
                                             nBeamsAll);
                }
                else
                {
                    gpu->uploadLongTermBatch(longTermFlat.data() + size_t(chunkStart) * perLinkLT,
                                             chunkLen,
                                             ltSPorts,
                                             ltUPorts);
                }
            }

            // -- Per-link delays and spatial Doppler projections -------
            // Delays (cluster-specific, time-independent) are computed
            // once per chunk.  The spatial Doppler projection
            //   proj[link][c] = dot(angles, speeds) + 2*alpha*D
            // is also time-independent; the actual Doppler factor at
            // slot s is exp(j * (slotTime + s*dt) * 2pi*fc/c * proj[c]).
            {
                SLS_PHASE_SCOPE("Mez::SB::DelayProj");
                chunkDelays.assign(size_t(chunkLen) * numClusters, 0.0f);
                // Spatial projection reused across M slots.
                // proj[li * numClusters + c] stores the unitless projection
                // so that tempDoppler_s[c] = dopplerScale_s * proj[c].
                std::vector<double> chunkSpatialProj(size_t(chunkLen) * numClusters, 0.0);
                // Fast path: use pre-built flat arrays to avoid m_channelParamsMap
                // pointer-chasing (~39 ms per bucket saved).
                if (!bucketDelaysFlat.empty() &&
                    size_t(chunkStart + chunkLen) * numClusters <= bucketDelaysFlat.size())
                {
                    const size_t cBytes = numClusters * sizeof(float);
                    const size_t spBytes = numClusters * sizeof(double);
                    for (uint32_t li = 0; li < chunkLen; ++li)
                    {
                        const size_t i = size_t(chunkStart) + li;
                        const size_t bBase = i * numClusters;
                        const size_t baseIdx = size_t(li) * numClusters;
                        std::memcpy(chunkDelays.data() + baseIdx,
                                    bucketDelaysFlat.data() + bBase,
                                    cBytes);
                        std::memcpy(chunkSpatialProj.data() + baseIdx,
                                    bucketSpatialProj.data() + bBase,
                                    spBytes);
                    }
                }
                else
                {
                    for (uint32_t li = 0; li < chunkLen; ++li)
                    {
                        const size_t i = size_t(chunkStart) + li;
                        const auto& ctx = runtimeLinks[bucketLinkIdxs[i]];
                        auto pit = m_channelParamsMap.find(ctx.paramsKey);
                        if (pit == m_channelParamsMap.end())
                        {
                            continue;
                        }
                        const auto p = DynamicCast<const ThreeGppChannelParams>(pit->second);
                        if (!p)
                        {
                            continue;
                        }
                        const size_t nc = std::min(size_t(numClusters), p->m_delay.size());
                        const size_t baseIdx = size_t(li) * numClusters;
                        for (size_t c = 0; c < nc; ++c)
                        {
                            chunkDelays[baseIdx + c] = static_cast<float>(p->m_delay[c]);
                        }
                        if (p->m_cachedAngleSincos.size() <= ZOD_INDEX)
                        {
                            continue;
                        }
                        const Vector sSpeed = ctx.sMob ? ctx.sMob->GetVelocity() : Vector(0, 0, 0);
                        const Vector uSpeed = ctx.uMob ? ctx.uMob->GetVelocity() : Vector(0, 0, 0);
                        const size_t ncDop = std::min({nc,
                                                       p->m_alpha.size(),
                                                       p->m_D.size(),
                                                       p->m_cachedAngleSincos[ZOA_INDEX].size(),
                                                       p->m_cachedAngleSincos[ZOD_INDEX].size(),
                                                       p->m_cachedAngleSincos[AOA_INDEX].size(),
                                                       p->m_cachedAngleSincos[AOD_INDEX].size()});
                        const auto& zoa = p->m_cachedAngleSincos[ZOA_INDEX];
                        const auto& zod = p->m_cachedAngleSincos[ZOD_INDEX];
                        const auto& aoa = p->m_cachedAngleSincos[AOA_INDEX];
                        const auto& aod = p->m_cachedAngleSincos[AOD_INDEX];
                        for (size_t c = 0; c < ncDop; ++c)
                        {
                            chunkSpatialProj[baseIdx + c] =
                                zoa[c].first * aoa[c].second * uSpeed.x +
                                zoa[c].first * aoa[c].first * uSpeed.y + zoa[c].second * uSpeed.z +
                                zod[c].first * aod[c].second * sSpeed.x +
                                zod[c].first * aod[c].first * sSpeed.y + zod[c].second * sSpeed.z +
                                2.0 * p->m_alpha[c] * p->m_D[c];
                        }
                    }
                } // end fallback

                // -- Per-slot Doppler -> dispatch (all M) -> wait -> readback --
                // Submit all M slot dispatches without stalling between them.
                // Each slot writes to a distinct region of reduceBatchOutBuf_
                // via out_offset.  A single waitForSpecBatch() + batch readback
                // replaces the previous Mx(waitIdle+readback) pattern.
                chunkBatchH.resize(size_t(batchM) * chunkLen * numRb * rxtxSb);
                for (uint32_t s = 0; s < batchM; ++s)
                {
                    const double dopplerScale_s =
                        2.0 * M_PI * (slotTime + s * slotDurationSec) * m_frequency / 3e8;

                    {
                        SLS_PHASE_SCOPE("Mez::SB::DopplerPrep");
                        chunkDoppler.assign(size_t(chunkLen) * numClusters,
                                            std::complex<float>(1.0f, 0.0f));
                        for (uint32_t li = 0; li < chunkLen; ++li)
                        {
                            const size_t baseIdx = size_t(li) * numClusters;
                            for (size_t c = 0; c < numClusters; ++c)
                            {
                                const double proj = chunkSpatialProj[baseIdx + c];
                                if (proj == 0.0)
                                {
                                    continue; // unset entry (nc < numClusters)
                                }
                                const double phase = dopplerScale_s * proj;
                                chunkDoppler[baseIdx + c] =
                                    std::complex<float>(static_cast<float>(std::cos(phase)),
                                                        static_cast<float>(std::sin(phase)));
                            }
                        }
                    }

                    {
                        SLS_PHASE_SCOPE("Mez::SB::Dispatch");
                        gpu->genSpecBatch(chunkLen,
                                          numClusters,
                                          numRb,
                                          numRxPorts,
                                          numTxPorts,
                                          ltUPorts,
                                          ltSPorts,
                                          chunkDelays,
                                          chunkDoppler,
                                          m_batchRbFreqs,
                                          s,
                                          batchM,
                                          nBeamsAll);
                    }
                } // end slot dispatch loop
                {
                    SLS_PHASE_SCOPE("Mez::SB::WaitIdle");
                    gpu->waitForSpecBatch();
                }
                // One readback + scatter per beam section, while THIS chunk's
                // results are still resident in the GPU buffers.
                for (uint32_t beamK = 0; beamK < nBeamsAll; ++beamK)
                {
                    const size_t varHBase = bucketBase + size_t(beamK) * bucketRegionOne;
                    const size_t varPowBase = powBucketBase + size_t(beamK) * powBucketRegionOne;
                    {
                        SLS_PHASE_SCOPE("Mez::SB::Readback");
                        chunkBatchPow.resize(2 * size_t(batchM) * chunkLen * numRb);
                        gpu->readSpecHAndPowBatchInto(chunkLen,
                                                      numRb,
                                                      static_cast<uint32_t>(rxtxSb),
                                                      batchM,
                                                      chunkBatchH.data(),
                                                      chunkBatchPow.data(),
                                                      beamK);
                    }
                    // MEZ_DIAG_H: kernel-I/O consistency -- recompute H for
                    // chunk link 0, rb 0 on the CPU from the exact buffers
                    // the kernel consumed and compare with the readback.
                    static const bool diagHsb = []() {
                        const char* e = std::getenv("MEZ_DIAG_H");
                        return e && e[0] == '1';
                    }();
                    if (diagHsb && chunkStart == 0 && !m_batchRbFreqs.empty())
                    {
                        const double fc0 = m_batchRbFreqs[0];
                        std::fprintf(stderr, "[MEZ_DIAG_H] specAB rb0 link0: ");
                        for (uint32_t sp = 0; sp < std::min<uint32_t>(numTxPorts, 4); ++sp)
                        {
                            for (uint32_t up = 0; up < std::min<uint32_t>(numRxPorts, 1); ++up)
                            {
                                std::complex<double> acc{0.0, 0.0};
                                for (uint32_t c = 0; c < numClusters; ++c)
                                {
                                    const double th = -2.0 * M_PI * fc0 * double(chunkDelays[c]);
                                    const std::complex<double> ds{std::cos(th), std::sin(th)};
                                    const std::complex<double> dop{double(chunkDoppler[c].real()),
                                                                   double(chunkDoppler[c].imag())};
                                    const auto lt =
                                        longTermFlat[size_t(c) * numRxPorts * numTxPorts +
                                                     sp * numRxPorts + up];
                                    acc += std::complex<double>(lt.real(), lt.imag()) * ds * dop;
                                }
                                const auto g =
                                    chunkBatchH[size_t(0) * rxtxSb + sp * numRxPorts + up];
                                std::fprintf(stderr,
                                             "sp%u gpu(%.3f,%.3f) ref(%.3f,%.3f) | ",
                                             sp,
                                             g.real(),
                                             g.imag(),
                                             acc.real(),
                                             acc.imag());
                            }
                        }
                        std::fprintf(stderr, "\n");
                    }

                    // Scatter chunkBatchH[s][li] -> bucket region of m_specHFlat,
                    // and the scalar power halves into m_specPowFlat / RevFlat.
                    const size_t perLinkH = size_t(numRb) * rxtxSb;
                    const size_t powRevHalf = size_t(batchM) * chunkLen * numRb;
                    for (uint32_t s = 0; s < batchM; ++s)
                    {
                        std::memcpy(m_specHFlat.data() + varHBase +
                                        size_t(s) * nBucketLinks * perLinkH +
                                        size_t(chunkStart) * perLinkH,
                                    chunkBatchH.data() + size_t(s) * chunkLen * perLinkH,
                                    size_t(chunkLen) * perLinkH * sizeof(std::complex<float>));
                        std::memcpy(m_specPowFlat.data() + varPowBase +
                                        size_t(s) * nBucketLinks * numRb +
                                        size_t(chunkStart) * numRb,
                                    chunkBatchPow.data() + size_t(s) * chunkLen * numRb,
                                    size_t(chunkLen) * numRb * sizeof(float));
                        std::memcpy(
                            m_specPowRevFlat.data() + varPowBase +
                                size_t(s) * nBucketLinks * numRb + size_t(chunkStart) * numRb,
                            chunkBatchPow.data() + powRevHalf + size_t(s) * chunkLen * numRb,
                            size_t(chunkLen) * numRb * sizeof(float));
                    }
                } // end per-beam readback loop
            } // end DelayProj + slot loops scope
        } // end chunk loop

        // Record each link's metadata in the flat buffer index. A lite uncached batch
        // is read by position and drops the index when it ends, so it does not hash the
        // beams of its links, which costs more than the GPU on large arrays.
        const Time generatedTime = Simulator::Now();
        const uint32_t perSlotStride = nBucketLinks * numRb * static_cast<uint32_t>(rxtxSb);
        const uint32_t nIndexedLinks = ws.liteUncached ? 0 : nBucketLinks;
        for (uint32_t bi = 0; bi < nIndexedLinks; ++bi)
        {
            const auto& ctx = runtimeLinks[bucketLinkIdxs[bi]];
            // Beam-aware key: the batch computed H with the refresh-time
            // beam pair of this link's antennas; only evals carrying the
            // same beams may consume it. Evals with other beams miss and
            // are computed + cached per beam pair by the D-3b path.
            const uint64_t entryKey = (ctx.sAnt && ctx.uAnt)
                                          ? MixBeamKey(ctx.matrixKey,
                                                       CanonicalBeamHash(*ctx.sAnt, ctx.sBeamVec),
                                                       CanonicalBeamHash(*ctx.uAnt, ctx.uBeamVec))
                                          : MixBeamKey(ctx.matrixKey, 0, 0);
            GpuChanSpctEntry& eRef = m_gpuChanSpctMap[entryKey];
            eRef.matrixKey = ctx.matrixKey;
            eRef.specHBaseIdx = static_cast<uint32_t>(
                bucketBase + size_t(bi) * numRb * rxtxSb); // slot-0 base in bucket region
            eRef.powBaseIdx = static_cast<uint32_t>(powBucketBase + size_t(bi) * numRb);
            eRef.powPerSlotStride = nBucketLinks * numRb;
            eRef.numRxPorts = numRxPorts;
            eRef.numTxPorts = numTxPorts;
            eRef.numRb = numRb;
            eRef.generatedTime = generatedTime;
            eRef.rbFreqsHash = rbFreqsHash;
            eRef.batchM = batchM;
            eRef.batchStartTimeSec = slotTime;
            eRef.slotDurationSec = slotDurationSec;
            eRef.perSlotStride = perSlotStride;
            eRef.cpuSection = false; // batch-owned from this refresh on

            // Variant entries, keyed with the hash-VERIFIED beams.
            if (nSpecVariants && ctx.sAnt && ctx.uAnt)
            {
                auto wit = m_wantedByLink.find(ctx.matrixKey);
                if (wit != m_wantedByLink.end())
                {
                    const uint32_t nv =
                        std::min<uint32_t>(nSpecVariants, uint32_t(wit->second.size()));
                    for (uint32_t v = 0; v < nv; ++v)
                    {
                        const WantedBeam& wb = wit->second[v];
                        GpuChanSpctEntry ve = eRef;
                        ve.specHBaseIdx =
                            static_cast<uint32_t>(bucketBase + size_t(v + 1) * bucketRegionOne +
                                                  size_t(bi) * numRb * rxtxSb);
                        ve.powBaseIdx = static_cast<uint32_t>(powBucketBase +
                                                              size_t(v + 1) * powBucketRegionOne +
                                                              size_t(bi) * numRb);
                        ve.variantIdx = static_cast<uint8_t>(v + 1);
                        ve.wasUsed = false;
                        ++m_varRegistered;
                        m_gpuChanSpctMap[MixBeamKey(ctx.matrixKey, wb.sWHash, wb.uWHash)] = ve;
                    }
                }
            }
        }
    }
    mezPrintMem("post-GenSpec");
    {
        static const bool diagLt2 = []() {
            const char* e = std::getenv("MEZ_DIAG_H");
            return e && e[0] == '1';
        }();
        if (diagLt2)
        {
            std::fprintf(stderr,
                         "[MEZ_DIAG_H] postBucket(s=%u,u=%u): ltMap=%zu chanSpctMap=%zu\n",
                         bSSize,
                         bUSize,
                         m_gpuLongTermMap.size(),
                         m_gpuChanSpctMap.size());
        }
    }
}

void
ThreeGppChannelModelWgpuMezzanine::RunDiagnosticAudits(RefreshWorkspace& ws)
{
    auto& runtimeLinks = ws.runtimeLinks;
    const auto& linkParams = ws.linkParams;
    const float maxXf = ws.maxXf;
    const float minXf = ws.minXf;
    const float maxYf = ws.maxYf;
    const float minYf = ws.minYf;

    // -- MEZ_DIAG_H=1: per-stage power audit ---------------------------
    // Stage 1: per-link total power of the generated channel matrix,
    //   E_mat = sum_c sum_{u,s} |H[u,s,c]|^2 / (numU * numS).
    //   With TR 38.901 normalized cluster powers (sum_c P_c = 1) this
    //   should sit in a tight band around 0 dB for every link. A wide
    //   spread here localizes the fading over-dispersion to the
    //   cluster-ray / matrix kernels.
    // Stage 2: same metric for the GPU longTerm,
    //   E_lt = sum_c sum_{uP,sP} |lt[uP,sP,c]|^2 / (uP * sP).
    static const bool diagH = []() {
        const char* e = std::getenv("MEZ_DIAG_H");
        return e && e[0] == '1';
    }();
    if (diagH)
    {
        std::vector<double> matDb;
        for (const auto& [key, mat] : m_channelMatrixMap)
        {
            const auto& ch = mat->m_channel;
            const size_t n = ch.GetNumRows() * ch.GetNumCols() * ch.GetNumPages();
            if (n == 0)
            {
                continue;
            }
            double acc = 0.0;
            const auto& vals = ch.GetValues();
            for (size_t i = 0; i < n; ++i)
            {
                acc += std::norm(vals[i]);
            }
            const double e = acc / double(ch.GetNumRows() * ch.GetNumCols());
            if (e > 0)
            {
                matDb.push_back(10.0 * std::log10(e));
            }
        }
        std::vector<double> ltDb;
        for (const auto& [key, lte] : m_gpuLongTermMap)
        {
            if (!lte.longTerm)
            {
                continue;
            }
            const auto& lt = *lte.longTerm;
            const size_t n = lt.GetNumRows() * lt.GetNumCols() * lt.GetNumPages();
            if (n == 0)
            {
                continue;
            }
            double acc = 0.0;
            const auto& vals = lt.GetValues();
            for (size_t i = 0; i < n; ++i)
            {
                acc += std::norm(vals[i]);
            }
            const double e = acc / double(lt.GetNumRows() * lt.GetNumCols());
            if (e > 0)
            {
                ltDb.push_back(10.0 * std::log10(e));
            }
        }
        auto dump = [](const char* tag, std::vector<double>& v) {
            if (v.empty())
            {
                return;
            }
            std::sort(v.begin(), v.end());
            const double mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
            double var = 0.0;
            for (double x : v)
            {
                var += (x - mean) * (x - mean);
            }
            var /= double(v.size());
            std::fprintf(stderr,
                         "[MEZ_DIAG_H] %s n=%zu mean=%.2f dB std=%.2f dB "
                         "p5=%.2f p50=%.2f p95=%.2f\n",
                         tag,
                         v.size(),
                         mean,
                         std::sqrt(var),
                         v[v.size() / 20],
                         v[v.size() / 2],
                         v[v.size() * 19 / 20]);
        };
        dump("matrixPower", matDb);
        dump("longTermPower", ltDb);

        // Effective azimuth pattern: per-link mean element power vs
        // off-boresight angle. With the 3GPP element this should track
        // 8 - min(12*(rel/65)^2, 30) dB plus fading noise; a steeper or
        // offset curve localizes a pattern/rotation bug without needing
        // the CPU reference run.
        // Fading residual: E_mat minus the LOS pattern expectation for every
        // LOS link. With a correct realization this is ~N(0, small); a deep
        // negative tail (-15..-20 dB on a few % of links) is the remaining
        // over-dispersion that drags outdoor serving RSRP outliers down.
        {
            std::vector<std::pair<double, const RuntimeLinkCtx*>> resid;
            std::vector<std::pair<double, const RuntimeLinkCtx*>> residN; // NLOS
            for (const auto& ctx : runtimeLinks)
            {
                if (!ctx.sAnt || !ctx.sMob || !ctx.uMob || !ctx.condition)
                {
                    continue;
                }
                const bool isLosLink =
                    ctx.condition->GetLosCondition() == ChannelCondition::LosConditionValue::LOS;
                auto mit2 = m_channelMatrixMap.find(ctx.matrixKey);
                if (mit2 == m_channelMatrixMap.end() || !mit2->second)
                {
                    continue;
                }
                const auto& ch = mit2->second->m_channel;
                const size_t n = ch.GetNumRows() * ch.GetNumCols() * ch.GetNumPages();
                if (n == 0)
                {
                    continue;
                }
                double acc = 0.0;
                const auto& vals = ch.GetValues();
                for (size_t i = 0; i < n; ++i)
                {
                    acc += std::norm(vals[i]);
                }
                const double powDb =
                    10.0 * std::log10(acc / double(ch.GetNumRows() * ch.GetNumCols()));
                auto upa = DynamicCast<UniformPlanarArray>(ctx.sAnt);
                if (!upa)
                {
                    continue;
                }
                const Vector sp = ctx.sMob->GetPosition();
                const Vector up = ctx.uMob->GetPosition();
                const double az = std::atan2(up.y - sp.y, up.x - sp.x) * 180.0 / M_PI;
                const double bear = upa->GetAlpha() * 180.0 / M_PI;
                const double rel = std::fabs(std::fmod(az - bear + 540.0, 360.0) - 180.0);
                const double expDb = 8.0 - std::min(12.0 * (rel / 65.0) * (rel / 65.0), 30.0);
                (isLosLink ? resid : residN).emplace_back(powDb - expDb, &ctx);
            }
            auto dumpResid = [&linkParams](
                                 const char* tag,
                                 std::vector<std::pair<double, const RuntimeLinkCtx*>>& v) {
                if (v.empty())
                {
                    return;
                }
                std::sort(v.begin(), v.end());
                const size_t n = v.size();
                std::fprintf(stderr,
                             "[MEZ_DIAG_H] %s n=%zu p5=%.1f p25=%.1f p50=%.1f "
                             "p75=%.1f p95=%.1f | worst:",
                             tag,
                             n,
                             v[n / 20].first,
                             v[n / 4].first,
                             v[n / 2].first,
                             v[3 * n / 4].first,
                             v[19 * n / 20].first);
                for (size_t i = 0; i < std::min<size_t>(4, n); ++i)
                {
                    const auto* c = v[i].second;
                    const LinkParams* lkp =
                        (c->lspReadIdx < linkParams.size()) ? &linkParams[c->lspReadIdx] : nullptr;
                    std::fprintf(stderr,
                                 " (cid%u,uid%u,%.1fdB,K=%.1f,DS=%.0fns)",
                                 c->cid,
                                 c->uid,
                                 v[i].first,
                                 lkp ? lkp->K : -1.0f,
                                 lkp ? lkp->DS : -1.0f);
                }
                std::fprintf(stderr, "\n");
            };
            dumpResid("losResid ", resid);
            dumpResid("nlosResid", residN);
        }

        // LSP draw statistics: the CRN-based draws must match the table's
        // mu/sigma. An inflated effective sigma (CRN normalization off)
        // widens ASD/ASA on every link -- total power preserved, but the
        // beamformed array gain drops (the generic bfAB deficit).
        if (!linkParams.empty())
        {
            auto lspStats = [&](const char* name, auto getter, bool losOnly) {
                double s = 0, s2 = 0;
                int n = 0;
                for (const auto& lk : linkParams)
                {
                    if (losOnly && lk.losInd == 0)
                    {
                        continue;
                    }
                    const double v = getter(lk);
                    if (!std::isfinite(v))
                    {
                        continue;
                    }
                    s += v;
                    s2 += v * v;
                    ++n;
                }
                if (n < 2)
                {
                    return;
                }
                const double mean = s / n;
                const double var = s2 / n - mean * mean;
                std::fprintf(stderr,
                             " %s=%.2f+-%.2f(n=%d)",
                             name,
                             mean,
                             var > 0 ? std::sqrt(var) : 0.0,
                             n);
            };
            // Raw values: which axis collapses? Identical values across
            // SECTORS (same uid, different cid) = identical per-site grids;
            // near-identical across UEs = over-correlation in the field.
            std::fprintf(stderr,
                         "[MEZ_DIAG_H] crnBounds x[%.0f,%.0f] y[%.0f,%.0f] uePos:",
                         minXf,
                         maxXf,
                         minYf,
                         maxYf);
            int bN = 0;
            for (const auto& ctx2 : runtimeLinks)
            {
                if (bN >= 4 || !ctx2.uMob)
                {
                    continue;
                }
                const Vector p = ctx2.uMob->GetPosition();
                std::fprintf(stderr,
                             " u%u(%.0f,%.0f|nx=%.2f,ny=%.2f)",
                             ctx2.uid,
                             p.x,
                             p.y,
                             (p.x - minXf) / (maxXf - minXf),
                             (p.y - minYf) / (maxYf - minYf));
                ++bN;
            }
            std::fprintf(stderr, "\n");
            std::fprintf(stderr, "[MEZ_DIAG_H] lspRaw ASA(cid,uid):");
            int rawN = 0;
            for (const auto& ctx2 : runtimeLinks)
            {
                if (rawN >= 12 || ctx2.lspReadIdx >= linkParams.size())
                {
                    continue;
                }
                if (ctx2.uid > 3)
                {
                    continue;
                }
                std::fprintf(stderr,
                             " (%u,%u)=%.2f",
                             ctx2.cid,
                             ctx2.uid,
                             linkParams[ctx2.lspReadIdx].ASA);
                ++rawN;
            }
            std::fprintf(stderr, "\n");
            // Cross-LSP correlation across links: TR 38.901 UMa-LOS expects
            // corr(lgASD, lgASA) = 0 and corr(SF, lgASA) = -0.2. If all CRN
            // grids are clones of one realization, every LSP is the same
            // shared draw scaled by its sqrtC row, forcing |corr| ~ 1.
            {
                std::vector<double> a, b, c;
                for (const auto& lk : linkParams)
                {
                    if (lk.losInd == 0 || !(lk.ASA > 0) || !(lk.ASD > 0))
                    {
                        continue;
                    }
                    a.push_back(std::log10(double(lk.ASD)));
                    b.push_back(std::log10(double(lk.ASA)));
                    c.push_back(double(lk.SF));
                }
                if (a.size() > 4)
                {
                    auto corr = [](const std::vector<double>& x, const std::vector<double>& y) {
                        const size_t n = x.size();
                        double mx = 0, my = 0;
                        for (size_t i = 0; i < n; ++i)
                        {
                            mx += x[i];
                            my += y[i];
                        }
                        mx /= n;
                        my /= n;
                        double sxy = 0, sxx = 0, syy = 0;
                        for (size_t i = 0; i < n; ++i)
                        {
                            sxy += (x[i] - mx) * (y[i] - my);
                            sxx += (x[i] - mx) * (x[i] - mx);
                            syy += (y[i] - my) * (y[i] - my);
                        }
                        return (sxx > 0 && syy > 0) ? sxy / std::sqrt(sxx * syy) : 0.0;
                    };
                    std::fprintf(stderr,
                                 "[MEZ_DIAG_H] lspCorr n=%zu corr(lgASD,lgASA)=%.2f "
                                 "corr(SF,lgASA)=%.2f\n",
                                 a.size(),
                                 corr(a, b),
                                 corr(c, b));
                }
            }
            std::fprintf(stderr, "[MEZ_DIAG_H] lspStats LOS:");
            lspStats("lgASA", [](const LinkParams& l) { return std::log10(double(l.ASA)); }, true);
            lspStats("lgASD", [](const LinkParams& l) { return std::log10(double(l.ASD)); }, true);
            lspStats("lgDSns", [](const LinkParams& l) { return std::log10(double(l.DS)); }, true);
            lspStats(
                "Kdb",
                [](const LinkParams& l) { return l.K > 0 ? 10.0 * std::log10(double(l.K)) : NAN; },
                true);
            lspStats("lgZSA", [](const LinkParams& l) { return std::log10(double(l.ZSA)); }, true);
            lspStats("lgZSD", [](const LinkParams& l) { return std::log10(double(l.ZSD)); }, true);
            // SF (dB): cv[SF] = 1.0 * z0 (identity Cholesky row), so this is a
            // DIRECT variance probe of CRN grid 0. Spec sigma: 4 dB (UMa LOS).
            lspStats("SFdb", [](const LinkParams& l) { return double(l.SF); }, true);
            std::fprintf(stderr, "\n");
        }

        std::fprintf(stderr, "[MEZ_DIAG_H] patternCurve (relDeg,powDb):");
        int pcN = 0;
        for (const auto& ctx : runtimeLinks)
        {
            if (pcN >= 24)
            {
                break;
            }
            auto mit2 = m_channelMatrixMap.find(ctx.matrixKey);
            if (mit2 == m_channelMatrixMap.end() || !mit2->second || !ctx.sAnt || !ctx.sMob ||
                !ctx.uMob)
            {
                continue;
            }
            const auto& ch = mit2->second->m_channel;
            const size_t n = ch.GetNumRows() * ch.GetNumCols() * ch.GetNumPages();
            if (n == 0)
            {
                continue;
            }
            double acc = 0.0;
            const auto& vals = ch.GetValues();
            for (size_t i = 0; i < n; ++i)
            {
                acc += std::norm(vals[i]);
            }
            const double powDb = 10.0 * std::log10(acc / double(ch.GetNumRows() * ch.GetNumCols()));
            auto upa = DynamicCast<UniformPlanarArray>(ctx.sAnt);
            if (!upa)
            {
                continue;
            }
            const Vector sp = ctx.sMob->GetPosition();
            const Vector up = ctx.uMob->GetPosition();
            const double az = std::atan2(up.y - sp.y, up.x - sp.x) * 180.0 / M_PI;
            const double bear = upa->GetAlpha() * 180.0 / M_PI;
            const double rel = std::fabs(std::fmod(az - bear + 540.0, 360.0) - 180.0);
            // Tag: O=outdoor/I=indoor, L=LOS/N=NLOS -- splits the curve to
            // localize level offsets that only affect one population.
            const bool outdoor = ctx.condition && ctx.condition->GetO2iCondition() ==
                                                      ChannelCondition::O2iConditionValue::O2O;
            const bool los = ctx.condition && ctx.condition->GetLosCondition() ==
                                                  ChannelCondition::LosConditionValue::LOS;
            std::fprintf(stderr,
                         " (%c%c,%.0f,%.1f)",
                         outdoor ? 'O' : 'I',
                         los ? 'L' : 'N',
                         rel,
                         powDb);
            ++pcN;
        }
        std::fprintf(stderr, "\n");

        // Stage 2b: element-wise GPU-vs-CPU longTerm comparison for the
        // first few runtime links. Replicates PRX::CalculateLongTermComponent
        // (sub-array port partition) on the ns-3 channel matrix with the
        // antennas' current beam weights and compares against the GPU lt.
        std::fprintf(stderr,
                     "[MEZ_DIAG_H] ltAB precheck: runtimeLinks=%zu ltMap=%zu matMap=%zu\n",
                     runtimeLinks.size(),
                     m_gpuLongTermMap.size(),
                     m_channelMatrixMap.size());
        // Per-batch audit cap. Default 4 (fast attachment spot-check); the NLOS
        // parameter-distribution study raises it via MEZ_DIAG_H_MAX to audit every
        // link in the batch (0 = unlimited) so the bfAB/angAB aggregates estimate
        // the A-vs-D distribution means over many links, not a 4-link sample.
        // Read fresh each batch (NOT a process-static): the regression suite runs
        // several GPU cases in one process, and a static would latch the first
        // case's value -- the NLOS angle-spread case sets MEZ_DIAG_H_MAX after an
        // earlier case already ran, so a cached 4 would starve its distribution.
        const int s_auditMax = [] {
            const char* e = std::getenv("MEZ_DIAG_H_MAX");
            return e ? std::atoi(e) : 4;
        }();
        int audited = 0;
        for (const auto& ctx : runtimeLinks)
        {
            if (s_auditMax > 0 && audited >= s_auditMax)
            {
                break;
            }
            auto lit = m_gpuLongTermMap.find(ctx.matrixKey);
            auto mit = m_channelMatrixMap.find(ctx.matrixKey);
            if (lit == m_gpuLongTermMap.end() || mit == m_channelMatrixMap.end() ||
                !lit->second.longTerm || !ctx.sAnt || !ctx.uAnt)
            {
                if (audited == 0)
                {
                    std::fprintf(stderr,
                                 "[MEZ_DIAG_H] ltAB skip link(cid=%u,uid=%u): ltFound=%d "
                                 "matFound=%d ltPtr=%d sAnt=%d uAnt=%d\n",
                                 ctx.cid,
                                 ctx.uid,
                                 lit != m_gpuLongTermMap.end(),
                                 mit != m_channelMatrixMap.end(),
                                 lit != m_gpuLongTermMap.end() && lit->second.longTerm,
                                 ctx.sAnt != nullptr,
                                 ctx.uAnt != nullptr);
                }
                continue;
            }
            const auto& gpuLt = *lit->second.longTerm;
            const auto& ch = mit->second->m_channel;
            const auto& sW =
                ctx.sBeamVec.GetSize() ? ctx.sBeamVec : ctx.sAnt->GetBeamformingVectorRef();
            const auto& uW = ctx.uAnt->GetBeamformingVectorRef();
            const size_t sPorts = ctx.sAnt->GetNumPorts();
            const size_t uPorts = ctx.uAnt->GetNumPorts();
            const size_t sPortElems = ctx.sAnt->GetNumElemsPerPort();
            const size_t uPortElems = ctx.uAnt->GetNumElemsPerPort();
            const size_t sElemsPerPort = ctx.sAnt->GetHElemsPerPort();
            const size_t uElemsPerPort = ctx.uAnt->GetHElemsPerPort();
            const size_t nPages = std::min<size_t>(ch.GetNumPages(), gpuLt.GetNumPages());
            double gpuPow = 0.0;
            double cpuPow = 0.0;
            double errPow = 0.0;
            for (size_t c = 0; c < nPages; ++c)
            {
                for (size_t sp = 0; sp < sPorts; ++sp)
                {
                    for (size_t up = 0; up < uPorts; ++up)
                    {
                        const auto startS = ctx.sAnt->ArrayIndexFromPortIndex(sp, 0);
                        const auto startU = ctx.uAnt->ArrayIndexFromPortIndex(up, 0);
                        std::complex<double> txSum{0.0, 0.0};
                        size_t sIndex = startS;
                        for (size_t t = 0; t < sPortElems; ++t)
                        {
                            std::complex<double> rxSum{0.0, 0.0};
                            size_t uIndex = startU;
                            for (size_t r = 0; r < uPortElems; ++r)
                            {
                                rxSum += uW[uIndex - startU] * ch(uIndex, sIndex, c);
                                ++uIndex;
                                if (uElemsPerPort > 0 && (r % uElemsPerPort) == uElemsPerPort - 1)
                                {
                                    uIndex += ctx.uAnt->GetNumColumns() - uElemsPerPort;
                                }
                            }
                            txSum += sW[sIndex - startS] * rxSum;
                            ++sIndex;
                            if (sElemsPerPort > 0 && (t % sElemsPerPort) == sElemsPerPort - 1)
                            {
                                sIndex += ctx.sAnt->GetNumColumns() - sElemsPerPort;
                            }
                        }
                        const auto g = gpuLt(up, sp, c);
                        gpuPow += std::norm(g);
                        cpuPow += std::norm(txSum);
                        errPow += std::norm(std::complex<double>(g.real(), g.imag()) - txSum);
                    }
                }
            }
            // Stage 3: cached spec-H band power for this link vs the
            // power implied by its own longTerm. The coherent port sum
            // sum_s lt[c,0,s] with random dt phases gives a band-average
            //   E[sum_rb |sum_s H|^2 / numRb] = sum_c |sum_s lt[c,s]|^2.
            // A per-link mismatch here (while lt matches the CPU) means
            // the eval entry is wired to ANOTHER link's H slab.
            double hBandPow = -1.0;
            double ltCohPow = 0.0;
            const uint64_t auditKey = MixBeamKey(ctx.matrixKey,
                                                 CanonicalBeamHash(*ctx.sAnt, ctx.sBeamVec),
                                                 CanonicalBeamHash(*ctx.uAnt, ctx.uBeamVec));
            auto eIt = m_gpuChanSpctMap.find(auditKey);
            if (eIt != m_gpuChanSpctMap.end() && !eIt->second.cpuSection && eIt->second.numRb > 0)
            {
                const auto& e = eIt->second;
                const size_t rxtxE = size_t(e.numRxPorts) * e.numTxPorts;
                const std::complex<float>* hb = m_specHFlat.data() + e.specHBaseIdx; // slot 0
                double acc = 0.0;
                for (size_t rb = 0; rb < e.numRb; ++rb)
                {
                    for (size_t up = 0; up < e.numRxPorts; ++up)
                    {
                        std::complex<double> rowSum{0.0, 0.0};
                        for (size_t sp = 0; sp < e.numTxPorts; ++sp)
                        {
                            const auto h = hb[rb * rxtxE + sp * e.numRxPorts + up];
                            rowSum += std::complex<double>(h.real(), h.imag());
                        }
                        acc += std::norm(rowSum);
                    }
                }
                hBandPow = acc / double(e.numRb);
                for (size_t c = 0; c < gpuLt.GetNumPages(); ++c)
                {
                    for (size_t up = 0; up < uPorts; ++up)
                    {
                        std::complex<double> rowSum{0.0, 0.0};
                        for (size_t sp = 0; sp < sPorts; ++sp)
                        {
                            const auto g = gpuLt(up, sp, c);
                            rowSum += std::complex<double>(g.real(), g.imag());
                        }
                        ltCohPow += std::norm(rowSum);
                    }
                }
            }
            std::fprintf(stderr,
                         "[MEZ_DIAG_H] ltAB link(cid=%u,uid=%u) pages=%zu "
                         "powGpu=%.3f powCpu=%.3f relErr=%.4f ratioDb=%.2f "
                         "| hBand=%.3f ltCoh=%.3f h/lt=%.2f dB\n",
                         ctx.cid,
                         ctx.uid,
                         nPages,
                         gpuPow,
                         cpuPow,
                         cpuPow > 0 ? std::sqrt(errPow / cpuPow) : -1.0,
                         (gpuPow > 0 && cpuPow > 0) ? 10.0 * std::log10(gpuPow / cpuPow) : 0.0,
                         hBandPow,
                         ltCohPow,
                         (hBandPow > 0 && ltCohPow > 0) ? 10.0 * std::log10(hBandPow / ltCohPow)
                                                        : -99.0);
            // Generator-parity comparator: draw a fresh CPU-MODEL channel for
            // this link (independent realization; same geometry, condition and
            // beams) and contract it identically. The ratio distribution of
            // beamformed powers GPU-vs-CPU samples parity of the quantity that
            // actually drives RSRP -- total matrix power and lt wiring can be
            // perfect while port-level coherence statistics differ. Diag-only
            // (advances the CPU RNG stream).
            {
                Ptr<MobilityModel> aMobOrd = ctx.sMob;
                Ptr<MobilityModel> bMobOrd = ctx.uMob;
                if (ctx.sNodeId > ctx.uNodeId)
                {
                    std::swap(aMobOrd, bMobOrd);
                }
                auto table = GetThreeGppTable(aMobOrd, bMobOrd, ctx.condition);
                // hAB: paired-draw ELEMENT-WISE matrix comparison. The link's
                // own params now carry the complete GPU draw (cluster powers/
                // delays/angles from ReadParams, per-ray angles + XPR + the 4
                // initial phases from the packed readback), so the CPU's
                // GetNewChannel rebuilds the SAME realization. Any element
                // mismatch beyond float32 noise is therefore a deterministic
                // assembly-math divergence (fields, element positions,
                // polarization, scaling) -- no statistics involved, unlike the
                // ensemble-ratio audits below.
                {
                    auto habIt = m_channelParamsMap.find(ctx.paramsKey);
                    auto gpPar = habIt != m_channelParamsMap.end()
                                     ? DynamicCast<ThreeGppChannelParams>(habIt->second)
                                     : nullptr;
                    if (gpPar && !gpPar->m_rayAoaRadian.empty() && !gpPar->m_clusterPhase.empty())
                    {
                        auto pairMat = ThreeGppChannelModel::GetNewChannel(gpPar,
                                                                           table,
                                                                           ctx.sMob,
                                                                           ctx.uMob,
                                                                           ctx.sAnt,
                                                                           ctx.uAnt);
                        if (pairMat)
                        {
                            const auto& pm = pairMat->m_channel;
                            if (pm.GetNumRows() == ch.GetNumRows() &&
                                pm.GetNumCols() == ch.GetNumCols() &&
                                pm.GetNumPages() == ch.GetNumPages())
                            {
                                // Per-page relative Frobenius error pins a
                                // divergence to LOS page 0, ordinary cluster
                                // pages, or the appended subcluster pages.
                                double num = 0.0;
                                double den = 0.0;
                                double gnum = 0.0; // GPU channel Frobenius power
                                double worstPageErr = 0.0;
                                size_t worstPage = 0;
                                for (size_t pg = 0; pg < pm.GetNumPages(); ++pg)
                                {
                                    double n2 = 0.0;
                                    double d2 = 0.0;
                                    for (size_t rr = 0; rr < pm.GetNumRows(); ++rr)
                                    {
                                        for (size_t cc = 0; cc < pm.GetNumCols(); ++cc)
                                        {
                                            n2 += std::norm(ch(rr, cc, pg) - pm(rr, cc, pg));
                                            d2 += std::norm(pm(rr, cc, pg));
                                            gnum += std::norm(ch(rr, cc, pg));
                                        }
                                    }
                                    num += n2;
                                    den += d2;
                                    const double pgErr = (d2 > 0) ? std::sqrt(n2 / d2) : 0.0;
                                    if (pgErr > worstPageErr)
                                    {
                                        worstPageErr = pgErr;
                                        worstPage = pg;
                                    }
                                }
                                // f32 + operation-order effect on the channel POWER
                                // (the quantity the MIMO SINR / CQI scales with),
                                // for IDENTICAL drawn parameters: 10log10(|H_gpu|^2 /
                                // |H_cpu|^2). With the deterministic-assembly bugs
                                // (downtilt) fixed, this bounds the f32 impact on CQI
                                // -- a fraction of a dB, far too small to explain the
                                // A-vs-D BLER gap (which is realization, not f32).
                                const double pwrRatioDb =
                                    (den > 0 && gnum > 0) ? 10.0 * std::log10(gnum / den) : 0.0;
                                // Accumulate for the ns-3 GPU-integration test.
                                {
                                    const double rf = (den > 0) ? std::sqrt(num / den) : 0.0;
                                    ++g_mezHabCount;
                                    if (rf > g_mezHabWorstRelFrob)
                                    {
                                        g_mezHabWorstRelFrob = rf;
                                    }
                                    const double apd = std::abs(pwrRatioDb);
                                    if (apd > g_mezHabWorstPwrDb)
                                    {
                                        g_mezHabWorstPwrDb = apd;
                                    }
                                }
                                // Raw element pairs for the first few links:
                                // page-0 LOS is geometry-dominated, so a
                                // phase/position bug is visible directly.
                                static int habDumps = 0;
                                if (habDumps < 6)
                                {
                                    ++habDumps;
                                    // Walk TX columns: a progressive phase
                                    // rotation along s with |g|/|c| ~ 1 means
                                    // the TX element-position phase convention
                                    // diverges -- energy parity, beam deficit.
                                    for (size_t k = 0; k < 4 && k < pm.GetNumCols(); ++k)
                                    {
                                        const auto gv = ch(0, k, 0);
                                        const auto cv = pm(0, k, 0);
                                        std::fprintf(stderr,
                                                     "[MEZ_DIAG_H] hABel cid=%u uid=%u s=%zu "
                                                     "g=(%.4g,%.4g) c=(%.4g,%.4g) |g|/|c|=%.3f "
                                                     "dPhaseDeg=%.1f\n",
                                                     ctx.cid,
                                                     ctx.uid,
                                                     k,
                                                     gv.real(),
                                                     gv.imag(),
                                                     cv.real(),
                                                     cv.imag(),
                                                     std::abs(cv) > 0 ? std::abs(gv) / std::abs(cv)
                                                                      : -1.0,
                                                     std::arg(gv * std::conj(cv)) * 180.0 / M_PI);
                                    }
                                }
                                std::fprintf(
                                    stderr,
                                    "[MEZ_DIAG_H] hAB link(cid=%u,uid=%u,%c) "
                                    "relFrob=%.4g pwrRatioDb=%.4g worstPage=%zu/%zu "
                                    "worstErr=%.4g\n",
                                    ctx.cid,
                                    ctx.uid,
                                    (ctx.condition && ctx.condition->GetLosCondition() ==
                                                          ChannelCondition::LosConditionValue::LOS)
                                        ? 'L'
                                        : 'N',
                                    (den > 0) ? std::sqrt(num / den) : -1.0,
                                    pwrRatioDb,
                                    worstPage,
                                    size_t(pm.GetNumPages()),
                                    worstPageErr);
                            }
                            else
                            {
                                std::fprintf(stderr,
                                             "[MEZ_DIAG_H] hAB link(cid=%u,uid=%u) DIM MISMATCH "
                                             "gpu(%zux%zux%zu) cpu(%zux%zux%zu)\n",
                                             ctx.cid,
                                             ctx.uid,
                                             size_t(ch.GetNumRows()),
                                             size_t(ch.GetNumCols()),
                                             size_t(ch.GetNumPages()),
                                             size_t(pm.GetNumRows()),
                                             size_t(pm.GetNumCols()),
                                             size_t(pm.GetNumPages()));
                            }
                        }
                    }
                }
                auto cpuParams = GenerateChannelParameters(ctx.condition, table, aMobOrd, bMobOrd);
                auto cpuMat = ThreeGppChannelModel::GetNewChannel(cpuParams,
                                                                  table,
                                                                  ctx.sMob,
                                                                  ctx.uMob,
                                                                  ctx.sAnt,
                                                                  ctx.uAnt);
                if (cpuMat)
                {
                    const auto& cm = cpuMat->m_channel;
                    // Element-level total powers of both realizations:
                    // separates a coherence deficit (totRatio ~ 0 dB while
                    // bf ratio is negative) from a level deficit.
                    double totGpu = 0.0;
                    double totCpu = 0.0;
                    {
                        const auto& gv = ch.GetValues();
                        for (size_t i = 0; i < ch.GetNumRows() * ch.GetNumCols() * ch.GetNumPages();
                             ++i)
                        {
                            totGpu += std::norm(gv[i]);
                        }
                        const auto& cvv = cm.GetValues();
                        for (size_t i = 0; i < cm.GetNumRows() * cm.GetNumCols() * cm.GetNumPages();
                             ++i)
                        {
                            totCpu += std::norm(cvv[i]);
                        }
                    }
                    // Page-0 beamformed power for both realizations: on LOS
                    // links page 0 carries the Rician (deterministic) ray, so
                    // a page-0-only ratio deficit pins the bug to the LOS-ray
                    // assembly while a uniform deficit points at the per-ray
                    // array-response math shared by all pages.
                    double bf0Gpu = 0.0;
                    double bf0Cpu = 0.0;
                    // Appended-subcluster group: both models append 4 pages
                    // (sub2/sub3 of the two strongest clusters) AFTER the
                    // ordinary cluster pages. Page indices don't align
                    // across independent realizations, but the appended
                    // GROUP does, so a group-level ratio isolates the
                    // subcluster assembly from the ordinary-cluster pages.
                    double bfSubGpu = 0.0;
                    double bfSubCpu = 0.0;
                    const size_t cpuSubStart =
                        cm.GetNumPages() >= 4 ? cm.GetNumPages() - 4 : cm.GetNumPages();
                    const size_t gpuSubStart = nPages >= 4 ? nPages - 4 : nPages;
                    double cpuModelPow = 0.0;
                    // Per-(cluster, port) complex lt of the CPU realization,
                    // kept for the COHERENT RB-domain comparison below
                    // (live RSRP sums clusters coherently per RB through the
                    // delay phases, unlike the incoherent sums here).
                    std::vector<std::complex<double>> cpuLtStore(cm.GetNumPages() * sPorts *
                                                                 uPorts);
                    for (size_t c = 0; c < cm.GetNumPages(); ++c)
                    {
                        for (size_t sp = 0; sp < sPorts; ++sp)
                        {
                            for (size_t up = 0; up < uPorts; ++up)
                            {
                                const auto startS = ctx.sAnt->ArrayIndexFromPortIndex(sp, 0);
                                const auto startU = ctx.uAnt->ArrayIndexFromPortIndex(up, 0);
                                std::complex<double> txSum{0.0, 0.0};
                                size_t sIndex = startS;
                                for (size_t t = 0; t < sPortElems; ++t)
                                {
                                    std::complex<double> rxSum{0.0, 0.0};
                                    size_t uIndex = startU;
                                    for (size_t r = 0; r < uPortElems; ++r)
                                    {
                                        rxSum += uW[uIndex - startU] * cm(uIndex, sIndex, c);
                                        ++uIndex;
                                        if (uElemsPerPort > 0 &&
                                            (r % uElemsPerPort) == uElemsPerPort - 1)
                                        {
                                            uIndex += ctx.uAnt->GetNumColumns() - uElemsPerPort;
                                        }
                                    }
                                    txSum += sW[sIndex - startS] * rxSum;
                                    ++sIndex;
                                    if (sElemsPerPort > 0 &&
                                        (t % sElemsPerPort) == sElemsPerPort - 1)
                                    {
                                        sIndex += ctx.sAnt->GetNumColumns() - sElemsPerPort;
                                    }
                                }
                                cpuModelPow += std::norm(txSum);
                                cpuLtStore[(c * sPorts + sp) * uPorts + up] = txSum;
                                if (c == 0)
                                {
                                    bf0Cpu += std::norm(txSum);
                                }
                                if (c >= cpuSubStart)
                                {
                                    bfSubCpu += std::norm(txSum);
                                }
                            }
                        }
                    }
                    // GPU per-page beamformed power groups (page 0 and the
                    // appended-subcluster tail), from the verified GPU lt.
                    for (size_t c = 0; c < nPages; ++c)
                    {
                        for (size_t sp = 0; sp < sPorts; ++sp)
                        {
                            for (size_t up = 0; up < uPorts; ++up)
                            {
                                const double n2 = std::norm(gpuLt(up, sp, c));
                                if (c == 0)
                                {
                                    bf0Gpu += n2;
                                }
                                if (c >= gpuSubStart)
                                {
                                    bfSubGpu += n2;
                                }
                            }
                        }
                    }
                    // COHERENT RB-domain power (cohAB): live RSRP is
                    // psd[rb] ~ sum_ports |sum_c lt(c) * e^{-j2pi f_rb tau_c}|^2
                    // -- clusters combine COHERENTLY through the delay phases,
                    // unlike the incoherent sum_c |lt|^2 of bfRatio above. If
                    // the coherent ratio diverges while the incoherent one
                    // sits at parity, the DELAY structure (e.g. LOS delay
                    // scaling, subcluster delay offsets) differs between the
                    // realizations even though per-cluster powers match.
                    double cohGpu = 0.0;
                    double cohCpu = 0.0;
                    {
                        auto gpPar2 = m_channelParamsMap.count(ctx.paramsKey)
                                          ? DynamicCast<ThreeGppChannelParams>(
                                                m_channelParamsMap.at(ctx.paramsKey))
                                          : nullptr;
                        constexpr double kRbW = 180e3;
                        constexpr int kNrb = 53;
                        if (gpPar2 && gpPar2->m_delay.size() >= nPages &&
                            cpuParams->m_delay.size() >= cm.GetNumPages())
                        {
                            for (int rb = 0; rb < kNrb; ++rb)
                            {
                                const double f = (rb - kNrb / 2) * kRbW; // from the carrier
                                for (size_t sp = 0; sp < sPorts; ++sp)
                                {
                                    for (size_t up = 0; up < uPorts; ++up)
                                    {
                                        std::complex<double> aG{0, 0};
                                        std::complex<double> aC{0, 0};
                                        for (size_t c = 0; c < nPages; ++c)
                                        {
                                            const double th = -2.0 * M_PI * f * gpPar2->m_delay[c];
                                            aG += gpuLt(up, sp, c) *
                                                  std::complex<double>(cos(th), sin(th));
                                        }
                                        for (size_t c = 0; c < cm.GetNumPages(); ++c)
                                        {
                                            const double th =
                                                -2.0 * M_PI * f * cpuParams->m_delay[c];
                                            aC += cpuLtStore[(c * sPorts + sp) * uPorts + up] *
                                                  std::complex<double>(cos(th), sin(th));
                                        }
                                        cohGpu += std::norm(aG);
                                        cohCpu += std::norm(aC);
                                    }
                                }
                            }
                        }
                    }
                    // Condition tag (L=LOS/N=NLOS) lets the analysis split
                    // the ratio distribution by population: a LOS-only
                    // deficit points at the Rician page-0 assembly, an
                    // everywhere deficit at the per-ray array-phase math.
                    const bool bfLos =
                        ctx.condition && ctx.condition->GetLosCondition() ==
                                             ChannelCondition::LosConditionValue::LOS;
                    std::fprintf(stderr,
                                 "[MEZ_DIAG_H] cohAB link(cid=%u,uid=%u,%c) cohRatioDb=%.2f\n",
                                 ctx.cid,
                                 ctx.uid,
                                 bfLos ? 'L' : 'N',
                                 (cohGpu > 0 && cohCpu > 0) ? 10.0 * std::log10(cohGpu / cohCpu)
                                                            : -99.0);
                    std::fprintf(
                        stderr,
                        "[MEZ_DIAG_H] bfAB link(cid=%u,uid=%u,%c) gpuBf=%.3f "
                        "cpuModelBf=%.3f ratioDb=%.2f totRatioDb=%.2f "
                        "p0RatioDb=%.2f restRatioDb=%.2f\n",
                        ctx.cid,
                        ctx.uid,
                        bfLos ? 'L' : 'N',
                        gpuPow,
                        cpuModelPow,
                        (gpuPow > 0 && cpuModelPow > 0) ? 10.0 * std::log10(gpuPow / cpuModelPow)
                                                        : -99.0,
                        (totGpu > 0 && totCpu > 0) ? 10.0 * std::log10(totGpu / totCpu) : -99.0,
                        (bf0Gpu > 0 && bf0Cpu > 0) ? 10.0 * std::log10(bf0Gpu / bf0Cpu) : -99.0,
                        (gpuPow - bf0Gpu > 0 && cpuModelPow - bf0Cpu > 0)
                            ? 10.0 * std::log10((gpuPow - bf0Gpu) / (cpuModelPow - bf0Cpu))
                            : -99.0);
                    // Cluster-angle spread comparison for the SAME link:
                    // std of the AOD offsets from the LOS direction over the
                    // clusters of each realization. The beamformed gain of
                    // the non-LOS pages is set by how far the cluster AODs
                    // sit from the (boresight-ish) beam, so a wider GPU
                    // spread directly predicts the observed page deficit.
                    {
                        auto angStd = [](const std::vector<double>& a, double center) {
                            if (a.size() < 2)
                            {
                                return -1.0;
                            }
                            double s = 0;
                            double s2 = 0;
                            for (double v : a)
                            {
                                double d = v - center;
                                while (d > 180.0)
                                {
                                    d -= 360.0;
                                }
                                while (d < -180.0)
                                {
                                    d += 360.0;
                                }
                                s += d;
                                s2 += d * d;
                            }
                            const double m = s / a.size();
                            return std::sqrt(std::max(0.0, s2 / a.size() - m * m));
                        };
                        auto gp = DynamicCast<ThreeGppChannelParams>(
                            m_channelParamsMap.count(ctx.paramsKey)
                                ? m_channelParamsMap.at(ctx.paramsKey)
                                : nullptr);
                        if (gp && gp->m_angle.size() > AOD_INDEX &&
                            cpuParams->m_angle.size() > AOD_INDEX)
                        {
                            // Use the first cluster of each as the LOS proxy
                            // center; both models recenter LOS links there.
                            const auto& ga = gp->m_angle[AOD_INDEX];
                            const auto& ca = cpuParams->m_angle[AOD_INDEX];
                            const double aodStdGpu = angStd(ga, ga.empty() ? 0.0 : ga[0]);
                            const double aodStdCpu = angStd(ca, ca.empty() ? 0.0 : ca[0]);
                            std::fprintf(stderr,
                                         "[MEZ_DIAG_H] angAB link(cid=%u,uid=%u,%c) "
                                         "aodStdGpu=%.1f aodStdCpu=%.1f nG=%zu nC=%zu\n",
                                         ctx.cid,
                                         ctx.uid,
                                         bfLos ? 'L' : 'N',
                                         aodStdGpu,
                                         aodStdCpu,
                                         ga.size(),
                                         ca.size());
                            // Accumulate the AOD-spread distribution (both means)
                            // for the regression test's systematic-divergence check.
                            if (aodStdGpu > 0.0 && aodStdCpu > 0.0)
                            {
                                g_mezAngSumGpu += aodStdGpu;
                                g_mezAngSumCpu += aodStdCpu;
                                ++g_mezAngCount;
                            }
                            // Accumulate the cluster-POWER-profile distribution
                            // (dominant-cluster fraction, Herfindahl, realized RMS
                            // delay spread) for the PDP-shape parity test. Same
                            // formulas as the MEZ_PROBE_CSV row below.
                            auto powStats = [](const Ptr<const ThreeGppChannelParams>& p,
                                               double& conc,
                                               double& herf,
                                               double& dsRmsNs) {
                                const auto& pw = p->m_clusterPower;
                                const auto& dl = p->m_delay;
                                double sp = 0;
                                double sp2 = 0;
                                double mx = 0;
                                double md = 0;
                                double md2 = 0;
                                for (double q : pw)
                                {
                                    sp += q;
                                    sp2 += q * q;
                                    mx = std::max(mx, q);
                                }
                                const size_t nd = std::min(pw.size(), dl.size());
                                for (size_t c = 0; c < nd; ++c)
                                {
                                    md += pw[c] * dl[c];
                                    md2 += pw[c] * dl[c] * dl[c];
                                }
                                if (sp > 0)
                                {
                                    conc = mx / sp;
                                    herf = sp2 / (sp * sp);
                                    const double mn = md / sp;
                                    dsRmsNs = std::sqrt(std::max(0.0, md2 / sp - mn * mn)) * 1e9;
                                }
                                else
                                {
                                    conc = -1.0;
                                    herf = -1.0;
                                    dsRmsNs = -1.0;
                                }
                            };
                            double cg;
                            double hg;
                            double dg;
                            double cc;
                            double hc;
                            double dc;
                            powStats(gp, cg, hg, dg);
                            powStats(cpuParams, cc, hc, dc);
                            if (cg > 0.0 && cc > 0.0 && dg >= 0.0 && dc >= 0.0)
                            {
                                g_mezConcFracSumGpu += cg;
                                g_mezConcFracSumCpu += cc;
                                g_mezHerfSumGpu += hg;
                                g_mezHerfSumCpu += hc;
                                g_mezDsRmsSumGpu += dg;
                                g_mezDsRmsSumCpu += dc;
                                ++g_mezPowCount;
                            }
                            // MEZ_PROBE_CSV=<path>: one row per generator (gpu=D
                            // draw, cpu=A independent ns-3 draw of the SAME
                            // geometry) with the drawn channel-parameter summaries,
                            // for a per-parameter CDF comparison (statistical
                            // equivalence, the way Aerial is validated vs 3GPP).
                            // Analyse with analyze_param_cdfs.py.
                            static const char* s_pcsv = std::getenv("MEZ_PROBE_CSV");
                            if (s_pcsv)
                            {
                                static std::ofstream s_csv(s_pcsv, std::ios::out | std::ios::trunc);
                                static bool s_h = [] {
                                    s_csv << "gen,cond,cid,uid,DS_ns,K,nCluster,concFrac,herf,"
                                             "dsRms_ns,aodStd,aoaStd,zodStd,zoaStd,meanXpr\n";
                                    return true;
                                }();
                                (void)s_h;
                                auto row = [&](const char* g,
                                               const Ptr<const ThreeGppChannelParams>& p) {
                                    if (!p)
                                    {
                                        return;
                                    }
                                    const auto& pw = p->m_clusterPower;
                                    const auto& dl = p->m_delay;
                                    double sp = 0;
                                    double mx = 0;
                                    double sp2 = 0;
                                    for (double q : pw)
                                    {
                                        sp += q;
                                        sp2 += q * q;
                                        mx = std::max(mx, q);
                                    }
                                    const double conc = sp > 0 ? mx / sp : -1.0;
                                    const double herf = sp > 0 ? sp2 / (sp * sp) : -1.0;
                                    double md = 0;
                                    double md2 = 0;
                                    const size_t nd = std::min(pw.size(), dl.size());
                                    for (size_t c = 0; c < nd; ++c)
                                    {
                                        md += pw[c] * dl[c];
                                        md2 += pw[c] * dl[c] * dl[c];
                                    }
                                    double dsr = -1.0;
                                    if (sp > 0)
                                    {
                                        const double mn = md / sp;
                                        dsr = std::sqrt(std::max(0.0, md2 / sp - mn * mn)) * 1e9;
                                    }
                                    double mxp = -1.0;
                                    if (!p->m_crossPolarizationPowerRatios.empty())
                                    {
                                        double sx = 0;
                                        size_t nx = 0;
                                        for (const auto& rr : p->m_crossPolarizationPowerRatios)
                                        {
                                            for (double x : rr)
                                            {
                                                sx += x;
                                                ++nx;
                                            }
                                        }
                                        mxp = nx ? sx / nx : -1.0;
                                    }
                                    auto st = [&](uint8_t i) {
                                        return (p->m_angle.size() > i && !p->m_angle[i].empty())
                                                   ? angStd(p->m_angle[i], p->m_angle[i][0])
                                                   : -1.0;
                                    };
                                    s_csv
                                        << g << ',' << (bfLos ? 'L' : 'N') << ',' << ctx.cid << ','
                                        << ctx.uid << ',' << (p->m_DS * 1e9) << ',' << p->m_K_factor
                                        << ',' << unsigned(p->m_reducedClusterNumber) << ',' << conc
                                        << ',' << herf << ',' << dsr << ',' << st(AOD_INDEX) << ','
                                        << st(AOA_INDEX) << ',' << st(ZOD_INDEX) << ','
                                        << st(ZOA_INDEX) << ',' << mxp << '\n';
                                };
                                row("gpu", gp);
                                row("cpu", cpuParams);
                            }
                        }
                    }
                    // Appended-subcluster group vs the ordinary middle pages
                    // (everything that is neither page 0 nor the last 4).
                    const double midGpu = gpuPow - bf0Gpu - bfSubGpu;
                    const double midCpu = cpuModelPow - bf0Cpu - bfSubCpu;
                    std::fprintf(
                        stderr,
                        "[MEZ_DIAG_H] bfPG link(cid=%u,uid=%u,%c) "
                        "subRatioDb=%.2f midRatioDb=%.2f\n",
                        ctx.cid,
                        ctx.uid,
                        bfLos ? 'L' : 'N',
                        (bfSubGpu > 0 && bfSubCpu > 0) ? 10.0 * std::log10(bfSubGpu / bfSubCpu)
                                                       : -99.0,
                        (midGpu > 0 && midCpu > 0) ? 10.0 * std::log10(midGpu / midCpu) : -99.0);
                }
            }

            if (audited == 0)
            {
                // Spatial-structure check: per-cluster power profile and the
                // per-element phase progression of cluster 0. A LOS-dominated
                // link must show (a) cluster 0 carrying most of the power
                // (K-factor) and (b) a smooth phase ramp across elements
                // (steering vector) -- that ramp is what beamforming gain
                // aligns with. Correct total power with a scrambled ramp
                // means no BF gain: matches RSRP low / SINR low symptoms.
                std::fprintf(stderr, "[MEZ_DIAG_H] clusterPow: ");
                for (size_t c = 0; c < std::min<size_t>(ch.GetNumPages(), 8); ++c)
                {
                    double pc = 0.0;
                    for (size_t u = 0; u < ch.GetNumRows(); ++u)
                    {
                        for (size_t s = 0; s < ch.GetNumCols(); ++s)
                        {
                            pc += std::norm(ch(u, s, c));
                        }
                    }
                    std::fprintf(stderr, "c%zu=%.3f ", c, pc);
                }
                std::fprintf(stderr, "\n[MEZ_DIAG_H] c0 elem phase/mag: ");
                for (size_t s = 0; s < std::min<size_t>(ch.GetNumCols(), 8); ++s)
                {
                    const auto h = ch(0, s, 0);
                    std::fprintf(stderr, "s%zu(%.2f rad,%.3f) ", s, std::arg(h), std::abs(h));
                }
                std::fprintf(stderr, "\n");
                // Per-cluster element dump for the first link, port (0,0):
                // shape of the divergence (permuted pages? scaled? unrelated?)
                std::fprintf(stderr, "[MEZ_DIAG_H] ltAB detail (up=0,sp=0): ");
                for (size_t c = 0; c < std::min<size_t>(nPages, 6); ++c)
                {
                    const auto g = gpuLt(0, 0, c);
                    // recompute cpu lt for (0,0,c)
                    const auto startS0 = ctx.sAnt->ArrayIndexFromPortIndex(0, 0);
                    const auto startU0 = ctx.uAnt->ArrayIndexFromPortIndex(0, 0);
                    std::complex<double> txSum{0.0, 0.0};
                    size_t sIndex = startS0;
                    for (size_t t = 0; t < sPortElems; ++t)
                    {
                        std::complex<double> rxSum{0.0, 0.0};
                        size_t uIndex = startU0;
                        for (size_t r = 0; r < uPortElems; ++r)
                        {
                            rxSum += uW[uIndex - startU0] * ch(uIndex, sIndex, c);
                            ++uIndex;
                            if (uElemsPerPort > 0 && (r % uElemsPerPort) == uElemsPerPort - 1)
                            {
                                uIndex += ctx.uAnt->GetNumColumns() - uElemsPerPort;
                            }
                        }
                        txSum += sW[sIndex - startS0] * rxSum;
                        ++sIndex;
                        if (sElemsPerPort > 0 && (t % sElemsPerPort) == sElemsPerPort - 1)
                        {
                            sIndex += ctx.sAnt->GetNumColumns() - sElemsPerPort;
                        }
                    }
                    std::fprintf(stderr,
                                 "c%zu gpu(%.3f,%.3f) cpu(%.3f,%.3f) | ",
                                 c,
                                 g.real(),
                                 g.imag(),
                                 txSum.real(),
                                 txSum.imag());
                }
                std::fprintf(stderr,
                             "\n[MEZ_DIAG_H] geom: sPorts=%zu uPorts=%zu sPortElems=%zu "
                             "uPortElems=%zu sElemsPerPort=%zu sCols=%u sW.size=%zu "
                             "sW[0]=(%.4f,%.4f) sW[1]=(%.4f,%.4f) matPages=%zu ltPages=%zu\n",
                             sPorts,
                             uPorts,
                             sPortElems,
                             uPortElems,
                             sElemsPerPort,
                             static_cast<unsigned>(ctx.sAnt->GetNumColumns()),
                             static_cast<size_t>(sW.GetSize()),
                             sW[0].real(),
                             sW[0].imag(),
                             sW.GetSize() > 1 ? sW[1].real() : 0.0,
                             sW.GetSize() > 1 ? sW[1].imag() : 0.0,
                             static_cast<size_t>(ch.GetNumPages()),
                             static_cast<size_t>(gpuLt.GetNumPages()));
            }
            ++audited;
        }
    }
}

void
ThreeGppChannelModelWgpuMezzanine::UpdateChannel()
{
    // MEZ_UC_LOG=1: one line per GPU channel regeneration (cadence audit).
    static const bool s_ucLog = []() {
        const char* e = std::getenv("MEZ_UC_LOG");
        return e && e[0] == '1';
    }();
    if (s_ucLog)
    {
        static uint64_t s_ucCalls = 0;
        std::fprintf(stderr,
                     "[MEZ_UC] #%llu t=%.4f links=%zu updPer=%.4f\n",
                     (unsigned long long)(++s_ucCalls),
                     Simulator::Now().GetSeconds(),
                     m_channelMatrixMap.size(),
                     m_updatePeriod.GetSeconds());
    }
    SLS_PHASE_SCOPE("Mez::UpdateChannel");
    NS_LOG_FUNCTION(this);
    // MEZ_TRACE_UC=1: trace whether/when the channel is actually updated, and the
    // refresh cadence actually seen (delta since last UpdateChannel).
    static const bool s_traceUc = (std::getenv("MEZ_TRACE_UC") != nullptr);
    if (s_traceUc)
    {
        static uint64_t s_ucN = 0;
        static double s_lastT = -1.0;
        const double t = Simulator::Now().GetSeconds();
        std::fprintf(stderr,
                     "[MEZ_TRACE_UC] call=%llu t=%.6f dt=%.6f nMatrix=%zu refreshPeriod=%.6f\n",
                     (unsigned long long)++s_ucN,
                     t,
                     (s_lastT < 0 ? 0.0 : t - s_lastT),
                     m_channelMatrixMap.size(),
                     RefreshPeriod().GetSeconds());
        s_lastT = t;
    }
#if SLS_PROFILE_INSTRUMENT
    // Dump phase stats every N UpdateChannel calls so kill-9 paths
    // (Windows TerminateProcess) still leave a snapshot. The file is
    // rewritten each call.
    {
        static thread_local int s_uc_calls = 0;
        if ((++s_uc_calls % 5) == 0)
        {
            ::sls::detail::dumpPhaseStats();
        }
    }
#endif

    // EnsureBatchFresh drives this synchronously at the start of every
    // tick now (see the override above), so the historical 10 ms
    // self-rescheduling loop is no longer needed.
    if (m_channelMatrixMap.empty())
    {
        NS_LOG_DEBUG("No cached channel matrices yet; nothing to upload to WGPU.");
        return;
    }

    RefreshWorkspace ws;
    ws.gpu = m_wgpuChannel.get();
    NS_ABORT_MSG_IF(ws.gpu == nullptr, "SlsChanWgpu not constructed");

    // Stage 1: site/UT discovery, NetDevice classification, runtimeLinks
    // construction and (sNAnt, uNAnt) bucket grouping.
    if (!CollectRefreshTopology(ws))
    {
        return;
    }

    // MEZ_UC_TIME=1: wall-clock the channel-generation refresh (both
    // backends), printing per-call ms + running mean to stderr.
    static const bool s_ucTime = []() {
        const char* e = std::getenv("MEZ_UC_TIME");
        return e && e[0] == '1';
    }();

    struct UcTimer
    {
        bool on;
        std::chrono::steady_clock::time_point t0;
        const char* tag;

        explicit UcTimer(bool enabled, const char* t)
            : on(enabled),
              t0(std::chrono::steady_clock::now()),
              tag(t)
        {
        }

        ~UcTimer()
        {
            if (!on)
            {
                return;
            }
            static thread_local double sumMs = 0.0;
            static thread_local uint64_t n = 0;
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            sumMs += ms;
            ++n;
            std::fprintf(stderr,
                         "[MEZ_UC_TIME] %s refresh %.1f ms (n=%llu mean %.1f ms)\n",
                         tag,
                         ms,
                         (unsigned long long)n,
                         sumMs / n);
        }
    };

#ifdef NS3_CU3GPPCHAN
    // MEZ_BACKEND=aerial: cu3gppchan generates the channel for every
    // workspace link and fills the ns-3 caches directly; the WGSL
    // LSP/cluster/matrix/spectrum pipelines are skipped entirely. Every
    // refresh is a full regeneration (matching the stock per-UpdatePeriod
    // redraw semantics); no static fast paths.
    if (m_useAerialBackend)
    {
        UcTimer t(s_ucTime, "aerial");
        // Freshness fast-path (parity with the WGSL Path A): within one
        // refresh period the current realization is still valid -- the
        // caches carry timestamps younger than the UpdatePeriod, so the
        // base-class freshness checks keep hitting without any work here.
        // The once-per-period full regeneration below is the ns-3 CPU
        // reference semantics (per-UpdatePeriod redraw).
        const Time nowT = Simulator::Now();
        // Frozen mode: after the first fill the realization never changes --
        // skip refreshes entirely (matching the example's UpdatePeriod=0
        // reference semantics and the WGSL backend's frozen behavior).
        static const bool s_aerialFrozenSkip = []() {
            const char* e = std::getenv("MEZ_AERIAL_FROZEN");
            return e && e[0] == '1';
        }();
        if (m_lastAerialRegenTime.has_value() &&
            (s_aerialFrozenSkip ||
             (!RefreshPeriod().IsZero() && nowT - *m_lastAerialRegenTime < RefreshPeriod())))
        {
            if (s_ucTime)
            {
                std::fprintf(stderr,
                             "[MEZ_UC_TIME] aerial refresh SKIP (%s)\n",
                             s_aerialFrozenSkip ? "frozen" : "fresh");
            }
            return;
        }
        RunAerialPipeline(ws);
        m_lastAerialRegenTime = nowT;
        return;
    }
#endif
    UcTimer t(s_ucTime, "wgsl");

    // Stage 2: static-channel fast paths. Path A handled everything
    // (cache lifetimes extended, zero GPU work); Path B falls through
    // with ws.skipLspCluster=true.
    if (RunStaticFastPaths(ws))
    {
        // Path A restamped the cached matrices without touching the grid
        // buffers, which still hold their realisation: the ray long-term
        // kernel may keep reading them for matrices of this stamp.
        m_rayGridGen = Simulator::Now();
        return;
    }

    // Path B / Path C only: upload and dispatch the LSP + cluster pipeline.
    // Path A never reaches here (it returned early).
    // Path B (skipLspCluster=true) skips the expensive CRN/LSP/clusterRay
    // kernels + 8 MB ReadParams readback; the GPU cluster-params buffers from
    // the previous full run are still valid for static channels.
    // A sparse link table keeps each link's slot (and its contents) when it
    // grows, so only the dense grid, or a switch between the two, renumbers.
    const auto gridDims =
        ws.sparse ? std::make_pair(kSlotDead, kSlotDead) : std::make_pair(ws.nSite, ws.nUt);
    if (m_prevGridDims != gridDims)
    {
        // The grid buffers are resized for the new dimensions, so no link can
        // keep or drift the clusters its slot held: every link redraws.
        m_prevLspReadIdx.clear();
        m_prevGridDims = gridDims;
    }
    if (!ws.skipLspCluster)
    {
        RunLspPipeline(ws);
        RunClusterPipeline(ws);
        ReadbackClusterParams(ws);
    }

    // Device-level constants for chunk sizing (shared across all buckets).
    const uint64_t maxBuf = ws.gpu->getMaxStorageBufferBindingSize();
    ws.effectiveBufCap = maxBuf == 0 ? (1ull << 31) : maxBuf;
    ws.sbNumRb = static_cast<uint32_t>(m_batchRbFreqs.size());
    ws.rbFreqsHash = HashFloatVector(m_batchRbFreqs);

    // -- Per-bucket pipeline ----------------------------------------------
    // Each unique (sNAnt, uNAnt) pair gets its own matrix/LT/spec dispatch.
    // Reset the per-refresh region allocators: buckets claim disjoint
    // regions of m_specHFlat / m_specPowFlat as they are processed.
    m_specHBucketBase = 0;
    m_powBucketBase = 0;
    for (const auto& [antKey, bucketLinkIdxs] : ws.bucketMap)
    {
        BucketWorkspace bw;
        bw.bSSize = antKey.first;  // BS elements
        bw.bUSize = antKey.second; // UE elements
        bw.nBucketLinks = static_cast<uint32_t>(bucketLinkIdxs.size());
        bw.bucketLinkIdxs = &bucketLinkIdxs;

        PrepareBucket(ws, bw);
        GenerateMatricesAndLongTerm(ws, bw);
        PopulateChannelMaps(ws, bw);
        RunSpectrumBatch(ws, bw);
    }

    // Spatial consistency bookkeeping: the next refresh may only drift a
    // link if its params came from the SAME grid slot this refresh.
    m_prevLspReadIdx.clear();
    m_rayLinkSlot.clear();
    for (const auto& ctx : ws.runtimeLinks)
    {
        m_prevLspReadIdx[ctx.paramsKey] = ctx.lspReadIdx;
        m_rayLinkSlot[ctx.paramsKey] = RayLinkSlot{ctx.lspReadIdx, ctx.cid, ctx.uid};
    }
    // The grid buffers now hold this refresh's realisation; the ray long-term
    // kernel may read them for a matrix stamped with this time.
    m_rayGridGen = Simulator::Now();
    m_rayNRays = 20u;

    mezPrintMem("post-UpdateChannel");

    RunDiagnosticAudits(ws);

    NS_LOG_DEBUG("Updated GPU-backed channel params + matrix caches.");
}

#ifdef NS3_CU3GPPCHAN
std::vector<float>
ThreeGppChannelModelWgpuMezzanine::AerialBeamPairSweepOnDevice(
    const std::vector<uint64_t>& linkKeys,
    const std::vector<std::vector<double>>& delays,
    const std::vector<PhasedArrayModel::ComplexVector>& txW,
    const std::vector<PhasedArrayModel::ComplexVector>& rxW,
    Ptr<const SpectrumValue> txPsd,
    uint32_t uPorts,
    const std::vector<PhasedArrayModel::ComplexVector>& doppler,
    std::vector<bool>& served,
    const std::vector<uint32_t>* sPortOf,
    const std::vector<uint32_t>* uPortOf) const
{
    auto* cuda = static_cast<SlsChanCuda*>(m_cudaPlane.get());
    const bool ports = sPortOf && uPortOf;
    if (!cuda || !m_lastAerialRegenTime.has_value() || linkKeys.empty() || txW.empty() ||
        rxW.empty() || !txPsd || delays.size() != linkKeys.size())
    {
        return {};
    }
    const uint32_t sE = txW[0].GetSize();
    const uint32_t uE = rxW[0].GetSize();
    if (sE == 0 || uE == 0 || (!ports && (uPorts == 0 || (uE % uPorts) != 0)))
    {
        return {};
    }

    // The links of the current refresh, gathered on the device from the
    // generator CIR with the site on the columns, as the host path sweeps them
    std::vector<size_t> pOfPair;
    std::vector<SlsChanDataPlane::ChanSlotSource> sources;
    std::vector<std::array<uint32_t, 4>> meta;
    std::vector<float> delayFlat;
    std::vector<std::complex<float>> dopFlat;
    const uint32_t numRb = txPsd->GetValuesN();
    auto sbit = txPsd->ConstBandsBegin();
    const double f0 = sbit->fc;
    uint64_t hElems = 0;
    for (size_t p = 0; p < linkKeys.size(); ++p)
    {
        const auto refIt = m_aerialLinkByPair.find(linkKeys[p]);
        const auto matIt = m_channelMatrixMap.find(linkKeys[p]);
        if (refIt == m_aerialLinkByPair.end() || matIt == m_channelMatrixMap.end() ||
            matIt->second->m_generatedTime != *m_lastAerialRegenTime)
        {
            continue;
        }
        const AerialLinkRef& ref = refIt->second;
        if (ref.uRows * ref.uCols * ref.uPols != uE || ref.sRows * ref.sCols * ref.sPols != sE)
        {
            continue;
        }
        const uint32_t nClus =
            std::min<uint32_t>(std::min<size_t>(delays[p].size(), SlsChanWgpu::kMatMaxPages),
                               ref.nTaps);
        if (nClus == 0)
        {
            continue;
        }
        SlsChanDataPlane::ChanSlotSource src;
        src.dstOffset = hElems * sizeof(std::complex<float>);
        src.cell = ref.cell;
        src.ut = ref.ut;
        src.nTaps = nClus;
        src.uE = uE;
        src.sE = sE;
        src.uRows = ref.uRows;
        src.uCols = ref.uCols;
        src.uPols = ref.uPols;
        src.sRows = ref.sRows;
        src.sCols = ref.sCols;
        src.sPols = ref.sPols;
        sources.push_back(src);
        meta.push_back({uint32_t(hElems), uint32_t(delayFlat.size() / 2), nClus, 0});
        hElems += uint64_t(nClus) * uE * sE;
        for (uint32_t cl = 0; cl < nClus; ++cl)
        {
            const double d = delays[p][cl];
            const double t = (f0 - m_frequency) * d;
            delayFlat.push_back(float(t - std::floor(t)));
            delayFlat.push_back(float(d));
            const std::complex<double> dp = (p < doppler.size() && cl < doppler[p].GetSize())
                                                ? doppler[p][cl]
                                                : std::complex<double>(1.0, 0.0);
            dopFlat.emplace_back(float(dp.real()), float(dp.imag()));
        }
        pOfPair.push_back(p);
    }
    if (pOfPair.empty())
    {
        return {};
    }
    SLS_PHASE_SCOPE("Mez::AerialBeamPairSweepOnDevice");

    std::vector<float> rbfRel(numRb);
    for (uint32_t rb = 0; rb < numRb; ++rb, ++sbit)
    {
        rbfRel[rb] = static_cast<float>(sbit->fc - f0);
    }
    std::vector<std::complex<float>> txwFlat;
    for (const auto& w : txW)
    {
        if (w.GetSize() != sE)
        {
            return {};
        }
        for (uint32_t e = 0; e < sE; ++e)
        {
            txwFlat.emplace_back(float(w[e].real()), float(w[e].imag()));
        }
    }
    std::vector<std::complex<float>> rxwFlat;
    for (const auto& w : rxW)
    {
        if (w.GetSize() != uE)
        {
            return {};
        }
        for (uint32_t e = 0; e < uE; ++e)
        {
            rxwFlat.emplace_back(float(w[e].real()), float(w[e].imag()));
        }
    }
    const uint32_t nTx = static_cast<uint32_t>(txW.size());
    const uint32_t nRx = static_cast<uint32_t>(rxW.size());
    const auto nPairs = static_cast<uint32_t>(pOfPair.size());
    cuda->SetSweepSources(std::move(sources));
    const std::vector<float> out = ports ? cuda->pairSweepPorts(nPairs,
                                                                nTx,
                                                                nRx,
                                                                numRb,
                                                                sE,
                                                                uE,
                                                                *sPortOf,
                                                                *uPortOf,
                                                                meta,
                                                                nullptr,
                                                                delayFlat,
                                                                rbfRel,
                                                                txwFlat,
                                                                rxwFlat,
                                                                dopFlat)
                                         : cuda->pairSweepDeviceH(nPairs,
                                                                  nTx,
                                                                  nRx,
                                                                  numRb,
                                                                  sE,
                                                                  uE,
                                                                  uPorts,
                                                                  meta,
                                                                  delayFlat,
                                                                  rbfRel,
                                                                  txwFlat,
                                                                  rxwFlat,
                                                                  dopFlat);
    cuda->SetSweepSources({});
    if (out.size() != size_t(nPairs) * nTx * nRx)
    {
        return {};
    }
    std::vector<float> powers(linkKeys.size() * nTx * nRx, 0.0f);
    for (size_t i = 0; i < pOfPair.size(); ++i)
    {
        std::copy_n(out.begin() + i * nTx * nRx,
                    nTx * nRx,
                    powers.begin() + pOfPair[i] * nTx * nRx);
        served[pOfPair[i]] = true;
    }
    return powers;
}

double
ThreeGppChannelModelWgpuMezzanine::FillAerialHostValues(uint64_t matrixKey) const
{
    const auto refIt = m_aerialLinkByPair.find(matrixKey);
    const auto matIt = m_channelMatrixMap.find(matrixKey);
    if (refIt == m_aerialLinkByPair.end() || matIt == m_channelMatrixMap.end() || !m_aerialChannel)
    {
        return 0.0;
    }
    const AerialLinkRef& ref = refIt->second;
    auto aerial = std::static_pointer_cast<SlsChanAerial>(m_aerialChannel);
    const std::complex<float>* cir = aerial->Cir(ref.cell, ref.ut);
    const uint32_t nBsAnt = aerial->NBsAnt();
    const uint32_t maxTaps = aerial->MaxTaps();
    ChannelMatrix* matrix = PeekPointer(matIt->second);
    const uint32_t uElems = matrix->m_channel.GetNumRows();
    const uint32_t sElems = matrix->m_channel.GetNumCols();
    const uint32_t pages = matrix->m_channel.GetNumPages();

    // Element-index mapping. ns-3's UniformPlanarArray orders elements
    // polarization-major (idx = p*R*C + r*C + c: the second polarization
    // occupies the top half), while the Aerial panel orders them
    // polarization-fastest (idx = (r*C + c)*P + p -- see the REM adapter's
    // ArrayIndexFromPortIndex). The beamforming vectors the CPU spectrum
    // stage applies use ns-3 indexing, so CIR element columns must be
    // permuted when filling the ns-3 matrix. Identity for single-pol.
    auto aerialElemIdx = [](uint32_t ns3Idx, uint32_t rows, uint32_t cols, uint32_t pols) {
        const uint32_t plane = rows * cols;
        const uint32_t pol = (pols > 1 && ns3Idx >= plane) ? 1u : 0u;
        const uint32_t rem = ns3Idx - pol * plane;
        return rem * pols + pol;
    };

    // Tap power, averaged over the element pairs
    const auto parIt = m_channelParamsMap.find(ref.paramsKey);
    if (parIt != m_channelParamsMap.end() && parIt->second)
    {
        auto& power = parIt->second->m_clusterPower;
        power.assign(ref.nTaps, 0.0);
        for (uint32_t t = 0; t < ref.nTaps; ++t)
        {
            double p = 0.0;
            for (uint32_t u = 0; u < uElems; ++u)
            {
                for (uint32_t s = 0; s < sElems; ++s)
                {
                    const std::complex<float>& h =
                        cir[(static_cast<size_t>(u) * nBsAnt + s) * maxTaps + t];
                    p += std::norm(std::complex<double>(h.real(), h.imag()));
                }
            }
            power[t] = p / (static_cast<double>(uElems) * sElems);
        }
    }

    // Base pages carry the CIR taps; the appended sub-cluster pages
    // are zero (their delay entries exist but contribute nothing, so
    // total power is conserved in the base pages).
    double linkPow = 0.0;
    for (uint32_t pg = 0; pg < pages; ++pg)
    {
        for (uint32_t u = 0; u < uElems; ++u)
        {
            for (uint32_t s = 0; s < sElems; ++s)
            {
                std::complex<double> v{0.0, 0.0};
                if (pg < ref.nTaps)
                {
                    const uint32_t ua = aerialElemIdx(u, ref.uRows, ref.uCols, ref.uPols);
                    const uint32_t sa = aerialElemIdx(s, ref.sRows, ref.sCols, ref.sPols);
                    const std::complex<float>& h =
                        cir[(static_cast<size_t>(ua) * nBsAnt + sa) * maxTaps + pg];
                    v = std::complex<double>(h.real(), h.imag());
                    linkPow += std::norm(v);
                }
                matrix->m_channel(u, s, pg) = v;
            }
        }
    }
    // The values are on the host now, like those of a WGSL refresh.
    const_cast<ThreeGppChannelModelWgpuMezzanine*>(this)->m_matValuesFilled[matrixKey] =
        matrix->m_generatedTime;
    return linkPow;
}

bool
ThreeGppChannelModelWgpuMezzanine::AerialIndex(uint32_t sNodeId,
                                               uint32_t uNodeId,
                                               uint32_t& cell,
                                               uint32_t& ut) const
{
    const auto cIt = m_aerialCellIdxByNode.find(sNodeId);
    const auto uIt = m_aerialUtIdxByNode.find(uNodeId);
    if (cIt == m_aerialCellIdxByNode.end() || uIt == m_aerialUtIdxByNode.end())
    {
        return false;
    }
    cell = cIt->second;
    ut = uIt->second;
    return true;
}

double
ThreeGppChannelModelWgpuMezzanine::GenerateAerialLinks(RefreshWorkspace& ws,
                                                       bool uncached,
                                                       bool copyCir)
{
    // The aerial adapter is stored type-erased so the header stays
    // CUDA-free; this is the only place that materialises the type.
    auto aerial = std::static_pointer_cast<SlsChanAerial>(m_aerialChannel);

    // The single-Aerial-model topology assumes ONE global (BS, UE)
    // antenna-element shape -- the same assumption SlsChanWgpu makes.
    NS_ABORT_MSG_IF(ws.bucketMap.size() > 1,
                    "MEZ_BACKEND=aerial supports one global (BS, UE) antenna shape; got "
                        << ws.bucketMap.size() << " buckets");
    NS_ABORT_MSG_IF(ws.antCfgs.size() < 2,
                    "MEZ_BACKEND=aerial needs the BS+UE reference antenna configs");

    // -- Lazy (re)configuration on topology change --------------------
    const bool needConfigure = !aerial || !aerial->IsConfigured() || uncached || m_aerialUncached ||
                               aerial->NCells() != ws.nSite || aerial->NUts() != ws.nUt ||
                               aerial->NBsAnt() != ws.globalBsAnt ||
                               aerial->NUeAnt() != ws.globalUeAnt;
    if (needConfigure)
    {
        constexpr double kRad2Deg = 180.0 / M_PI;
        SlsChanAerial::Config cfg;
        cfg.scenario = (m_scenario == "UMi-StreetCanyon" || m_scenario == "UMi") ? 1u
                       : (m_scenario == "RMa")                                   ? 2u
                                                                                 : 0u;
        cfg.centerFreqHz = m_frequency;
        // The bandwidth/SCS/FFT grid only sets the CIR tap sample rate;
        // tap delays are converted back to seconds with the SAME rate, so
        // the ns-3 spectrum stage sees correct absolute delays for any
        // simulated bandwidth. 100 MHz @ 30 kHz gives 8.1 ns resolution.
        cfg.bandwidthHz = 100e6;
        cfg.scSpacingHz = 30e3;
        cfg.fftSize = 4096;
        cfg.nPrb = 273;
        // The site positions come from ns-3; the generator only checks the
        // inter-site distance against those of its scenario (RMa: 1732 or 5000 m)
        cfg.isd = (cfg.scenario == 2u) ? 1732.0f : 500.0f;
        cfg.seed = DeviceRunSeed();
        // MEZ_AERIAL_CONTINUOUS=1: drop-static LSPs/clusters + Doppler
        // phase evolution at virtual 3 km/h instead of the per-refresh
        // full redraw (see SlsChanAerial::Config::continuousFading).
        static const bool s_aerialContinuous = []() {
            const char* e = std::getenv("MEZ_AERIAL_CONTINUOUS");
            return e && e[0] == '1';
        }();
        cfg.continuousFading = s_aerialContinuous;
        // MEZ_AERIAL_FROZEN=1: one realization for the whole run -- this
        // benchmark's actual reference semantics (the calibration example
        // forces UpdatePeriod=0) and the WGSL backend's behavior.
        static const bool s_aerialFrozen = []() {
            const char* e = std::getenv("MEZ_AERIAL_FROZEN");
            return e && e[0] == '1';
        }();
        cfg.frozenFading = s_aerialFrozen;
        // MEZ_AERIAL_REDRAW=1: an independent realization per refresh instead of Procedure A
        static const bool s_aerialRedraw = []() {
            const char* e = std::getenv("MEZ_AERIAL_REDRAW");
            return e && e[0] == '1';
        }();
        cfg.procedureA = !s_aerialRedraw && !uncached;
        cfg.clusterDoppler = !RayDopplerPhaseOn();
        cfg.cells.resize(ws.nSite);
        for (uint32_t c = 0; c < ws.nSite; ++c)
        {
            cfg.cells[c].pos[0] = ws.cells[c].loc[0];
            cfg.cells[c].pos[1] = ws.cells[c].loc[1];
            cfg.cells[c].pos[2] = ws.cells[c].loc[2];
            // Workspace panelOrientation = {bearing(alpha), downtilt(beta), 0}
            // in radians; Aerial wants (theta=downtilt, phi=bearing) degrees.
            cfg.cells[c].thetaDeg =
                ws.cellsSS[c].antPanelOrientation[1] * static_cast<float>(kRad2Deg);
            cfg.cells[c].phiDeg =
                ws.cellsSS[c].antPanelOrientation[0] * static_cast<float>(kRad2Deg);
        }
        cfg.uts.resize(ws.nUt);
        for (uint32_t u = 0; u < ws.nUt; ++u)
        {
            cfg.uts[u].pos[0] = ws.uts[u].loc.x;
            cfg.uts[u].pos[1] = ws.uts[u].loc.y;
            cfg.uts[u].pos[2] = ws.uts[u].loc.z;
            cfg.uts[u].outdoorInd = static_cast<uint8_t>(ws.uts[u].outdoor_ind);
            // Horizontal velocity only (TR 38.901 UT mobility); a static UE keeps the
            // epsilon default
            const float vx = ws.utsSS[u].velocity[0];
            const float vy = ws.utsSS[u].velocity[1];
            if (vx * vx + vy * vy > 1.0e-6f)
            {
                cfg.uts[u].vel[0] = vx;
                cfg.uts[u].vel[1] = vy;
                cfg.uts[u].vel[2] = 0.0f;
            }
        }
        // Per-UT panel orientation from the ns-3 UE antennas (UPA
        // BearingAngle / DowntiltAngle attributes, radians). Aerial UT
        // convention: orientation[0] = boresight zenith (90 = horizontal,
        // i.e. 90 + downtilt), orientation[1] = bearing. Without this every
        // aerial UE panel defaults to boresight-up with a horizontal element
        // grid, decohering the UE-side phasing against the ns-3 beams.
        {
            std::vector<bool> utOriSet(ws.nUt, false);
            for (const auto& ctx : ws.runtimeLinks)
            {
                if (ctx.uid < ws.nUt && !utOriSet[ctx.uid] && ctx.uAnt)
                {
                    DoubleValue bearing;
                    DoubleValue downtilt;
                    if (ctx.uAnt->GetAttributeFailSafe("BearingAngle", bearing) &&
                        ctx.uAnt->GetAttributeFailSafe("DowntiltAngle", downtilt))
                    {
                        cfg.uts[ctx.uid].bearingDeg = static_cast<float>(bearing.Get() * kRad2Deg);
                        cfg.uts[ctx.uid].zenithDeg =
                            static_cast<float>(90.0 + downtilt.Get() * kRad2Deg);
                    }
                    utOriSet[ctx.uid] = true;
                }
            }
        }
        auto toPanel = [](const AntPanelConfigGPU& in) {
            SlsChanAerial::PanelCfg p;
            p.nAnt = in.nAnt;
            p.antModel = in.antModel;
            for (int i = 0; i < 5; ++i)
            {
                p.antSize[i] = in.antSize[i];
            }
            for (int i = 0; i < 4; ++i)
            {
                p.antSpacing[i] = in.antSpacing[i];
            }
            p.antPolarAngles[0] = in.antPolarAngles[0];
            p.antPolarAngles[1] = in.antPolarAngles[1];
            return p;
        };
        cfg.bsPanel = toPanel(ws.antCfgs[0]);
        cfg.uePanel = toPanel(ws.antCfgs[1]);
        NS_ABORT_MSG_IF(cfg.bsPanel.nAnt != ws.globalBsAnt || cfg.uePanel.nAnt != ws.globalUeAnt,
                        "MEZ_BACKEND=aerial: panel element counts disagree with the workspace");

        if (!uncached || !m_aerialUncached || !aerial || !aerial->CanServe(cfg))
        {
            // Release the previous generator first: a batch can fill the device
            aerial.reset();
            m_aerialChannel.reset();
            aerial = std::make_shared<SlsChanAerial>();
            NS_ABORT_MSG_IF(!aerial->Configure(cfg), "SlsChanAerial::Configure failed");
        }
        m_aerialUncached = uncached;
        // Freeze THIS refresh's (cid, uid) assignment as the Aerial index
        // space, keyed by stable node ids. Later refreshes re-sweep an
        // unordered map and may assign different cid/uid to the same nodes;
        // every Aerial access below must translate through these maps.
        m_aerialCellIdxByNode.clear();
        m_aerialUtIdxByNode.clear();
        for (const auto& ctx : ws.runtimeLinks)
        {
            m_aerialCellIdxByNode[ctx.sNodeId] = ctx.cid;
            m_aerialUtIdxByNode[ctx.uNodeId] = ctx.uid;
        }
        m_aerialChannel = aerial;
        NS_LOG_INFO("Aerial backend configured: " << ws.nSite << " cells x " << ws.nUt << " UTs");
    }

    // -- ns-3 owns the LOS decision: force it per link ----------------
    // Setting the override also arms a full LOS/LSP/cluster regeneration,
    // so every refresh redraws the channel (stock UpdatePeriod semantics).
    // A batch can have fewer terminals than the generator, whose spare ones are not read.
    const uint32_t nUt = aerial->NUts();
    std::vector<uint8_t> losInd(static_cast<size_t>(ws.nSite) * nUt,
                                0xFF /* SLS_LOS_OVERRIDE_NONE: model draws */);
    for (const auto& ctx : ws.runtimeLinks)
    {
        uint32_t aCell = 0;
        uint32_t aUt = 0;
        if (!AerialIndex(ctx.sNodeId, ctx.uNodeId, aCell, aUt))
        {
            continue;
        }
        const size_t aLinkIdx = static_cast<size_t>(aCell) * nUt + aUt;
        if (ctx.condition->GetLosCondition() == ChannelCondition::LOS)
        {
            losInd[aLinkIdx] = 1u;
        }
        else if (ctx.condition->GetLosCondition() == ChannelCondition::NLOS)
        {
            losInd[aLinkIdx] = 0u;
        }
    }
    aerial->SetLosOverride(losInd);

    // Under wraparound a terminal sees the wrapped copy of a site: hand the
    // generator each link's own site position, or none without wraparound.
    std::vector<float> linkSites;
    if (m_wraparound)
    {
        // The generator's cell index was frozen at configuration; the
        // workspace's can differ, so each cell's own position is taken
        // through the links rather than by index.
        std::vector<float> cellXy(static_cast<size_t>(ws.nSite) * 2, 0.0F);
        for (const auto& ctx : ws.runtimeLinks)
        {
            uint32_t aCell = 0;
            uint32_t aUt = 0;
            if (AerialIndex(ctx.sNodeId, ctx.uNodeId, aCell, aUt))
            {
                cellXy[2 * aCell] = ws.cells[ctx.cid].loc[0];
                cellXy[2 * aCell + 1] = ws.cells[ctx.cid].loc[1];
            }
        }
        linkSites.resize(static_cast<size_t>(ws.nSite) * nUt * 2);
        for (uint32_t c = 0; c < ws.nSite; ++c)
        {
            for (uint32_t u = 0; u < nUt; ++u)
            {
                const size_t k = (static_cast<size_t>(c) * nUt + u) * 2;
                linkSites[k] = cellXy[2 * c];
                linkSites[k + 1] = cellXy[2 * c + 1];
            }
        }
        for (const auto& ctx : ws.runtimeLinks)
        {
            uint32_t aCell = 0;
            uint32_t aUt = 0;
            if (ctx.sLocPerLinkValid && AerialIndex(ctx.sNodeId, ctx.uNodeId, aCell, aUt))
            {
                const size_t k = (static_cast<size_t>(aCell) * nUt + aUt) * 2;
                linkSites[k] = static_cast<float>(ctx.sLocPerLink.x);
                linkSites[k + 1] = static_cast<float>(ctx.sLocPerLink.y);
            }
        }
    }
    aerial->SetLinkSiteLocations(linkSites);

    // -- Generate on the GPU and pull the CIR host mirrors ------------
    const auto tRun0 = std::chrono::steady_clock::now();
    {
        std::vector<float> utXyz(3 * static_cast<size_t>(nUt));
        for (uint32_t k = 0; k < nUt; ++k)
        {
            const uint32_t u = k < ws.nUt ? k : 0;
            utXyz[3 * k] = static_cast<float>(ws.uts[u].loc.x);
            utXyz[3 * k + 1] = static_cast<float>(ws.uts[u].loc.y);
            utXyz[3 * k + 2] = static_cast<float>(ws.uts[u].loc.z);
        }
        aerial->SetUtLocations(utXyz);
    }
    aerial->Run(Simulator::Now().GetSeconds(), copyCir);
    const auto tRun1 = std::chrono::steady_clock::now();
    // The CUDA data plane gathers channel-ring slots from these blocks.
    if (m_cudaPlane)
    {
        std::vector<const void*> cir(aerial->NCells());
        for (uint32_t c = 0; c < aerial->NCells(); ++c)
        {
            cir[c] = aerial->DeviceCir(c);
        }
        static_cast<SlsChanCuda*>(m_cudaPlane.get())
            ->SetGeneratorCir(cir, aerial->NUeAnt(), aerial->NBsAnt(), aerial->MaxTaps());
    }
    return std::chrono::duration<double, std::milli>(tRun1 - tRun0).count();
}

void
ThreeGppChannelModelWgpuMezzanine::RunAerialPipeline(RefreshWorkspace& ws)
{
    SLS_PHASE_SCOPE("Mez::RunAerialPipeline");
    static const bool s_ucTime = []() {
        const char* e = std::getenv("MEZ_UC_TIME");
        return e && e[0] == '1';
    }();
    // The CUDA data plane reads the CIR on the device; the host copies its
    // CPU consumers need are filled per link on demand (FillAerialHostValues).
    // The first refresh fills them all: the initial association reads the
    // element matrices directly.
    static const bool s_aerialDiagEager = []() {
        const char* e = std::getenv("MEZ_AERIAL_DIAG");
        return e && e[0] == '1';
    }();
    const bool lazyValues = m_cudaPlane && !s_aerialDiagEager && m_lastAerialRegenTime.has_value();
    const double runMs = GenerateAerialLinks(ws, false, !lazyValues);
    const auto tFill0 = std::chrono::steady_clock::now();
    auto aerial = std::static_pointer_cast<SlsChanAerial>(m_aerialChannel);
    m_aerialLinkByPair.clear();

    // -- Fill the ns-3 caches (mirrors PopulateChannelMaps' full path,
    //    with CIR taps standing in for clusters) ----------------------
    const Time now = Simulator::Now();
    const double sampleRate = aerial->SampleRateHz();
    uint32_t filled = 0;

    // Panel shapes the link refs carry for FillAerialHostValues
    const uint32_t bsR = ws.antCfgs[0].antSize[2];
    const uint32_t bsC = ws.antCfgs[0].antSize[3];
    const uint32_t bsP = ws.antCfgs[0].antSize[4];
    const uint32_t ueR = ws.antCfgs[1].antSize[2];
    const uint32_t ueC = ws.antCfgs[1].antSize[3];
    const uint32_t ueP = ws.antCfgs[1].antSize[4];

    for (const auto& ctx : ws.runtimeLinks)
    {
        uint32_t aCell = 0;
        uint32_t aUt = 0;
        if (!AerialIndex(ctx.sNodeId, ctx.uNodeId, aCell, aUt))
        {
            // Node pair unknown to the Aerial config (e.g. a link that
            // appeared after configure) -- leave it to the CPU fallback.
            continue;
        }
        const uint16_t nTaps = aerial->Ntaps(aCell, aUt);
        if (nTaps == 0)
        {
            // No usable CIR for this link (shouldn't happen with the LOS
            // override applied) -- leave any previous cache entry alone;
            // GetChannel falls back to the CPU builder for it.
            continue;
        }
        const uint16_t* tapIdx = aerial->TapIdx(aCell, aUt);
        const std::complex<float>* cir = lazyValues ? nullptr : aerial->Cir(aCell, aUt);
        const SlsChanAerial::LinkLsp lsp = aerial->Lsp(aCell, aUt);
        const SlsChanAerial::TapAngles ang = aerial->Clusters(aCell, aUt);

        const uint32_t uElems = ctx.uAnt->GetNumElems();
        const uint32_t sElems = ctx.sAnt->GetNumElems();

        Ptr<ThreeGppChannelParams>& paramsRef = m_channelParamsMap[ctx.paramsKey];
        if (!paramsRef)
        {
            paramsRef = Create<ThreeGppChannelParams>();
        }
        Ptr<ThreeGppChannelParams> params = paramsRef;
        params->m_generatedTime = now;

        // Site first, as the device drew the link (see the refresh path).
        Ptr<MobilityModel> aMobOrdered = ctx.sMob;
        Ptr<MobilityModel> bMobOrdered = ctx.uMob;
        params->m_nodeIds = std::make_pair(aMobOrdered->GetObject<Node>()->GetId(),
                                           bMobOrdered->GetObject<Node>()->GetId());
        params->m_losCondition = lsp.los ? ChannelCondition::LOS : ChannelCondition::NLOS;
        params->m_o2iCondition = ctx.condition->GetO2iCondition();

        UpdateLinkGeometry(aMobOrdered,
                           bMobOrdered,
                           &params->m_dis2D,
                           &params->m_dis3D,
                           &params->m_endpointDisplacement2D,
                           &params->m_relativeDisplacement2D,
                           &params->m_lastPositionFirst,
                           &params->m_lastPositionSecond,
                           &params->m_lastRelativePosition2D);
        params->m_losPhaseDistance3D = params->m_dis3D;

        params->m_txSpeed = aMobOrdered->GetVelocity();
        params->m_rxSpeed = bMobOrdered->GetVelocity();
        params->m_DS = lsp.dsSec;
        params->m_K_factor = lsp.kDb;
        params->m_ASD = lsp.asdDeg;
        params->m_ASA = lsp.asaDeg;
        params->m_ZSD = lsp.zsdDeg;
        params->m_ZSA = lsp.zsaDeg;

        // Taps-as-clusters: each non-zero CIR tap becomes one ns-3
        // "cluster" whose per-element gains are the tap coefficients and
        // whose delay is the tap position on the sample grid.
        params->m_reducedClusterNumber = static_cast<uint8_t>(nTaps);
        params->m_delay.resize(nTaps);
        // The PRX delay-sincos cache is keyed on dims only; this object
        // is REUSED across realizations, so stale phasors survive a
        // delay rewrite unless we invalidate here.
        params->m_cachedDelaySincos = ComplexMatrixArray();
        params->m_cachedRbWidth = 0.0;

        params->m_clusterPower.assign(nTaps, 0.0);
        params->m_angle.resize(4);
        for (int a = 0; a < 4; ++a)
        {
            params->m_angle[a].assign(nTaps, 0.0);
        }
        const uint32_t nRay = std::max<uint32_t>(ang.nRayPerCluster, 1u);
        const std::vector<SlsChanAerial::TapPath> tapPath = aerial->TapPaths(aCell, aUt);
        double firstDelay = 0.0;
        if (!tapPath.empty())
        {
            firstDelay =
                std::min_element(tapPath.begin(), tapPath.end(), [](const auto& a, const auto& b) {
                    return a.delaySec < b.delaySec;
                })->delaySec;
        }
        for (uint16_t t = 0; t < nTaps; ++t)
        {
            // Rebase to the first tap: cu3gppchan tap indices carry the absolute
            // propagation delay, while ns-3 cluster delays are relative to the
            // first cluster (the CPU model's convention; PRX consumers expect
            // ~O(100 ns) values, not ~us absolute delays). The delay is that of the
            // strongest path, not of the grid sample, which would move by a whole
            // step when a drifting cluster crosses it.
            params->m_delay[t] = tapPath.empty()
                                     ? static_cast<double>(tapIdx[t] - tapIdx[0]) / sampleRate
                                     : tapPath[t].delaySec - firstDelay;
            // The angles only feed the per-cluster Doppler term of the PRX and the
            // beam sweep: between two refreshes a tap rotates at the rate of the
            // cluster that carries most of its power.
            const uint16_t n = tapPath.empty() ? 0 : tapPath[t].cluster;
            if (n < ang.nCluster)
            {
                params->m_angle[AOA_INDEX][t] = ang.aoaDeg[n];
                params->m_angle[AOD_INDEX][t] = ang.aodDeg[n];
                params->m_angle[ZOA_INDEX][t] = ang.zoaDeg[n];
                params->m_angle[ZOD_INDEX][t] = ang.zodDeg[n];
            }
        }
        // The CIR carries the Doppler phase up to this refresh, so the
        // phase of the PRX restarts here.
        params->m_dopplerPhase.assign(nTaps, 0.0);
        params->m_dopplerRate.clear();
        params->m_dopplerPhaseTime = now;

        params->m_rayAoaRadian.assign(nTaps, DoubleVector(nRay, 0.0));
        params->m_rayAodRadian.assign(nTaps, DoubleVector(nRay, 0.0));
        params->m_rayZoaRadian.assign(nTaps, DoubleVector(nRay, 0.0));
        params->m_rayZodRadian.assign(nTaps, DoubleVector(nRay, 0.0));
        params->m_crossPolarizationPowerRatios.assign(nTaps, DoubleVector(nRay, 0.0));
        params->m_clusterShadowing.assign(nTaps, 0.0);
        params->m_attenuation_dB.assign(nTaps, 0.0);
        params->m_nonSelfBlocking.clear();
        params->m_norRvAngles.clear();
        params->m_alpha.assign(nTaps, 0.0);
        params->m_D.assign(nTaps, 0.0);
        params->m_clusterXnNlosSign.assign(nTaps, 1);

        params->m_delayConsistency = params->m_delay;
        for (auto& d : params->m_delayConsistency)
        {
            d += params->m_dis3D / 3e8;
        }

        // No TR 38.901 sub-cluster split here: the CIR taps already carry the
        // library's cluster splitting, and the four appended pages were zero
        // (they contributed nothing). Dropping them keeps nTaps (<= 24) pages,
        // so the link fits the resident LT slot and the deferred kernel serves
        // it like a WebGPU-generated link. The pages == m_alpha.size()
        // alignment GetChannel checks holds with nTaps entries in both.
        params->m_cluster1st = 0;
        params->m_cluster2nd = 0;
        params->m_cachedAngleSincos.clear();
        PrecomputeAnglesSinCos(params, &params->m_cachedAngleSincos);
        // Calibration row from the library's OWN cluster stage (steps 5-9),
        // not from the tap-grid representation the data plane consumes: a CIR
        // tap merges and splits clusters, carries no weak-cluster removal, and
        // repeats the last cluster's angles on the trailing taps, so the
        // tap-derived cluster count, power concentration and angle spreads are
        // not comparable with the CPU or WebGPU cluster stage.
#ifdef NS3_3GPP_CALIBRATION_TRACE
        if (std::getenv("MEZ_PARAM_CSV") && ang.nCluster > 0 && ang.delaysNs && ang.powers)
        {
            Ptr<ThreeGppChannelParams> cs = Create<ThreeGppChannelParams>();
            // The trace reports the link geometry beside the parameters, and a
            // fresh params object has none, so an unset distance reads as a
            // disagreement with the CPU rather than as a missing column.
            cs->m_dis2D = params->m_dis2D;
            cs->m_dis3D = params->m_dis3D;
            cs->m_lastPositionFirst = params->m_lastPositionFirst;
            cs->m_lastPositionSecond = params->m_lastPositionSecond;
            cs->m_DS = lsp.dsSec;
            cs->m_K_factor = lsp.kDb;
            cs->m_ASD = lsp.asdDeg;
            cs->m_ASA = lsp.asaDeg;
            cs->m_ZSD = lsp.zsdDeg;
            cs->m_ZSA = lsp.zsaDeg;
            cs->m_reducedClusterNumber = static_cast<uint8_t>(ang.nCluster);
            cs->m_delay.assign(ang.nCluster, 0.0);
            cs->m_clusterPower.assign(ang.nCluster, 0.0);
            cs->m_angle.assign(4, DoubleVector(ang.nCluster, 0.0));
            // The library folds the zenith angles of its rays into [0, 180] deg
            // (TR 38.901 step 7) but reports those of its clusters unfolded,
            // whereas the CPU and WebGPU fold the cluster angles; fold them here
            // so that the spreads of the trace compare the same quantity.
            auto foldZenith = [](double deg) {
                deg = std::fmod(deg, 360.0);
                if (deg < 0.0)
                {
                    deg += 360.0;
                }
                return deg > 180.0 ? 360.0 - deg : deg;
            };
            for (uint16_t c = 0; c < ang.nCluster; ++c)
            {
                cs->m_delay[c] = static_cast<double>(ang.delaysNs[c]) * 1e-9;
                cs->m_clusterPower[c] = ang.powers[c];
                cs->m_angle[AOA_INDEX][c] = ang.aoaDeg[c];
                cs->m_angle[AOD_INDEX][c] = ang.aodDeg[c];
                cs->m_angle[ZOA_INDEX][c] = foldZenith(ang.zoaDeg[c]);
                cs->m_angle[ZOD_INDEX][c] = foldZenith(ang.zodDeg[c]);
            }
            // The library folds the Rician scaling (TR 38.901 eq. 7.5-8) into its LOS
            // cluster powers, while ns-3 keeps the 7.5-6 powers and applies K when it
            // builds the coefficients; undo the scaling so both rows report the same quantity.
            if (ctx.condition->GetLosCondition() == ChannelCondition::LOS)
            {
                const double kLin = std::pow(10.0, lsp.kDb / 10.0);
                const double kFrac = kLin / (kLin + 1.0);
                if (cs->m_clusterPower[0] >= kFrac - 1e-6)
                {
                    cs->m_clusterPower[0] -= kFrac;
                    for (auto& pw : cs->m_clusterPower)
                    {
                        pw *= kLin + 1.0;
                    }
                }
            }
            if (ang.xpr && ang.nRayPerCluster > 0)
            {
                cs->m_crossPolarizationPowerRatios.assign(ang.nCluster,
                                                          DoubleVector(ang.nRayPerCluster, 0.0));
                for (uint16_t c = 0; c < ang.nCluster; ++c)
                {
                    for (uint16_t r = 0; r < ang.nRayPerCluster; ++r)
                    {
                        cs->m_crossPolarizationPowerRatios[c][r] =
                            ang.xpr[size_t(c) * ang.nRayPerCluster + r];
                    }
                }
            }
            LogParamRow("gpu", ctx.condition, ctx.sNodeId, ctx.uNodeId, cs);
        }
#endif

        const auto pages = static_cast<uint16_t>(params->m_alpha.size());
        {
            AerialLinkRef ref;
            ref.cell = aCell;
            ref.ut = aUt;
            ref.nTaps = nTaps;
            ref.uRows = ueR;
            ref.uCols = ueC;
            ref.uPols = ueP;
            ref.sRows = bsR;
            ref.sCols = bsC;
            ref.sPols = bsP;
            ref.paramsKey = ctx.paramsKey;
            m_aerialLinkByPair[ctx.matrixKey] = ref;
        }

        Ptr<ChannelMatrix>& matrixRef = m_channelMatrixMap[ctx.matrixKey];
        if (!matrixRef)
        {
            matrixRef = Create<ChannelMatrix>();
            matrixRef->m_channel = MatrixBasedChannelModel::Complex3DVector(uElems, sElems, pages);
        }
        else if (matrixRef->m_channel.GetNumRows() != uElems ||
                 matrixRef->m_channel.GetNumCols() != sElems ||
                 matrixRef->m_channel.GetNumPages() != pages)
        {
            matrixRef->m_channel = MatrixBasedChannelModel::Complex3DVector(uElems, sElems, pages);
        }
        ChannelMatrix* matrix = PeekPointer(matrixRef);
        matrix->m_generatedTime = now;
        matrix->m_nodeIds = std::make_pair(ctx.sMob->GetObject<Node>()->GetId(),
                                           ctx.uMob->GetObject<Node>()->GetId());
        matrix->m_antennaPair = std::make_pair(ctx.sAntId, ctx.uAntId);

        double linkPow = 0.0;
        if (cir)
        {
            linkPow = FillAerialHostValues(ctx.matrixKey);
        }
        ++filled;

        // MEZ_AERIAL_DIAG=1: per-refresh mean per-element-pair channel power
        // by LOS class. Unit-normalized fading x element gains should land
        // around O(1) linear; a large constant deficit here means the loss
        // is inside the Aerial CIR, not in the ns-3 spectrum stage.
        static const bool s_aerialDiag = []() {
            const char* e = std::getenv("MEZ_AERIAL_DIAG");
            return e && e[0] == '1';
        }();
        if (s_aerialDiag)
        {
            static thread_local double sumLos = 0.0, sumNlos = 0.0;
            static thread_local uint64_t nLos = 0, nNlos = 0, nTapsSum = 0;
            static thread_local double maxBfN = -1e30, maxBfC = -1e30;
            static thread_local double sumBfN = 0.0, sumBfC = 0.0;
            static thread_local uint64_t nBf = 0;
            const double p = linkPow / (double(uElems) * sElems);
            if (lsp.los)
            {
                sumLos += p;
                ++nLos;
            }
            else
            {
                sumNlos += p;
                ++nNlos;
            }
            nTapsSum += nTaps;

            // Beamforming probe: project this link's H through the link's
            // ACTUAL ns-3 beam vectors, as-is and with H conjugated. The
            // serving links should show ~+10*log10(nTx) coherent gain over
            // the per-element-pair mean in exactly one of the two variants.
            const auto& wS =
                ctx.sBeamVec.GetSize() ? ctx.sBeamVec : ctx.sAnt->GetBeamformingVectorRef();
            const auto& wU = ctx.uAnt->GetBeamformingVectorRef();
            if (wS.GetSize() == sElems && wU.GetSize() == uElems && linkPow > 0.0)
            {
                double ltN = 0.0, ltC = 0.0;
                for (uint16_t t = 0; t < nTaps; ++t)
                {
                    std::complex<double> accN{0, 0}, accC{0, 0};
                    for (uint32_t u = 0; u < uElems; ++u)
                    {
                        for (uint32_t s = 0; s < sElems; ++s)
                        {
                            const std::complex<double> h = matrix->m_channel(u, s, t);
                            const std::complex<double> w = wU[u] * wS[s];
                            accN += w * h;
                            accC += w * std::conj(h);
                        }
                    }
                    ltN += std::norm(accN);
                    ltC += std::norm(accC);
                }
                const double bfN = 10.0 * std::log10(ltN / linkPow * (double(uElems) * sElems));
                const double bfC = 10.0 * std::log10(ltC / linkPow * (double(uElems) * sElems));
                // Phase-structure dump for the strongest-BF LOS link: per-BS-element
                // phase of w_s * H(0,s,tap0). Coherent = flat phases; a linear drift
                // along one array dimension names the mismatched phase term.
                if (lsp.los && bfN > maxBfN && bfN > 8.0)
                {
                    const Vector sp = ctx.sMob->GetPosition();
                    const Vector up = ctx.uMob->GetPosition();
                    auto dump = [&](const char* tag, auto phaseOf) {
                        std::string line = std::string("[MEZ_AERIAL_DIAG] ") + tag +
                                           " cid=" + std::to_string(ctx.cid) +
                                           " uid=" + std::to_string(ctx.uid) + ":";
                        for (uint32_t s = 0; s < sElems; ++s)
                        {
                            char buf[16];
                            std::snprintf(buf, sizeof(buf), " %.0f", phaseOf(s) * 180.0 / M_PI);
                            line += buf;
                        }
                        std::fprintf(stderr, "%s\n", line.c_str());
                    };
                    std::fprintf(
                        stderr,
                        "[MEZ_AERIAL_DIAG] link cid=%u uid=%u bfN=%.2f gnb=(%.0f,%.0f,%.0f) "
                        "ue=(%.0f,%.0f,%.0f)\n",
                        ctx.cid,
                        ctx.uid,
                        bfN,
                        sp.x,
                        sp.y,
                        sp.z,
                        up.x,
                        up.y,
                        up.z);
                    dump("argH", [&](uint32_t s) { return std::arg(matrix->m_channel(0, s, 0)); });
                    dump("argW", [&](uint32_t s) { return std::arg(wS[s]); });
                }
                maxBfN = std::max(maxBfN, bfN);
                maxBfC = std::max(maxBfC, bfC);
                sumBfN += bfN;
                sumBfC += bfC;
                ++nBf;
            }

            if (filled == ws.runtimeLinks.size())
            {
                std::fprintf(stderr,
                             "[MEZ_AERIAL_DIAG] links=%zu LOS=%llu meanPow=%.3f dB | NLOS=%llu "
                             "meanPow=%.3f dB | meanTaps=%.1f\n",
                             ws.runtimeLinks.size(),
                             (unsigned long long)nLos,
                             nLos ? 10.0 * std::log10(sumLos / nLos) : -999.0,
                             (unsigned long long)nNlos,
                             nNlos ? 10.0 * std::log10(sumNlos / nNlos) : -999.0,
                             nLos + nNlos ? double(nTapsSum) / (nLos + nNlos) : 0.0);
                std::fprintf(stderr,
                             "[MEZ_AERIAL_DIAG] BF gain over per-elem mean (dB, ideal~%.1f): "
                             "normal mean=%.2f max=%.2f | conjH mean=%.2f max=%.2f (n=%llu)\n",
                             10.0 * std::log10(double(sElems)),
                             nBf ? sumBfN / nBf : -999.0,
                             maxBfN,
                             nBf ? sumBfC / nBf : -999.0,
                             maxBfC,
                             (unsigned long long)nBf);
                sumLos = sumNlos = 0.0;
                nLos = nNlos = nTapsSum = 0;
                maxBfN = maxBfC = -1e30;
                sumBfN = sumBfC = 0.0;
                nBf = 0;
            }
        }
    }

    if (s_ucTime)
    {
        const auto tEnd = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "[MEZ_UC_TIME] aerial run %.1f ms fill %.1f ms (%u links)\n",
                     runMs,
                     std::chrono::duration<double, std::milli>(tEnd - tFill0).count(),
                     filled);
    }
    NS_LOG_DEBUG("Aerial pipeline refreshed " << filled << "/" << ws.runtimeLinks.size()
                                              << " links");
}
#endif // NS3_CU3GPPCHAN

#ifdef NS3_CU3GPPCHAN
namespace
{
/// Taps per link the generator allocates
constexpr uint32_t kAerialMaxTaps = 24;
/// Largest CIR of an uncached batch, in bytes; the generator needs it on the device
constexpr uint64_t kAerialBatchBytes = 1ULL << 30;

/**
 * SlsChanCuda::LinkPowerPerRb on the host, in double precision, for a machine whose CUDA
 * data plane is off.
 *
 * @param aerial the generator after its run
 * @param links the links
 * @param maps element maps
 * @param weights antenna weights
 * @param delayFlat delays of the taps
 * @param rbfRel relative frequencies of the resource blocks
 * @return powers [link * rbfRel.size() + rb]
 */
std::vector<float>
AerialLinkPowerOnHost(const SlsChanAerial& aerial,
                      const std::vector<SlsChanCuda::PowerLink>& links,
                      const std::vector<uint32_t>& maps,
                      const std::vector<std::complex<float>>& weights,
                      const std::vector<float>& delayFlat,
                      const std::vector<float>& rbfRel)
{
    using Cd = std::complex<double>;
    const size_t numRb = rbfRel.size();
    // The generator orders the elements polarization first
    auto element = [](uint32_t e, uint32_t rows, uint32_t cols, uint32_t pols) {
        const uint32_t plane = rows * cols;
        const uint32_t pol = (pols > 1 && e >= plane) ? 1 : 0;
        return (e - pol * plane) * pols + pol;
    };
    std::vector<float> power(links.size() * numRb, 0.0F);
    for (size_t k = 0; k < links.size(); ++k)
    {
        const auto& l = links[k];
        const std::complex<float>* cir = aerial.Cir(l.cell, l.ut);
        const uint32_t* uMap = maps.data() + l.mapOff;
        const uint32_t* sMap = uMap + size_t(l.uPorts) * l.uPe;
        std::vector<Cd> lt(l.nTaps);
        for (uint32_t port = 0; port < l.uPorts * l.sPorts; ++port)
        {
            const uint32_t up = port % l.uPorts;
            const uint32_t sp = port / l.uPorts;
            std::fill(lt.begin(), lt.end(), Cd{});
            for (uint32_t i = 0; i < l.uPe; ++i)
            {
                const uint32_t ua = element(uMap[up * l.uPe + i], l.uRows, l.uCols, l.uPols);
                for (uint32_t j = 0; j < l.sPe; ++j)
                {
                    const uint32_t sa = element(sMap[sp * l.sPe + j], l.sRows, l.sCols, l.sPols);
                    const Cd w = Cd(weights[l.wOff + i]) * Cd(weights[l.wOff + l.uPe + j]);
                    const auto* h = cir + (size_t(ua) * aerial.NBsAnt() + sa) * aerial.MaxTaps();
                    for (uint32_t tap = 0; tap < l.nTaps; ++tap)
                    {
                        lt[tap] += w * Cd(h[tap]);
                    }
                }
            }
            for (size_t rb = 0; rb < numRb; ++rb)
            {
                Cd h{};
                for (uint32_t tap = 0; tap < l.nTaps; ++tap)
                {
                    const float* d = &delayFlat[2 * (l.delayOff + tap)];
                    h += lt[tap] * std::polar(1.0, -2 * M_PI * (d[0] + double(rbfRel[rb]) * d[1]));
                }
                power[k * numRb + rb] += static_cast<float>(std::norm(h));
            }
        }
    }
    return power;
}
} // namespace

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::RunAerialUncachedBatch(RefreshWorkspace& ws,
                                                          size_t nLinks,
                                                          uint32_t numRb)
{
    SLS_PHASE_SCOPE("Mez::RunAerialUncachedBatch");
    static const bool s_ucTime = []() {
        const char* e = std::getenv("MEZ_UC_TIME");
        return e && e[0] == '1';
    }();
    auto* cuda = static_cast<SlsChanCuda*>(m_cudaPlane.get());
    // The next refresh of the live links configures the generator again
    m_lastAerialRegenTime.reset();
    const auto tGen0 = std::chrono::steady_clock::now();
    const double runMs = GenerateAerialLinks(ws, true, false);
    const auto tEval0 = std::chrono::steady_clock::now();
    auto aerial = std::static_pointer_cast<SlsChanAerial>(m_aerialChannel);

    // Element maps, one per antenna layout: the ns-3 elements of every port
    using Layout = std::array<uint32_t, 10>;
    std::map<Layout, uint32_t> mapOffByLayout;
    std::vector<uint32_t> maps;
    std::vector<std::complex<float>> weights;
    std::vector<float> delayFlat;
    std::vector<SlsChanCuda::PowerLink> power;
    std::vector<size_t> inputIdx;
    std::vector<float> rbfRel(numRb);
    for (uint32_t rb = 0; rb < numRb; ++rb)
    {
        rbfRel[rb] = static_cast<float>(m_batchRbFreqsD[rb] - m_batchRbFreqsD[0]);
    }
    auto layoutOf = [](const PhasedArrayModel& ant) {
        return std::array<uint32_t, 5>{ant.GetNumRows(),
                                       ant.GetNumColumns(),
                                       ant.GetNumHorizontalPorts(),
                                       ant.GetNumVerticalPorts(),
                                       ant.IsDualPol()};
    };
    const auto& bs = ws.antCfgs[0];
    const auto& ue = ws.antCfgs[1];
    for (const auto& ctx : ws.runtimeLinks)
    {
        SlsChanCuda::PowerLink l;
        if (!AerialIndex(ctx.sNodeId, ctx.uNodeId, l.cell, l.ut))
        {
            continue;
        }
        l.nTaps = aerial->Ntaps(l.cell, l.ut);
        if (l.nTaps == 0)
        {
            continue;
        }
        l.uRows = ue.antSize[2];
        l.uCols = ue.antSize[3];
        l.uPols = ue.antSize[4];
        l.sRows = bs.antSize[2];
        l.sCols = bs.antSize[3];
        l.sPols = bs.antSize[4];
        l.uPorts = ctx.uAnt->GetNumPorts();
        l.sPorts = ctx.sAnt->GetNumPorts();
        l.uPe = ctx.uAnt->GetNumElemsPerPort();
        l.sPe = ctx.sAnt->GetNumElemsPerPort();

        Layout layout;
        const auto uLayout = layoutOf(*ctx.uAnt);
        const auto sLayout = layoutOf(*ctx.sAnt);
        std::copy(sLayout.begin(),
                  sLayout.end(),
                  std::copy(uLayout.begin(), uLayout.end(), layout.begin()));
        const auto [mapIt, isNew] = mapOffByLayout.try_emplace(layout, uint32_t(maps.size()));
        if (isNew)
        {
            for (const auto& [ant, ports, pe] : {std::make_tuple(ctx.uAnt, l.uPorts, l.uPe),
                                                 std::make_tuple(ctx.sAnt, l.sPorts, l.sPe)})
            {
                for (uint32_t p = 0; p < ports; ++p)
                {
                    for (uint32_t e = 0; e < pe; ++e)
                    {
                        maps.push_back(ant->ArrayIndexFromPortIndex(p, e));
                    }
                }
            }
        }
        l.mapOff = mapIt->second;

        // The weights of a port are at the offsets of its elements from its first one
        l.wOff = uint32_t(weights.size());
        const auto& uW =
            ctx.uBeamVec.GetSize() ? ctx.uBeamVec : ctx.uAnt->GetBeamformingVectorRef();
        const auto& sW =
            ctx.sBeamVec.GetSize() ? ctx.sBeamVec : ctx.sAnt->GetBeamformingVectorRef();
        const uint32_t* uMap = maps.data() + l.mapOff;
        const uint32_t* sMap = uMap + size_t(l.uPorts) * l.uPe;
        for (uint32_t e = 0; e < l.uPe; ++e)
        {
            weights.emplace_back(uW[uMap[e] - uMap[0]]);
        }
        for (uint32_t e = 0; e < l.sPe; ++e)
        {
            weights.emplace_back(sW[sMap[e] - sMap[0]]);
        }

        // Only the delay differences between the taps change the power
        l.delayOff = uint32_t(delayFlat.size() / 2);
        const std::vector<SlsChanAerial::TapPath> paths = aerial->TapPaths(l.cell, l.ut);
        const uint16_t* tapIdx = aerial->TapIdx(l.cell, l.ut);
        for (uint32_t t = 0; t < l.nTaps; ++t)
        {
            const double d = paths.empty() ? (tapIdx[t] - tapIdx[0]) / aerial->SampleRateHz()
                                           : paths[t].delaySec - paths[0].delaySec;
            const double cycles = m_batchRbFreqsD[0] * d;
            delayFlat.push_back(static_cast<float>(cycles - std::floor(cycles)));
            delayFlat.push_back(static_cast<float>(d));
        }
        power.push_back(l);
        inputIdx.push_back(ctx.inputIdx);
    }

    std::vector<float> perLink;
    if (cuda)
    {
        perLink = cuda->LinkPowerPerRb(power, maps, weights, delayFlat, rbfRel);
        NS_ABORT_MSG_IF(perLink.empty(), "the CUDA data plane did not evaluate the batch");
    }
    else
    {
        perLink = AerialLinkPowerOnHost(*aerial, power, maps, weights, delayFlat, rbfRel);
    }
    std::vector<float> result(nLinks * numRb, 0.0F);
    for (size_t k = 0; k < power.size(); ++k)
    {
        std::copy_n(perLink.begin() + k * numRb, numRb, result.begin() + inputIdx[k] * numRb);
    }
    if (s_ucTime)
    {
        const auto tEnd = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "[MEZ_UC_TIME] aerial batch: configure %.1f ms run %.1f ms evaluate %.1f ms "
                     "(%zu links)\n",
                     std::chrono::duration<double, std::milli>(tEval0 - tGen0).count() - runMs,
                     runMs,
                     std::chrono::duration<double, std::milli>(tEnd - tEval0).count(),
                     power.size());
    }
    return result;
}
#endif // NS3_CU3GPPCHAN

void
ThreeGppChannelModelWgpuMezzanine::SetBypassGpuBatch(bool bypass)
{
    m_bypassGpuBatch = bypass;
    m_bypassBatchGen = bypass;
}

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::RunUncachedGpuBatch(const std::vector<LinkDescriptor>& links,
                                                       Ptr<const SpectrumValue> txPsd,
                                                       uint32_t& numRbOut,
                                                       bool txPort0Only)
{
    numRbOut = 0;
    if (links.empty())
    {
        return {};
    }

    SlsChanWgpu* gpu = m_wgpuChannel.get();
    if (gpu == nullptr)
    {
        // GPU back-end unavailable (e.g. NS3_ENABLE_3GPP_GPU=OFF or adapter
        // init failed) -- caller falls back to the CPU path.
        return {};
    }

    // Capture the RB centre frequencies from the representative PSD.
    CaptureRbFreqs(txPsd);
    if (m_batchRbFreqs.empty())
    {
        return {};
    }
    const uint32_t numRb = static_cast<uint32_t>(m_batchRbFreqs.size());

#ifdef NS3_CU3GPPCHAN
    // The generator holds the element channel of the whole batch on the device, so a
    // batch over the budget runs in parts, cut where the terminal changes: the links of
    // one terminal belong to one draw.
    if (m_useAerialBackend)
    {
        const uint64_t linkBytes = links[0].sAnt->GetNumElems() * links[0].uAnt->GetNumElems() *
                                   uint64_t(kAerialMaxTaps) * sizeof(std::complex<float>);
        const size_t maxLinks = std::max<uint64_t>(1, kAerialBatchBytes / linkBytes);
        if (links.size() > maxLinks)
        {
            std::vector<float> result;
            size_t first = 0;
            while (first < links.size())
            {
                size_t end = std::min(first + maxLinks, links.size());
                while (end < links.size() && end > first && links[end].uMob == links[end - 1].uMob)
                {
                    --end;
                }
                if (end == first)
                {
                    end = first + 1;
                    while (end < links.size() && links[end].uMob == links[first].uMob)
                    {
                        ++end;
                    }
                }
                if (first == 0 && end == links.size())
                {
                    break; // one terminal: nothing to cut
                }
                const std::vector<LinkDescriptor> part(links.begin() + first, links.begin() + end);
                const std::vector<float> power =
                    RunUncachedGpuBatch(part, txPsd, numRbOut, txPort0Only);
                if (power.empty())
                {
                    numRbOut = 0;
                    return {};
                }
                result.insert(result.end(), power.begin(), power.end());
                first = end;
            }
            if (!result.empty())
            {
                return result;
            }
        }
    }
#endif

    // Fresh caches: every call supplies unique antenna/node pairs, so without
    // this the base maps would grow without bound and stale entries could
    // shadow this batch's results.
    ClearChannelCaches();
    // The batch overwrites the grid buffers: they no longer hold a refresh's
    // realization for the ray kernel or for MaterializeHostMatrices.
    m_rayGridGen = Seconds(-1);

    // Evaluate "now" with no Doppler lookahead -- force single-slot batches
    // for the duration of the call and restore the user setting afterwards.
    const uint32_t savedBatchM = m_batchM;
    m_batchM = 1;

    RefreshWorkspace ws;
    ws.gpu = gpu;

    if (!BuildWorkspaceFromDescriptors(ws, links))
    {
        m_batchM = savedBatchM;
        return {};
    }

    // The result rows are addressed by the caller's input index. The runtime
    // links are ordered by (BS node id, UE node id), NOT input order, so each
    // bucket link index is mapped back through RuntimeLinkCtx::inputIdx (a
    // plain identity here silently shuffled the attach sweep's per-gNB rows).
    NS_ABORT_MSG_IF(ws.runtimeLinks.size() != links.size(),
                    "RunUncachedGpuBatch expects a 1:1 descriptor->runtimeLink mapping");

#ifdef NS3_CU3GPPCHAN
    if (m_useAerialBackend)
    {
        NS_ABORT_MSG_IF(m_forceBeamVariants != 0 || txPort0Only,
                        "MEZ_BACKEND=aerial supports the plain uncached batch only");
        std::vector<float> result = RunAerialUncachedBatch(ws, links.size(), numRb);
        m_batchM = savedBatchM;
        ClearChannelCaches();
        numRbOut = numRb;
        return result;
    }
#endif

    // Full GPU pipeline -- never the static fast paths (always a fresh draw).
    // Lite mode: the result comes from m_specPowFlat / m_specHFlat, so skip the
    // per-link ns-3 ChannelMatrix / longTerm CPU copies and the matrix GPU
    // readback. Under MEZ_DIAG_H, force the NON-lite path so PopulateChannelMaps
    // fills m_channelMatrixMap / m_channelParamsMap / m_gpuLongTermMap and the
    // RunDiagnosticAudits (hAB/ltAB/cohAB) below can audit this batch's links.
    // The spec-batch result is unaffected (it reads m_specPowFlat / m_specHFlat
    // either way).
    static const bool diagForceFull = []() {
        const char* e = std::getenv("MEZ_DIAG_H");
        return e && e[0] == '1';
    }();
    ws.skipLspCluster = false;
    ws.liteUncached = !diagForceFull;
    RunLspPipeline(ws);
    RunClusterPipeline(ws);
    ReadbackClusterParams(ws);

    const uint64_t maxBuf = gpu->getMaxStorageBufferBindingSize();
    ws.effectiveBufCap = maxBuf == 0 ? (1ull << 31) : maxBuf;
    ws.sbNumRb = numRb;
    ws.rbFreqsHash = HashFloatVector(m_batchRbFreqs);

    // Multi-beam sweep: (link, beam)-major rows; plain calls keep 1 beam.
    const uint32_t nBeamsRes = m_forceBeamVariants ? (m_forceBeamVariants + 1) : 1;
    std::vector<float> result(static_cast<size_t>(links.size()) * nBeamsRes * numRb, 0.0f);

    // Per-bucket matrix/longTerm/spectrum pipeline (mirrors UpdateChannel's
    // bucket loop), reading back the slot-0 forward power per link.
    m_specHBucketBase = 0;
    m_powBucketBase = 0;
    for (const auto& [antKey, bucketLinkIdxs] : ws.bucketMap)
    {
        BucketWorkspace bw;
        bw.bSSize = antKey.first;
        bw.bUSize = antKey.second;
        bw.nBucketLinks = static_cast<uint32_t>(bucketLinkIdxs.size());
        bw.bucketLinkIdxs = &bucketLinkIdxs;

        PrepareBucket(ws, bw);
        GenerateMatricesAndLongTerm(ws, bw);
        PopulateChannelMaps(ws, bw);

        // RunSpectrumBatch advances m_powBucketBase / m_specHBucketBase, so
        // capture this bucket's bases first. Layouts (m_batchM==1, slot 0):
        //   scalar power : m_specPowFlat[powBase + bi*numRb + rb]
        //   per-port H   : m_specHFlat[hBase + bi*numRb*rxtx + rb*rxtx + tx*nRx + rx]
        const size_t powBase = m_powBucketBase;
        const size_t hBase = m_specHBucketBase;
        RunSpectrumBatch(ws, bw);

        if (txPort0Only)
        {
            // sum_rx |H[rx, txPort0, rb]|^2 -- all UE (rx) ports, gNB (tx) port 0
            // only. Within each (link, rb) the rxtx block is indexed tx*nRx+rx,
            // so tx=0 occupies the first nRx entries (rx = 0..nRx-1).
            const uint32_t nRx = bw.ltUPorts;
            const size_t rxtx = static_cast<size_t>(nRx) * bw.ltSPorts;
            const size_t perLinkH = static_cast<size_t>(numRb) * rxtx;
            // Beam sections are laid out one full bucket region apart
            // (m_batchM==1 here, so a region is nBucketLinks*perLinkH).
            const size_t beamRegion = static_cast<size_t>(bw.nBucketLinks) * perLinkH;
            for (uint32_t bk = 0; bk < nBeamsRes; ++bk)
            {
                for (uint32_t bi = 0; rxtx != 0 && bi < bw.nBucketLinks; ++bi)
                {
                    const size_t inputIdx = ws.runtimeLinks[bucketLinkIdxs[bi]].inputIdx;
                    const size_t srcBase = hBase + static_cast<size_t>(bk) * beamRegion +
                                           static_cast<size_t>(bi) * perLinkH;
                    const size_t dstBase = (inputIdx * nBeamsRes + bk) * numRb;
                    if (srcBase + perLinkH > m_specHFlat.size())
                    {
                        continue;
                    }
                    for (uint32_t rb = 0; rb < numRb; ++rb)
                    {
                        const size_t rbBase = srcBase + static_cast<size_t>(rb) * rxtx;
                        float acc = 0.0f;
                        for (uint32_t rx = 0; rx < nRx; ++rx)
                        {
                            acc += std::norm(m_specHFlat[rbBase + rx]); // tx=0 -> offset rx
                        }
                        result[dstBase + rb] = acc;
                    }
                }
            }
        }
        else
        {
            for (uint32_t bi = 0; bi < bw.nBucketLinks; ++bi)
            {
                const size_t inputIdx = ws.runtimeLinks[bucketLinkIdxs[bi]].inputIdx;
                const size_t srcBase = powBase + static_cast<size_t>(bi) * numRb;
                const size_t dstBase = inputIdx * numRb;
                if (srcBase + numRb <= m_specPowFlat.size())
                {
                    std::copy_n(m_specPowFlat.data() + srcBase, numRb, result.data() + dstBase);
                }
            }
        }
    }

    // MEZ_DIAG_H: run the same-realization hAB/ltAB/cohAB audits on the
    // attachment's RECONFIGURED antennas. The live UpdateChannel audit only
    // covers the unmodified live arrays; the attachment reconfigures the gNB
    // (ExtractGnbParameters) to a different port/element geometry, so audit it
    // here to localize any port-offset / element-ordering divergence.
    static const bool diagAudit = []() {
        const char* e = std::getenv("MEZ_DIAG_H");
        return e && e[0] == '1';
    }();
    if (diagAudit)
    {
        RunDiagnosticAudits(ws);
    }

    m_batchM = savedBatchM;

    // This batch may have sized the GPU scratch buffers for MANY links with TINY
    // (reduced-antenna, 1-port) matrices. A following dispatch with FEWER but
    // LARGER matrices -- notably live traffic right after the maxRSRP attachment
    // sweep, or the next attachment chunk -- must not inherit those link-count
    // capacity trackers, or it would bind a too-small buffer. Reset them so the
    // next dispatch reallocates to its own dimensions.
    if (ws.gpu)
    {
        ws.gpu->resetBatchScratchCapacities();
    }

    // Drop this batch's channel/cache entries so they do NOT leak into the next
    // (live-traffic) computation. The params map is keyed by NODE pair, which the
    // attachment shares with traffic; leaving the attachment's reduced-antenna /
    // wrapped-geometry entries behind makes the first post-attachment channel
    // query reuse them and return zero power -- which, under the Kronecker
    // quasi-omni beamformer, leaves an empty gNB beam (an assert in
    // BeamformingHelperBase). ClearChannelCaches at the START of this method only
    // guards the batch's own inputs; clear again here to protect what follows.
    ClearChannelCaches();

    numRbOut = numRb;
    return result;
}

void
ThreeGppChannelModelWgpuMezzanine::SetRandomFieldExtent(double minX,
                                                        double maxX,
                                                        double minY,
                                                        double maxY)
{
    NS_LOG_FUNCTION(this << minX << maxX << minY << maxY);
    m_fieldExtent = std::array<double, 4>{minX, maxX, minY, maxY};
}

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::ComputeUncachedBatchPerRb(
    const std::vector<UncachedBatchLink>& links,
    Ptr<const SpectrumValue> txPsd,
    uint32_t& numRbOut)
{
    numRbOut = 0;
    if (links.empty())
    {
        return {};
    }
    NS_ABORT_MSG_IF(m_channelConditionModel == nullptr,
                    "ComputeUncachedBatchPerRb requires a ChannelConditionModel to be set");

    std::vector<LinkDescriptor> descriptors;
    descriptors.reserve(links.size());
    for (const auto& lnk : links)
    {
        if (!lnk.sMob || !lnk.uMob || !lnk.sAnt || !lnk.uAnt)
        {
            // A null link would break the identity result mapping; bail out
            // so the caller falls back to the CPU path for the whole batch.
            return {};
        }
        LinkDescriptor d;
        d.sMob = lnk.sMob;
        d.uMob = lnk.uMob;
        d.sAnt = lnk.sAnt;
        d.uAnt = lnk.uAnt;
        d.condition = m_channelConditionModel->GetChannelCondition(lnk.sMob, lnk.uMob);
        d.uVelocity = lnk.uMob->GetVelocity();
        d.sBeamOverride = lnk.sBeamOverride;
        d.sKeyOverride = lnk.sKeyOverride;
        descriptors.push_back(std::move(d));
    }
    return RunUncachedGpuBatch(descriptors, txPsd, numRbOut);
}

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::ComputeBeamSweepTxPort0PerRb(
    const std::vector<UncachedBatchLink>& links,
    Ptr<const SpectrumValue> txPsd,
    uint32_t& numRbOut)
{
    numRbOut = 0;
    if (links.empty())
    {
        return {};
    }
    NS_ABORT_MSG_IF(m_channelConditionModel == nullptr,
                    "ComputeBeamSweepTxPort0PerRb requires a ChannelConditionModel to be set");

    std::vector<LinkDescriptor> descriptors;
    descriptors.reserve(links.size());
    for (const auto& lnk : links)
    {
        if (!lnk.sMob || !lnk.uMob || !lnk.sAnt || !lnk.uAnt)
        {
            return {};
        }
        LinkDescriptor d;
        d.sMob = lnk.sMob;
        d.uMob = lnk.uMob;
        d.sAnt = lnk.sAnt;
        d.uAnt = lnk.uAnt;
        d.condition = m_channelConditionModel->GetChannelCondition(lnk.sMob, lnk.uMob);
        d.uVelocity = lnk.uMob->GetVelocity();
        d.sBeamOverride = lnk.sBeamOverride;
        d.sKeyOverride = lnk.sKeyOverride;
        descriptors.push_back(std::move(d));
    }
    return RunUncachedGpuBatch(descriptors, txPsd, numRbOut, /*txPort0Only=*/true);
}

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::ComputeBeamPairSweep(
    const std::vector<MatrixBasedChannelModel::Complex3DVector>& chans,
    const std::vector<std::vector<double>>& delays,
    const std::vector<PhasedArrayModel::ComplexVector>& txW,
    const std::vector<PhasedArrayModel::ComplexVector>& rxW,
    Ptr<const SpectrumValue> txPsd,
    uint32_t uPorts,
    const std::vector<PhasedArrayModel::ComplexVector>& doppler,
    const std::vector<uint32_t>* sPortOf,
    const std::vector<uint32_t>* uPortOf) const
{
    SlsChanDataPlane* gpu = DataPlane();
    const bool ports = sPortOf && uPortOf;
    if (ports)
    {
        uPorts = 1;
    }
    if (!gpu || chans.empty() || txW.empty() || rxW.empty() || !txPsd ||
        chans.size() != delays.size())
    {
        return {};
    }
    const uint32_t uE = chans[0].GetNumRows();
    const uint32_t sE = chans[0].GetNumCols();
    if (uE == 0 || uE > 32 || sE == 0)
    {
        return {};
    }
    // Kernel contract (see pair_sweep_kernel banner): u_ports must divide
    // u_elems, else the kernel silently drops trailing rx elements. Decline
    // rather than compute a wrong power.
    if (uPorts == 0 || (uE % uPorts) != 0)
    {
        return {};
    }
    const uint32_t numRb = txPsd->GetValuesN();
    auto sbit = txPsd->ConstBandsBegin();
    const double f0 = sbit->fc;
    std::vector<float> rbfRel(numRb);
    for (uint32_t rb = 0; rb < numRb; ++rb, ++sbit)
    {
        rbfRel[rb] = static_cast<float>(sbit->fc - f0);
    }
    std::vector<std::array<uint32_t, 4>> meta(chans.size());
    std::vector<std::complex<float>> hFlat;
    std::vector<float> delayFlat;
    std::vector<std::complex<float>>
        dopFlat; // per-cluster Doppler phasor, parallel to delayFlat clusters
    for (size_t p = 0; p < chans.size(); ++p)
    {
        const auto& c3 = chans[p];
        const uint32_t nClus =
            std::min<uint32_t>(c3.GetNumPages(), std::min<size_t>(delays[p].size(), 24));
        if (c3.GetNumRows() != uE || c3.GetNumCols() != sE || nClus == 0)
        {
            return {}; // non-uniform dims: caller falls back
        }
        meta[p] = {uint32_t(hFlat.size()), uint32_t(delayFlat.size() / 2), nClus, 0};
        const size_t base = hFlat.size();
        hFlat.resize(base + size_t(nClus) * uE * sE);
        for (uint32_t c = 0; c < nClus; ++c)
        {
            const auto* page = c3.GetPagePtr(c);
            for (uint32_t i = 0; i < uE * sE; ++i)
            {
                hFlat[base + size_t(c) * uE * sE + i] =
                    std::complex<float>(float(page[i].real()), float(page[i].imag()));
            }
        }
        const bool haveDop = (p < doppler.size());
        for (uint32_t c = 0; c < nClus; ++c)
        {
            const double d = delays[p][c];
            const double t = (f0 - m_frequency) * d;
            delayFlat.push_back(float(t - std::floor(t)));
            delayFlat.push_back(float(d));
            const std::complex<double> dp = (haveDop && c < doppler[p].GetSize())
                                                ? doppler[p][c]
                                                : std::complex<double>(1.0, 0.0);
            dopFlat.emplace_back(float(dp.real()), float(dp.imag()));
        }
    }
    std::vector<std::complex<float>> txwFlat;
    txwFlat.reserve(txW.size() * sE);
    for (const auto& w : txW)
    {
        if (w.GetSize() != sE)
        {
            return {};
        }
        for (uint32_t e = 0; e < sE; ++e)
        {
            txwFlat.emplace_back(float(w[e].real()), float(w[e].imag()));
        }
    }
    std::vector<std::complex<float>> rxwFlat;
    rxwFlat.reserve(rxW.size() * uE);
    for (const auto& w : rxW)
    {
        if (w.GetSize() != uE)
        {
            return {};
        }
        for (uint32_t e = 0; e < uE; ++e)
        {
            rxwFlat.emplace_back(float(w[e].real()), float(w[e].imag()));
        }
    }
    if (ports)
    {
        return gpu->pairSweepPorts(uint32_t(chans.size()),
                                   uint32_t(txW.size()),
                                   uint32_t(rxW.size()),
                                   numRb,
                                   sE,
                                   uE,
                                   *sPortOf,
                                   *uPortOf,
                                   meta,
                                   &hFlat,
                                   delayFlat,
                                   rbfRel,
                                   txwFlat,
                                   rxwFlat,
                                   dopFlat);
    }
    return gpu->pairSweep(uint32_t(chans.size()),
                          uint32_t(txW.size()),
                          uint32_t(rxW.size()),
                          numRb,
                          sE,
                          uE,
                          uPorts,
                          meta,
                          hFlat,
                          delayFlat,
                          rbfRel,
                          txwFlat,
                          rxwFlat,
                          dopFlat);
}

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::ComputeBeamSweepMultiTxPort0PerRb(
    const std::vector<UncachedBatchLink>& links,
    const std::vector<std::vector<PhasedArrayModel::ComplexVector>>& sBeamVariants,
    Ptr<const SpectrumValue> txPsd,
    uint32_t& numRbOut,
    uint32_t& nBeamsOut,
    bool txPort0Only)
{
    numRbOut = 0;
    nBeamsOut = 0;
    if (links.empty() || sBeamVariants.size() != links.size())
    {
        return {};
    }
    const uint32_t nVar = static_cast<uint32_t>(sBeamVariants.front().size());
    if (nVar == 0 || nVar + 1 > 32) // SB_MAX_BEAMS bound in three-gpp-channel-model-wgpu.wgsl
    {
        return {};
    }
    NS_ABORT_MSG_IF(m_channelConditionModel == nullptr,
                    "ComputeBeamSweepMultiTxPort0PerRb requires a ChannelConditionModel");

    std::vector<LinkDescriptor> descriptors;
    descriptors.reserve(links.size());
    m_uncachedBeamVariants.clear();
    for (size_t li = 0; li < links.size(); ++li)
    {
        const auto& lnk = links[li];
        if (!lnk.sMob || !lnk.uMob || !lnk.sAnt || !lnk.uAnt || sBeamVariants[li].size() != nVar)
        {
            m_uncachedBeamVariants.clear();
            return {};
        }
        LinkDescriptor d;
        d.sMob = lnk.sMob;
        d.uMob = lnk.uMob;
        d.sAnt = lnk.sAnt;
        d.uAnt = lnk.uAnt;
        d.condition = m_channelConditionModel->GetChannelCondition(lnk.sMob, lnk.uMob);
        d.uVelocity = lnk.uMob->GetVelocity();
        d.sBeamOverride = lnk.sBeamOverride;
        d.sKeyOverride = lnk.sKeyOverride;
        descriptors.push_back(std::move(d));

        const uint64_t key = MatrixBasedChannelModel::GetKey(lnk.sAnt->GetId(), lnk.uAnt->GetId());
        const PhasedArrayModel::ComplexVector uW = lnk.uAnt->GetBeamformingVector();
        const uint64_t uWHash = CanonicalBeamHash(uW);
        auto& perLink = m_uncachedBeamVariants[key];
        perLink.reserve(nVar);
        for (const auto& sW : sBeamVariants[li])
        {
            WantedBeam wb;
            wb.linkKey = key;
            wb.sW = sW;
            wb.uW = uW;
            wb.sWHash = CanonicalBeamHash(sW);
            wb.uWHash = uWHash;
            perLink.push_back(std::move(wb));
        }
    }

    // Force the LT + spectrum variant pipeline for this call only, and make
    // sure the pass cap admits every variant.
    const uint32_t savedPasses = m_ltMaxPasses;
    m_ltMaxPasses = std::min<uint32_t>(std::max<uint32_t>(m_ltMaxPasses, nVar), 32u);
    m_forceBeamVariants = nVar;
    std::vector<float> r = RunUncachedGpuBatch(descriptors, txPsd, numRbOut, txPort0Only);
    m_forceBeamVariants = 0;
    m_ltMaxPasses = savedPasses;
    m_uncachedBeamVariants.clear();
    if (!r.empty())
    {
        nBeamsOut = nVar + 1;
    }
    return r;
}

std::vector<double>
ThreeGppChannelModelWgpuMezzanine::ComputeUncachedBatch(const std::vector<UncachedBatchLink>& links,
                                                        Ptr<const SpectrumValue> txPsd)
{
    uint32_t numRb = 0;
    const std::vector<float> perRb = ComputeUncachedBatchPerRb(links, txPsd, numRb);
    if (perRb.empty() || numRb == 0)
    {
        return {};
    }
    const size_t nLinks = links.size();
    std::vector<double> result(nLinks, 0.0);
    for (size_t li = 0; li < nLinks; ++li)
    {
        const float* rp = perRb.data() + li * numRb;
        double s = 0.0;
        for (uint32_t rb = 0; rb < numRb; ++rb)
        {
            s += static_cast<double>(rp[rb]);
        }
        result[li] = s;
    }
    return result;
}

void
ThreeGppChannelModelWgpuMezzanine::ClearChannelCaches()
{
    // Base-class channel caches.
    m_channelMatrixMap.clear();
    m_channelParamsMap.clear();
    m_linkEndpoints.clear();
    m_gpuLspCache.clear();
    // Mezzanine GPU-side caches.
    m_gpuChanSpctMap.clear();
    m_gpuLongTermMap.clear();
    m_antennaIdToObjectMap.clear();
    m_prevLspReadIdx.clear();
    m_matValuesFilled.clear();
}

void
ThreeGppChannelModelWgpuMezzanine::CaptureRbFreqs(Ptr<const SpectrumValue> psd)
{
    if (!psd || !m_batchRbFreqs.empty())
    {
        return;
    }
    const size_t numRb =
        static_cast<size_t>(std::distance(psd->ConstBandsBegin(), psd->ConstBandsEnd()));
    std::vector<float> freqs;
    std::vector<double> freqsD;
    freqs.reserve(numRb);
    for (auto it = psd->ConstBandsBegin(); it != psd->ConstBandsEnd(); ++it)
    {
        freqs.push_back(static_cast<float>(it->fc - m_frequency));
        freqsD.push_back(it->fc - m_frequency);
    }
    if (freqs.size() == numRb)
    {
        m_batchRbFreqs = std::move(freqs);
        m_batchRbFreqsD = std::move(freqsD);
        m_batchRbFreqsHash = HashFloatVector(m_batchRbFreqs);
    }
}

uint64_t
ThreeGppChannelModelWgpuMezzanine::GetMaxStorageBindingSize() const
{
    return m_wgpuChannel ? m_wgpuChannel->getMaxStorageBufferBindingSize() : 0;
}

bool
ThreeGppChannelModelWgpuMezzanine::RbLayoutMatches(Ptr<const SpectrumValue> psd) const
{
    const size_t numRb =
        static_cast<size_t>(std::distance(psd->ConstBandsBegin(), psd->ConstBandsEnd()));
    if (numRb != m_batchRbFreqsD.size())
    {
        return false;
    }
    size_t i = 0;
    for (auto it = psd->ConstBandsBegin(); it != psd->ConstBandsEnd(); ++it, ++i)
    {
        if (it->fc - m_frequency != m_batchRbFreqsD[i])
        {
            return false;
        }
    }
    return true;
}

void
ThreeGppChannelModelWgpuMezzanine::EnsureBatchFresh()
{
    NS_LOG_FUNCTION(this);
    // Dedup ourselves: EnsureBatchFresh is called once per per-link
    // CalcRxPowerSpectralDensity invocation, but we only want to do the
    // GPU batch work once per simulator-time tick. Without this, the
    // 2nd per-link call within the same tick would re-enter
    // UpdateChannel with m_channelMatrixMap containing just the 1
    // entry the previous link's GetChannel had populated -- the GPU
    // pipeline would then run with nSite=1/nUt=1, producing garbage
    // LSPs and cp.nCluster=0 downstream.
    const Time now = Simulator::Now();
    if (m_lastMezBatchTime.has_value() && *m_lastMezBatchTime == now)
    {
        return;
    }
    m_lastMezBatchTime = now;

    if (std::getenv("MEZ_TRACE_UC"))
    {
        static uint64_t s_ebfN = 0;
        if ((++s_ebfN % 40) == 1)
        {
            std::fprintf(stderr,
                         "[MEZ_TRACE_EBF] t=%.4f matrixMap=%zu paramsMap=%zu prSched=%d "
                         "updPer=%.4f lastUC=%.4f\n",
                         now.GetSeconds(),
                         m_channelMatrixMap.size(),
                         m_channelParamsMap.size(),
                         int(m_periodicRefreshScheduled),
                         m_updatePeriod.GetSeconds(),
                         m_lastUCSimTime.GetSeconds());
        }
    }

    // 1. LSP draw (base class GPU kernel; fills m_gpuLspCache).
    ThreeGppChannelModel::EnsureBatchFresh();
    // Bypass GPU batch dispatch during initial-attachment / REM-map phases.
    // Base-class LSP draw above still runs so GetChannel stays functional.
    // MEZ_GPU_REGEN=1 decouples GENERATION from the spec-cache bypass: with
    // it, MEZ_BYPASS_SPEC_CACHE keeps disabling only the spec-result cache
    // (the frozen-Doppler accuracy trap) while per-UpdatePeriod realization
    // regeneration runs on the GPU batch pipeline instead of lazy CPU.
    static const bool s_gpuRegen = []() {
        const char* e = std::getenv("MEZ_GPU_REGEN");
        return e && e[0] == '1';
    }();
    if (m_bypassBatchGen || (m_bypassGpuBatch && !s_gpuRegen))
    {
        return;
    }
    // 2. Small-scale (calClusterRay + generateCIR) on GPU, then write
    //    cluster delays / ray angles / XPR / cluster powers into
    //    m_channelParamsMap so the per-link GetNewChannel skips the
    //    CPU small-scale draw.
    //
    //    UpdateChannel needs m_channelMatrixMap to have at least one
    //    entry per link to know what to refresh. That map gets
    //    populated by GetChannel only AFTER its first call. So the
    //    very first EnsureBatchFresh at the very first tick has
    //    nothing to act on -- tick 1 falls through to CPU. From
    //    tick 2 onward the GPU path takes over.
    if (!m_channelMatrixMap.empty())
    {
        // UpdateChannel rate gate -- memory safety.
        //
        // EnsureBatchFresh can be called thousands of times per simtime-second
        // (once per unique NS-3 slot event in NR). Without a gate, each call
        // allocates D3D12/WARP staging buffers that accumulate to ~50 GB/s.
        //
        // The gate: fire UpdateChannel at most once per effectivePeriod of
        // simulated time. When m_updatePeriod=0 (calibration default: "always
        // fresh") we fall back to 100 ms -- matching the typical 3GPP coherence
        // time used by PeriodicRefresh. When m_updatePeriod>0 we respect it
        // directly.
        //
        // Note: PeriodicRefresh (Phase D) is the PRIMARY driver of updates once
        // it arms itself. This path is a secondary guard that handles the window
        // between simulation start and PeriodicRefresh arming, and any scenario
        // where PeriodicRefresh is disabled (m_refreshPeriod=0).
        //
        // m_lastUCSimTime sentinel -1 s means "never fired"; first call always
        // passes regardless of effectivePeriod.
        // Once PeriodicRefresh is armed it owns all UpdateChannel calls.
        // EnsureBatchFresh only fires UpdateChannel during the startup window
        // before the periodic loop is running (m_periodicRefreshScheduled=false)
        // and when the periodic loop is disabled (m_refreshPeriod=0).
        //
        // The rate gate prevents memory explosion in the startup window: without
        // it, EnsureBatchFresh fires on every unique NS-3 tick (~6000/s), each
        // call creating D3D12/WARP staging buffers that accumulate ~50 GB/s.
        //
        // m_updatePeriod=0 is a STATIC channel in the CPU ThreeGppChannelModel
        // (generated once, never updated). Match that: the sentinel lets the
        // first call generate, and a zero period never re-fires. (This used to
        // fall back to a 100 ms regen, which kept redrawing the GPU channel
        // between CQI measurement and TB decode on a frozen CPU-equivalent
        // scenario -> ~50% BLER from stale CQI. Explicit periods are unchanged.)
        const bool timeToUpdate =
            (m_lastUCSimTime < Seconds(0.0)) ||
            (!m_updatePeriod.IsZero() && ((now - m_lastUCSimTime) >= m_updatePeriod));
        // Opt H compatibility: m_ucPeriod still gates within the time window.
        const bool periodicOk = (m_ucPeriod <= 1) || ((m_ucTickCount % m_ucPeriod) == 0);
        if (timeToUpdate && periodicOk && !m_periodicRefreshScheduled)
        {
            UpdateChannel();
            m_lastUCSimTime = now;
        }
        ++m_ucTickCount;
    }
    // Phase D: kick off the periodic refresh loop the first time
    // EnsureBatchFresh fires. At sim start the channel maps are empty
    // so we have nothing to refresh; once the first PRX call populates
    // them, mez owns the channel-update cadence from then on.
    if (!m_periodicRefreshScheduled && !RefreshPeriod().IsZero() && !m_channelMatrixMap.empty())
    {
        m_periodicRefreshScheduled = true;
        // Arm the loop on the GENERATION clock, not on this call's: the maps
        // fill a few slots after the first UpdateChannel, and a loop armed here
        // fired at 0.105, 0.205, ... while every link generated at 0 fell due at
        // 0.100. In each such window every evaluated link took the per-link CPU
        // update + CPU rebuild before the GPU refresh redid it (the CPU
        // GetNewChannel+sincos block at ~28% of the startup profile).
        Time first = RefreshPeriod();
        if (m_lastUCSimTime >= Seconds(0.0))
        {
            const Time due = m_lastUCSimTime + RefreshPeriod();
            first = (due > now) ? (due - now) : Time(0);
        }
        Simulator::Schedule(first, &ThreeGppChannelModelWgpuMezzanine::PeriodicRefresh, this);
    }
}

Ptr<const MatrixBasedChannelModel::ChannelMatrix>
ThreeGppChannelModelWgpuMezzanine::GetChannel(Ptr<const MobilityModel> aMob,
                                              Ptr<const MobilityModel> bMob,
                                              Ptr<const PhasedArrayModel> aAntenna,
                                              Ptr<const PhasedArrayModel> bAntenna)
{
    NS_LOG_FUNCTION(this);
    // Short-circuit when the mezzanine has already populated a matching
    // (params, matrix) pair for this link in the current tick. This
    // bypasses the base class's GenerateChannelParameters call --
    // critical with UpdatePeriod=0 (NR calibration default), where
    // the base would otherwise regenerate channel params on every
    // eval and break the cached matrix's cluster-count alignment.
    const uint64_t paramsKey = MatrixBasedChannelModel::GetKey(aMob->GetObject<Node>()->GetId(),
                                                               bMob->GetObject<Node>()->GetId());
    const uint64_t matrixKey =
        MatrixBasedChannelModel::GetKey(aAntenna->GetId(), bAntenna->GetId());
    m_linkEndpoints[paramsKey] = {aMob, bMob, aAntenna, bAntenna};

    auto matIt = m_channelMatrixMap.find(matrixKey);
    auto parIt = m_channelParamsMap.find(paramsKey);
    static thread_local uint64_t miss_no_mat_entry = 0;
    static thread_local uint64_t miss_no_par_entry = 0;
    static thread_local uint64_t miss_unaligned = 0;
    static thread_local uint64_t miss_time = 0;
    static thread_local uint64_t miss_antenna = 0;
    static thread_local uint64_t hit_total = 0;
    if (matIt != m_channelMatrixMap.end() && parIt != m_channelParamsMap.end())
    {
        const Ptr<const ChannelMatrix> cachedMatrix = matIt->second;
        const Ptr<const ChannelParams> cachedParams = parIt->second;
        const size_t pages = cachedMatrix->m_channel.GetNumPages();
        const size_t alphaSize = cachedParams->m_alpha.size();
        const size_t dSize = cachedParams->m_D.size();
        const auto& cas = cachedParams->m_cachedAngleSincos;
        const bool casOk = cas.size() > MatrixBasedChannelModel::ZOD_INDEX &&
                           cas[MatrixBasedChannelModel::ZOA_INDEX].size() == pages &&
                           cas[MatrixBasedChannelModel::ZOD_INDEX].size() == pages &&
                           cas[MatrixBasedChannelModel::AOA_INDEX].size() == pages &&
                           cas[MatrixBasedChannelModel::AOD_INDEX].size() == pages;
        const bool aligned = pages > 0 && pages == alphaSize && pages == dSize && casOk;
        const bool sameTime = cachedMatrix->m_generatedTime == cachedParams->m_generatedTime;
        const bool antennaOk = !AntennaSetupChanged(aAntenna, bAntenna, cachedMatrix);
        static const bool s_hitDiag = []() {
            const char* e = std::getenv("MEZ_AERIAL_DIAG");
            return e && e[0] == '1';
        }();
        const uint64_t gcTotal = hit_total + miss_no_mat_entry + miss_no_par_entry +
                                 miss_unaligned + miss_time + miss_antenna;
        if (s_hitDiag && (gcTotal % 32768 == 0))
        {
            std::fprintf(stderr,
                         "[MEZ_HIT_DIAG] GetChannel hit=%llu noMat=%llu noPar=%llu unaligned=%llu "
                         "time=%llu antenna=%llu\n",
                         (unsigned long long)hit_total,
                         (unsigned long long)miss_no_mat_entry,
                         (unsigned long long)miss_no_par_entry,
                         (unsigned long long)miss_unaligned,
                         (unsigned long long)miss_time,
                         (unsigned long long)miss_antenna);
        }
        if (aligned && sameTime && antennaOk)
        {
            // Spatial consistency for the resident/cached channel: even though the
            // (matrix, params) pair is resident and shape-fresh, let the base class
            // drift/regenerate it once per UpdatePeriod when the UE has moved. In the
            // hook/resident config UpdateChannel never runs, so this short-circuit is
            // the ONLY place the mobility drift can be triggered -- without this the
            // channel is frozen at its initial draw (never evolves with UE motion),
            // which is what made D refuse to track A and ignore MezRefreshPeriod. The
            // base class (reached below) applies ChannelUpdateNeeded ->
            // UpdateChannelParameters (or NewChannelParamsNeeded regen), and our
            // GetNewChannel then rebuilds an aligned matrix + resident-H. Between
            // updates we still serve the fast cached matrix. UpdatePeriod=0 keeps the
            // original unconditional short-circuit.
            // While the periodic refresh owns the cadence, the GPU drifts every
            // link on its clock; the per-link base-class update would only
            // duplicate it on the CPU (and rebuild H on the CPU) for a link
            // evaluated between the due instant and the refresh event.
            // A link the grid does not carry (terminal to terminal) is updated by
            // the base class on its own clock, as on the CPU; the periodic
            // refresh never touches it.
            const bool onDevice = m_deviceLinkKeys.contains(
                MatrixBasedChannelModel::GetKey(aAntenna->GetId(), bAntenna->GetId()));
            const bool updateDue =
                (!m_periodicRefreshScheduled || !onDevice) && !m_updatePeriod.IsZero() &&
                (Simulator::Now() - cachedParams->m_generatedTime) > m_updatePeriod;
            if (!updateDue)
            {
                ++hit_total;
                return cachedMatrix;
            }
            ++miss_time;
        }
        else if (!aligned)
        {
            ++miss_unaligned;
        }
        else if (!sameTime)
        {
            ++miss_time;
        }
        else if (!antennaOk)
        {
            ++miss_antenna;
        }
    }
    else
    {
        if (matIt == m_channelMatrixMap.end())
        {
            ++miss_no_mat_entry;
        }
        else
        {
            ++miss_no_par_entry;
        }
    }

    // Cache miss / shape mismatch / antenna change -- fall through to
    // the base class which will GenerateChannelParameters and
    // GetNewChannel as needed. Our GetNewChannel override below also
    // short-circuits to the cached matrix when the params it's handed
    // happen to be the ones we wrote.
    return ThreeGppChannelModel::GetChannel(aMob, bMob, aAntenna, bAntenna);
}

Ptr<MatrixBasedChannelModel::ChannelMatrix>
ThreeGppChannelModelWgpuMezzanine::GetNewChannel(Ptr<const ThreeGppChannelParams> channelParams,
                                                 Ptr<const ParamsTable> table3gpp,
                                                 Ptr<const MobilityModel> sMob,
                                                 Ptr<const MobilityModel> uMob,
                                                 Ptr<const PhasedArrayModel> sAntenna,
                                                 Ptr<const PhasedArrayModel> uAntenna) const
{
    m_antennaIdToObjectMap[sAntenna->GetId()] = sAntenna;
    m_antennaIdToObjectMap[uAntenna->GetId()] = uAntenna;

    // GPU-fast path: UpdateChannel populated m_channelMatrixMap[key]
    // with the GPU-built matrix this tick. If it's there and recent
    // (params haven't moved past it), short-circuit. The cache lookup
    // collapses the CPU GetNewChannel cost (~5 ms/eval = 84% of the
    // per-eval budget at DenseAmimoIntel scale) to a hash hit.
    const uint64_t matrixKey =
        MatrixBasedChannelModel::GetKey(sAntenna->GetId(), uAntenna->GetId());
    static thread_local uint64_t gnc_gpu_hit = 0;
    static thread_local uint64_t gnc_stale_erase = 0;
    static thread_local uint64_t gnc_cpu_fallback = 0;

    if (auto it = m_channelMatrixMap.find(matrixKey); it != m_channelMatrixMap.end())
    {
        const Time matrixT = it->second->m_generatedTime;
        const Time paramsT = channelParams ? channelParams->m_generatedTime : Time(0);
        const size_t cachedPages = it->second->m_channel.GetNumPages();
        const size_t paramsAlpha = channelParams ? channelParams->m_alpha.size() : 0;
        const size_t cachedRows = it->second->m_channel.GetNumRows();
        const size_t cachedCols = it->second->m_channel.GetNumCols();
        // Verify the cached matrix dimensions match this link's antenna
        // geometry. The GPU pipeline runs per-bucket so every (sElems,
        // uElems) pair gets its own dispatch; a stale cache entry from a
        // previous tick with a different shape must be rejected before
        // PRX's CalcLongTerm OOBs on row/col indices that overflow the
        // matrix. Matrix is stored (uRows, sCols, clusters).
        const size_t sElems = sAntenna->GetNumElems();
        const size_t uElems = uAntenna->GetNumElems();
        const bool dimsMatchNormal = (uElems == cachedRows && sElems == cachedCols);
        const bool dimsMatchSwapped = (uElems == cachedCols && sElems == cachedRows);
        const bool dimsOk = dimsMatchNormal || dimsMatchSwapped;
        // Strict cache validity: matrix must be at least as fresh as
        // params AND the cached pages must match the current params'
        // cluster count (otherwise CalcBeamformingGain asserts
        // numCluster <= m_alpha.size()). When CPU
        // GenerateChannelParameters runs alongside the GPU pipeline
        // it can shrink alpha/D/angle without touching the matrix
        // cache; falling through here lets the base class regenerate
        // an aligned pair.
        if (matrixT >= paramsT && cachedPages == paramsAlpha && cachedPages > 0 && dimsOk)
        {
            ++gnc_gpu_hit;
            return DynamicCast<ChannelMatrix>(
                ConstCast<MatrixBasedChannelModel::ChannelMatrix>(it->second));
        }
        // Stale or shape-mismatched -- erase by key so the base class
        // doesn't re-encounter a misleading hit on its own
        // m_channelMatrixMap lookup later in this tick. The base
        // class declares m_channelMatrixMap non-mutable but the
        // virtual is const-qualified; const_cast is the only way
        // to invalidate without an intrusive base-class change.
        ++gnc_stale_erase;
        static const bool s_staleDiag = []() {
            const char* e = std::getenv("MEZ_AERIAL_DIAG");
            return e && e[0] == '1';
        }();
        if (s_staleDiag && gnc_stale_erase <= 8)
        {
            std::fprintf(stderr,
                         "[MEZ_STALE] t=%.4f s=%u u=%u ants=%u/%u matT=%.4f parT=%.4f pages=%zu "
                         "alpha=%zu dims=%zux%zu elems=%zu/%zu\n",
                         Simulator::Now().GetSeconds(),
                         sMob->GetObject<Node>()->GetId(),
                         uMob->GetObject<Node>()->GetId(),
                         sAntenna->GetId(),
                         uAntenna->GetId(),
                         matrixT.GetSeconds(),
                         paramsT.GetSeconds(),
                         cachedPages,
                         paramsAlpha,
                         cachedRows,
                         cachedCols,
                         sElems,
                         uElems);
        }
        const_cast<ThreeGppChannelModelWgpuMezzanine*>(this)->m_channelMatrixMap.erase(matrixKey);
        m_gpuLongTermMap.erase(matrixKey);
        // The matrix entry is gone; force a fresh GPU->CPU readback on its
        // next fill (otherwise the MEZ_SKIP_MATCOPY readback-elision would
        // leave the rebuilt entry with stale/zero values).
        m_matValuesFilled.erase(matrixKey);
        // Spec entries are keyed per (link, beam pair); erase every beam
        // variant of this link. Rare path (stale-matrix invalidation).
        for (auto it = m_gpuChanSpctMap.begin(); it != m_gpuChanSpctMap.end();)
        {
            it = (it->second.matrixKey == matrixKey) ? m_gpuChanSpctMap.erase(it) : std::next(it);
        }
    }

    // Fallback: CPU build (first tick before UpdateChannel has run,
    // or any link the GPU pipeline didn't see).
    ++gnc_cpu_fallback;
    static thread_local uint64_t gnc_ray_materialized = 0;
    if (MaterializeRayStage(channelParams, table3gpp))
    {
        ++gnc_ray_materialized;
        static const bool s_rayDiag = []() {
            const char* e = std::getenv("MEZ_RAY_DIAG");
            return e && e[0] == '1';
        }();
        if (s_rayDiag && ((gnc_ray_materialized & (gnc_ray_materialized - 1)) == 0))
        {
            std::fprintf(stderr,
                         "[MEZ_RAY_STAGE] materialized=%llu (CPU assembly of GPU cluster-stage "
                         "params)\n",
                         (unsigned long long)gnc_ray_materialized);
        }
    }
    static const bool s_gncDiag = []() {
        const char* e = std::getenv("MEZ_AERIAL_DIAG");
        return e && e[0] == '1';
    }();
    if (s_gncDiag && (gnc_cpu_fallback % 128 == 0))
    {
        std::fprintf(stderr,
                     "[MEZ_HIT_DIAG] GetNewChannel gpuHit=%llu staleErase=%llu cpuFallback=%llu\n",
                     (unsigned long long)gnc_gpu_hit,
                     (unsigned long long)gnc_stale_erase,
                     (unsigned long long)gnc_cpu_fallback);
    }
    // A parameter set the device never populated (no clusters, so no angles and
    // no phases) cannot be turned into a channel: the base model would index
    // its empty per-cluster arrays. Draw the link on the host instead, which is
    // what happens anyway for a link the GPU pipeline has not seen.
    if (channelParams->m_reducedClusterNumber == 0 || channelParams->m_clusterPhase.empty())
    {
        // Registration leaves a placeholder in the map until the device fills
        // it; a link the device has not reached yet still arrives here. Draw it
        // on the host and publish it, so that the consumers which read the
        // parameters separately (the spectrum loss model asks for them right
        // after the channel) see the same complete object.
        NS_LOG_DEBUG("Device parameters are empty for this link; generating them on the host");
        auto condition = m_channelConditionModel->GetChannelCondition(sMob, uMob);
        auto fresh =
            GenerateChannelParameters(condition, table3gpp, sMob, uMob, sAntenna, uAntenna);
        const uint64_t paramsKey =
            MatrixBasedChannelModel::GetKey(sMob->GetObject<Node>()->GetId(),
                                            uMob->GetObject<Node>()->GetId());
        const_cast<ThreeGppChannelModelWgpuMezzanine*>(this)->m_channelParamsMap[paramsKey] = fresh;
        channelParams = fresh;
    }

    // A matrix the host builds holds its values, whatever the grid did with
    // the link before; the next refresh overwrites it with the device's.
    auto hostMatrix = ThreeGppChannelModel::GetNewChannel(channelParams,
                                                          table3gpp,
                                                          sMob,
                                                          uMob,
                                                          sAntenna,
                                                          uAntenna);
    if (hostMatrix && sAntenna && uAntenna)
    {
        m_matValuesFilled[GetKey(sAntenna->GetId(), uAntenna->GetId())] =
            hostMatrix->m_generatedTime;
    }
    return hostMatrix;
}

bool
ThreeGppChannelModelWgpuMezzanine::MaterializeRayStage(
    Ptr<const ThreeGppChannelParams> channelParams,
    Ptr<const ParamsTable> table3gpp) const
{
    if (!channelParams || !table3gpp || channelParams->m_reducedClusterNumber == 0 ||
        channelParams->m_angle.size() < 4)
    {
        return false;
    }
    const uint8_t nClus = channelParams->m_reducedClusterNumber;
    const auto& xpr = channelParams->m_crossPolarizationPowerRatios;
    // CPU-generated params carry a strictly positive XPR (10^(x/10)); the GPU
    // read-back leaves the per-ray arrays zero-filled (or empty). Either
    // marks a cluster-stage-only object.
    const auto& phase = channelParams->m_clusterPhase;
    const bool lite = xpr.size() < nClus || xpr[0].empty() || xpr[0][0] == 0.0 ||
                      channelParams->m_rayAoaRadian.size() < nClus ||
                      channelParams->m_rayAoaRadian[0].size() < table3gpp->m_raysPerCluster ||
                      phase.size() < nClus || phase[0].size() < table3gpp->m_raysPerCluster;
    if (!lite)
    {
        return false;
    }
    auto p = ConstCast<ThreeGppChannelParams>(channelParams);
    const size_t nRay = table3gpp->m_raysPerCluster;
    p->m_rayAoaRadian.assign(nClus, DoubleVector(nRay, 0.0));
    p->m_rayAodRadian.assign(nClus, DoubleVector(nRay, 0.0));
    p->m_rayZoaRadian.assign(nClus, DoubleVector(nRay, 0.0));
    p->m_rayZodRadian.assign(nClus, DoubleVector(nRay, 0.0));
    // Steps 8a/8b/9/10 of TR 38.901 7.5, exactly as GenerateChannelParameters.
    ComputeRayAngles(p,
                     table3gpp,
                     &p->m_rayAoaRadian,
                     &p->m_rayAodRadian,
                     &p->m_rayZoaRadian,
                     &p->m_rayZodRadian);
    RandomRaysCoupling(p,
                       &p->m_rayAoaRadian,
                       &p->m_rayAodRadian,
                       &p->m_rayZoaRadian,
                       &p->m_rayZodRadian);
    GenerateCrossPolPowerRatiosAndInitialPhases(&p->m_crossPolarizationPowerRatios,
                                                &p->m_clusterPhase,
                                                nClus,
                                                table3gpp->m_raysPerCluster,
                                                table3gpp);
    // The base model reads the per-cluster ray count from the parameters when
    // it is set, so record the count the rays were just built with.
    p->m_numRaysPerCluster = table3gpp->m_raysPerCluster;
    // The scatterer-Doppler terms are drawn per cluster and are zero unless the
    // vehicular extension is configured, but the consumers index them per
    // cluster, so they must exist.
    if (p->m_alpha.size() < nClus)
    {
        p->m_alpha.assign(nClus, 0.0);
    }
    if (p->m_D.size() < nClus)
    {
        p->m_D.assign(nClus, 0.0);
    }
    return true;
}

Ptr<const MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::GetCachedLongTerm(
    Ptr<const ChannelMatrix> channelMatrix,
    Ptr<const PhasedArrayModel> sAnt,
    Ptr<const PhasedArrayModel> uAnt,
    const PhasedArrayModel::ComplexVector& sW,
    const PhasedArrayModel::ComplexVector& uW) const
{
    const uint64_t key = MatrixBasedChannelModel::GetKey(sAnt->GetId(), uAnt->GetId());

    // -- A1 proof-of-concept instrumentation (SLS_LT_STATS=1) -------------
    // Pure measurement, zero overhead when off. Quantifies the ceiling of a
    // predictive cross-tick multi-beam longTerm cache WITHOUT building the GPU
    // warmup: of the GetCachedLongTerm calls that miss the single snapshot-beam
    // cache (-> CPU CalcLongTerm today), how many request a (link, beam) that
    // was seen on a PRIOR tick (a predictive cache populated last tick WOULD
    // serve it = "recurring") vs a brand-new beam (it could not = "new").
    // potential-hit% = (snapshot hits + recurring misses) / calls is the best
    // a predictive cache could achieve.
    static const bool s_ltStats = []() {
        const char* e = std::getenv("SLS_LT_STATS");
        return e && e[0] == '1';
    }();
    static thread_local uint64_t s_calls = 0, s_hits = 0, s_missRec = 0, s_missNew = 0;
    // Miss-reason breakdown: [1]=noEntry [2]=genTime [3]=pages [4]=sizes
    // [5]=ports [6]=hash. Diagnoses WHY the GPU longTerm cache misses, which
    // determines the right A1 fix (no-entry -> link not batched; hash -> beam
    // genuinely differs; genTime -> staleness).
    static thread_local uint64_t s_reason[7] = {0};
    static thread_local std::unordered_set<uint64_t> s_seenBeams; // MixBeamKey, prior-tick set
    static thread_local Time s_statTick = Time::Min();
    static thread_local std::unordered_set<uint64_t> s_thisTickBeams;
    auto ltRecord = [&](int reason) {
        if (!s_ltStats)
        {
            return;
        }
        ++s_calls;
        if (reason == 0)
        {
            ++s_hits;
        }
        else
        {
            ++s_reason[reason];
            const uint64_t mbk =
                MixBeamKey(key, CanonicalBeamHash(*sAnt), CanonicalBeamHash(*uAnt));
            // A predictive cache is filled at the tick boundary, so only beams
            // first seen on an EARLIER tick count as "would-have-hit".
            const Time now = Simulator::Now();
            if (now != s_statTick)
            {
                for (uint64_t b : s_thisTickBeams)
                {
                    s_seenBeams.insert(b);
                }
                s_thisTickBeams.clear();
                s_statTick = now;
            }
            if (s_seenBeams.count(mbk))
            {
                ++s_missRec;
            }
            else
            {
                ++s_missNew;
            }
            s_thisTickBeams.insert(mbk);
        }
        if ((s_calls % 2000) == 0)
        {
            std::fprintf(stderr,
                         "[SLS_LT_STATS] miss reasons: noEntry=%llu genTime=%llu pages=%llu "
                         "sizes=%llu ports=%llu hash=%llu\n",
                         (unsigned long long)s_reason[1],
                         (unsigned long long)s_reason[2],
                         (unsigned long long)s_reason[3],
                         (unsigned long long)s_reason[4],
                         (unsigned long long)s_reason[5],
                         (unsigned long long)s_reason[6]);
            const double miss = double(s_missRec + s_missNew);
            std::fprintf(stderr,
                         "[SLS_LT_STATS] calls=%llu snapHit=%.1f%% miss=%.1f%% "
                         "(recurring=%.1f%% new=%.1f%% of miss) -> predictive ceiling=%.1f%%\n",
                         (unsigned long long)s_calls,
                         100.0 * double(s_hits) / double(s_calls),
                         100.0 * miss / double(s_calls),
                         miss > 0 ? 100.0 * double(s_missRec) / miss : 0.0,
                         miss > 0 ? 100.0 * double(s_missNew) / miss : 0.0,
                         100.0 * double(s_hits + s_missRec) / double(s_calls));
        }
    };

    // -- A1 multi-beam longTerm cache (MEZ_LT_MULTIBEAM=1) ---------------
    // The single-entry m_gpuLongTermMap below only ever holds the beam a link
    // carried at refresh time, which measurement showed PRX essentially never
    // asks for (0.0% hit over 2.75M calls). Consult the multi-beam cache
    // first: it is filled at refresh for the (link, beam) pairs recorded on
    // the previous tick, 92.3% of which recur.
    // The caller's beams, not the antennas' current ones: the transmitter's
    // beam is the one of the transmission, which the antenna may have left.
    auto beamHash = [](const PhasedArrayModel& ant, const PhasedArrayModel::ComplexVector& w) {
        return (w.GetSize() == ant.GetNumElems() && w == ant.GetBeamformingVectorRef())
                   ? CanonicalBeamHash(ant)
                   : CanonicalBeamHash(w);
    };
    const uint64_t sWHash = beamHash(*sAnt, sW);
    const uint64_t uWHash = beamHash(*uAnt, uW);

    static const bool s_ltMultiBeam = []() {
        const char* e = std::getenv("MEZ_LT_MULTIBEAM");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    const uint64_t sWHashNow = s_ltMultiBeam ? sWHash : 0;
    const uint64_t uWHashNow = s_ltMultiBeam ? uWHash : 0;
    const uint64_t mbKey = s_ltMultiBeam ? MixBeamKey(key, sWHashNow, uWHashNow) : 0;
    if (s_ltMultiBeam)
    {
        ++m_beamUseCount[mbKey];
        auto mit = m_gpuLongTermMultiMap.find(mbKey);
        if (mit != m_gpuLongTermMultiMap.end())
        {
            const GpuLongTermEntry& me = mit->second;
            // Same validity gates as the single-beam path: longTerm is a
            // function of the channel matrix, so an entry generated for a
            // different matrix must NOT be served.
            if (channelMatrix && me.longTerm &&
                me.generatedTime == channelMatrix->m_generatedTime &&
                me.longTerm->GetNumPages() >= channelMatrix->m_channel.GetNumPages() &&
                me.sWSize == sW.GetSize() && me.uWSize == uW.GetSize() && me.sWHash == sWHashNow &&
                me.uWHash == uWHashNow)
            {
                ltRecord(0);
                return me.longTerm;
            }
        }
        // Predicted-and-precomputed? Materialise it from the flat GPU readback
        // (5.1 us/link on the GPU, versus ~54 us for PRX::CalcLongTerm on the
        // CPU) and cache the Ptr so later evals of this beam are a hash hit.
        // m_ltVariantIndex is keyed with the ANTENNA's byte-wise hash (that is
        // what the recorder captured), while mbKey above uses the mezzanine's
        // word-wise HashComplexVector. Look up with the antenna's own cached
        // hash -- free, and the correct key by construction. When the caller's
        // sW/uW are not the antennas' current beams this simply misses.
        auto lit = m_ltVariantIndex.find(mbKey);
        if (lit != m_ltVariantIndex.end() && channelMatrix)
        {
            const LtVariantLoc& loc = lit->second;
            if (loc.variant < m_ltVariantFlat.size())
            {
                const auto& flat = m_ltVariantFlat[loc.variant];
                const size_t numOC = channelMatrix->m_channel.GetNumPages();
                const size_t perPage = size_t(loc.uPorts) * loc.sPorts;
                const size_t cells = perPage * numOC;
                const size_t base = size_t(loc.bucketLink) * loc.perLink;
                if (base + cells <= flat.size())
                {
                    auto lt = Create<Complex3DVector>(loc.uPorts,
                                                      loc.sPorts,
                                                      static_cast<uint16_t>(numOC));
                    const std::complex<float>* src = flat.data() + base;
                    std::complex<double>* dst = lt->GetPagePtr(0);
                    for (size_t q = 0; q < cells; ++q)
                    {
                        dst[q] = std::complex<double>(src[q].real(), src[q].imag());
                    }
                    GpuLongTermEntry& ne = m_gpuLongTermMultiMap[mbKey];
                    ne.longTerm = lt;
                    ne.generatedTime = channelMatrix->m_generatedTime;
                    ne.sWHash = sWHashNow;
                    ne.uWHash = uWHashNow;
                    ne.sWSize = sW.GetSize();
                    ne.uWSize = uW.GetSize();
                    ltRecord(0);
                    return lt;
                }
            }
        }

        // Miss: remember this pair so the next refresh batches it onto the
        // GPU. Bounded so a beam-churning scenario cannot grow without limit.
        // NOTE: recording moved to the spectrum miss site (see
        // MEZ_BEAMREC). The beams reaching THIS function are the long-term
        // path's effective vectors, which are NOT the ones the spectrum cache
        // is keyed on -- recording them here filled the candidate store with
        // unusable entries and starved the verified recorder.
    }

    auto it = m_gpuLongTermMap.find(key);
    if (it == m_gpuLongTermMap.end())
    {
        ltRecord(1);
        return nullptr;
    }
    const GpuLongTermEntry& entry = it->second;
    // Validity: the cached longTerm was computed from THIS
    // channelMatrix (matching generatedTime) AND from beam weights
    // whose 64-bit hash + size matches the caller's now. A
    // collision on two distinct beam vectors yielding a false hit
    // is ~1 in 1.8e19 -- fine for any realistic sim.
    if (!channelMatrix || entry.generatedTime != channelMatrix->m_generatedTime)
    {
        ltRecord(2);
        return nullptr;
    }
    // PRX::CalcBeamformingGain iterates the doppler loop up to
    // channelMatrix->m_channel.GetNumPages() and asserts that the
    // longTerm exposes at least that many pages. When the base class
    // falls through and CPU-rebuilds the matrix with a different page
    // count from the one our mezzanine cached (cluster-count drift), the
    // mismatch crashes the assert. Reject the cached longTerm in that
    // case so PRX falls back to CalcLongTerm.
    if (!entry.longTerm || entry.longTerm->GetNumPages() < channelMatrix->m_channel.GetNumPages())
    {
        ltRecord(3);
        return nullptr;
    }
    if (entry.sWSize != sW.GetSize() || entry.uWSize != uW.GetSize())
    {
        ltRecord(4);
        return nullptr;
    }
    // Validate port-count dimensions against the CURRENT antenna model.
    // The cached longTerm has shape (entry.ltUPorts, entry.ltSPorts,
    // pages). If the antenna's port count has changed since the cache
    // was filled -- e.g. a link that was dominant in the previous tick
    // (cached with 1x4 ports) is now queried with different antennas
    // having (4,4) ports -- the cached longTerm shape no longer
    // matches what PRX::GenSpectrumChannelMatrix expects, and its
    // c * (numRxPorts * numTxPorts) flat-index walk OOBs the
    // underlying valarray.
    const auto curSPorts = static_cast<uint16_t>(sAnt->GetNumPorts());
    const auto curUPorts = static_cast<uint16_t>(uAnt->GetNumPorts());
    if (entry.ltSPorts != curSPorts || entry.ltUPorts != curUPorts)
    {
        ltRecord(5);
        return nullptr;
    }
    if (entry.sWHash != sWHash || entry.uWHash != uWHash)
    {
        ltRecord(6);
        return nullptr;
    }
    ltRecord(0);
    return entry.longTerm;
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::TryServeBatchEntry(Ptr<const ChannelMatrix> channelMatrix,
                                                      Ptr<const Complex3DVector> longTerm,
                                                      Ptr<const SpectrumValue> inPsd,
                                                      uint32_t numRb,
                                                      uint8_t numRxPorts,
                                                      uint8_t numTxPorts,
                                                      bool isReverse,
                                                      uint64_t sWBeamHash,
                                                      uint64_t uWBeamHash,
                                                      bool scalarPsdOk) const
{
    if (channelMatrix)
    {
        // Beam-aware key: entries are valid only for the exact (sW, uW)
        // beam pair they were computed with. gNB beams change per
        // scheduled UE within an update period; serving a refresh-time
        // beam to all evals silently destroyed the beamforming gain
        // structure (serving links lost gain, interference gained).
        const uint64_t key =
            MixBeamKey(MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                       channelMatrix->m_antennaPair.second),
                       sWBeamHash,
                       uWBeamHash);
        // Miss forensics: classify BEFORE the validity gate so we learn whether
        // a predicted entry was present and which check rejected it.
        static const bool s_missDiag = []() {
            const char* e = std::getenv("MEZ_LT_MULTIBEAM_DIAG");
            return e && e[0] == '1';
        }();
        auto it = m_gpuChanSpctMap.find(key);
        if (s_missDiag)
        {
            if (it == m_gpuChanSpctMap.end())
            {
                ++m_missNoEntry;
            }
            else
            {
                const GpuChanSpctEntry& d = it->second;
                const bool dFwd =
                    !isReverse && d.numRxPorts == numRxPorts && d.numTxPorts == numTxPorts;
                const bool dRev =
                    isReverse && d.numRxPorts == numTxPorts && d.numTxPorts == numRxPorts;
                const bool gen = channelMatrix && d.generatedTime == channelMatrix->m_generatedTime;
                if (!gen)
                {
                    ++m_missGenTime;
                    // Is the entry OLDER (expected post-refresh invalidation)
                    // or NEWER/other (a stamping bug)? And how far off is it?
                    if (channelMatrix)
                    {
                        const int64_t dNs = d.generatedTime.GetNanoSeconds() -
                                            channelMatrix->m_generatedTime.GetNanoSeconds();
                        if (dNs < 0)
                        {
                            ++m_missEntryOlder;
                        }
                        else
                        {
                            ++m_missEntryNewer;
                        }
                        if (d.variantIdx)
                        {
                            m_missPredDeltaNsSum += dNs;
                            ++m_missPredDeltaN;
                        }
                    }
                }
                else if (!(dFwd || dRev))
                {
                    ++m_missPorts;
                }
                else if (d.numRb != numRb)
                {
                    ++m_missNumRb;
                }
                else if (d.rbFreqsHash != m_batchRbFreqsHash)
                {
                    ++m_missRbHash;
                }
                if (!gen || !(dFwd || dRev) || d.numRb != numRb ||
                    d.rbFreqsHash != m_batchRbFreqsHash)
                {
                    if (d.variantIdx)
                    {
                        ++m_missWasVariant;
                    }
                }
            }
            const uint64_t tot =
                m_missNoEntry + m_missGenTime + m_missPorts + m_missNumRb + m_missRbHash;
            if (tot && (tot % 500000) == 0)
            {
                std::fprintf(stderr,
                             "[MEZ_MISSWHY] total=%llu noEntry=%llu genTime=%llu ports=%llu "
                             "numRb=%llu rbHash=%llu (ofWhichPredicted=%llu)\n",
                             (unsigned long long)tot,
                             (unsigned long long)m_missNoEntry,
                             (unsigned long long)m_missGenTime,
                             (unsigned long long)m_missPorts,
                             (unsigned long long)m_missNumRb,
                             (unsigned long long)m_missRbHash,
                             (unsigned long long)m_missWasVariant);
                std::fprintf(stderr,
                             "[MEZ_MISSAGE] entryOlder=%llu entryNewerOrEq=%llu "
                             "predictedRejected=%llu meanPredDelta=%.3f ms\n",
                             (unsigned long long)m_missEntryOlder,
                             (unsigned long long)m_missEntryNewer,
                             (unsigned long long)m_missPredDeltaN,
                             m_missPredDeltaN
                                 ? double(m_missPredDeltaNsSum) / double(m_missPredDeltaN) / 1e6
                                 : 0.0);
            }
        }
        if (it != m_gpuChanSpctMap.end())
        {
            GpuChanSpctEntry& e = it->second;
            // m_batchRbFreqsHash is captured atomically with
            // m_batchRbFreqs (see MaybeCaptureBatchRbFreqs) and the array
            // is write-once,
            // so comparing the stored hash avoids re-running FNV over
            // 273 floats on every PRX eval.
            //
            // Orientation: entries are stored in DL orientation
            // (numRxPorts = UE ports, numTxPorts = gNB ports). A forward
            // eval must match the stored ports directly and reads the
            // forward reduction; a reverse (UL) eval arrives with the
            // ports swapped and reads the reverse one, which the kernel
            // writes with the same value: without precoding the ports add
            // without a common phase in either direction.
            const bool fwdOk =
                !isReverse && e.numRxPorts == numRxPorts && e.numTxPorts == numTxPorts;
            const bool revOk =
                isReverse && e.numRxPorts == numTxPorts && e.numTxPorts == numRxPorts;
            if (e.generatedTime == channelMatrix->m_generatedTime && (fwdOk || revOk) &&
                e.numRb == numRb && e.rbFreqsHash == m_batchRbFreqsHash)
            {
                // Prediction-accuracy accounting: count this entry the first
                // time it is consumed, so registered-vs-used gives precision
                // and hits-per-used gives depth of reuse.
                if (e.variantIdx)
                {
                    ++m_varHits;
                    if (!e.wasUsed)
                    {
                        e.wasUsed = true;
                        ++m_varUsed;
                    }
                }
                SLS_PHASE_SCOPE("Mez::TryGenSpecHit");
                // GPU reduction kernel computed:
                //   reducedPow[link,rb] = reducedPowRev[link,rb]
                //                       = sum_rx sum_tx |H_unscaled[rx,tx,rb]|^2
                //
                // For small MIMO (numRx*numTx <= kMaxMimoFakeEntries) return a
                // (numRx,numTx,numRb) matrix with amplitude only at H[0,0,rb] so
                // that all signals in NrInterference have consistent dimensions.
                // For large MIMO (e.g. 32x32 bench arrays) stay with (1,1,numRb)
                // since PRX::PsdReduction handles any shape and NrInterference is
                // not used in the bench path.
                //
                // PsdReduction result (isotropic path, precodingMatrix=null):
                //   (numRx,numTx) case: invN=1/numTx, |H[0,0]|^2=reducedPow*inPsd
                //     -> psd[rb] = (1/numTx) * reducedPow[rb] * inPsd[rb]
                //   (1,1) case: invN=1, |H[0,0]|^2=reducedPow*inPsd/numTx
                //     -> psd[rb] = (1/numTx) * reducedPow[rb] * inPsd[rb]
                // The batch kernel cached the complex per-port matrix
                // H[rx,tx,rb] in canonical DL orientation with the
                // Complex3DVector page layout. Return the caller-oriented
                // matrix scaled by sqrt(inPsd[rb]) -- the same quantity
                // PRX's CPU GenSpec produces -- so both PsdReduction and
                // NrInterference's MIMO covariance see the real phased
                // per-port channel (a scalar power cache skewed SINR by
                // 16-19 dB while RSRP still matched).
                // M>1 slot lookup: find the pre-computed slot whose time
                // best matches Simulator::Now(). Slot 0 is batchStartTimeSec;
                // each subsequent slot covers one slotDurationSec window.
                // CPU-miss (D-3b) entries always have batchM == 1.
                uint32_t slotIdx = 0;
                if (e.batchM > 1 && e.slotDurationSec > 0.0 && e.batchStartTimeSec >= 0.0)
                {
                    const double elapsed = Simulator::Now().GetSeconds() - e.batchStartTimeSec;
                    if (elapsed >= 0.0)
                    {
                        const auto raw = static_cast<uint32_t>(elapsed / e.slotDurationSec);
                        slotIdx = raw < e.batchM ? raw : e.batchM - 1u;
                    }
                }
                // Doppler-binned de-frozen serve: re-collapse the partial
                // sums at (quantized) eval time so the served H tracks the
                // per-cluster rotation instead of staying frozen at fill
                // time. Also refreshes the scalar pow rows from the rotated
                // H so the 1-rx-port fast path is de-frozen too.
                if (e.cpuSection && e.nBins > 0)
                {
                    static const double rotQuantum = []() {
                        const char* q = std::getenv("MEZ_DOPPLER_ROT_US");
                        const long v = q ? std::atol(q) : 0;
                        return (v > 0 ? double(v) : 250.0) * 1e-6;
                    }();
                    const double nowSec = Simulator::Now().GetSeconds();
                    if (nowSec - e.lastRotSec >= rotQuantum)
                    {
                        const size_t elems = size_t(e.numRxPorts) * e.numTxPorts * e.numRb;
                        std::complex<float>* dst = m_specHCpuFlat.data() + e.specHBaseIdx;
                        const double dt = nowSec - e.fillTimeSec;
                        std::fill(dst, dst + elems, std::complex<float>(0.0f, 0.0f));
                        for (uint32_t b = 0; b < e.nBins; ++b)
                        {
                            const double ph = double(e.binRates[b]) * dt;
                            const std::complex<float> rot(float(std::cos(ph)), float(std::sin(ph)));
                            const std::complex<float>* part = dst + elems * (1 + b);
                            for (size_t i2 = 0; i2 < elems; ++i2)
                            {
                                dst[i2] += part[i2] * rot;
                            }
                        }
                        // Refresh the scalar pow rows from the rotated H.
                        const size_t rxtxE = size_t(e.numRxPorts) * e.numTxPorts;
                        float* powF = m_specPowCpuFlat.data() + e.powBaseIdx;
                        float* powR = m_specPowCpuRevFlat.data() + e.powBaseIdx;
                        for (size_t rb = 0; rb < e.numRb; ++rb)
                        {
                            const std::complex<float>* slice = dst + rb * rxtxE;
                            float acc = 0.0f;
                            for (size_t k = 0; k < size_t(e.numRxPorts) * e.numTxPorts; ++k)
                            {
                                acc += std::norm(slice[k]);
                            }
                            powF[rb] = acc;
                            powR[rb] = acc;
                        }
                        e.lastRotSec = nowSec;
                        static uint64_t s_rots = 0;
                        if (s_rots == 0)
                        {
                            double sum0 = 0.0;
                            double sumR = 0.0;
                            for (size_t i2 = 0; i2 < std::min<size_t>(elems, 64); ++i2)
                            {
                                sumR += std::norm(dst[i2]);
                                std::complex<float> fr{0.0f, 0.0f};
                                for (uint32_t b2 = 0; b2 < e.nBins; ++b2)
                                {
                                    fr += dst[elems * (1 + b2) + i2];
                                }
                                sum0 += std::norm(fr);
                            }
                            std::fprintf(stderr,
                                         "[MEZ_DBIN] probe dt=%.4f rates=%.2f/%.2f/%.2f/"
                                         "%.2f frozenPow=%.6g rotPow=%.6g\n",
                                         dt,
                                         e.binRates[0],
                                         e.binRates[1],
                                         e.binRates[2],
                                         e.binRates[3],
                                         sum0,
                                         sumR);
                        }
                        if (((++s_rots) % 100000) == 1)
                        {
                            std::fprintf(stderr,
                                         "[MEZ_DBIN] rotations=%llu\n",
                                         (unsigned long long)s_rots);
                        }
                    }
                }
                // PSD fingerprint for the identity cache: repeat evals of a
                // link within a slot carry identical PSDs (full-buffer data
                // with frozen pathloss), so (batch, slot, fingerprint) hits
                // return the previous output Ptr untouched.
                const double* psdVals = &(*inPsd->ConstValuesBegin());
                const double fp0 = psdVals[0];
                const double fpm = psdVals[numRb / 2];
                const double fpl = psdVals[numRb - 1];
                // identityHit: the cached build in the CURRENT ring slot was
                // made from this exact (slot, batch, PSD fingerprint), so it
                // can be returned untouched.
                auto identityHit = [&](GpuChanSpctEntry::HitOutCache& oc) -> bool {
                    return oc.lastSlot == slotIdx && oc.lastBatch == e.generatedTime &&
                           oc.lastRot == e.lastRotSec && oc.p0 == fp0 && oc.pm == fpm &&
                           oc.pl == fpl && oc.ring[oc.ringIdx];
                };
                // stamp: record what the build we are about to return was
                // made from, so the next identical eval identity-hits.
                auto stamp = [&](GpuChanSpctEntry::HitOutCache& oc) {
                    oc.lastSlot = slotIdx;
                    oc.lastRot = e.lastRotSec;
                    oc.lastBatch = e.generatedTime;
                    oc.p0 = fp0;
                    oc.pm = fpm;
                    oc.pl = fpl;
                };
                // Scalar fast path: with one RX port and no precoding the
                // interference covariance is a scalar, so the power-only
                // (1,1) matrix is exact and skips the per-port copy.
                // Delivered power matches the full-H path exactly:
                //   psd[rb] = pow[rb] * inPsd[rb] / numTxCaller.
                if (scalarPsdOk && numRxPorts == 1)
                {
                    GpuChanSpctEntry::HitOutCache& oc = revOk ? e.outScalarRev : e.outScalarFwd;
                    if (identityHit(oc))
                    {
                        return oc.ring[oc.ringIdx];
                    }
                    const float* powBase;
                    if (e.cpuSection)
                    {
                        powBase =
                            (revOk ? m_specPowCpuRevFlat : m_specPowCpuFlat).data() + e.powBaseIdx;
                    }
                    else
                    {
                        powBase = (revOk ? m_specPowRevFlat : m_specPowFlat).data() + e.powBaseIdx +
                                  size_t(slotIdx) * e.powPerSlotStride;
                    }
                    // Rotate the 2-deep output ring: rebuild into the buffer
                    // NOT returned last time, since a live signal in
                    // NrInterference may still reference the other Ptr.
                    oc.ringIdx ^= 1u;
                    Ptr<Complex3DVector>& scalarSlot = oc.ring[oc.ringIdx];
                    if (!scalarSlot || scalarSlot->GetNumPages() != numRb)
                    {
                        scalarSlot = Create<Complex3DVector>(1, 1, static_cast<uint16_t>(numRb));
                    }
                    const double invTx = 1.0 / static_cast<double>(numTxPorts);
                    auto* page0 = reinterpret_cast<double*>(scalarSlot->GetPagePtr(0));
                    for (size_t rb = 0; rb < numRb; ++rb)
                    {
                        const double psd = static_cast<double>(powBase[rb]) * psdVals[rb] * invTx;
                        page0[rb * 2] = psd > 0.0 ? std::sqrt(psd) : 0.0;
                        page0[rb * 2 + 1] = 0.0;
                    }
                    stamp(oc);
                    return scalarSlot;
                }

                GpuChanSpctEntry::HitOutCache& ocH = revOk ? e.outRev : e.outFwd;
                if (identityHit(ocH))
                {
                    return ocH.ring[ocH.ringIdx];
                }
                // Same 2-deep ring rotation as the scalar path above.
                ocH.ringIdx ^= 1u;
                Ptr<Complex3DVector>& fakeSlot = ocH.ring[ocH.ringIdx];
                if (!fakeSlot || fakeSlot->GetNumPages() != numRb ||
                    fakeSlot->GetNumRows() != numRxPorts || fakeSlot->GetNumCols() != numTxPorts)
                {
                    fakeSlot = Create<Complex3DVector>(numRxPorts,
                                                       numTxPorts,
                                                       static_cast<uint16_t>(numRb));
                }
                Ptr<Complex3DVector> chanSpct = fakeSlot;

                const std::complex<float>* hBase;
                if (e.cpuSection)
                {
                    hBase = m_specHCpuFlat.data() + e.specHBaseIdx;
                }
                else
                {
                    hBase = m_specHFlat.data() + e.specHBaseIdx + size_t(slotIdx) * e.perSlotStride;
                }
                // Deliver exactly H * sqrt(inPsd[rb]) -- the same quantity
                // the CPU GenSpec contraction returns -- and let
                // PsdReduction apply its own 1/numTx normalization, just as
                // it does for CPU-produced matrices. No empirical scale
                // factors: the old scalar-power path delivered
                // pow*inPsd WITHOUT the 1/numTx for D-3b-cached far links
                // (numTx x too hot), which skewed interference and SINR.
                const size_t rxtx = size_t(e.numRxPorts) * e.numTxPorts;
                auto psdIt = inPsd->ConstValuesBegin();
                if (!revOk)
                {
                    // Canonical layout matches the output page layout:
                    // contiguous scale-and-convert per rb page.
                    for (size_t rb = 0; rb < numRb; ++rb, ++psdIt)
                    {
                        const double v = *psdIt;
                        const double s = (v > 0.0 ? std::sqrt(v) : 0.0);
                        const std::complex<float>* src = hBase + rb * rxtx;
                        auto* pageD = reinterpret_cast<double*>(chanSpct->GetPagePtr(rb));
                        for (size_t i = 0; i < rxtx; ++i)
                        {
                            pageD[i * 2] = static_cast<double>(src[i].real()) * s;
                            pageD[i * 2 + 1] = static_cast<double>(src[i].imag()) * s;
                        }
                    }
                }
                else
                {
                    // UL: transpose the canonical matrix. Cached index is
                    // u + uPorts*s (rx-fast canonical); output index is
                    // s + sPorts*u (rx-fast in the caller's orientation,
                    // whose rows are the gNB s-ports).
                    const size_t uPorts = e.numRxPorts; // canonical rows
                    const size_t sPorts = e.numTxPorts; // canonical cols
                    for (size_t rb = 0; rb < numRb; ++rb, ++psdIt)
                    {
                        const double v = *psdIt;
                        const double s = (v > 0.0 ? std::sqrt(v) : 0.0);
                        const std::complex<float>* src = hBase + rb * rxtx;
                        auto* pageD = reinterpret_cast<double*>(chanSpct->GetPagePtr(rb));
                        for (size_t u = 0; u < uPorts; ++u)
                        {
                            for (size_t sp = 0; sp < sPorts; ++sp)
                            {
                                const std::complex<float> h = src[u + uPorts * sp];
                                const size_t oi = sp + sPorts * u;
                                pageD[oi * 2] = static_cast<double>(h.real()) * s;
                                pageD[oi * 2 + 1] = static_cast<double>(h.imag()) * s;
                            }
                        }
                    }
                }
                stamp(ocH);
                return chanSpct;
            }
            else if (!longTerm)
            {
                // Miss-reason accounting, first failing condition only.
                // Gated on !longTerm so only CBG's first probe per eval
                // counts (the two GenSpec-internal retries pass a real
                // longTerm and would triple-count).
                if (e.generatedTime != channelMatrix->m_generatedTime)
                {
                    SLS_PHASE_SCOPE("Mez::Miss::StaleTime");
                }
                else if (!fwdOk && !revOk)
                {
                    SLS_PHASE_SCOPE("Mez::Miss::Ports");
                }
                else if (e.numRb != numRb)
                {
                    SLS_PHASE_SCOPE("Mez::Miss::NumRb");
                }
                else
                {
                    SLS_PHASE_SCOPE("Mez::Miss::RbFreqs");
                }
                if (isReverse)
                {
                    SLS_PHASE_SCOPE("Mez::Miss::IsReverse");
                }
            }
        }
        else if (!longTerm)
        {
            SLS_PHASE_SCOPE("Mez::Miss::NoEntry");
            if (isReverse)
            {
                SLS_PHASE_SCOPE("Mez::Miss::IsReverse");
            }
        }
    }
    return nullptr;
}

void
ThreeGppChannelModelWgpuMezzanine::MaybeCaptureBatchRbFreqs(Ptr<const SpectrumValue> inPsd,
                                                            uint32_t numRb) const
{
    // First-ever eval (or rb_freqs invalidated): capture rb_freqs from
    // inPsd's subband layout. Next tick's UpdateChannel will see the
    // captured array and dispatch gen_spec_batch_kernel; this eval
    // still falls through to CPU GenSpec.
    if (m_batchRbFreqs.empty() && inPsd)
    {
        const auto bandsEnd = inPsd->ConstBandsEnd();
        std::vector<float> freqs;
        std::vector<double> freqsD;
        freqs.reserve(numRb);
        for (auto it = inPsd->ConstBandsBegin(); it != bandsEnd && freqs.size() < numRb; ++it)
        {
            freqs.push_back(static_cast<float>(it->fc - m_frequency));
            freqsD.push_back(it->fc - m_frequency);
        }
        if (freqs.size() == numRb)
        {
            m_batchRbFreqs = std::move(freqs);
            m_batchRbFreqsD = std::move(freqsD);
            m_batchRbFreqsHash = HashFloatVector(m_batchRbFreqs);
        }
    }
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::ServeCpuMissEntry(
    Ptr<const ChannelMatrix> channelMatrix,
    Ptr<const ChannelParams> channelParams,
    Ptr<const Complex3DVector> longTerm,
    Ptr<const SpectrumValue> inPsd,
    const std::vector<std::complex<double>>& delayT,
    const std::vector<double>& sqrtVit,
    uint32_t numRb,
    uint8_t numRxPorts,
    uint8_t numTxPorts,
    bool isReverse,
    uint64_t sWBeamHash,
    uint64_t uWBeamHash,
    bool scalarPsdOk,
    const std::vector<double>* dopplerPhase) const
{
    // Phase D-3b: on-demand miss caching. When the batched GenSpec
    // path didn't pre-compute this link (link wasn't dominant in the
    // last UpdateChannel tick, OR the very first eval just captured
    // rb_freqs and no UpdateChannel has run yet, OR shape drift
    // invalidated the cached entry), compute chanSpct_unscaled on CPU
    // once and stash it. Subsequent PRX evals on the same
    // (matrixKey, generatedTime, rb_freqs, shape) hit the cache in
    // TryServeBatchEntry and skip the contraction entirely.
    //
    // Without this, ~67% of PRX evals at NR-cali densities fall
    // through to PRX::GenSpec's CPU contraction (~540 us each in
    // Debug) -- the first call pays that, every later call is the
    // existing O(rxtx * numRb) scaling-only path.
    //
    // Both orientations are cached. `longTerm` always arrives in the
    // canonical (DL) orientation -- PRX only materialises the transpose
    // later, inside its own CPU contraction -- so the contraction below
    // is canonical and both reductions (fwd + rev) are derived from it.
    // The entry stores canonical ports; the returned fake matrix is
    // shaped in the caller's orientation.
    if (channelMatrix && channelParams && longTerm && !m_batchRbFreqs.empty() &&
        longTerm->GetNumPages() == channelMatrix->m_channel.GetNumPages() &&
        (isReverse
             ? (longTerm->GetNumRows() == numTxPorts && longTerm->GetNumCols() == numRxPorts)
             : (longTerm->GetNumRows() == numRxPorts && longTerm->GetNumCols() == numTxPorts)) &&
        delayT.size() == size_t(longTerm->GetNumPages()) * numRb && sqrtVit.size() == numRb)
    {
        SLS_PHASE_SCOPE("Mez::TryGenSpecCpuMiss");
        const size_t numCluster = channelMatrix->m_channel.GetNumPages();
        // Canonical (DL) port dims, independent of the caller's orientation.
        const uint32_t canRx = static_cast<uint32_t>(longTerm->GetNumRows());
        const uint32_t canTx = static_cast<uint32_t>(longTerm->GetNumCols());
        const size_t rxtx = size_t(canRx) * canTx;
        // Beam-aware key: the caller's longTerm reflects the CURRENT beam
        // pair (PRX::GetLongTerm recomputes on beam change), so the entry
        // is cached per (link, beam pair) and only matching-beam evals
        // will hit it.
        const uint64_t plainKey =
            MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                            channelMatrix->m_antennaPair.second);
        const uint64_t key = MixBeamKey(plainKey, sWBeamHash, uWBeamHash);

        // -- Record the CANONICAL beams for the multi-beam sweep ---------
        // Keying the spectrum cache from the LONG-TERM path's beam vectors
        // served entries computed with a different beam (SINR -0.14 dB,
        // 2026-08-26). The vectors that matter are the ones whose hashes the
        // caller keyed on, i.e. the antennas' CURRENT beams at this instant.
        // Recording is GUARDED: if the hashes do not match, we record nothing
        // rather than risk serving another beam's channel.
        static const bool s_recBeams = []() {
            const char* e = std::getenv("MEZ_LT_MULTIBEAM");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        if (s_recBeams && m_wantedBeams.size() < size_t(m_ltMultiBeamCap) * 8)
        {
            auto ait = m_antennasByKey.find(plainKey);
            if (ait != m_antennasByKey.end() && ait->second.first && ait->second.second)
            {
                const auto& sBV = ait->second.first->GetBeamformingVectorRef();
                const auto& uBV = ait->second.second->GetBeamformingVectorRef();
                // Use the antenna's CACHED hash (m_bfHashValid) rather than
                // rehashing ~1 KB of beam weights on every one of the 3.1M
                // misses -- it is the same function, memoised, and is exactly
                // what the caller keyed on.
                if (CanonicalBeamHash(*ait->second.first) == sWBeamHash &&
                    CanonicalBeamHash(*ait->second.second) == uWBeamHash)
                {
                    ++m_beamRecOk;
                    ++m_beamUseCount[key];
                    if (m_wantedBeams.count(key) == 0)
                    {
                        WantedBeam wb;
                        wb.linkKey = plainKey;
                        wb.sW = sBV;
                        wb.uW = uBV;
                        wb.sWHash = sWBeamHash; // antenna-compatible, by construction
                        wb.uWHash = uWBeamHash;
                        m_wantedBeams.emplace(key, std::move(wb));
                    }
                }
                else
                {
                    ++m_beamRecReject;
                }
            }
            else
            {
                ++m_beamRecReject;
            }
            static const bool s_recDiag = []() {
                const char* e = std::getenv("MEZ_LT_MULTIBEAM_DIAG");
                return e && e[0] == '1';
            }();
            if (s_recDiag && ((m_beamRecOk + m_beamRecReject) % 500000) == 0)
            {
                std::fprintf(stderr,
                             "[MEZ_BEAMREC] ok=%llu reject=%llu (%.1f%% usable)\n",
                             (unsigned long long)m_beamRecOk,
                             (unsigned long long)m_beamRecReject,
                             100.0 * double(m_beamRecOk) / double(m_beamRecOk + m_beamRecReject));
            }
        }

        // Assign a CPU-section region on first sight, or when the entry was
        // previously batch-owned (a stale batch baseIdx must NOT be written
        // through -- it aliases another link's batch region). Regions vary
        // in size (numRb * rxtx differs per antenna bucket), so allocation
        // is a running offset. Once assigned it is reused across recomputes.
        GpuChanSpctEntry& eRef = m_gpuChanSpctMap[key];
        const bool isNewEntry = (eRef.numRb == 0 && eRef.numRxPorts == 0);
        const size_t entryElems = rxtx * numRb;
        if (isNewEntry || !eRef.cpuSection ||
            size_t(eRef.numRxPorts) * eRef.numTxPorts * eRef.numRb != entryElems)
        {
            eRef.cpuSection = true;
            eRef.specHBaseIdx = static_cast<uint32_t>(m_cpuMissNextOffset);
            // Doppler binning stores nBins partial regions after the
            // collapsed one; sized at first sight (env is static, so the
            // layout is consistent for the whole run).
            m_cpuMissNextOffset += entryElems * (1 + DopplerBinCount());
            if (m_specHCpuFlat.size() < m_cpuMissNextOffset)
            {
                m_specHCpuFlat.resize(m_cpuMissNextOffset);
            }
            eRef.powBaseIdx = static_cast<uint32_t>(m_cpuMissPowOffset);
            m_cpuMissPowOffset += numRb;
            if (m_specPowCpuFlat.size() < m_cpuMissPowOffset)
            {
                m_specPowCpuFlat.resize(m_cpuMissPowOffset);
                m_specPowCpuRevFlat.resize(m_cpuMissPowOffset);
            }
        }

        // Contraction H[rx,tx,rb] = sum_c longTerm[c,rx,tx] * delayT[c,rb],
        // written directly into the CPU-section cache in the canonical
        // Complex3DVector page layout (rb pages, rx-fast). This is the
        // exact quantity PRX's CPU GenSpec computes (pre sqrt(psd) scale),
        // so cached evals reproduce the CPU path bit-for-bit modulo f32.
        std::complex<float>* hDst = m_specHCpuFlat.data() + eRef.specHBaseIdx;
        std::fill(hDst, hDst + entryElems, std::complex<float>(0.0f, 0.0f));
        auto* outRaw = reinterpret_cast<float*>(hDst);
        const auto& ltVals = longTerm->GetValues();
        const auto* ltRaw = reinterpret_cast<const double*>(&ltVals[0]);
        const auto* dRaw = reinterpret_cast<const double*>(delayT.data());
        // Doppler binning: assign each cluster to a rate bin (dopplerPhase
        // carries the Doppler rate of every cluster in rad/s). Cluster c's
        // contraction lands in its bin's partial
        // region; the collapsed region is the sum of the partials, exactly
        // the frozen H at fill time. The serve re-collapses with per-bin
        // rotation, so the served H tracks Doppler between refills.
        const uint32_t nBins = DopplerBinCount();
        const double nowSec = Simulator::Now().GetSeconds();
        std::array<uint8_t, 64> clusterBin{};
        eRef.nBins = 0;
        if (nBins > 0 && dopplerPhase && dopplerPhase->size() >= numCluster &&
            numCluster <= clusterBin.size())
        {
            double kMin = std::numeric_limits<double>::max();
            double kMax = std::numeric_limits<double>::lowest();
            for (size_t c = 0; c < numCluster; ++c)
            {
                const double k = (*dopplerPhase)[c];
                kMin = std::min(kMin, k);
                kMax = std::max(kMax, k);
            }
            const double span = kMax - kMin;
            std::array<double, 8> rateSum{};
            std::array<uint32_t, 8> rateN{};
            for (size_t c = 0; c < numCluster; ++c)
            {
                const double k = (*dopplerPhase)[c];
                uint32_t b =
                    span > 0.0 ? std::min<uint32_t>(nBins - 1, uint32_t((k - kMin) / span * nBins))
                               : 0u;
                clusterBin[c] = static_cast<uint8_t>(b);
                rateSum[b] += k;
                rateN[b] += 1;
            }
            eRef.nBins = static_cast<uint8_t>(nBins);
            for (uint32_t b = 0; b < nBins; ++b)
            {
                eRef.binRates[b] = rateN[b] ? static_cast<float>(rateSum[b] / rateN[b]) : 0.0f;
            }
            eRef.fillTimeSec = nowSec;
            eRef.lastRotSec = nowSec;
            static uint64_t s_binFills = 0;
            if (((++s_binFills) % 20000) == 1)
            {
                std::fprintf(stderr,
                             "[MEZ_DBIN] binFills=%llu nBins=%u now=%.4f "
                             "kMin=%.3f kMax=%.3f\n",
                             (unsigned long long)s_binFills,
                             unsigned(nBins),
                             nowSec,
                             kMin,
                             kMax);
            }
            // Zero the partial regions (reused across refills).
            std::fill(hDst + entryElems,
                      hDst + entryElems * (1 + nBins),
                      std::complex<float>(0.0f, 0.0f));
        }
        for (size_t c = 0; c < numCluster; ++c)
        {
            const double* aRow = ltRaw + c * rxtx * 2;
            const double* bRow = dRaw + c * numRb * 2;
            float* dstRaw = eRef.nBins
                                ? reinterpret_cast<float*>(hDst + entryElems * (1 + clusterBin[c]))
                                : outRaw;
            for (size_t rb = 0; rb < numRb; ++rb)
            {
                const double bRe = bRow[rb * 2];
                const double bIm = bRow[rb * 2 + 1];
                float* outRow = dstRaw + rb * rxtx * 2;
                for (size_t i = 0; i < rxtx; ++i)
                {
                    const double aRe = aRow[i * 2];
                    const double aIm = aRow[i * 2 + 1];
                    outRow[i * 2] += static_cast<float>(aRe * bRe - aIm * bIm);
                    outRow[i * 2 + 1] += static_cast<float>(aRe * bIm + aIm * bRe);
                }
            }
        }
        if (eRef.nBins)
        {
            // Collapsed region = sum of partials (== frozen H at fill time).
            for (uint32_t b = 0; b < eRef.nBins; ++b)
            {
                const std::complex<float>* part = hDst + entryElems * (1 + b);
                for (size_t i2 = 0; i2 < entryElems; ++i2)
                {
                    hDst[i2] += part[i2];
                }
            }
        }
        m_reducedPowNumRb = static_cast<uint32_t>(numRb);

        // Scalar power rows for the 1-rx-port fast path, the transmit ports
        // adding without a common phase in either direction:
        //   pow[rb] = powRev[rb] = sum |H|^2
        {
            float* powF = m_specPowCpuFlat.data() + eRef.powBaseIdx;
            float* powR = m_specPowCpuRevFlat.data() + eRef.powBaseIdx;
            for (size_t rb = 0; rb < numRb; ++rb)
            {
                const std::complex<float>* slice = hDst + rb * rxtx;
                float acc = 0.0f;
                for (size_t k = 0; k < size_t(canRx) * canTx; ++k)
                {
                    acc += std::norm(slice[k]);
                }
                powF[rb] = acc;
                powR[rb] = acc;
            }
        }

        // Store ports canonically (DL orientation) -- the hit path's
        // fwdOk/revOk checks compare against this.
        eRef.matrixKey = plainKey;
        eRef.numRxPorts = canRx;
        eRef.numTxPorts = canTx;
        eRef.numRb = numRb;
        eRef.generatedTime = channelMatrix->m_generatedTime;
        eRef.rbFreqsHash = m_batchRbFreqsHash;
        // CPU-miss entries hold exactly one slot; clear any leftover
        // batch metadata so the hit path never indexes slots 1..M-1.
        eRef.batchM = 1;
        eRef.perSlotStride = 0;
        eRef.batchStartTimeSec = -1.0;

        // PSD fingerprint + ring-buffered outputs, mirroring the hit path:
        // the entry's HitOutCache is stamped so the NEXT eval of this link
        // with the same (batch, slot, psd) takes the identity-hit return.
        const double* psdValsM = &(*inPsd->ConstValuesBegin());
        auto stampM = [&](GpuChanSpctEntry::HitOutCache& oc) {
            oc.lastSlot = 0;
            oc.lastBatch = eRef.generatedTime;
            oc.p0 = psdValsM[0];
            oc.pm = psdValsM[numRb / 2];
            oc.pl = psdValsM[numRb - 1];
        };

        // Scalar fast path for this eval too (1 rx port, no precoding).
        if (scalarPsdOk && numRxPorts == 1)
        {
            const float* powBase =
                (isReverse ? m_specPowCpuRevFlat : m_specPowCpuFlat).data() + eRef.powBaseIdx;
            GpuChanSpctEntry::HitOutCache& oc = isReverse ? eRef.outScalarRev : eRef.outScalarFwd;
            oc.ringIdx ^= 1u;
            Ptr<Complex3DVector>& scalarSlot = oc.ring[oc.ringIdx];
            if (!scalarSlot || scalarSlot->GetNumPages() != numRb)
            {
                scalarSlot = Create<Complex3DVector>(1, 1, static_cast<uint16_t>(numRb));
            }
            const double invTx = 1.0 / static_cast<double>(numTxPorts);
            auto psdItSc = inPsd->ConstValuesBegin();
            auto* page0 = reinterpret_cast<double*>(scalarSlot->GetPagePtr(0));
            for (size_t rb = 0; rb < numRb; ++rb, ++psdItSc)
            {
                const double psd = static_cast<double>(powBase[rb]) * (*psdItSc) * invTx;
                page0[rb * 2] = psd > 0.0 ? std::sqrt(psd) : 0.0;
                page0[rb * 2 + 1] = 0.0;
            }
            stampM(oc);
            return scalarSlot;
        }

        // Build the output matrix in the caller's orientation, scaled by
        // sqrt(inPsd[rb]) -- same as the hit path in TryServeBatchEntry.
        GpuChanSpctEntry::HitOutCache& ocM = isReverse ? eRef.outRev : eRef.outFwd;
        ocM.ringIdx ^= 1u;
        Ptr<Complex3DVector>& fakeSlot2 = ocM.ring[ocM.ringIdx];
        if (!fakeSlot2 || fakeSlot2->GetNumPages() != numRb ||
            fakeSlot2->GetNumRows() != numRxPorts || fakeSlot2->GetNumCols() != numTxPorts)
        {
            fakeSlot2 =
                Create<Complex3DVector>(numRxPorts, numTxPorts, static_cast<uint16_t>(numRb));
        }
        auto psdIt2 = inPsd->ConstValuesBegin();
        if (!isReverse)
        {
            for (size_t rb = 0; rb < numRb; ++rb, ++psdIt2)
            {
                const double v = *psdIt2;
                const double s = v > 0.0 ? std::sqrt(v) : 0.0;
                const std::complex<float>* src = hDst + rb * rxtx;
                auto* pageD = reinterpret_cast<double*>(fakeSlot2->GetPagePtr(rb));
                for (size_t i = 0; i < rxtx; ++i)
                {
                    pageD[i * 2] = static_cast<double>(src[i].real()) * s;
                    pageD[i * 2 + 1] = static_cast<double>(src[i].imag()) * s;
                }
            }
        }
        else
        {
            for (size_t rb = 0; rb < numRb; ++rb, ++psdIt2)
            {
                const double v = *psdIt2;
                const double s = v > 0.0 ? std::sqrt(v) : 0.0;
                const std::complex<float>* src = hDst + rb * rxtx;
                auto* pageD = reinterpret_cast<double*>(fakeSlot2->GetPagePtr(rb));
                for (size_t u = 0; u < canRx; ++u)
                {
                    for (size_t sp = 0; sp < canTx; ++sp)
                    {
                        const std::complex<float> h = src[u + canRx * sp];
                        const size_t oi = sp + canTx * u;
                        pageD[oi * 2] = static_cast<double>(h.real()) * s;
                        pageD[oi * 2 + 1] = static_cast<double>(h.imag()) * s;
                    }
                }
            }
        }
        stampM(ocM);
        return fakeSlot2;
    }
    return nullptr;
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::DispatchPerEvalGpuSpec(
    Ptr<const ChannelMatrix> channelMatrix,
    Ptr<const ChannelParams> channelParams,
    const std::vector<std::complex<double>>& delayT,
    const std::vector<double>& sqrtVit,
    uint32_t numRb,
    uint8_t numRxPorts,
    uint8_t numTxPorts,
    bool isReverse) const
{
    // Disabled by default. Per-eval GPU dispatch overhead (~600 us
    // observed via Dawn on D3D12 for the small chanSpct kernel) is
    // ~3x the CPU contraction cost (~190 us in Debug) at
    // DenseAmimoIntel sizes, so enabling this path makes the bench
    // noticeably slower (16 s -> 27 s in the A/B test). The kernel
    // and host plumbing are kept as scaffolding for a future batched
    // approach: do the per-cluster outer-product for ALL active
    // links in one dispatch during UpdateChannel, cache per-link
    // chanSpct, and have the eval-time hook just do a hash-keyed
    // cache lookup. That requires capturing PSD + Simulator::Now()
    // upstream of UpdateChannel which the current API doesn't expose
    // -- left as follow-up work. Set MEZ_GPU_SPEC=1 to force-enable
    // the per-eval path for measurement / future profiling.
    static const bool gpuSpecEnabled = []() {
        const char* e = std::getenv("MEZ_GPU_SPEC");
        return (e && e[0] == '1' && e[1] == '\0');
    }();
    if (!gpuSpecEnabled)
    {
        return nullptr;
    }
    if (!channelMatrix || !channelParams)
    {
        return nullptr;
    }
    // channelMatrix->m_antennaPair = (sAntId, uAntId) -- the GetKey
    // pair is symmetric (min/max) so the lookup works regardless of
    // PRX's isReverse orientation.
    const uint64_t key = MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                         channelMatrix->m_antennaPair.second);
    auto it = m_gpuLongTermMap.find(key);
    if (it == m_gpuLongTermMap.end())
    {
        return nullptr;
    }
    const GpuLongTermEntry& entry = it->second;
    if (entry.generatedTime != channelMatrix->m_generatedTime)
    {
        return nullptr;
    }
    auto* gpu = m_wgpuChannel.get();
    if (!gpu)
    {
        return nullptr;
    }
    const size_t numCluster = channelMatrix->m_channel.GetNumPages();
    if (delayT.size() != numCluster * numRb || sqrtVit.size() != numRb)
    {
        return nullptr;
    }
    // Pack delayT + sqrtVit into f32 buffers for the kernel. delayT is
    // 24*24=576 complex entries (~9 KB f64 -> ~4.6 KB f32) for the
    // DenseAmimoIntel config -- small enough that the f32 quantisation
    // contributes orders of magnitude less error than the f32 longTerm
    // already does.
    std::vector<std::complex<float>> delayTF(delayT.size());
    for (size_t i = 0; i < delayT.size(); ++i)
    {
        delayTF[i] = std::complex<float>(static_cast<float>(delayT[i].real()),
                                         static_cast<float>(delayT[i].imag()));
    }
    std::vector<float> sqrtVitF(sqrtVit.size());
    for (size_t i = 0; i < sqrtVit.size(); ++i)
    {
        sqrtVitF[i] = static_cast<float>(sqrtVit[i]);
    }
    const std::vector<std::complex<float>> outFlat =
        gpu->genSpecChan(entry.gpuLinkIdx,
                         static_cast<uint32_t>(numCluster),
                         numRb,
                         numRxPorts,
                         numTxPorts,
                         entry.ltUPorts,
                         entry.ltSPorts,
                         isReverse,
                         delayTF,
                         sqrtVitF);
    if (outFlat.empty())
    {
        return nullptr;
    }
    Ptr<Complex3DVector> chanSpct = Create<Complex3DVector>(static_cast<uint16_t>(numRxPorts),
                                                            static_cast<uint16_t>(numTxPorts),
                                                            static_cast<uint16_t>(numRb));
    // chanSpct column-major: (rx, tx, rb) at rx + numRxPorts*tx + per_page*rb,
    // which matches the kernel's output layout. Single contiguous f32 -> f64
    // conversion.
    auto* dst = reinterpret_cast<double*>(chanSpct->GetPagePtr(0));
    const size_t cells = size_t(numRxPorts) * numTxPorts * numRb;
    for (size_t k = 0; k < cells; ++k)
    {
        const auto* sr = reinterpret_cast<const float*>(&outFlat[k]);
        dst[k * 2] = static_cast<double>(sr[0]);
        dst[k * 2 + 1] = static_cast<double>(sr[1]);
    }
    return chanSpct;
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppChannelModelWgpuMezzanine::TryGenSpectrumChannelMatrix(
    Ptr<const ChannelMatrix> channelMatrix,
    Ptr<const ChannelParams> channelParams,
    Ptr<const Complex3DVector> longTerm,
    Ptr<const SpectrumValue> inPsd,
    const std::vector<std::complex<double>>& delayT,
    const std::vector<double>& sqrtVit,
    uint32_t numRb,
    uint8_t numRxPorts,
    uint8_t numTxPorts,
    bool isReverse,
    uint64_t sWBeamHash,
    uint64_t uWBeamHash,
    bool scalarPsdOk,
    const std::vector<double>* dopplerPhase) const
{
    // Initial-attachment / REM-map bypass: skip all GPU cache work and fall
    // through to the CPU path so temporary antenna objects never pollute the
    // batch cache with stale entries for dimensions that won't match later.
    if (m_bypassGpuBatch)
    {
        return nullptr;
    }
    if (m_useAerialBackend)
    {
        // Aerial backend: no WGSL batch pre-compute exists, but the
        // beam-aware spectrum cache works unchanged on the aerial-filled
        // matrices. After each refresh the first eval of a (link, beam)
        // pair recomputes the contraction on the CPU (ServeCpuMissEntry --
        // bit-identical to the plain CPU path modulo f32) and every
        // subsequent eval collapses to a hash hit in TryServeBatchEntry.
        // Only the per-eval WGSL GPU dispatch at the bottom is skipped.
        static const bool s_specStats = []() {
            const char* e = std::getenv("MEZ_PSD_DIAG");
            return e && e[0] == '1';
        }();
        static thread_local uint64_t aHit = 0, aMissNoLt = 0, aMissFill = 0;
        static thread_local double aFillSecs = 0.0;
        if (Ptr<Complex3DVector> hit = TryServeBatchEntry(channelMatrix,
                                                          longTerm,
                                                          inPsd,
                                                          numRb,
                                                          numRxPorts,
                                                          numTxPorts,
                                                          isReverse,
                                                          sWBeamHash,
                                                          uWBeamHash,
                                                          scalarPsdOk))
        {
            if (s_specStats && ((++aHit % 100000) == 0))
            {
                std::fprintf(stderr,
                             "[MEZ_SPEC_STATS] aerial hits=%llu missNoLt=%llu fills=%llu "
                             "fillTime=%.2f s\n",
                             (unsigned long long)aHit,
                             (unsigned long long)aMissNoLt,
                             (unsigned long long)aMissFill,
                             aFillSecs);
            }
            return hit;
        }
        if (s_specStats && !longTerm)
        {
            ++aMissNoLt;
        }
        MaybeCaptureBatchRbFreqs(inPsd, numRb);
        if (s_specStats && longTerm)
        {
            const auto t0 = std::chrono::steady_clock::now();
            auto r = ServeCpuMissEntry(channelMatrix,
                                       channelParams,
                                       longTerm,
                                       inPsd,
                                       delayT,
                                       sqrtVit,
                                       numRb,
                                       numRxPorts,
                                       numTxPorts,
                                       isReverse,
                                       sWBeamHash,
                                       uWBeamHash,
                                       scalarPsdOk,
                                       dopplerPhase);
            aFillSecs +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (r)
            {
                ++aMissFill;
            }
            return r;
        }
        return ServeCpuMissEntry(channelMatrix,
                                 channelParams,
                                 longTerm,
                                 inPsd,
                                 delayT,
                                 sqrtVit,
                                 numRb,
                                 numRxPorts,
                                 numTxPorts,
                                 isReverse,
                                 sWBeamHash,
                                 uWBeamHash,
                                 scalarPsdOk,
                                 dopplerPhase);
    }

    // Batched per-tick path: if UpdateChannel has already run
    // gen_spec_batch_kernel for this link with the current rb_freqs,
    // the chanSpct_unscaled is cached in m_gpuChanSpctMap and the
    // per-eval cost collapses to a hash lookup + per-PRB
    // sqrt(PSD[rb]) scale. Otherwise we either capture rb_freqs from
    // inPsd for the NEXT tick to pre-compute, or fall back to CPU /
    // the per-eval GPU dispatch below.
    if (Ptr<Complex3DVector> hit = TryServeBatchEntry(channelMatrix,
                                                      longTerm,
                                                      inPsd,
                                                      numRb,
                                                      numRxPorts,
                                                      numTxPorts,
                                                      isReverse,
                                                      sWBeamHash,
                                                      uWBeamHash,
                                                      scalarPsdOk))
    {
        return hit;
    }

    MaybeCaptureBatchRbFreqs(inPsd, numRb);

    // D-3b CPU-miss fill: compute + cache the contraction once so the
    // next eval of this (link, beam pair) hits the batch-entry path.
    if (Ptr<Complex3DVector> missFill = ServeCpuMissEntry(channelMatrix,
                                                          channelParams,
                                                          longTerm,
                                                          inPsd,
                                                          delayT,
                                                          sqrtVit,
                                                          numRb,
                                                          numRxPorts,
                                                          numTxPorts,
                                                          isReverse,
                                                          sWBeamHash,
                                                          uWBeamHash,
                                                          scalarPsdOk,
                                                          dopplerPhase))
    {
        return missFill;
    }

    // Env-gated (MEZ_GPU_SPEC=1) per-eval GPU dispatch; returns nullptr
    // when disabled or unavailable, and PRX then falls back to its CPU
    // GenSpec contraction.
    return DispatchPerEvalGpuSpec(channelMatrix,
                                  channelParams,
                                  delayT,
                                  sqrtVit,
                                  numRb,
                                  numRxPorts,
                                  numTxPorts,
                                  isReverse);
}

uint64_t
ThreeGppChannelModelWgpuMezzanine::HashFloatVector(const std::vector<float>& v)
{
    uint64_t h = 1469598103934665603ull;
    constexpr uint64_t kPrime = 1099511628211ull;
    for (float f : v)
    {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        h ^= bits;
        h *= kPrime;
    }
    return h;
}

uint64_t
ThreeGppChannelModelWgpuMezzanine::CanonicalBeamHash(const PhasedArrayModel::ComplexVector& v)
{
    return HashBeamBytesLikeAntenna(v);
}

uint64_t
ThreeGppChannelModelWgpuMezzanine::HashComplexVector(const PhasedArrayModel::ComplexVector& v)
{
    // FNV-1a 64-bit over the raw double pairs (re, im) of each
    // complex element. The PhasedArrayModel::ComplexVector is
    // backed by a contiguous valarray<complex<double>>, so we walk
    // GetValues() as a uint64_t* stream.
    uint64_t h = 1469598103934665603ull; // offset basis
    constexpr uint64_t kPrime = 1099511628211ull;
    const size_t n = v.GetSize();
    const auto& values = v.GetValues();
    const auto* raw = reinterpret_cast<const uint64_t*>(&values[0]);
    const size_t words = n * 2; // 2 doubles per complex<double>
    for (size_t i = 0; i < words; ++i)
    {
        h ^= raw[i];
        h *= kPrime;
    }
    return h;
}

ThreeGppChannelModelWgpuMezzanine::RefreshWorkspace*
ThreeGppChannelModelWgpuMezzanine::ReplayWorkspace() const
{
    if (m_replayWs && m_replayWsGen == m_rayGridGen)
    {
        return m_replayWs.get();
    }
    static const bool s_log = std::getenv("MEZ_REPLAY_LOG") != nullptr;
    static uint64_t s_builds = 0;
    auto ws = std::make_shared<RefreshWorkspace>();
    ws->gpu = m_wgpuChannel.get();
    if (!const_cast<ThreeGppChannelModelWgpuMezzanine*>(this)->CollectRefreshTopology(*ws))
    {
        m_replayWs.reset();
        return nullptr;
    }
    SelectParamTables(*ws);
    ws->skipLspCluster = true;
    const uint64_t maxBuf = ws->gpu->getMaxStorageBufferBindingSize();
    ws->effectiveBufCap = maxBuf == 0 ? (1ull << 31) : maxBuf;
    ws->sbNumRb = static_cast<uint32_t>(m_batchRbFreqs.size());
    ws->rbFreqsHash = HashFloatVector(m_batchRbFreqs);
    m_replayWs = std::move(ws);
    m_replayWsGen = m_rayGridGen;
    if (s_log)
    {
        std::fprintf(stderr,
                     "[MEZ_REPLAY] topology #%llu at t=%.4f (%zu links)\n",
                     (unsigned long long)++s_builds,
                     Simulator::Now().GetSeconds(),
                     m_replayWs->runtimeLinks.size());
    }
    return m_replayWs.get();
}

void
ThreeGppChannelModelWgpuMezzanine::MaterializeHostMatrices(
    const std::vector<uint64_t>& matrixKeys) const
{
    // Links the device holds the realization of, and whose host values are not
    // of it yet.
    std::unordered_set<uint64_t> wanted;
    for (const uint64_t key : matrixKeys)
    {
        const auto it = m_channelMatrixMap.find(key);
        if (it != m_channelMatrixMap.end() && m_deviceLinkKeys.contains(key) &&
            it->second->m_generatedTime == m_rayGridGen && !HostMatrixMaterialised(it->second))
        {
            wanted.insert(key);
        }
    }
#ifdef NS3_CU3GPPCHAN
    if (m_useAerialBackend)
    {
        // The generator's links: their filter above compares the WGSL grid
        // stamp, so they are selected again against the Aerial refresh.
        for (const uint64_t key : matrixKeys)
        {
            const auto it = m_channelMatrixMap.find(key);
            if (it != m_channelMatrixMap.end() && m_lastAerialRegenTime.has_value() &&
                it->second->m_generatedTime == *m_lastAerialRegenTime &&
                !HostMatrixMaterialised(it->second))
            {
                FillAerialHostValues(key);
            }
        }
        return;
    }
#endif
    if (wanted.empty() || m_useAerialBackend || !m_wgpuChannel)
    {
        return;
    }
    SLS_PHASE_SCOPE("Mez::MaterializeHostMatrices");
    auto* self = const_cast<ThreeGppChannelModelWgpuMezzanine*>(this);

    // The refresh's topology, with every link on its grid slot, restricted to
    // the wanted links; the cluster and ray kernels are not run, the matrix
    // kernel reads their resident output.
    RefreshWorkspace* replay = ReplayWorkspace();
    if (!replay)
    {
        return;
    }
    RefreshWorkspace& ws = *replay;
    // The resident cluster and ray state is the refresh's; the inputs the
    // matrix kernel reads beside it (panels, per-cell and per-terminal
    // small-scale parameters) are re-uploaded, as other dispatches reuse their
    // buffers between refreshes.
    UploadSmallScaleInputs(ws);
    ws.forceMatReadback = true;
    ws.suppressMatReadback = false;
    const uint64_t maxBuf = ws.gpu->getMaxStorageBufferBindingSize();
    ws.effectiveBufCap = maxBuf == 0 ? (1ull << 31) : maxBuf;
    ws.sbNumRb = static_cast<uint32_t>(m_batchRbFreqs.size());
    ws.rbFreqsHash = HashFloatVector(m_batchRbFreqs);

    auto& matFlat = g_mezScratch.matFlat;
    for (const auto& [antKey, bucketLinkIdxs] : ws.bucketMap)
    {
        std::vector<size_t> idxs;
        for (const size_t rl : bucketLinkIdxs)
        {
            if (wanted.contains(ws.runtimeLinks[rl].matrixKey))
            {
                idxs.push_back(rl);
            }
        }
        if (idxs.empty())
        {
            continue;
        }
        BucketWorkspace bw;
        bw.bSSize = antKey.first;
        bw.bUSize = antKey.second;
        bw.nBucketLinks = static_cast<uint32_t>(idxs.size());
        bw.bucketLinkIdxs = &idxs;
        self->PrepareBucket(ws, bw);
        self->GenerateMatricesAndLongTerm(ws, bw);

        const size_t perPage = size_t(bw.bUSize) * bw.bSSize;
        for (uint32_t bi = 0; bi < bw.nBucketLinks; ++bi)
        {
            const auto& ctx = ws.runtimeLinks[idxs[bi]];
            const auto matIt = m_channelMatrixMap.find(ctx.matrixKey);
            if (matIt == m_channelMatrixMap.end())
            {
                continue;
            }
            ChannelMatrix* matrix = PeekPointer(matIt->second);
            const size_t linkBase = bi * bw.perLinkMatLen;
            const size_t linkCells = perPage * matrix->m_channel.GetNumPages();
            if (matrix->m_channel.GetNumRows() != bw.bUSize ||
                matrix->m_channel.GetNumCols() != bw.bSSize ||
                linkBase + linkCells > matFlat.size())
            {
                continue;
            }
            const std::complex<float>* src = matFlat.data() + linkBase;
            std::complex<double>* dst = matrix->m_channel.GetPagePtr(0);
            for (size_t k = 0; k < linkCells; ++k)
            {
                dst[k] = std::complex<double>(src[k].real(), src[k].imag());
            }
            m_matValuesFilled[ctx.matrixKey] = matrix->m_generatedTime;
        }
    }
}

std::vector<float>
ThreeGppChannelModelWgpuMezzanine::ComputeBeamPairSweepOnDevice(
    const std::vector<uint64_t>& linkKeys,
    const std::vector<std::vector<double>>& delays,
    const std::vector<PhasedArrayModel::ComplexVector>& txW,
    const std::vector<PhasedArrayModel::ComplexVector>& rxW,
    Ptr<const SpectrumValue> txPsd,
    uint32_t uPorts,
    const std::vector<PhasedArrayModel::ComplexVector>& doppler,
    std::vector<bool>& served,
    const std::vector<uint32_t>* sPortOf,
    const std::vector<uint32_t>* uPortOf) const
{
    served.assign(linkKeys.size(), false);
    const bool ports = sPortOf && uPortOf;
    if (ports)
    {
        uPorts = 1;
    }
#ifdef NS3_CU3GPPCHAN
    if (m_useAerialBackend)
    {
        return AerialBeamPairSweepOnDevice(linkKeys,
                                           delays,
                                           txW,
                                           rxW,
                                           txPsd,
                                           uPorts,
                                           doppler,
                                           served,
                                           sPortOf,
                                           uPortOf);
    }
#endif
    SlsChanDataPlane* plane = DataPlane();
    if (!plane || m_useAerialBackend || !m_wgpuChannel || linkKeys.empty() || txW.empty() ||
        rxW.empty() || !txPsd || delays.size() != linkKeys.size())
    {
        return {};
    }
    // The device serves the links whose realization its grid holds.
    std::unordered_map<uint64_t, size_t> pOfKey;
    for (size_t p = 0; p < linkKeys.size(); ++p)
    {
        const auto it = m_channelMatrixMap.find(linkKeys[p]);
        if (it != m_channelMatrixMap.end() && m_deviceLinkKeys.contains(linkKeys[p]) &&
            it->second->m_generatedTime == m_rayGridGen)
        {
            pOfKey.emplace(linkKeys[p], p);
        }
    }
    if (pOfKey.empty())
    {
        return {};
    }
    const uint32_t sE = txW[0].GetSize();
    const uint32_t uE = rxW[0].GetSize();
    if (sE == 0 || uE == 0 || uPorts == 0 || (uE % uPorts) != 0)
    {
        return {};
    }
    SLS_PHASE_SCOPE("Mez::BeamPairSweepOnDevice");
    auto* self = const_cast<ThreeGppChannelModelWgpuMezzanine*>(this);

    RefreshWorkspace* replay = ReplayWorkspace();
    if (!replay)
    {
        return {};
    }
    RefreshWorkspace& ws = *replay;
    UploadSmallScaleInputs(ws);
    ws.forceMatReadback = false;
    ws.suppressMatReadback = true;
    const uint64_t maxBuf = ws.gpu->getMaxStorageBufferBindingSize();
    ws.effectiveBufCap = maxBuf == 0 ? (1ull << 31) : maxBuf;
    ws.sbNumRb = static_cast<uint32_t>(m_batchRbFreqs.size());
    ws.rbFreqsHash = HashFloatVector(m_batchRbFreqs);

    // The sweep's weights fix the bucket and orientation (site on the
    // columns); links of another bucket are left to the caller.
    std::vector<size_t> idxs;
    for (const auto& [antKey, bucketLinkIdxs] : ws.bucketMap)
    {
        if (antKey.first != sE || antKey.second != uE)
        {
            continue;
        }
        for (const size_t rl : bucketLinkIdxs)
        {
            if (pOfKey.contains(ws.runtimeLinks[rl].matrixKey))
            {
                idxs.push_back(rl);
            }
        }
    }
    if (idxs.empty())
    {
        return {};
    }

    const uint32_t numRb = txPsd->GetValuesN();
    auto sbit = txPsd->ConstBandsBegin();
    const double f0 = sbit->fc;
    std::vector<float> rbfRel(numRb);
    for (uint32_t rb = 0; rb < numRb; ++rb, ++sbit)
    {
        rbfRel[rb] = static_cast<float>(sbit->fc - f0);
    }
    std::vector<std::complex<float>> txwFlat;
    for (const auto& w : txW)
    {
        if (w.GetSize() != sE)
        {
            return {};
        }
        for (uint32_t e = 0; e < sE; ++e)
        {
            txwFlat.emplace_back(float(w[e].real()), float(w[e].imag()));
        }
    }
    std::vector<std::complex<float>> rxwFlat;
    for (const auto& w : rxW)
    {
        if (w.GetSize() != uE)
        {
            return {};
        }
        for (uint32_t e = 0; e < uE; ++e)
        {
            rxwFlat.emplace_back(float(w[e].real()), float(w[e].imag()));
        }
    }
    const uint32_t nTx = static_cast<uint32_t>(txW.size());
    const uint32_t nRx = static_cast<uint32_t>(rxW.size());
    std::vector<float> powers(linkKeys.size() * nTx * nRx, 0.0f);
    bool ok = true;

    BucketWorkspace bw;
    bw.bSSize = sE;
    bw.bUSize = uE;
    bw.nBucketLinks = static_cast<uint32_t>(idxs.size());
    bw.bucketLinkIdxs = &idxs;
    bw.afterChunkMatrices = [&](uint32_t chunkStart, uint32_t chunkLen) {
        std::vector<std::array<uint32_t, 4>> meta;
        std::vector<float> delayFlat;
        std::vector<std::complex<float>> dopFlat;
        std::vector<size_t> pOfPair;
        for (uint32_t i = 0; i < chunkLen; ++i)
        {
            const size_t p = pOfKey.at(ws.runtimeLinks[idxs[chunkStart + i]].matrixKey);
            const uint32_t nClus = std::min<uint32_t>(delays[p].size(), SlsChanWgpu::kMatMaxPages);
            meta.push_back(
                {uint32_t(size_t(i) * bw.perLinkMatLen), uint32_t(delayFlat.size() / 2), nClus, 0});
            for (uint32_t cl = 0; cl < nClus; ++cl)
            {
                const double d = delays[p][cl];
                const double t = (f0 - m_frequency) * d;
                delayFlat.push_back(float(t - std::floor(t)));
                delayFlat.push_back(float(d));
                const std::complex<double> dp = (p < doppler.size() && cl < doppler[p].GetSize())
                                                    ? doppler[p][cl]
                                                    : std::complex<double>(1.0, 0.0);
                dopFlat.emplace_back(float(dp.real()), float(dp.imag()));
            }
            pOfPair.push_back(p);
        }
        const auto out = ports ? plane->pairSweepPorts(chunkLen,
                                                       nTx,
                                                       nRx,
                                                       numRb,
                                                       sE,
                                                       uE,
                                                       *sPortOf,
                                                       *uPortOf,
                                                       meta,
                                                       nullptr,
                                                       delayFlat,
                                                       rbfRel,
                                                       txwFlat,
                                                       rxwFlat,
                                                       dopFlat)
                               : plane->pairSweepDeviceH(chunkLen,
                                                         nTx,
                                                         nRx,
                                                         numRb,
                                                         sE,
                                                         uE,
                                                         uPorts,
                                                         meta,
                                                         delayFlat,
                                                         rbfRel,
                                                         txwFlat,
                                                         rxwFlat,
                                                         dopFlat);
        if (out.size() != size_t(chunkLen) * nTx * nRx)
        {
            ok = false;
            return;
        }
        for (uint32_t i = 0; i < chunkLen; ++i)
        {
            std::copy_n(out.begin() + size_t(i) * nTx * nRx,
                        size_t(nTx) * nRx,
                        powers.begin() + pOfPair[i] * nTx * nRx);
            served[pOfPair[i]] = true;
        }
    };
    self->PrepareBucket(ws, bw);
    self->GenerateMatricesAndLongTerm(ws, bw);
    if (!ok)
    {
        served.assign(linkKeys.size(), false);
        return {};
    }
    return powers;
}

} // namespace ns3
