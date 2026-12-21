// This is an AI translated version of the original Nvidia source for GPU compute,
// but ported to WGPU for cross-platform support
// https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/testBenches/chanModels/src/sls_chan_src/sls_chan_large_scale_GPU.cu

#ifndef THREE_GPP_CHANNEL_MODEL_WGPU_H
#define THREE_GPP_CHANNEL_MODEL_WGPU_H
#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// HDF5 include (optional, conditional on SLS_CHAN_HDF5)
#ifdef SLS_CHAN_HDF5
#include <H5Cpp.h>
#endif

#include "sls-chan-data-plane.h"

#include <webgpu/webgpu.hpp> // C++ wrapper around webgpu.h

// -----------------------------------------------------------------------------
// Debug logging -- disabled by default, opt in with `SLS_DEBUG=1` in the
// environment. Use SLS_LOG(fmt, ...) for printf-style messages; SLS_CERR
// and SLS_COUT for stream-style. None of these produce any output unless
// SLS_DEBUG is set to a non-empty, non-"0" value at process start.
// -----------------------------------------------------------------------------
inline bool
slsDebugEnabled()
{
    static const bool v = []() {
        const char* e = std::getenv("SLS_DEBUG");
        return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

#define SLS_LOG(...)                                                                               \
    do                                                                                             \
    {                                                                                              \
        if (slsDebugEnabled())                                                                     \
        {                                                                                          \
            std::fprintf(stderr, __VA_ARGS__);                                                     \
        }                                                                                          \
    } while (0)

#define SLS_CERR                                                                                   \
    if (!slsDebugEnabled())                                                                        \
    {                                                                                              \
    }                                                                                              \
    else                                                                                           \
        std::cerr
#define SLS_COUT                                                                                   \
    if (!slsDebugEnabled())                                                                        \
    {                                                                                              \
    }                                                                                              \
    else                                                                                           \
        std::cout

// -----------------------------------------------------------------------------
// Plain-old-data structs that map exactly to the WGSL struct layouts.
// alignas values mirror the WGSL std430 rules.
//
// These live in ns3::slswgpu rather than the global namespace because three of
// them (CellParam, UtParam, LinkParams) share a name with a public cu3gppchan
// API struct of a *different* layout (e.g. this CellParam is 80 B, the
// cu3gppchan one is 56 B). With MEZ_BACKEND=aerial both libspectrum and
// libchanModels are loaded into one process, so identically-mangled weak
// instantiations such as std::vector<CellParam>::_M_realloc_insert exist in
// both. The dynamic linker interposes a single definition process-wide, so the
// 80-byte push_back could run against a 56-byte vector inside libchanModels and
// desynchronise its size(). Namespacing changes the mangled names and keeps the
// two ABIs apart. The using-declarations after the block preserve the
// unqualified spellings that the rest of the WebGPU back-end uses.
// -----------------------------------------------------------------------------

namespace ns3
{
namespace slswgpu
{

struct alignas(16) Vec3f
{
    float x, y, z, _p;
};

// -- Large-scale CellParam / UtParam ------------------------------------------
// Used by calLinkParam (bindings 7 & 8 in cal_link_param_kernel).
// Layout MUST match the WGSL `CellParam` struct exactly. Per the WGSL spec,
// `vec3<f32>` has alignment 16 *but size 12* -- i.e. the next field can start
// 12 bytes after a vec3 begins, not 16. So we model vec3 with `float[3]` and
// insert explicit padding before each one to satisfy alignment. Total struct
// size is 80 bytes.
struct alignas(16) CellParam
{
    uint32_t cid;                       // 0
    uint32_t siteId;                    // 4
    uint32_t _pad_a[2];                 // 8  -- pad to 16 for `loc`
    float loc[3];                       // 16-27 (vec3<f32>, 12 bytes)
    uint32_t antPanelIdx;               // 28 -- fits in the implicit-pad slot
    float antPanelOrientation[3];       // 32-43 (vec3<f32>, 12 bytes)
    uint32_t monostaticInd;             // 44
    uint32_t _pad1;                     // 48
    uint32_t _pad2;                     // 52
    uint32_t secondAntPanelIdx;         // 56
    uint32_t _pad_b;                    // 60 -- pad to 64 for next vec3
    float secondAntPanelOrientation[3]; // 64-75
    // alignas(16) pads to 80
};

static_assert(sizeof(CellParam) == 80, "CellParam size must match WGSL layout (80 B)");
static_assert(offsetof(CellParam, loc) == 16, "CellParam.loc must be at offset 16");
static_assert(offsetof(CellParam, antPanelIdx) == 28, "CellParam.antPanelIdx offset 28");
static_assert(offsetof(CellParam, antPanelOrientation) == 32, "antPanelOrientation offset 32");
static_assert(offsetof(CellParam, monostaticInd) == 44, "monostaticInd offset 44");
static_assert(offsetof(CellParam, secondAntPanelIdx) == 56, "secondAntPanelIdx offset 56");
static_assert(offsetof(CellParam, secondAntPanelOrientation) == 64,
              "secondAntPanelOrientation offset 64");

struct alignas(16) UtParam
{
    Vec3f loc;
    float d_2d_in;
    uint32_t outdoor_ind;
    float o2i_penetration_loss;
    float _p;
    // add remaining large-scale fields from sls_chan.cuh here
};

// -- Small-scale CellParam / UtParam ------------------------------------------
// Used by calClusterRay / generateCIR / generateCFR (bindings 23 & 24).
// Layout MUST match the WGSL SspCellParam / SspUtParam structs. The
// element stride for arrays of these in storage buffers is 32 / 48 B in
// the running wgpu-native implementation (16-byte structure stride). The
// WGSL structs include explicit trailing padding to land at that stride;
// the host structs use `alignas(16)` to do the same.
struct alignas(16) CellParamSS
{
    uint32_t antPanelIdx;
    float antPanelOrientation[3]; // [theta_tilt, phi_tilt, zeta_offset]
    uint32_t _pad0;
};

static_assert(sizeof(CellParamSS) == 32, "CellParamSS must be 32 bytes to match WGSL stride");

struct alignas(16) UtParamSS
{
    uint32_t antPanelIdx;
    uint32_t outdoor_ind;         // 1 = outdoor, 0 = indoor (O2I)
    float antPanelOrientation[3]; // [theta_tilt, phi_tilt, zeta_offset]
    float velocity[3];
    uint32_t _pad0;
    float scX;         ///< terminal x (m), where the small-scale fields are sampled
    float scY;         ///< terminal y (m)
    uint32_t scRegion; ///< field region of the terminal (floor of an O2I terminal)
};

static_assert(sizeof(UtParamSS) == 48, "UtParamSS must be 48 bytes to match WGSL stride");

// -- Large-scale LinkParams ----------------------------------------------------
struct LinkParamsHdf5
{
    uint32_t cid; ///< Serving cell (sector) ID
    float d2d;
    float d2d_in;
    float d2d_out;
    float d3d;
    float d3d_in;
    float d3d_out;
    float phi_LOS_AOD;
    float theta_LOS_ZOD;
    float phi_LOS_AOA;
    float theta_LOS_ZOA;
    uint32_t losInd;
    float pathloss;
    float SF;
    float K;
    float DS;
    float ASD;
    float ASA;
    float mu_lgZSD;
    float sigma_lgZSD;
    float mu_offset_ZOD;
    float ZSD;
    float ZSA;
    float delta_tau;
};

static_assert(sizeof(LinkParamsHdf5) == 96, "LinkParamsHdf5 size mismatch");

// -- Large-scale LinkParams --------
//       (phi/theta field order swapped, ZSD/ZSA at the end).
//       Two layouts are intentionally kept separate - this one is written by
//       calLinkParam and read back via readLinkParams.
struct LinkParams
{
    float d2d, d2d_in, d2d_out, d3d;
    float d3d_in, d3d_out;
    float phi_LOS_AOD, phi_LOS_AOA;
    float theta_LOS_ZOD, theta_LOS_ZOA;
    uint32_t losInd;
    float pathloss;
    float SF, K, DS, ASD, ASA, ZSD, ZSA;
    float mu_lgZSD, sigma_lgZSD, mu_offset_ZOD, _pad;
};

struct alignas(16) RngState
{
    uint32_t s0, s1, s2, s3;
};

// -- Large-scale uniforms / config structs -------------------------------------

struct LinkParamUniforms
{
    float maxX, minX, maxY, minY;
    uint32_t nSite, nUT, nSectorPerSite;
    uint32_t updatePL, updateAllLSPs, updateLosState, updateOptionalPL;
    int32_t nX, nY;
    uint32_t nearestLsp; ///< 1 = nearest-pixel CRN sampling (independent LSP draws)
    uint32_t sparse;     ///< 1 = the slots come from the link table (SlotDescGpu)
    uint32_t lspSeed;    ///< run seed of the spatially consistent large-scale fields
    /// Correlation distance (m) of each random field (LOS 0-7, NLOS 8-14,
    /// O2I 15-21).
    float crnCorr[24];
};

static_assert(sizeof(LinkParamUniforms) == 160, "LinkParamUniforms size mismatch with WGSL");

// Binding 9  -- sys_config (large-scale kernel)
struct SystemLevelConfigGPU
{
    uint32_t scenario;
    uint32_t enable_propagation_delay;
    uint32_t o2i_bldg;
    uint32_t o2i_car;
    float force_los_indoor;  // -1.0 = use formula
    float force_los_outdoor; // -1.0 = use formula
    float _p2[2];
};

static_assert(sizeof(SystemLevelConfigGPU) == 32, "SystemLevelConfigGPU size mismatch");

// Binding 10 -- sim_config (large-scale kernel)
struct SimConfigGPU
{
    float center_freq_hz;
    float _p0, _p1, _p2;
};

struct CmnLinkParamsGPU
{
    float sqrtCorrMatLos[49];  // 7x7 lower-triangular Cholesky
    float sqrtCorrMatNlos[36]; // 6x6
    float sqrtCorrMatO2i[36];  // 6x6
    float mu_K[4], sigma_K[4];
    float mu_lgDS[4], sigma_lgDS[4];
    float mu_lgASD[4], sigma_lgASD[4];
    float mu_lgASA[4], sigma_lgASA[4];
    float mu_lgZSA[4], sigma_lgZSA[4];
    float mu_lgDT[4], sigma_lgDT[4];
    float lgfc;
    float _pad[2];
};

// -- Small-scale structs -------------------------------------------------------
// MAX_CLUSTERS=20, MAX_RAYS=20 -- must match WGSL constants

static constexpr uint32_t MAX_CLUSTERS = 20;
static constexpr uint32_t MAX_RAYS = 20;

// Exact host-side mirror of WGSL `ClusterParams`.
// IMPORTANT: per-ray data (phinm*, thetanm*, xpr, randomPhases)
// lives in separate GPU buffers and is NOT part of this struct.
struct ClusterParamsGpu
{
    uint32_t nCluster;
    uint32_t nRayPerCluster;
    float delays[MAX_CLUSTERS];
    float powers[MAX_CLUSTERS];
    uint32_t strongest2clustersIdx[2];
    float phinAoA[MAX_CLUSTERS];
    float phinAoD[MAX_CLUSTERS];
    float thetanZOA[MAX_CLUSTERS];
    float thetanZOD[MAX_CLUSTERS];
};

static_assert(sizeof(ClusterParamsGpu) == 496,
              "ClusterParamsGpu must match WGSL ClusterParams layout");

struct ActiveLink
{
    uint32_t cid;
    uint32_t uid;
    uint32_t linkIdx;
    uint32_t lspReadIdx;
    uint32_t cirCoeOffset;       // element offset into flat cirCoe buffer
    uint32_t cirNormDelayOffset; // element offset into flat cirNormDelay buffer
    uint32_t cirNtapsOffset;     // element offset into flat cirNtaps buffer
    uint32_t freqChanPrbgOffset; // element offset into flat freqChanPrbg buffer
};

// Binding 20 -- uni_sim (small-scale kernels)
// Fields must be in exactly this order and with these types to match WGSL.
struct SmallScaleSimConfig
{
    float scSpacingHz;                // +0   sc_spacing_hz
    uint32_t fftSize;                 // +4   fft_size
    uint32_t nPrb;                    // +8   n_prb
    uint32_t nPrbg;                   // +12  n_prbg
    uint32_t nSnapshotPerSlot;        // +16  n_snapshot_per_slot
    uint32_t enablePropagationDelay;  // +20
    uint32_t disableSmallScaleFading; // +24
    uint32_t disablePlShadowing;      // +28
    uint32_t optionalCfrDim;          // +32
    float lambda0;                    // +36
    float _pad0;                      // +40
    float _pad1;                      // +44
}; // = 48 bytes

static_assert(sizeof(SmallScaleSimConfig) == 48,
              "SmallScaleSimConfig size mismatch vs WGSL uni_sim");

// Binding 21 -- uni_sys (small-scale kernels)
// This is NOT the same struct as SystemLevelConfigGPU (binding 9).
struct SmallScaleSysConfig
{
    uint32_t enablePropagationDelay;  // +0
    uint32_t disableSmallScaleFading; // +4
    uint32_t disablePlShadowing;      // +8
    uint32_t _pad0;                   // +12
}; // = 16 bytes

static_assert(sizeof(SmallScaleSysConfig) == 16,
              "SmallScaleSysConfig size mismatch vs WGSL uni_sys");

// Binding 2 in calClusterRay / generateCIR.
// Must match WGSL struct SsCmnParams exactly (520 bytes, no extra padding).
struct SsCmnParams
{
    float mu_lgDS[3];
    float sigma_lgDS[3];
    float mu_lgASD[3];
    float sigma_lgASD[3];
    float mu_lgASA[3];
    float sigma_lgASA[3];
    float mu_lgZSA[3];
    float sigma_lgZSA[3];
    float mu_K[3];
    float sigma_K[3];
    float r_tao[3];
    float mu_XPR[3];
    float sigma_XPR[3];
    uint32_t nCluster[3];
    uint32_t nRayPerCluster[3];
    float C_DS[3];
    float C_ASD[3];
    float C_ASA[3];
    float C_ZSA[3];
    float xi[3];
    float C_phi_LOS, C_phi_NLOS, C_phi_O2I;
    float C_theta_LOS, C_theta_NLOS, C_theta_O2I;
    float lgfc;
    float lambda_0;
    float mu_lgDT[3];    // mean of log10(delta_tau) by scenario (NLOS=0, LOS=1, O2I=2)
    float sigma_lgDT[3]; // stddev of log10(delta_tau) by scenario
    uint32_t raysInSubCluster0[10];
    uint32_t raysInSubCluster1[10];
    uint32_t raysInSubCluster2[10];
    uint32_t raysInSubClusterSizes[3];
    uint32_t nSubCluster, nUeAnt, nBsAnt;
    float RayOffsetAngles[20];
};

// AntPanelConfigGPU: layout must match WGSL `AntPanelConfig` (64 bytes).
// The previous version had two trailing u32 pads (68 bytes), which made the
// UE panel (index 1) read with a 4-byte shift -- the GPU saw nUtAnt = 0 and
// silently skipped the UE-antenna loop in calc_los_coeff / calc_ray_coeff,
// producing zero CIR for every link.
struct AntPanelConfigGPU
{
    uint32_t nAnt;
    uint32_t antModel;       // 0=isotropic, 1=directional, 2=direct pattern
    uint32_t antSize[5];     // Mg, Ng, M, N, P
    float antSpacing[4];     // dgh, dgv, dh, dv
    float antPolarAngles[2]; // roll angle first/second polarization
    uint32_t thetaOffset;    // offset into flat antTheta buffer (181 entries per panel)
    uint32_t phiOffset;      // offset into flat antPhi buffer   (360 entries per panel)
    float bearingDeg;        // panel bearing (alpha) in degrees; rotates the
                             // azimuth before the directional pattern lookup
    float gMax;              // element boresight gain G_E,max (dBi) per TR 38.901
                             // Table 7.3-1 (OUTDOOR 8 / INDOOR 5). Replaces the
                             // WGSL's formerly hardcoded GMAX const.
    float aMaxCombined;      // combined-attenuation clamp A_max (dB) (OUTDOOR 30 /
                             // INDOOR 25). Replaces the WGSL's hardcoded 30.
    float downtiltDeg;       // panel downtilt (beta) in degrees; applied in the
                             // TR 38.901 7.1-4 rotation of element positions.
                             // (was pad0; repurposed, struct stays 80 B)
    float pad1;              // padding
};

static_assert(sizeof(AntPanelConfigGPU) == 80, "AntPanelConfigGPU must be 80 B (WGSL stride)");

// Spatial-consistency drift entry (WGSL DriftEntry): per-cluster mean-angle
// deltas (degrees) applied to the preserved packed per-ray angles of one
// link (TR 38.901 7.6.3.2 procedure A).
struct DriftEntryGpu
{
    uint32_t linkIdx;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
    float dAOA[20];
    float dAOD[20];
    float dZOA[20];
    float dZOD[20];
};

static_assert(sizeof(DriftEntryGpu) == 336, "DriftEntryGpu must match the WGSL stride");

/// Marks a slot of the link table that holds no link (WGSL SLOT_DEAD).
constexpr uint32_t kSlotDead = 0xFFFFFFFFu;
/// Marks a site without a correlated random field (WGSL CRN_NONE).
constexpr uint32_t kCrnNone = 0xFFFFFFFFu;
/// Marks a slot without a host shadow fading variate (WGSL NO_SF_VARIATE).
constexpr float kNoSfVariate = 1e30f;

/**
 * One entry of the link table (WGSL SlotDesc). The large-scale, cluster and
 * drift kernels index their per-link buffers by slot; the table says which
 * site and terminal a slot holds, which correlated random field its
 * large-scale parameters come from, and how its transmitter moves.
 */
struct SlotDescGpu
{
    uint32_t site{kSlotDead}; //!< cell index of the transmitter, kSlotDead for an empty slot
    uint32_t ut{0};           //!< terminal index of the receiver
    uint32_t crn{kCrnNone};   //!< random-field index of the site, kCrnNone to hash per link
    uint32_t seed{0};         //!< per-link seed of the hashed large-scale draws
    float txLoc[4]{};         //!< transmitter position; used when txLoc[3] > 0.5 (wraparound)
    /// Transmitter velocity (m/s) in [0..2], zero for a base station; [3] holds
    /// the variate of the shadow fading applied to the link (see
    /// ThreeGppChannelModel::GetAppliedShadowingVariate), kNoSfVariate if none
    float vTx[4]{0.0f, 0.0f, 0.0f, kNoSfVariate};
};

static_assert(sizeof(SlotDescGpu) == 48, "SlotDescGpu must match the WGSL stride");

} // namespace slswgpu
} // namespace ns3

// Re-export the WGSL mirror structs under their unqualified names. This keeps
// the back-end sources unchanged while the types themselves keep their
// ns3::slswgpu identity (and therefore their distinct mangled names).
using ns3::slswgpu::ActiveLink;
using ns3::slswgpu::AntPanelConfigGPU;
using ns3::slswgpu::CellParam;
using ns3::slswgpu::CellParamSS;
using ns3::slswgpu::ClusterParamsGpu;
using ns3::slswgpu::CmnLinkParamsGPU;
using ns3::slswgpu::DriftEntryGpu;
using ns3::slswgpu::kCrnNone;
using ns3::slswgpu::kNoSfVariate;
using ns3::slswgpu::kSlotDead;
using ns3::slswgpu::LinkParams;
using ns3::slswgpu::LinkParamsHdf5;
using ns3::slswgpu::LinkParamUniforms;
using ns3::slswgpu::MAX_CLUSTERS;
using ns3::slswgpu::MAX_RAYS;
using ns3::slswgpu::RngState;
using ns3::slswgpu::SimConfigGPU;
using ns3::slswgpu::SlotDescGpu;
using ns3::slswgpu::SmallScaleSimConfig;
using ns3::slswgpu::SmallScaleSysConfig;
using ns3::slswgpu::SsCmnParams;
using ns3::slswgpu::SystemLevelConfigGPU;
using ns3::slswgpu::UtParam;
using ns3::slswgpu::UtParamSS;
using ns3::slswgpu::Vec3f;

// -----------------------------------------------------------------------------
// String helper for v24 WGPUStringView
// WGPU_STRLEN = SIZE_MAX -> null-terminated, compute length internally
// -----------------------------------------------------------------------------
static inline WGPUStringView
sv(const char* s)
{
    return {s, WGPU_STRLEN};
}

// -----------------------------------------------------------------------------
class SlsChanWgpu : public ns3::SlsChanDataPlane
{
  public:
    SlsChanWgpu();

    /**
     * Destroy the buffers this instance created: the wrapper handles do not
     * release themselves, and the shared device outlives every instance.
     */
    ~SlsChanWgpu() override;

    // Upload topology/config once (or whenever it changes).
    // `nSectorPerSite` is the number of sector cells per radio site; the
    // total number of sites (used to size per-site buffers in
    // `generateCRN`) is computed as `cells.size() / nSectorPerSite`.
    // Defaults to 3 to preserve the Phase-1 calibration harness's prior
    // behaviour; the ThreeGppChannelModel batch back-end passes 1.
    void uploadCellParams(const std::vector<CellParam>& cells, uint32_t nSectorPerSite = 3);
    void uploadUtParams(const std::vector<UtParam>& uts);

    /**
     * Set the link table of the next refresh. With sparse = false the slots
     * are the dense site x terminal grid (slot = site * nUT + ut) and the
     * table is optional: it only carries per-link transmitter positions, which
     * wraparound needs because a wrapped link's geometry is not a property of
     * its cell; an empty table keeps every cell's own position. With sparse =
     * true the table lists every slot, the kernels run over table.size()
     * slots, and the per-link buffers keep their contents when they grow, so
     * a slot keeps its realization while its link lives. Call BEFORE
     * calLinkParam.
     *
     * @param table the slots
     * @param sparse whether the table replaces the dense grid
     */
    void setSlotTable(const std::vector<SlotDescGpu>& table, bool sparse);

    /**
     * Set how many correlated random fields generateCRN draws. Zero (the
     * default) draws one per site; a sparse table that sends some sites to
     * the per-link hash sets the number of the others.
     *
     * @param n number of random-field sites, or 0 for one per site
     */
    void setCrnSiteCount(uint32_t n)
    {
        crnSiteCount_ = n;
    }

    /**
     * Let sites share random fields: fieldOf[site] is the field of each
     * random-field site (the index the link kernel looks up), so that the cells
     * of one physical site draw their large-scale parameters together, as the
     * CPU model does when the channel condition model gives them one site key.
     * An empty map gives every site its own field.
     *
     * @param fieldOf field of each random-field site
     */
    void setCrnFieldMap(std::vector<uint32_t> fieldOf)
    {
        crnFieldOf_ = std::move(fieldOf);
    }

    // Override the system-level config that calLinkParam would otherwise
    // lazily initialise to "UMa / formula LOS / no O2I". Pass force_los_*
    // as 1.0 to force LOS for that UT class, 0.0 to force NLOS, or
    // -1.0 to use the TR 38.901 LOS-probability formula. Call this
    // BEFORE calLinkParam; subsequent calls overwrite the buffer.
    void setSystemLevelConfig(uint32_t scenario,
                              uint32_t enablePropagationDelay,
                              uint32_t o2iBldg,
                              uint32_t o2iCar,
                              float forceLosIndoor,
                              float forceLosOutdoor);

    // Override the GPU's sim-level center frequency. calLinkParam will
    // otherwise lazily initialise this to 3.5 GHz. Call BEFORE
    // calLinkParam if you want path-loss to use a different fc.
    // The value is also cached and emitted into the HDF5 file by
    // `saveSlsChanToHdf5`.
    void setCenterFrequencyHz(float centerFreqHz);

    // Check if running in GPU mode (always true now)
    bool isCpuOnlyMode() const
    {
        return false;
    }

    // Upload small-scale cell/UT params (different layout from large-scale)
    void uploadCellParamsSS(const std::vector<CellParamSS>& cells);
    void uploadUtParamsSS(const std::vector<UtParamSS>& uts);

    // Upload antenna configs + flat theta/phi tables (call once after topology)
    void uploadAntPanelConfigs(const std::vector<AntPanelConfigGPU>& configs,
                               const std::vector<float>& antThetaFlat,
                               const std::vector<float>& antPhiFlat);

    // Upload CmnLinkParams extended with small-scale fields
    void uploadCmnLinkParamsSmallScale(const SsCmnParams& cmn);

    // Spatial-consistency drift (TR 38.901 7.6.3.2 procedure A):
    // uploadClusterSkipMask marks links whose realization calClusterRay
    // must preserve (1 entry per nSite*nUT grid slot); writeClusterParams
    // overwrites one link's cluster-level data with host-drifted values;
    // driftPackedAngles shifts the preserved per-ray angles by per-cluster
    // deltas on the GPU.
    void uploadClusterSkipMask(const std::vector<uint32_t>& mask);
    void writeClusterParams(uint32_t linkIdx, const ClusterParamsGpu& cp);
    void driftPackedAngles(const std::vector<DriftEntryGpu>& entries);
    // Write ns-3 channel-condition LOS states into LinkParams.losInd so the
    // GPU fading matches the CPU pathloss condition. Call BEFORE calLinkParam
    // and pass updateLos=false there.
    void uploadLosOverride(const std::vector<uint32_t>& losInd);

    // Upload the large-scale LSP draw parameters (mu/sigma per condition
    // slot [0]=LOS, [1]=NLOS, [2]=O2I, the sqrt cross-correlation
    // matrices, and lgfc) used by cal_link_param_kernel. Replaces the
    // hardcoded UMa/identity defaults that calLinkParam installs lazily
    // when nothing was uploaded. Call before calLinkParam.
    void uploadCmnLinkParams(const CmnLinkParamsGPU& cl);

    constexpr int32_t nSite()
    {
        return nSite_;
    }

    constexpr int32_t nX()
    {
        return nX_;
    }

    constexpr int32_t nY()
    {
        return nY_;
    }

    ///////////////////////////////
    //// Large-scale pipeline
    ///////////////////////////////
    void generateCRN(float maxX,
                     float minX,
                     float maxY,
                     float minY,
                     const float corrDistsLos[8],
                     const float corrDistsNlos[7],
                     const float corrDistsO2i[7]);

    /**
     * Independent LSP draws (no inter-UE spatial consistency): the link
     * kernel samples the nearest CRN pixel instead of interpolating.
     * @param v true for independent draws
     */
    /**
     * Draw the cluster and ray variables of new realizations from spatially
     * correlated fields sampled at the terminal (TR 38.901 Sec. 7.6.3.1),
     * instead of a stream per link.
     * @param on whether the fields are used
     * @param corrLos correlation distance of LOS links (m)
     * @param corrNlos correlation distance of NLOS links (m)
     * @param corrO2i correlation distance of O2I links (m)
     */
    void setSmallScaleFields(bool on, float corrLos, float corrNlos, float corrO2i)
    {
        smallScaleFields_ = on;
        smallScaleCorr_ = {corrLos, corrNlos, corrO2i};
    }

    void setIndependentLsp(bool v)
    {
        independentLsp_ = v;
    }

    void calLinkParam(uint32_t nSite,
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
                      int32_t nY);

    std::vector<LinkParams> readLinkParams(uint32_t nSite, uint32_t nUT);

    ///////////////////////////////
    //// Small-scale pipeline
    ///////////////////////////////

    // Must be called before calClusterRay / generateCIR / generateCFR.
    // Populates both ssSimConfigBuf_ (binding 20) and ssSysConfigBuf_ (binding 21).
    void uploadSmallScaleConfig(float scSpacingHz,
                                uint32_t fftSize,
                                uint32_t nPrb,
                                uint32_t nPrbg,
                                uint32_t nSnapshotPerSlot,
                                uint32_t enablePropagationDelay,
                                uint32_t disableSmallScaleFading,
                                uint32_t disablePlShadowing,
                                uint32_t optionalCfrDim,
                                float lambda0);

    /**

     * Cluster/ray generation for the [nSite x nUT] grid. Links flagged in the

     * skip mask keep their realization (procedure-A drift applies instead).

     * @param nSite number of sites

     * @param nUT number of UTs

     * @param nowSec simulation time of this refresh (stamped into the drift state)

     */

    void calClusterRay(uint32_t nSite, uint32_t nUT, float nowSec = 0.0f);

    /**

     * TR 38.901 7.6.3.2 procedure A on the GPU for every skip-masked link:

     * drifts delays/angles/powers in place from the GPU-resident state, then

     * shifts the preserved per-ray angles by the per-cluster deltas. No host

     * round trip; the next readClusterParams sees the drifted values.

     * @param nowSec simulation time of this refresh

     * @param nSite number of sites

     * @param nUT number of UTs

     */

    void driftClustersGpu(float nowSec,
                          uint32_t nSite,
                          uint32_t nUT,
                          float dcorLos,
                          float dcorNlos,
                          float dcorO2i);

    // Upload activeLinkBuf_ without running the CIR kernel.
    // Must be called before genChannelMatrix when skipping generateCIR.
    void uploadActiveLinkBuf(const std::vector<ActiveLink>& activeLinks);

    void generateCIR(const std::vector<ActiveLink>& activeLinks,
                     uint32_t nActiveLinks,
                     uint32_t nSnapshots,
                     float refTime);

    void generateCFR(const std::vector<ActiveLink>& activeLinks,
                     uint32_t nActiveLinks,
                     uint32_t nSnapshots);

    std::vector<std::complex<float>> readCirCoe(uint32_t nActiveLinks,
                                                uint32_t nSnapshots,
                                                uint32_t nUtAnt,
                                                uint32_t nBsAnt);
    std::vector<std::complex<float>> readFreqChanPrbg(uint32_t nActiveLinks,
                                                      uint32_t nSnapshots,
                                                      uint32_t nUtAnt,
                                                      uint32_t nBsAnt);
    void generateCFRBatched(const std::vector<ActiveLink>& activeLinks,
                            uint32_t nActiveLinks,
                            uint32_t nSnapshots);
    void invalidateOutputBuffers();
    /// Reset the persistent scratch-buffer capacity trackers (matFieldPre /
    /// channelMatrix / longTerm / specChan / specBatch / reduceBatch) to zero so
    /// the next dispatch reallocates every scratch buffer to its own dimensions.
    /// Several of these buffers grow-only on link COUNT while their byte size
    /// also depends on per-link element/port counts; an uncached batch with MANY
    /// links but TINY (reduced-antenna) matrices would otherwise leave the
    /// trackers high and make a following dispatch with FEWER but LARGER matrices
    /// (e.g. live traffic after the maxRSRP attachment sweep) skip the realloc
    /// and bind a too-small buffer. Call this after an uncached batch.
    void resetBatchScratchCapacities();
    void readFreqChanPrbgBatched(std::vector<std::complex<float>>& outBuf);
    wgpu::BindGroup emptyBg(wgpu::ComputePipeline& pip, uint32_t slot);
    template <typename T>
    std::vector<T> mapReadBuffer(wgpu::Buffer& staging, uint64_t byteSize);
    bool mapReadBufferInto(wgpu::Buffer& staging, uint64_t byteSize, void* dst);
    /**
     * Map a staging buffer for reading and hand the mapped bytes to a consumer.
     * @param staging the buffer to map
     * @param byteSize bytes to map
     * @param use called with the mapped bytes while the buffer is mapped
     * @return false if the buffer could not be mapped
     */
    bool mapReadBufferWith(wgpu::Buffer& staging,
                           uint64_t byteSize,
                           const std::function<void(const void*)>& use);
    bool isDead();
    std::vector<ClusterParamsGpu> readClusterParams(uint32_t nSite, uint32_t nUT);
    std::vector<uint32_t> readCirNtaps();
    std::vector<float> readXpr();
    std::vector<float> readPhiNmAoA();
    std::vector<float> readPhiNmAoD();
    std::vector<float> readThetaNmZOA();
    std::vector<float> readThetaNmZOD();

    // Layout constants for the packed cluster-output buffer written by
    // calClusterRay. Each link occupies kPackedLinkStride f32 values;
    // per-ray sub-arrays start at the offsets below.
    static constexpr uint32_t kPackedLinkStride = 3600u;
    static constexpr uint32_t kMaxCr = 400u; // MAX_CLUSTERS * MAX_RAYS
    static constexpr uint32_t kPackedOffXpr = 0u;
    static constexpr uint32_t kPackedOffRndp = 400u; // 4 phases per ray, idx*4+p
    static constexpr uint32_t kPackedOffAoA = 2000u;
    static constexpr uint32_t kPackedOffAoD = 2400u;
    static constexpr uint32_t kPackedOffZoA = 2800u;
    static constexpr uint32_t kPackedOffZoD = 3200u;

    // Download the entire clusterOutputsBuf_ in a single GPU-to-CPU
    // transfer.  The caller can then slice the five per-ray sub-arrays
    // from this flat f32 vector using the kPackedOff* / kMaxCr constants
    // above -- avoiding the five redundant full-buffer readbacks that the
    // individual readXpr/readPhiNm*/readTheta* helpers would otherwise issue.
    std::vector<float> downloadClusterOutputsPacked();

    // Bulk readback: copies clusterParamsBuf_ AND clusterOutputsBuf_ in a
    // single CommandEncoder submit + one WaitIdle, then maps both staging
    // buffers sequentially.  Preferred over calling readClusterParams() +
    // downloadClusterOutputsPacked() individually because it issues only one
    // GPU submission.
    struct AllClusterData
    {
        std::vector<ClusterParamsGpu> clusterParams; ///< per-link cluster params
        std::vector<float> packedOutputs;            ///< raw kPackedLinkStride*nLinks floats
    };

    AllClusterData readAllClusterData(uint32_t nSite, uint32_t nUT);

    // Dispatch gen_channel_matrix_kernel. Reads cluster-ray angles from
    // clusterOutputsBuf_ (set by calClusterRay) via activeLinkBuf_ (set by
    // uploadActiveLinkBuf). Writes H[u,s,n] into channelMatrixBuf_ sized for
    // nActiveLinks * uSize * sSize * MAT_MAX_PAGES vec2<f32>.
    void genChannelMatrix(const std::vector<ActiveLink>& activeLinks,
                          uint32_t nActiveLinks,
                          uint32_t uSize,
                          uint32_t sSize,
                          uint32_t numOverallCluster,
                          uint32_t numReducedCluster,
                          uint32_t nRays,
                          uint8_t cluster1st,
                          uint8_t cluster2nd);

    // Maximum per-link page count the channel-matrix kernel
    // writes -- mirrors MAT_MAX_PAGES in three-gpp-channel-model-wgpu.wgsl. Output
    // buffer size is nLinks * uSize * sSize * MAX_OVERALL_CLUSTER
    // vec2<f32>.
    static constexpr uint32_t kMatMaxPages = 24u;

    // Read back the per-link channel matrix block sized
    // uSize * sSize * MAT_MAX_PAGES per link. Caller slices the
    // result into per-link Complex3DVector(uSize, sSize, numPages).
    std::vector<std::complex<float>> readChannelMatrix(uint32_t nLinks,
                                                       uint32_t uSize,
                                                       uint32_t sSize);

    // Dispatch gen_long_term_kernel. Consumes the channel matrix that
    // genChannelMatrix wrote into channelMatrixBuf_ and produces a
    // per-link uPorts x sPorts x kMatMaxPages vec2<f32> reduced by the
    // (sW, conj(uW)) beam weights -- exactly what PRX::CalcLongTerm
    // builds on CPU. sWFlat / uWFlat are per-link concatenations of
    // size sPortElems / uPortElems each (the first sPortElems / uPortElems
    // entries of GetBeamformingVectorRef, matching the CPU loop). The
    // startS / startU vectors are the global ArrayIndexFromPortIndex(*,
    // 0) values for each port; they're shared across all links because
    // the mezzanine path currently assumes one BS antenna geometry +
    // one UE antenna geometry per batch.
    void genLongTerm(uint32_t nActiveLinks,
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
                     const std::vector<uint32_t>& startU);

    // Overload that takes raw pointers + lengths for the per-link sW
    // / uW slabs. The chunked mezzanine path holds the full per-tick
    // ltSWFlat / ltUWFlat once and feeds each chunk's slice via
    // pointer arithmetic, avoiding the per-chunk `chunkSW` / `chunkUW`
    // copy.
    void genLongTerm(uint32_t nActiveLinks,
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
                     const std::vector<uint32_t>& startU);

    // Read back the longTerm buffer. Layout per link:
    //   (u, s, c) at u + uPorts*s + uPorts*sPorts*c
    // for c in [0, kMatMaxPages). Caller slices into per-link
    // Complex3DVector(uPorts, sPorts, numOverallCluster).
    std::vector<std::complex<float>> readLongTerm(uint32_t nLinks,
                                                  uint32_t sPorts,
                                                  uint32_t uPorts);

    // Per-eval dispatch of gen_spec_chan_kernel. Consumes the
    // longTerm slab for `linkIdx` already on the GPU and produces the
    // (numRxPorts, numTxPorts, numRb) spectrum channel matrix the
    // caller would have built on CPU via the per-cluster outer-product.
    // delayT is doppler[c] * delaySincos[c, rb] packed CPU-side (small
    // enough that uploading is cheaper than computing on GPU and the
    // doppler/delaySincos factors vary per eval anyway). Returned
    // vector is column-major: (rx, tx, rb) at rx + numRxPorts*tx +
    // numRxPorts*numTxPorts*rb.
    /**
     * Deferred-H flush contraction (deferred_spec_kernel): one dispatch for a
     * wave of independent LT x delayT contractions with per-request cluster
     * counts. rxtx and numRb are uniform per call (the caller groups).
     *
     * @param nReq requests in this group
     * @param numRb resource blocks (uniform)
     * @param rxtx rx*tx port product (uniform, <= 32)
     * @param meta per-request {ltOff, dtOff, nCluster, hOff} in vec2f units
     * @param ltFlat concatenated longTermT [c*rxtx + i] per request
     * @param dtFlat concatenated delayT [c*numRb + rb] per request
     * @param svitFlat per-request per-RB sqrtVit [req*numRb + rb]
     * @param hOut receives nReq*numRb*rxtx complex values (h_off ordering)
     * @return true on success (false: GPU unavailable, caller falls back)
     */
    using ns3::SlsChanDataPlane::CovCopySpec;

    /**
     * Whether a deferred wave buffer is still resident (not yet evicted by the
     * wave-pool byte budget).
     *
     * @param waveId id returned by deferredContract
     * @return true while the buffer is alive
     */
    bool isWaveAlive(uint64_t waveId) const override
    {
        return dhWaves_.count(waveId) != 0;
    }

    std::vector<uint64_t> wavesEvictedBy(uint64_t outBytes) const override;

    void releaseWave(uint64_t waveId) override;

    /**
     * The pool holds only the waves a receiver may still read, which the
     * channel model releases as they go idle; this is the ceiling that
     * protects the device when that set grows larger.
     *
     * @return the byte ceiling of the resident wave pool (MEZ_DH_POOL_MB
     * overrides a twelfth of the device-local memory, within 768 MB to 4 GB)
     */
    static uint64_t WavePoolBudget();

    /**
     * @return whether dispatch outputs are kept resident in the wave pool
     */
    static bool WaveRetainEnabled();

    /**
     * Covariance batch fed from RESIDENT deferred-H wave buffers: the
     * interferer channel matrices are assembled into the kernel input with
     * GPU-to-GPU region copies (no host packing, no PCIe upload), then the
     * regular gen_interf_cov_batch_kernel runs unchanged.
     *
     * @param copies GPU region copies building the flattened channel input
     * @param chanBytes total bytes of the assembled channel input
     * @param desc per-chunk [complex offset, interferer count] pairs
     * @param noiseFlat per-chunk per-RB noise
     * @param nChunks receivers in the batch
     * @param nRxPorts rows of each H
     * @param nTxPorts cols of each H
     * @param nRb resource blocks
     * @return per-chunk covariances (empty on failure -> caller falls back)
     */
    std::vector<float> computeInterfCovBatchResident(const std::vector<CovCopySpec>& copies,
                                                     uint64_t chanBytes,
                                                     const std::vector<uint32_t>& desc,
                                                     const std::vector<float>& noiseFlat,
                                                     uint32_t nChunks,
                                                     uint32_t nRxPorts,
                                                     uint32_t nTxPorts,
                                                     uint32_t nRb) override;
    std::vector<float> computeInterfCovPrecoded(const std::vector<CovCopySpec>& copies,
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
                                                uint32_t nRb) override;

    /**
     * Pair-sweep: power(pair, txBeam, rxBeam) from element-level cluster
     * channels uploaded per epoch. One dispatch; ~1 float per candidate out.
     * All inputs flat f32; empty return on any failure.
     */
    /**
     * Run seed folded into every GPU RNG state (per-link xoshiro states and the
     * CRN grid fill). Without it the WebGPU channel realization is a pure
     * function of geometry and ignores ns-3's RngRun. Set before the first
     * dispatch; changing it later only affects states allocated afterwards.
     * @param s seed (the mezzanine passes RngSeed*1000 + RngRun)
     */
    void setSeed(uint32_t s)
    {
        seed_ = s;
    }

    std::vector<float> pairSweep(uint32_t nPairs,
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
                                 const std::vector<std::complex<float>>& dopFlat) override;
    std::vector<float> pairSweepDeviceH(uint32_t nPairs,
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
                                        const std::vector<std::complex<float>>& dopFlat) override;

    std::vector<float> pairSweepPorts(uint32_t nPairs,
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
                                      const std::vector<std::complex<float>>& dopFlat) override;

  private:
    /**
     * Shared body of pairSweep, pairSweepDeviceH and pairSweepPorts.
     * @param hFlat the matrices to upload, or nullptr for those in channelMatrixBuf_
     * @param portMap element ports (tx, then rx) for pair_sweep_ports_kernel, or
     *        nullptr for pair_sweep_kernel
     * @param sPorts tx ports (with portMap)
     * @return powers, empty on failure
     */
    std::vector<float> pairSweepImpl(uint32_t nPairs,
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
                                     const std::vector<uint32_t>* portMap = nullptr,
                                     uint32_t sPorts = 1);

  public:
    /**
     * LT-generation on directory miss: upload NEW element-channel slots to
     * the resident channel ring, then one lt_gen_kernel dispatch writes the
     * requested LT slots in the deferred LT cache (queue-ordered before any
     * subsequent deferredContract dispatch reads them).
     *
     * @param chanUpOffsets byte offsets of channel slots to upload
     * @param chanUpLens element counts per upload
     * @param chanUpArena concatenated upload payload
     * @param meta 12 u32s per request (see lt_gen_kernel doc)
     * @param maps port-element index tables (wave-local, offsets in meta)
     * @param weights conj'd u templates + s templates (wave-local)
     * @param nReq requests in meta
     * @param maxClus dispatch cluster bound (>= every request's nClus)
     * @return false when the dispatch could not run (caller must CPU-fill)
     */
    bool ltGenDispatch(const std::vector<uint64_t>& chanUpOffsets,
                       const std::vector<uint32_t>& chanUpLens,
                       const std::vector<std::complex<float>>& chanUpArena,
                       const std::vector<uint32_t>& meta,
                       const std::vector<uint32_t>& maps,
                       const std::vector<std::complex<float>>& weights,
                       uint32_t nReq,
                       uint32_t maxClus,
                       const std::vector<ChanSlotSource>* devSources = nullptr) override;

    bool ltRayDispatch(const std::vector<uint32_t>& metaMaps,
                       const std::vector<std::complex<float>>& weights,
                       const std::vector<uint32_t>& links,
                       uint32_t nReq,
                       uint32_t maxPages,
                       uint32_t maxPp,
                       uint32_t nRays,
                       bool rayDoppler = false,
                       float nowSec = 0.0f) override;
    uint32_t ltRayMaxLinks() override;

    /// @return capacity of the element-channel ring in ELEMENTS (0 = no GPU)
    uint64_t chanRingCapElems() override;

    bool deferredContract(uint32_t nReq,
                          uint32_t numRb,
                          uint32_t rxtx,
                          const std::vector<std::array<uint32_t, 4>>& meta,
                          const std::vector<std::complex<float>>& ltFlat,
                          const std::vector<float>& delayFlat,
                          const std::vector<std::complex<float>>& dopFlat,
                          const std::vector<float>& rbFreqs,
                          const std::vector<float>& svitFlat,
                          std::vector<std::complex<float>>& hOut,
                          uint64_t* waveIdOut = nullptr,
                          bool skipReadback = false,
                          bool ltResident = false,
                          std::vector<float>* psdOut = nullptr) override;

    using ns3::SlsChanDataPlane::ChanSlotSource;
    using ns3::SlsChanDataPlane::SlabReadSpec;

    /**
     * Batched on-demand readback of resident deferred-H slabs (M5): one
     * encoder of slab copies into one staging buffer and a single map,
     * instead of a synchronous round trip per matrix.
     *
     * @param slabs slabs to fetch (any evicted wave fails the whole call)
     * @param out receives the concatenated slab payloads in request order
     * @return true on success (false: caller must not trust @p out)
     */
    bool deferredContractStart(uint32_t nReq,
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
                               uint64_t& ticketOut) override;
    bool deferredContractFinish(uint64_t ticket,
                                std::vector<std::complex<float>>& probe,
                                std::vector<float>* psdOut) override;
    bool readWaveSlabs(const std::vector<SlabReadSpec>& slabs,
                       std::vector<std::complex<float>>& out) override;
    bool readWaveSlabs(const std::vector<SlabReadSpec>& slabs,
                       const SlabConsumer& consume) override;

    /**
     * Upload new long-term entries into the persistent GPU LT cache (M4).
     * Each entry is written at its fixed byte offset; entries are packed f32
     * complex. One writeBuffer per entry (bounded per flush by the miss rate).
     *
     * @param offsets per-entry byte offsets into the LT cache
     * @param data per-entry payloads
     * @return false when the cache buffer cannot be created
     */
    bool uploadLtSlotsFlat(const std::vector<uint64_t>& offsets,
                           const std::vector<uint32_t>& lens,
                           const std::vector<std::complex<float>>& arena) override;

    /**
     * Rare-path readback of LT cache slots (CPU fallback of a failed chunk).
     *
     * @param offsets per-slot byte offsets
     * @param bytes per-slot lengths
     * @param out concatenated payloads in request order
     * @return true on success
     */
    bool readLtSlots(const std::vector<uint64_t>& offsets,
                     const std::vector<uint64_t>& bytes,
                     std::vector<std::complex<float>>& out) override;

    /// Byte capacity of the GPU LT cache (0 until first use).
    uint64_t ltCacheBytes() const override
    {
        return dhLtCacheBuf_ ? dhLtCacheBuf_.getSize() : 0;
    }

    std::vector<std::complex<float>> genSpecChan(uint32_t linkIdx,
                                                 uint32_t numClusters,
                                                 uint32_t numRb,
                                                 uint32_t numRxPorts,
                                                 uint32_t numTxPorts,
                                                 uint32_t ltUPorts,
                                                 uint32_t ltSPorts,
                                                 bool isReverse,
                                                 const std::vector<std::complex<float>>& delayT,
                                                 const std::vector<float>& sqrtVit);

    // Per-tick batched version of genSpecChan. One dispatch builds the
    // *unscaled* chanSpct (no sqrt(PSD) factor) for ALL active links
    // and the caller reads them back in a single mapAsync. The
    // per-link slab layout in the returned vector is column-major:
    //   (rx, tx, rb) at rx + numRxPorts*tx + numRxPorts*numTxPorts*rb
    // delays / doppler are flat per-link arrays of size numClusters
    // each. rbFreqs is a single shared [numRb] f32 vector. delaySincos
    // is computed inside the kernel from delays + rbFreqs (avoids the
    // ~9 MB upload a CPU-side pre-pack would cost per tick).
    void genSpecBatch(uint32_t nLinks,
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
                      /// Beam variants packed into the longTerm/H/pow buffers.
                      /// One dispatch computes all of them, sharing the
                      /// per-RB phase term. 1 = original behaviour.
                      uint32_t nBeams = 1);
    // Signal completion of all genSpecBatch dispatches submitted since the
    // last waitForSpecBatch() / waitIdle() call. Called once after the M-slot
    // dispatch loop to avoid per-slot GPU round-trips.
    void waitForSpecBatch();
    // Read the per-port complex H matrices written by gen_spec_pow_kernel.
    // Layout: dst[((s * nLinks + li) * numRb + rb) * rxtx + tx*nRx + rx] for
    // slot s, link li; rxtx = numRxPorts * numTxPorts. dst must hold
    // nSlots * nLinks * numRb * rxtx complex<float>.
    bool readSpecHBatchInto(uint32_t nLinks,
                            uint32_t numRb,
                            uint32_t rxtx,
                            uint32_t nSlots,
                            std::complex<float>* dst);
    // Read the scalar power sections (fwd for all nSlots, then rev):
    // dst must hold 2 * nSlots * nLinks * numRb floats.
    bool readPowBatchInto(uint32_t nLinks, uint32_t numRb, uint32_t nSlots, float* dst);
    // Fused H + pow readback: one encoder/submit/waitIdle for both copies
    // (halves the per-chunk round-trip cost vs the two separate reads).
    bool readSpecHAndPowBatchInto(uint32_t nLinks,
                                  uint32_t numRb,
                                  uint32_t rxtx,
                                  uint32_t nSlots,
                                  std::complex<float>* hDst,
                                  float* powDst,
                                  uint32_t beamIdx = 0);
    std::vector<std::complex<float>> readSpecBatch(uint32_t nLinks,
                                                   uint32_t numRb,
                                                   uint32_t numRxPorts,
                                                   uint32_t numTxPorts);

    /**
     * Device's maxStorageBufferBindingSize (in bytes), captured at
     * adapter init. Returns 0 if the adapter limit query failed.
     * Used by chunked-batch callers to size per-chunk dispatches.
     */
    uint64_t getMaxStorageBufferBindingSize() const override
    {
        return m_maxGpuBuffer_;
    }

    /**
     * Repopulate longTermOutBuf_ from a host vector. Used by chunked
     * spec-batch dispatch to feed each chunk's pre-computed longTerm
     * (from a prior chunk-1 readback) back into the GPU without
     * re-running gen_long_term_kernel.
     */
    void uploadLongTermBatch(const std::complex<float>* hostData,
                             uint32_t nLinks,
                             uint32_t sPorts,
                             uint32_t uPorts,
                             uint32_t nBeams = 1);

    /**
     * No-allocation readback variants. Chunked callers pre-allocate a
     * single full-size host accumulator and ask each chunk's readback
     * to memcpy into the chunk's slice -- avoids returning ~120 MB
     * vectors per chunk and the staging-buffer churn that comes with
     * it. Returns true on a successful map+copy, false if the source
     * buffer isn't populated yet.
     */
    bool readChannelMatrixInto(uint32_t nLinks,
                               uint32_t uSize,
                               uint32_t sSize,
                               std::complex<float>* dst);
    bool readLongTermInto(uint32_t nLinks,
                          uint32_t sPorts,
                          uint32_t uPorts,
                          std::complex<float>* dst);

    // Opt E: fuse genChannelMatrix + readChannelMatrix + genLongTerm +
    // readLongTerm into a single command encoder submission. Reduces
    // WaitIdle calls from 4 per chunk to 1, cutting D3D12 round-trip
    // overhead. WebGPU guarantees execution order within an encoder, so
    // the implicit storage barrier between compute passes and copy
    // commands ensures channelMatrixBuf_ is fully written before either
    // the staging copy or genLongTerm reads it.
    bool genChannelMatrixAndLongTermFused(uint32_t nActiveLinks,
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
                                          std::complex<float>* ltDst);
    bool readSpecBatchInto(uint32_t nLinks,
                           uint32_t numRb,
                           uint32_t numRxPorts,
                           uint32_t numTxPorts,
                           std::complex<float>* dst);
    // Reads back the GPU-reduced isotropic power per (link, rb) computed by
    // reduce_spec_batch_kernel. dst must hold nLinks * numRb float values.
    // Returns false if the reduction kernel hasn't been dispatched yet.
    bool readReducedPowInto(uint32_t nLinks, uint32_t numRb, float* dst);

  private:
    // Gather one of the per-link sub-views out of the packed
    // clusterOutputsBuf_. linkOffF32 is the f32 offset into each
    // link's PACKED_LINK_STRIDE slab; perLinkLenF32 is how many
    // f32 to copy per link. Public read* helpers delegate to this.
    std::vector<float> sliceClusterOutput(uint32_t linkOffF32, uint32_t perLinkLenF32);

  public:
    // 16 f32 per link, populated by generate_cir_kernel. Layout described in
    // three-gpp-channel-model-wgpu.wgsl near the `cir_dbg` binding.
    std::vector<float> readCirDebug(uint32_t nActiveLinks);

    // Lever B: out-of-cell MIMO interference covariance on the GPU.
    // Inputs are interleaved (re,im) f32 in Complex3DVector column-major
    // layout. chanFlat holds nInterferers interferer channels, each
    // [nRxPorts x nTxPorts x nRb] complex, concatenated in the caller's
    // (fixed, deterministic) order. Returns the covariance
    // [nRxPorts x nRxPorts x nRb] complex as interleaved (re,im) f32.
    std::vector<float> computeInterfCov(const std::vector<float>& chanFlat,
                                        const std::vector<float>& noisePerRb,
                                        uint32_t nRxPorts,
                                        uint32_t nTxPorts,
                                        uint32_t nRb,
                                        uint32_t nInterferers) override;

    // Lever C (inc 3): batched out-of-cell covariance -- many chunks in one
    // dispatch. chanFlat concatenates every chunk's interferer channels
    // (interleaved re/im f32, Complex3DVector column-major); desc holds 2 u32 per
    // chunk [complex offset into chanFlat, interferer count]; noiseFlat holds nRb
    // f32 per chunk. Returns covariances [nChunks x nRxPorts x nRxPorts x nRb]
    // concatenated as interleaved (re,im) f32. Uniform dims across chunks.
    std::vector<float> computeInterfCovBatch(const std::vector<float>& chanFlat,
                                             const std::vector<uint32_t>& desc,
                                             const std::vector<float>& noiseFlat,
                                             uint32_t nChunks,
                                             uint32_t nRxPorts,
                                             uint32_t nTxPorts,
                                             uint32_t nRb);

    /**
     * Scene-level metadata to write alongside the channel state. The
     * pipeline doesn't actually use any of these -- they're recorded so
     * downstream analyzers (e.g. analysis_channel_stats.py) can see
     * how the deployment was constructed.
     */
    struct SceneMeta
    {
        float isd = 0.0f;
        float bsHeight = 0.0f;
        float minBsUeDist2d = 0.0f;
        float maxBsUeDist2dIndoor = 0.0f;
        float indoorUtPercent = 0.0f;
        float bandwidthHz = 0.0f;
    };

#ifdef SLS_CHAN_HDF5
    /**
     * Write the full GPU channel state to `filename` in the
     * NVIDIA-compatible HDF5 layout. Reads back every output buffer
     * via the existing read*() methods and pulls topology / config
     * inputs from the host-side caches populated by `upload*` and
     * `uploadSmallScaleConfig`. Small-scale buffers that haven't been
     * computed yet (e.g. when the caller only ran `calLinkParam`)
     * are written as empty datasets rather than skipped, so the
     * resulting file's schema is always the same.
     *
     * Only compiled when the spectrum library is built with HDF5
     * (controlled by the `HDF5_FOUND` branch in
     * `src/spectrum/CMakeLists.txt`).
     */
    void saveSlsChanToHdf5(const std::string& filename, const SceneMeta& meta);
#endif

  private:
    // Keep the instance alive for the lifetime of the device. Dawn's
    // `Instance::processEvents()` is the only way to fire
    // `AllowProcessEvents`-mode callbacks (mapAsync, onSubmittedWorkDone).
    // wgpu-native v24 doesn't need this (its `Device::poll` handles
    // both), so the field is empty (`wgpu::Instance{}`) there.
    wgpu::Instance instance_;
    wgpu::Device device_;
    wgpu::Queue queue_;
    wgpu::ShaderModule shader_;

    uint32_t nSite_ = 0;
    uint32_t seed_ = 0; ///< run seed folded into GPU RNG states (setSeed)
    int32_t nX_ = 0;
    int32_t nY_ = 0;
    // Metres per CRN grid cell. The CRN sizing scales as O(area / step)^2, so a
    // coarser step keeps the per-buffer footprint bounded for spec-sized
    // deployments. Default matches the CUDA reference (10 m).
    float crnStep_ = 10.0f;
    /// Correlation distance (m) per random field (LOS 0-7, NLOS 8-14, O2I 15-21)
    std::array<float, 24> crnCorr_{};

    // generateCRN cache: every per-tick call to generateCRN spends most of
    // its time inside the convolve_crn_kernel on a grid that, for any
    // single sim, is a function of (deployment bounds, site count, the
    // correlation-distance constants, crnStep_). For a stationary
    // deployment those don't change across consecutive UpdateChannel
    // ticks, so the kernel is producing the same field every tick. When
    // UEs move slightly the new bounds usually fit inside the
    // previously-generated grid, so cache validity is "current_bounds is
    // a subset of cached_bounds AND other inputs unchanged" rather than
    // exact equality. On a miss we re-generate with extra padding so the
    // next few ticks' motion still hits the cache.
    //
    // Per 3GPP TR 38.901, large-scale parameters are spatially-correlated
    // random fields that are constant within a channel consistency window
    // (~100 ms), so re-using the field across ticks within that window is
    // statistically equivalent to drawing fresh shadowing each tick (and
    // the previous code's per-tick draws were already wasting statistical
    // information by ignoring within-window correlation).
    float crnCacheMaxX_ = 0.f;
    float crnCacheMinX_ = 0.f;
    float crnCacheMaxY_ = 0.f;
    float crnCacheMinY_ = 0.f;
    uint32_t crnCacheNSite_ = 0;
    uint64_t crnCacheCorrKey_ = 0;
    bool crnCacheValid_ = false;

    /// Destroy and release a buffer handle (no-op when empty).
    /// @param buf the handle; empty on return
    void dropBuffer(wgpu::Buffer& buf);
    wgpu::Buffer makeBuffer(uint64_t size, wgpu::BufferUsage usage, const void* data = nullptr);
    std::unordered_set<WGPUBuffer> ownedBuffers_; ///< live makeBuffer buffers, one extra ref each

    /**
     * Grow a per-link buffer to at least size bytes. A sparse link table keeps
     * a slot's realization across refreshes, so its state buffers keep their
     * contents (the old bytes are copied to the front of the new buffer); the
     * dense grid renumbers its slots when it grows, so there the buffer starts
     * from init (or zeros).
     *
     * @param buf the buffer, replaced when it is smaller than size
     * @param size required size in bytes
     * @param usage usage of a new buffer (CopySrc and CopyDst are added)
     * @param init contents of a new buffer, size bytes, or nullptr for zeros
     * @return true when the buffer was replaced
     */
    bool growLinkBuffer(wgpu::Buffer& buf,
                        uint64_t size,
                        wgpu::BufferUsage usage,
                        const void* init);

    /**
     * @param nSite number of sites of the dense grid
     * @param nUT number of terminals of the dense grid
     * @return number of slots the per-link kernels run over
     */
    uint32_t slotCount(uint32_t nSite, uint32_t nUT) const
    {
        return sparseSlots_ ? static_cast<uint32_t>(slotTableCount_) : nSite * nUT;
    }

    /// @return number of random-field sites the link kernel looks up
    uint32_t crnSites() const
    {
        return crnSiteCount_ ? crnSiteCount_ : nSite_;
    }

    /// @return number of random fields generateCRN draws (see setCrnFieldMap)
    uint32_t crnFields() const
    {
        return crnFieldOf_.empty() ? crnSites()
                                   : *std::max_element(crnFieldOf_.begin(), crnFieldOf_.end()) + 1;
    }

    void waitIdle();
#ifdef WEBGPU_BACKEND_DAWN
    // Pump Dawn's event queue. Used inside busy-wait loops on
    // `AllowProcessEvents`-mode callbacks (mapAsync, etc).
    void dawnPumpEvents();
#endif

    // Compile a single compute kernel into a ComputePipeline. Used both
    // eagerly (large-scale kernels in the constructor) and lazily
    // (small-scale kernels only when their owning method is called) so
    // backends that can't compile the small-scale kernels (Vulkan /
    // OpenGL with some drivers and the current wgpu-native v24) can
    // still be used for the LSP-only ns-3 batch path.
    wgpu::ComputePipeline makePipeline(const char* entryPoint);

    ///////////////////////////////
    //// Large-scale buffers & pipelines
    ///////////////////////////////
    wgpu::ComputePipeline linkParamPipeline_;
    wgpu::ComputePipeline crnFillPipeline_;
    wgpu::ComputePipeline crnConvPipeline_;

    wgpu::Buffer cellParamsBuf_, utParamsBuf_;
    wgpu::Buffer slotTableBuf_;        //!< link table, see setSlotTable
    uint64_t slotTableCount_{0};       //!< entries in slotTableBuf_ (0: one dummy entry)
    bool sparseSlots_{false};          //!< the table replaces the dense grid
    uint32_t crnSiteCount_{0};         //!< see setCrnSiteCount
    std::vector<uint32_t> crnFieldOf_; //!< see setCrnFieldMap
    /// Slack (m) around the deployment over which the random fields are drawn.
    static constexpr float kCrnSlackMeters = 25.0f;
    wgpu::Buffer sysConfigBuf_, simConfigBuf_, cmnLinkBuf_;
    wgpu::Buffer linkParamsBuf_, rngStatesBuf_, crnTempBuf_;
    // Combined CRN data + offsets buffer. The old 3+3 split blew past
    // the WebGPU per-stage SSBO limit of 10; concatenating reduces
    // cal_link_param_kernel's storage-buffer count from 13 to 9.
    // Layout of crnDataBuf_:    [LOS region | NLOS region | O2I region]
    // Layout of crnOffsetsBuf_: [losOffs   | nlosOffs   | o2iOffs   ]
    // with offsets pre-baked to address into the combined data buffer
    // (so losOffs[i] is in [0, lossSize), nlosOffs[i] in [losSize,
    // losSize+nlosSize), etc).
    wgpu::Buffer crnDataBuf_;
    wgpu::Buffer crnOffsetsBuf_;
    wgpu::Buffer stagingBuf_;
    int32_t crnLastNX_ = 0;
    int32_t crnLastNY_ = 0;

    ///////////////////////////////
    //// Small-scale buffers & pipelines
    ///////////////////////////////
    wgpu::ComputePipeline clusterRayPipeline_;
    wgpu::ComputePipeline generateCIRPipeline_;
    wgpu::ComputePipeline generateCFRPipeline_;

    wgpu::Buffer clusterParamsBuf_;
    wgpu::Buffer activeLinkBuf_;
    wgpu::Buffer cirCoeBuf_;       // (legacy, unused after pack refactor)
    wgpu::Buffer cirNormDelayBuf_; // (legacy)
    wgpu::Buffer cirNtapsBuf_;     // (legacy)
    // Packed CIR output buffer holding cirCoe + cirNormDelay + cirNtaps
    // per link in one storage allocation (Dawn caps storage bindings
    // per stage at 10, so the three separate output buffers had to
    // merge). Per-link u32 stride is cirPackedStrideU32_; cirCoe
    // occupies the first nSnap*nUeAnt*nBsAnt*24*2 u32, then 24 u32
    // cirNormDelay, then 1 u32 cirNtaps.
    wgpu::Buffer cirOutputsPackedBuf_;
    uint32_t cirPackedNLinks_{0};
    uint32_t cirPackedStrideU32_{0};
    // Small uniform-layout buffer holding only the SsCmnParams fields
    // generate_cir_kernel reads. Frees one storage SSBO slot.
    wgpu::Buffer cirCmnUniformBuf_;
    wgpu::Buffer freqChanPrbgBuf_;
    static constexpr uint32_t CFR_BATCH_SIZE = 1024u;
    wgpu::Buffer antPanelConfigBuf_;
    wgpu::Buffer antThetaBuf_;
    wgpu::Buffer antPhiBuf_;
    wgpu::Buffer ssSimConfigBuf_; // SmallScaleSimConfig  -- binding 20
    wgpu::Buffer ssCmnLinkBuf_;   // SsCmnParams -- binding 2 in calClusterRay/generateCIR
    wgpu::Buffer ssSysConfigBuf_; // SmallScaleSysConfig  -- binding 21
    wgpu::Buffer ssDispatchBuf_;  // DispatchUniforms     -- binding 36
    // Single buffer that packs six per-link f32 arrays (xpr,
    // randomPhases, phi_nm_AoA/AoD, theta_nm_ZOA/ZOD) into one
    // PACKED_LINK_STRIDE-sized slab per link. Lets the cluster-ray
    // kernel fit Dawn-D3D12's 10 SSBO-per-stage hard cap. The
    // readXpr / readPhiNmA*/ readThetaNmZ* helpers slice this back
    // into independent views on the host side.
    wgpu::Buffer clusterOutputsBuf_;
    // Spatial-consistency drift: per-link skip mask for cal_cluster_ray
    // and the per-cluster angle-delta entries for drift_packed_angles.
    wgpu::Buffer clusterSkipBuf_;
    wgpu::Buffer driftBuf_;
    wgpu::ComputePipeline driftPipeline_;
    // GPU-resident procedure-A drift: per-link state (consistency delays,
    // shadowing, signs, last update time), per-link angle deltas, uniform.
    wgpu::Buffer driftStateBuf_;
    wgpu::Buffer driftDeltaBuf_;
    wgpu::Buffer driftUniBuf_;
    wgpu::ComputePipeline driftClusterPipeline_;
    wgpu::ComputePipeline driftAllPipeline_;
    // Persistent readback staging for clusterOutputsBuf_ and
    // clusterParamsBuf_.  Re-used across UpdateChannel calls to avoid
    // the per-call D3D12 READBACK heap allocation overhead.
    wgpu::Buffer clusterOutputsStagingBuf_;
    wgpu::Buffer clusterParamsStagingBuf_;
    // Output of gen_channel_matrix_kernel: per-link block of
    // uSize * sSize * MAT_MAX_PAGES vec2<f32>. Sized at the
    // first genChannelMatrix() call.
    wgpu::Buffer channelMatrixBuf_;
    wgpu::Buffer channelMatrixStagingBuf_; // persistent readback staging for readChannelMatrixInto
    wgpu::ComputePipeline channelMatrixPipeline_;
    // Per-(link, cluster-ray, pol) field components, precomputed once per
    // matrix generation by mat_field_precompute_kernel instead of per
    // (u, s) element pair inside the matrix kernel (the field pattern
    // depends on angle + polarization only). 481 slots per link
    // (24 clusters x 20 rays + 1 LOS direction) x 4 components.
    wgpu::ComputePipeline matFieldPrePipeline_;
    // matFieldPreBuf_ holds, per (link, cluster-ray) slot, both the field-pattern
    // components AND the ray-invariant geometry/polarisation hoisted out of the
    // matrix kernel's per-element loop. MAT_FIELD_PRE_STRIDE (=11) vec2f/slot.
    wgpu::Buffer matFieldPreBuf_;
    uint32_t matFieldPreCfgNLinks_{0};
    wgpu::Buffer matrixDispatchBuf_;
    uint32_t channelMatrixCfgUSize_{0};
    uint32_t channelMatrixCfgSSize_{0};
    uint32_t channelMatrixCfgNLinks_{0};

    // gen_long_term_kernel scratch. Bindings live in @group(0) at 50..56.
    wgpu::ComputePipeline longTermPipeline_;
    wgpu::Buffer longTermDispatchBuf_;
    wgpu::Buffer longTermSWBuf_;      // per-link [sPortElems] vec2f
    wgpu::Buffer longTermUWBuf_;      // per-link [uPortElems] vec2f
    wgpu::Buffer longTermStartSBuf_;  // [sPorts] u32
    wgpu::Buffer longTermStartUBuf_;  // [uPorts] u32
    wgpu::Buffer longTermOutBuf_;     // per-link [uPorts*sPorts*kMatMaxPages] vec2f
    wgpu::Buffer longTermStagingBuf_; // persistent readback staging for readLongTermInto
    uint32_t longTermCfgNLinks_{0};
    uint32_t longTermCfgSPorts_{0};
    uint32_t longTermCfgUPorts_{0};
    uint32_t longTermCfgSPortElems_{0};
    uint32_t longTermCfgUPortElems_{0};

    // gen_spec_chan_kernel scratch. Bindings @group(0) at 60..64.
    wgpu::ComputePipeline specChanPipeline_;
    wgpu::ComputePipeline deferredSpecPipeline_;   ///< deferred_spec_kernel
    wgpu::ComputePipeline deferredSpecWgPipeline_; ///< deferred_spec_wg_kernel

    /// Readback of one started deferred contraction.
    struct DhTicket
    {
        wgpu::Buffer probe;     ///< sentinel window staging
        wgpu::Buffer psd;       ///< PSD staging, if requested
        uint64_t probeBytes{0}; ///< bytes in probe
        uint64_t psdBytes{0};   ///< bytes in psd
    };

    std::unordered_map<uint64_t, DhTicket> dhTickets_; ///< started, not finished
    uint64_t dhLastTicket_{0};                         ///< last ticket issued
    uint64_t* dhStartTicket_{nullptr};                 ///< set while starting asynchronously
    std::vector<wgpu::Buffer> dhStagingFree_;          ///< idle readback staging buffers

    /**
     * @param bytes the size needed
     * @return an idle MapRead staging buffer of at least that size
     */
    wgpu::Buffer TakeDhStaging(uint64_t bytes);

    /**
     * Map a contraction's staging buffers and return them to the pool.
     * @param t the contraction's readback
     * @param probe receives the sentinel window
     * @param psdOut receives the PSD, if requested
     * @return false if the sentinel window could not be read
     */
    bool FinishDhTicket(DhTicket& t,
                        std::vector<std::complex<float>>& probe,
                        std::vector<float>* psdOut);
    wgpu::ComputePipeline dhGatherPipeline_;      ///< dh_gather_kernel
    wgpu::ComputePipeline interfCovPrecPipeline_; ///< gen_interf_cov_prec_kernel
    wgpu::Buffer covChunkDescBuf_;                ///< precoded covariance: per-chunk ranges
    wgpu::Buffer covGramBuf_;                     ///< precoded covariance: Gram matrices

    /**
     * Record the gathers that copy resident channels into a covariance input.
     * @param pass the compute pass to record into
     * @param copies region copies, all of one length
     * @param chanBuf the covariance input buffer
     * @param chanBytes its size in bytes
     * @return false if a source wave is gone or the copies differ in length
     */
    bool EncodeCovGather(wgpu::ComputePassEncoder& pass,
                         const std::vector<CovCopySpec>& copies,
                         wgpu::Buffer chanBuf,
                         uint64_t chanBytes);
    wgpu::ComputePipeline psPipeline_;      ///< pair_sweep_kernel
    wgpu::ComputePipeline psPortsPipeline_; ///< pair_sweep_ports_kernel
    wgpu::ComputePipeline lgPipeline_;      ///< lt_gen_kernel
    wgpu::Buffer lgParBuf_;                 ///< lt-gen uniforms
    wgpu::Buffer lgMetaBuf_;                ///< lt-gen request meta
    wgpu::Buffer lgMapsBuf_;                ///< lt-gen port-element maps
    wgpu::Buffer lgWBuf_;                   ///< lt-gen beam templates
    wgpu::Buffer dhChanBuf_;                ///< resident element-channel ring
    wgpu::ComputePipeline lrPipeline_;      ///< lt_ray_kernel
    wgpu::Buffer lrParBuf_;                 ///< lt-ray uniforms
    wgpu::Buffer lrMmBuf_;                  ///< lt-ray request meta + maps
    wgpu::Buffer lrWBuf_;                   ///< lt-ray beam templates
    wgpu::ComputePipeline lrFieldPipeline_; ///< lt_ray_field_kernel
    wgpu::Buffer lrLinksBuf_;               ///< lt-ray distinct links
    wgpu::Buffer lrFieldBuf_;               ///< lt-ray per-link field table
    wgpu::Buffer psParBuf_;                 ///< pair-sweep uniforms
    wgpu::Buffer psMetaBuf_;                ///< pair-sweep per-pair meta
    wgpu::Buffer psHBuf_;                   ///< pair-sweep element channels
    wgpu::Buffer psDelayBuf_;               ///< pair-sweep delays
    wgpu::Buffer psRbfBuf_;                 ///< pair-sweep rb freq offsets
    wgpu::Buffer psTxwBuf_;                 ///< pair-sweep tx weights
    wgpu::Buffer psRxwBuf_;                 ///< pair-sweep rx weights
    wgpu::Buffer psOutBuf_;                 ///< pair-sweep output
    wgpu::Buffer psStagingBuf_;             ///< pair-sweep readback staging
    wgpu::Buffer psDopBuf_;                 ///< pair-sweep per-cluster Doppler phasors
    wgpu::Buffer psPortBuf_;                ///< pair-sweep element ports (tx, then rx)
    // Persistent scratch for the covariance batches (packed + resident):
    // fresh makeBuffer per batch measured as the dominant per-batch cost.
    wgpu::Buffer covCfgBuf_;
    wgpu::Buffer covChanBuf_;
    wgpu::Buffer covDescBuf_;
    wgpu::Buffer covNoiseBuf_;
    wgpu::Buffer covOutBuf_;
    wgpu::Buffer covStagingBuf_;
    std::vector<wgpu::Buffer> dhGatherGpBufs_;   ///< per wave-group params
    std::vector<wgpu::Buffer> dhGatherSpecBufs_; ///< per wave-group specs
    wgpu::Buffer dhParamsBuf_;                   ///< DhParams uniform
    wgpu::Buffer dhMetaBuf_;                     ///< per-request meta
    wgpu::Buffer dhLtBuf_;                       ///< concatenated longTermT
    wgpu::Buffer dhDtBuf_;                       ///< per-request cluster delays (seconds)
    wgpu::Buffer dhDopBuf_;                      ///< per-request eval-time Doppler phasors
    wgpu::Buffer dhRbfBuf_;                      ///< shared RB centre frequencies
    uint64_t dhRbfHash_{0};                      ///< dedupes the rb-freq upload
    wgpu::Buffer dhSvitBuf_;                     ///< per-request sqrtVit
    wgpu::Buffer dhOutBuf_;                      ///< H output (scratch when pooling disabled)
    /// Deferred-H wave pool: per-dispatch output buffers kept resident so the
    /// covariance batch can consume H without a CPU round trip. Byte-budgeted
    /// FIFO eviction.
    std::map<uint64_t, wgpu::Buffer> dhWaves_;
    std::deque<uint64_t> dhWaveOrder_;             ///< eviction order
    std::vector<wgpu::Buffer> dhWaveFree_;         ///< recycled wave buffers
    wgpu::Buffer dhSlabStagingBuf_;                ///< on-demand slab readback staging
    wgpu::Buffer dhProbeStagingBuf_;               ///< 256 B sentinel probe staging
    wgpu::Buffer dhLtCacheBuf_;                    ///< persistent GPU long-term cache (M4)
    bool smallScaleFields_{false};                 ///< cluster/ray draws from spatial fields
    std::array<float, 3> smallScaleCorr_{0, 0, 0}; ///< their LOS/NLOS/O2I correlation (m)
    bool independentLsp_{false};                   ///< nearest-pixel CRN sampling flag
    wgpu::Buffer ltStagingBuf_;                    ///< staging for the per-wave LT slot uploads
    uint64_t ltStagingCap_{0};                     ///< bytes allocated for ltStagingBuf_
    wgpu::Buffer dhPsdBuf_;                        ///< in-kernel PSD output (channel hook)
    wgpu::Buffer dhPsdStagingBuf_;                 ///< PSD readback staging
    uint64_t dhWaveBytes_{0};                      ///< pooled bytes
    uint64_t dhNextWaveId_{1};                     ///< id source
    wgpu::Buffer dhStagingBuf_;                    ///< H readback staging
    wgpu::Buffer specChanDispatchBuf_;
    wgpu::Buffer specChanDelayTBuf_;
    wgpu::Buffer specChanSqrtVitBuf_;
    wgpu::Buffer specChanOutBuf_;
    wgpu::Buffer specChanStagingBuf_;
    uint32_t specChanCfgNumRxPorts_{0};
    uint32_t specChanCfgNumTxPorts_{0};
    uint32_t specChanCfgNumRb_{0};

    // gen_spec_batch_kernel scratch. Bindings @group(0) at 70..75.
    // NOTE: specBatchOutBuf_ / specBatchStagingBuf_ are no longer allocated;
    // gen_spec_pow_kernel replaces gen_spec_batch + reduce with a single
    // fused pass that never materialises the 4+ GB intermediate buffer.
    wgpu::ComputePipeline specBatchPipeline_;
    wgpu::Buffer specBatchDispatchBuf_;
    wgpu::Buffer specBatchDopplerBuf_;
    wgpu::Buffer specBatchDelaysBuf_;
    wgpu::Buffer specBatchRbFreqsBuf_;
    uint32_t specBatchCfgNumRb_{0};
    // gen_spec_pow_kernel: fused outer-product + reduction.
    // Bindings 70..74 (shared with gen_spec_batch) + 77 (rb_pow_out).
    wgpu::ComputePipeline genSpecPowPipeline_;
    wgpu::ComputePipeline interfCovPipeline_;      // Lever B: interference covariance
    wgpu::ComputePipeline interfCovBatchPipeline_; // Lever C: batched covariance
    // reduce_spec_batch_kernel scratch (kept for readReducedPowInto path).
    wgpu::ComputePipeline reduceBatchPipeline_;
    wgpu::Buffer reduceBatchOutBuf_;
    wgpu::Buffer reduceBatchStagingBuf_;
    // Scalar power (fwd + rev sections) written by gen_spec_pow_kernel
    // alongside the per-port H; consumed by 1-rx-port fast-path evals.
    wgpu::Buffer powBatchOutBuf_;
    wgpu::Buffer powBatchStagingBuf_;
    uint32_t reduceBatchCfgNLinks_{0};
    uint32_t reduceBatchCfgNumRb_{0};
    uint32_t reduceBatchCfgNBeams_{0};
    uint32_t reduceBatchCfgNSlots_{0};
    // Small-scale cell/UT param buffers (separate from large-scale ones)
    wgpu::Buffer ssCellParamsBuf_; // bindings 23
    wgpu::Buffer ssUtParamsBuf_;   // binding  24

    // Debug buffer for generate_cir_kernel -- 16 f32 per link (binding 21).
    wgpu::Buffer cirDbgBuf_;

    // Staging for small-scale readback
    wgpu::Buffer cirStagingBuf_;
    wgpu::Buffer cfrStagingBuf_;

    // Batched CFR results storage
    std::vector<std::complex<float>> m_cfrBatchedResult_;
    uint32_t m_cfrBatchedNActiveLinks_ = 0;
    uint32_t m_cfrBatchedNSnapshots_ = 0;

    uint64_t m_maxGpuBuffer_ = 0;

    uint32_t ssNUeAnt_ = 0;
    uint32_t ssNBsAnt_ = 0;
    uint32_t ssNPrbg_ = 0;

    // -- Cached host-side copies of the most recent upload* inputs --
    // Used by saveSlsChanToHdf5() to write topology metadata back to
    // the HDF5 file without forcing every caller to thread these
    // values through a 30-arg function. Populated automatically by
    // the corresponding upload* / config methods; missing entries
    // (e.g. small-scale buffers when the caller only ran the LSP
    // pipeline) are written to the HDF5 as empty datasets.
    std::vector<CellParam> cellsCache_;
    std::vector<UtParam> utsCache_;
    std::vector<CellParamSS> cellsSSCache_;
    std::vector<UtParamSS> utsSSCache_;
    std::vector<AntPanelConfigGPU> antCfgsCache_;
    SsCmnParams ssCmnCache_{};
    bool ssCmnCacheValid_ = false;
    uint32_t nSectorPerSiteCache_ = 1;
    uint32_t nUTCache_ = 0;
    float scSpacingHzCache_ = 0.0f;
    uint32_t fftSizeCache_ = 0;
    uint32_t nPrbCache_ = 0;
    uint32_t nSnapshotPerSlotCache_ = 0;
    float centerFreqHzCache_ = 0.0f;
    std::vector<ActiveLink> activeLinksCache_;
    uint32_t nSnapshotsCache_ = 0;
};
#endif // THREE_GPP_CHANNEL_MODEL_WGPU_H
