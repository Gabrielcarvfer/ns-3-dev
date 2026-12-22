//
// Created by gabri on 04/04/2026.
//

#ifndef THREE_GPP_CHANNEL_MODEL_WGPU_MEZZANINE_H
#define THREE_GPP_CHANNEL_MODEL_WGPU_MEZZANINE_H

#include "sls-chan-data-plane.h"
#include "three-gpp-channel-model.h"

#include "ns3/phased-array-model.h"

#include <array>
#include <cstdlib>
#include <deque>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

class SlsChanWgpu;              // forward declaration because we use an opaque pointer here
class ThreeGppGpuMultiCellTest; // plants a lost resident target
class ThreeGppGpuMatrixRegistrationTest; // reads the matrix registrations
class ThreeGppGpuWaveSplitTest;          // caps the long-term ring
class ThreeGppGpuPrecodedCovarianceTest; // reads the resident channels
class ThreeGppGpuSubWaveTest;            // lowers the sub-wave length
class ThreeGppGpuIdleWaveReleaseTest;    // reads the wave target lists
class ThreeGppGpuGridResizeTest;         // reads the grid stamp
class ThreeGppGpuHostUpdateShapeTest;    // reads the parameter tables
class ThreeGppGpuSubClusterDelayTest;    // reads the parameter tables
class ThreeGppGpuSparseTableTest;        // switches the sparse link table on
class ThreeGppGpuSharedSiteFieldTest;    // switches the sparse link table off
class ThreeGppGpuStableFieldTest;        // reads the grid stamp
class ThreeGppGpuContinuousFieldTest;    // reads the drawn parameters
class ThreeGppGpuFieldExtentTest;        // reads the drawn parameters
class ThreeGppGpuSmallScaleFieldTest;    // reads the drawn parameters
class ThreeGppGpuUnusedSlotTest;         // reads the draw count
struct SparseTableFixture;               // switches the sparse link table on
class ThreeGppGpuMovingTransmitterTest;  // switches the sparse link table on
class ThreeGppGpuLosDriftTest;           // drifts a LOS link against the host

namespace ns3
{
class ThreeGppAntennaModel; // for BuildElementPatternTables()

/***
 * @ingroup spectrum
 *
 * @brief 3GPP Channel Model WGPU Mezzanine
 * The only reason for this class to exist is to be able to configure
 * the 3GPP WGPU channel model to load settings from the CPU 3GPP
 * channel model, without exposing WGPU channel model internals.
 */
class ThreeGppChannelModelWgpuMezzanine : public ThreeGppChannelModel
{
  public:
    ThreeGppChannelModelWgpuMezzanine();
    ~ThreeGppChannelModelWgpuMezzanine();
    static TypeId GetTypeId();

    /**
     * Build the per-degree element field-pattern attenuation tables that the GPU
     * panel config uploads, matching ThreeGppAntennaModel::GetGainDb (TR 38.901
     * Table 7.3-1) for the element's actual radiation pattern (OUTDOOR / INDOOR /
     * custom). Exposed (static, GPU-independent) so the GPU element pattern can
     * be unit-tested directly against the CPU antenna model. The kernel
     * reconstructs the 3D gain as geMax - min(aMax, -(thetaDb[t] + phiDb[f])).
     *
     * @param elem the 3GPP directional antenna element
     * @param thetaDb [out] 181 entries: vertical cut A_v(theta) in dB, theta 0..180
     * @param phiDb [out] 360 entries: horizontal cut A_h(phi) in dB, phi index 0..359 (signed)
     * @param geMaxDb [out] boresight element gain G_E,max (dBi)
     * @param aMaxDb [out] front-back / combined-attenuation clamp A_max (dB)
     */
    static void BuildElementPatternTables(const ThreeGppAntennaModel& elem,
                                          std::vector<float>& thetaDb,
                                          std::vector<float>& phiDb,
                                          float& geMaxDb,
                                          float& aMaxDb);

    /**
     * Lever B: out-of-cell MIMO interference covariance on the GPU. Flattens
     * the interferer spectrum matrices in the caller's (fixed, deterministic)
     * order, runs the GPU covariance kernel, and returns
     * cov[nRxPorts x nRxPorts x nRb] as a ComplexMatrixArray. All interferers
     * must share nRxPorts/nTxPorts/nRb. Returns nullptr if the GPU backend is
     * unavailable.
     * @param interferers the interferer spectrum channel matrices
     * @param noisePerRb the noise PSD per RB (covariance diagonal)
     * @param nRxPorts receive ports
     * @param nTxPorts transmit ports (uniform across interferers)
     * @return the covariance matrix, or nullptr
     */
    Ptr<ComplexMatrixArray> ComputeInterfCovGpu(
        const std::vector<Ptr<const ComplexMatrixArray>>& interferers,
        const std::vector<double>& noisePerRb,
        uint32_t nRxPorts,
        uint32_t nTxPorts);

    /**
     * Lever C (increment 3): batched out-of-cell covariance for many chunks in a
     * single GPU dispatch. Per chunk: its interferer effective-channel matrices
     * and its noise-per-RB. All chunks must share nRxPorts/nTxPorts/nRb. Returns
     * one covariance ComplexMatrixArray [nRxPorts x nRxPorts x nRb] per chunk, in
     * input order, or an empty vector if the GPU is unavailable or dims are
     * non-uniform (caller falls back to the per-chunk CPU path).
     * @param perChunkInterferers per-chunk interferer matrices (fixed order)
     * @param perChunkNoise per-chunk noise PSD per RB
     * @param nRxPorts receive ports (uniform)
     * @param nTxPorts transmit ports (uniform)
     * @return one covariance per chunk, or empty on fallback
     */
    std::vector<Ptr<ComplexMatrixArray>> ComputeInterfCovBatchGpu(
        const std::vector<std::vector<Ptr<const ComplexMatrixArray>>>& perChunkInterferers,
        const std::vector<std::vector<double>>& perChunkNoise,
        uint32_t nRxPorts,
        uint32_t nTxPorts);

    /**
     * Out-of-cell covariances of many receivers from the interferers' raw
     * channels and precoders, so a channel still resident on the device is
     * read there and never copied to the host. Per chunk and RB: noise +
     * sum_i (H_i P_i)(H_i P_i)^H, or H_i H_i^H for an interferer without a
     * precoder.
     * @param perChunkChannels per-chunk interferer channels [nRxPorts x nTxPorts x nRb]
     * @param perChunkPrecoders per-chunk interferer precoders [nTxPorts x rank x nRb],
     *        nullptr for an interferer without one
     * @param perChunkNoise per-chunk noise per RB
     * @param nRxPorts receive ports (uniform)
     * @param nTxPorts transmit ports (uniform)
     * @return one covariance per chunk, or empty if the device cannot serve the batch
     */
    std::vector<Ptr<ComplexMatrixArray>> ComputeInterfCovPrecodedBatchGpu(
        const std::vector<std::vector<Ptr<const ComplexMatrixArray>>>& perChunkChannels,
        const std::vector<std::vector<Ptr<const ComplexMatrixArray>>>& perChunkPrecoders,
        const std::vector<std::vector<double>>& perChunkNoise,
        uint32_t nRxPorts,
        uint32_t nTxPorts) const;

    /**
     * The most-recently-constructed GPU-enabled mezzanine, or nullptr. Lets
     * NrInterference reach a GPU device for the interference-covariance offload
     * without threading a pointer through the spectrum framework. The kernel is
     * stateless, so any GPU-enabled instance works.
     * @return active instance or nullptr
     */
    static ThreeGppChannelModelWgpuMezzanine* GetActiveGpuInstance();

    void UpdateChannel();
    // Phase D: decouple channel-state advancement from PRX events.
    // The mez schedules itself on a periodic NS-3 timer and refreshes
    // the GPU caches independent of when PRX evaluates. PRX events
    // become pure cache consumers. NR reconfigurations (antenna
    // reshuffle from MaxRsrpInitialAssociation, BWP/numerology change
    // on MIB/SIB1) are caught at the next refresh tick.
    void PeriodicRefresh();

    /**
     * Register a beam an antenna will actually use in the upcoming slot.
     *
     * Callers publish per-ANTENNA intent, not per-link: the refresh expands it
     * over runtimeLinks, so a gNB beam is paired with every UE the channel model
     * knows about. That is what brings the INTERFERING gNB->UE pairs in, which a
     * per-link registration from one gNB could never see (a gNB knows only its
     * own UEs). The resulting set is unioned with the speculative hot set, never
     * substituted for it, so coverage can only widen.
     *
     * @param antId PhasedArrayModel object id
     * @param w beam weights this antenna will use
     */
    void RegisterSlotBeam(uint32_t antId, const PhasedArrayModel::ComplexVector& w);

    /**
     * Whether scheduler-driven slot refresh is enabled (env MEZ_SLOT_DRIVEN=1).
     *
     * @return true when the per-slot work list replaces speculative recording
     */
    static bool SlotDrivenEnabled();

    /**
     * Number of Doppler bins for the de-frozen cpu-section spectrum cache
     * (env MEZ_DOPPLER_BINS, 0..8; 0 = frozen serve, the old behavior).
     *
     * @return the configured bin count
     */
    static uint32_t DopplerBinCount()
    {
        static const uint32_t n = []() -> uint32_t {
            const char* e = std::getenv("MEZ_DOPPLER_BINS");
            const long v = e ? std::atol(e) : 0;
            return v > 0 && !RayDopplerOn() ? std::min<long>(v, 8) : 0;
        }();
        return n;
    }

    /**
     * @return true when the ray long terms carry the per-ray Doppler phase of
     * TR 38.901 7.6.6 (MEZ_RAY_DOPPLER=1), regenerated at every evaluation
     */
    static bool RayDopplerOn();

    /// @return true when the regenerated ray long terms apply the per-ray phase (MEZ_RAY_DOPPLER=1)
    static bool RayDopplerPhaseOn();

    // Deferred spectrum-matrix batching (MEZ_DEFER_H=1): PRX enqueues each
    // eval's contraction; one flush per simulation timestamp executes the
    // whole wave. See MatrixBasedChannelModel::TryDeferSpectrumChannelMatrix.
    /**
     * @return true when the resident LT directory holds a fresh entry for
     *         (pair, beams, generation) -- the caller may then defer with an
     *         EMPTY longTermT and an explicit element count, skipping the
     *         transpose + flatten entirely.
     */
    bool DeferLtProbe(uint64_t ltPairKey, uint64_t ltBeamsKey, Time ltGeneratedTime) const;

    /// @return true when long terms are computed on the device from the ray
    /// parameters (MEZ_LT_RAY), which makes the host element matrix optional
    bool LtRayEnabled() const
    {
        return m_ltRayOn;
    }

    /**
     * Whether the host holds the element values of a channel matrix. A link the
     * ray kernel serves in a port-rich bucket never has them, so a host
     * contraction of it would run on zeros.
     * @param matrix the channel matrix
     * @return true when the host values are valid
     */
    bool HostMatrixMaterialised(Ptr<const ChannelMatrix> matrix) const;

    /**
     * Read the element values of device links back to their host matrices, for
     * a host evaluation outside the device routes. With the channel resident,
     * a refresh leaves them on the device only; this regenerates them there
     * from the resident cluster and ray state of the refresh and copies only
     * these links. Links whose matrix is not that of the refresh the device
     * holds are left as they are.
     * @param matrixKeys the antenna-pair keys of the matrices
     */
    void MaterializeHostMatrices(const std::vector<uint64_t>& matrixKeys) const;

    /**
     * Copy a generator link's CIR into its host matrix and tap powers. Under
     * the CUDA data plane a refresh leaves them on the device only.
     * @param matrixKey the antenna-pair key of the matrix
     * @return the summed power of the matrix elements
     */
    double FillAerialHostValues(uint64_t matrixKey) const;

    /**
     * ComputeBeamPairSweepOnDevice for the generator links of the CUDA plane:
     * their element channels are gathered on the device from the generator CIR.
     * Same parameters and result as ComputeBeamPairSweepOnDevice.
     * @param linkKeys antenna-pair keys of the links
     * @param delays per-link cluster delays
     * @param txW tx candidate weights
     * @param rxW rx candidate weights
     * @param txPsd tx PSD giving the resource blocks
     * @param uPorts rx ports
     * @param doppler per-link cluster Doppler phasors
     * @param served set for the links the device swept
     * @param sPortOf tx port of every tx element, or nullptr
     * @param uPortOf rx port of every rx element, or nullptr
     * @return powers [(p*nTx + bt)*nRx + br], empty when none was served
     */
    std::vector<float> AerialBeamPairSweepOnDevice(
        const std::vector<uint64_t>& linkKeys,
        const std::vector<std::vector<double>>& delays,
        const std::vector<PhasedArrayModel::ComplexVector>& txW,
        const std::vector<PhasedArrayModel::ComplexVector>& rxW,
        Ptr<const SpectrumValue> txPsd,
        uint32_t uPorts,
        const std::vector<PhasedArrayModel::ComplexVector>& doppler,
        std::vector<bool>& served,
        const std::vector<uint32_t>* sPortOf,
        const std::vector<uint32_t>* uPortOf) const;

    /**
     * Why the ray long-term path would not take a request for this matrix and
     * antenna pair right now (diagnostic for the host-evaluation abort).
     * @param matrix the channel matrix
     * @param sAnt canonical transmit-side antenna
     * @param uAnt canonical receive-side antenna
     * @return a short reason, or "no decline"
     */
    std::string RayDeclineReason(Ptr<const ChannelMatrix> matrix,
                                 Ptr<const PhasedArrayModel> sAnt,
                                 Ptr<const PhasedArrayModel> uAnt) const;

    /**
     * Defer with GPU LT generation on a directory miss: allocates an LT slot,
     * stages an lt_gen request (element channel resident ring + per-port beam
     * templates and index maps), inserts the directory entry so later evals
     * of the same (pair, beams, generation) probe-hit, and enqueues the
     * normal deferred request against the slot. The LT content materializes
     * at flush, queue-ordered before the spectrum dispatches that read it.
     *
     * @param chanMatrix holder of the canonical element channel
     * @param sAnt canonical s antenna (templates, ports, index maps)
     * @param uAnt canonical u antenna
     * @param isReverse caller orientation vs canonical
     * @param sW the request's beam on the s antenna (the transmitter's is the
     *        one of the transmission, which the antenna may have left)
     * @param uW the request's beam on the u antenna
     * @return the pending matrix, or nullptr to fall back to the full path
     */
    Ptr<Complex3DVector> TryDeferSpectrumChannelMatrixLtGen(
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
        Time ltGeneratedTime) const;

    /**
     * Defer a spectrum request whose long term the device computes from the
     * link's resident ray parameters (lt_ray_kernel), so no element channel
     * is contracted on the host and none is uploaded. Serves any link the
     * last refresh placed on the grid, for any beam pair.
     *
     * @copydetails TryDeferSpectrumChannelMatrixLtGen
     */
    Ptr<Complex3DVector> TryDeferSpectrumChannelMatrixLtRay(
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
        Time ltGeneratedTime) const;

    Ptr<Complex3DVector> TryDeferSpectrumChannelMatrix(
        const std::vector<std::complex<double>>& longTermT,
        const std::vector<double>& clusterDelays,
        const std::vector<std::complex<double>>& doppler,
        const std::vector<double>& sqrtVit,
        uint32_t numRb,
        uint8_t numRxPorts,
        uint8_t numTxPorts,
        Ptr<SpectrumValue> psd,
        uint64_t ltPairKey = 0,
        uint64_t ltBeamsKey = 0,
        Time ltGeneratedTime = Time(),
        uint32_t ltLenOverride = 0) const override;

    bool IsDeferredSpecPending(const void* mat) const override;

    /**
     * @param wraparound the channel's wraparound model, or nullptr for none
     */
    void SetWraparoundModel(Ptr<WraparoundModel> wraparound) override;

    /// Execute every queued deferred spectrum request (same-timestamp event).
    void FlushDeferredSpec() const;

    /// Requests queued in one instant before the queue is started on the
    /// device without waiting, so the device works while the deliveries of
    /// the instant are still being evaluated.
    static constexpr size_t kSubWaveRequests = 2048;

    /**
     * Register a BS->UE link for GPU generation before any evaluation of it
     * happens (placeholder matrix + params entries, antennas registered), so
     * the first DL-control broadcast at t=0 does not generate 4410 channels
     * on the CPU that the first GPU refresh then redraws 5 ms later.
     *
     * @param sMob BS mobility
     * @param uMob UE mobility
     * @param sAnt BS antenna
     * @param uAnt UE antenna
     */
    void PreregisterLink(Ptr<const MobilityModel> sMob,
                         Ptr<const MobilityModel> uMob,
                         Ptr<const PhasedArrayModel> sAnt,
                         Ptr<const PhasedArrayModel> uAnt);

    /// Generate every registered link on the GPU now (one UpdateChannel).
    void PregenerateRegistered();

    /**
     * Wave hook: every link of the wave that has no GPU matrix yet, or whose
     * cached matrix does not fit the antennas the wave evaluates it with
     * (the initial-association sweep leaves reduced-geometry copies under the
     * real antenna ids), is registered at the wave's geometry and the whole
     * link set is generated in ONE batch before the per-link lookups. This is
     * what MEZ_PREGEN did from the NR helper, made generic and driven by the
     * evaluations themselves.
     *
     * @param links The distinct links of the wave.
     */
    void PrepareLinks(const std::vector<LinkSpec>& links) override;

    /**
     * Whether deferred H stays GPU-resident with no per-request readback
     * (env MEZ_H_RESIDENT=1; requires the resident covariance consumer).
     *
     * @return true when interferer H is never copied back eagerly
     */
    static bool HResidentEnabled()
    {
        static const bool on = []() {
            const char* e = std::getenv("MEZ_H_RESIDENT");
            return e && e[0] == '1';
        }();
        return on;
    }

    /**
     * Copy the listed GPU-resident deferred-H matrices into their CPU
     * Complex3DVector storage in ONE batched readback. Matrices without a
     * live residency record are skipped (already materialized or CPU-filled).
     * Consumers that read H VALUES (serving-signal SINR, PDSCH-based CSI)
     * must call this before touching them.
     *
     * @param mats matrices to materialize
     * @return false when a required wave was evicted (values LOST -- the
     *         caller should treat affected matrices as invalid)
     */
    bool MaterializeResidentHBatch(const std::vector<Ptr<const Complex3DVector>>& mats) const;
    // Override the base batch-fresh hook so the small-scale GPU
    // pipeline runs at the start of each tick instead of waiting for
    // an external 10 ms self-scheduled loop. Base does LSP draw; this
    // override additionally calls UpdateChannel() to write GPU cluster
    // delays / ray angles / XPR into m_channelParamsMap, so the
    // per-link GetNewChannel that follows skips the CPU small-scale
    // draw entirely.
    void EnsureBatchFresh() override;
    // Override GetChannel so we control both the matrix AND the
    // channelParams lookup as a unit. The base class's GetChannel
    // calls GenerateChannelParameters mid-call (with UpdatePeriod=0
    // it fires on every eval), which can leave the cached matrix
    // out of sync with the freshly-written m_alpha / m_D / m_angle
    // vectors -- PRX::CalcBeamformingGain then asserts
    // numCluster <= m_alpha.size(). We short-circuit when the
    // mezzanine has populated both maps with a matching (params,
    // matrix) pair this tick.
    Ptr<const ChannelMatrix> GetChannel(Ptr<const MobilityModel> aMob,
                                        Ptr<const MobilityModel> bMob,
                                        Ptr<const PhasedArrayModel> aAntenna,
                                        Ptr<const PhasedArrayModel> bAntenna) override;
    Ptr<MatrixBasedChannelModel::ChannelMatrix> GetNewChannel(
        Ptr<const ThreeGppChannelParams> channelParams,
        Ptr<const ParamsTable> table3gpp,
        Ptr<const MobilityModel> sMob,
        Ptr<const MobilityModel> uMob,
        Ptr<const PhasedArrayModel> sAntenna,
        Ptr<const PhasedArrayModel> uAntenna) const override;

    /**
     * Materialize the per-ray stage (ray angles, coupling, XPR, initial
     * phases) of GPU-generated params that only carry the cluster stage.
     *
     * The normal GPU read-back skips the 8 MB per-ray transfer, leaving
     * m_rayAo*Radian at 0 and m_crossPolarizationPowerRatios at 0; a CPU
     * assembly from such params (any link whose antenna geometry the GPU
     * pipeline has not seen, e.g. the initial-association sweep on
     * sub-array copies after MEZ_PREGEN) yields a degenerate matrix.
     * This runs the base class's own steps 8-10 on the CPU, once, so the
     * CPU fallback draws a valid realization from the GPU cluster stage.
     *
     * @param channelParams The params to complete (in place).
     * @param table3gpp The scenario parameter table.
     * @return true when the ray stage was materialized by this call.
     */
    bool MaterializeRayStage(Ptr<const ThreeGppChannelParams> channelParams,
                             Ptr<const ParamsTable> table3gpp) const;

    // Surfaces longTerm computed by gen_long_term_kernel during the
    // most recent UpdateChannel. PRX::GetLongTerm calls this before
    // falling through to CalcLongTerm; on a match (channelMatrix is
    // the cached one, beam weights identical to the snapshot) we
    // bypass the CPU compute entirely.
    Ptr<const Complex3DVector> GetCachedLongTerm(
        Ptr<const ChannelMatrix> channelMatrix,
        Ptr<const PhasedArrayModel> sAnt,
        Ptr<const PhasedArrayModel> uAnt,
        const PhasedArrayModel::ComplexVector& sW,
        const PhasedArrayModel::ComplexVector& uW) const override;

    // Override the GenSpec hook to dispatch gen_spec_chan_kernel against
    // the longTerm matrix this same back-end produced in the most
    // recent UpdateChannel. Returns nullptr (and PRX falls back to CPU
    // GenSpec) when this link has no GPU-built longTerm entry.
    Ptr<Complex3DVector> TryGenSpectrumChannelMatrix(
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
        const std::vector<double>* dopplerPhase = nullptr) const override;

    // Pre-seed the RB frequency table from a representative PSD so that
    // the first UpdateChannel call can run GenSpecBatch immediately
    // rather than waiting for the first PRX eval to capture rb_freqs.
    // Call this (with txPsd) after pre-warming GetChannel for all links
    // but before the first Simulator::Run() tick to eliminate tick-0
    // TryGenSpecCpuMiss calls (Opt C).
    void CaptureRbFreqs(Ptr<const SpectrumValue> psd);

    /**
     * Check whether a PSD has the band layout of the captured RB frequency table.
     *
     * @param psd The PSD to compare.
     * @return True if the table holds exactly the band centres of the PSD.
     */
    bool RbLayoutMatches(Ptr<const SpectrumValue> psd) const;

    /**
     * Get the largest storage buffer binding the back-end sizes its dispatches to.
     *
     * @return the binding size limit in bytes, or 0 without a device
     */
    uint64_t GetMaxStorageBindingSize() const;

    // Bypass GPU batch dispatch for a phase of the simulation where GPU
    // pre-computation would create stale cache entries (e.g. maxRSRP initial
    // UE attachment uses temporary single-port antenna copies that differ from
    // the user-configured antennas used during real traffic).
    //
    // When true:
    //   - TryGenSpectrumChannelMatrix returns nullptr immediately (CPU fallback).
    //   - EnsureBatchFresh skips UpdateChannel (no GPU batch dispatch or cache writes).
    //
    // NR initial-association code should call SetBypassGpuBatch(true) before the
    // maxRSRP scan and SetBypassGpuBatch(false) after. The real simulation then
    // starts with a clean cache that only holds entries for the configured antennas.
    void SetBypassGpuBatch(bool bypass) override;

    // --- Parallel uncached batch path for initial attachment and REM maps ----
    //
    // Context: NR initial attachment (maxRSRP) and REM-map generation scan
    // every (gNB, UE) pair through many beam angles.  Going through the normal
    // per-link DoCalcRxPowerSpectralDensity path serialises these evaluations;
    // even with the bypass flag above the cost is pure CPU.
    //
    // This method accepts a flat list of (link, beam) descriptors, fires ONE
    // GPU genSpecBatch dispatch covering all of them in parallel, waits for
    // completion, and returns the per-link isotropic power -- without touching
    // m_gpuChanSpctMap.  Results are not cached.
    //
    // Intended callers:
    //   - NrInitialAssociation::PopulateRsrps (replace the per-link loop)
    //   - NrRadioEnvironmentMapHelper (REM map generation, COVERAGE_AREA path)
    //
    // Implemented: the channel matrices/params are still drawn on the CPU via
    // ThreeGppChannelModel::GetChannel, but the per-RB spectrum/fading stage
    // (genSpecBatch) runs on the GPU for the whole batch at once.  Results are
    // not cached in m_gpuChanSpctMap.  Returns an empty vector when the GPU
    // back-end is unavailable, so callers transparently fall back to CPU.
    struct UncachedBatchLink
    {
        Ptr<const MobilityModel> sMob;
        Ptr<const MobilityModel> uMob;
        Ptr<const PhasedArrayModel> sAnt; ///< may have any beam vector already set
        Ptr<const PhasedArrayModel> uAnt;
        /// Optional per-beam override for the maxRSRP beam sweep. When
        /// @c sBeamOverride is non-empty, the GPU batch uses it as the s-side
        /// (gNB) beam instead of @c sAnt's own vector, and keys the per-beam
        /// channel slab by @c sKeyOverride instead of @c sAnt->GetId(). This
        /// lets the sweep share ONE antenna object across all swept beams
        /// rather than minting a fresh-id antenna per beam -- the fresh ids grew
        /// the global out-of-date antenna-pair adjacency matrix and made the
        /// attach sweep O(N^2). Empty / zero => use the antenna's own beam+id
        /// (the default for every normal link).
        PhasedArrayModel::ComplexVector sBeamOverride;
        uint32_t sKeyOverride{0};
    };

    /// @return per-link isotropic received power in the same order as @p links,
    ///         or an empty vector if the GPU path is unavailable.
    std::vector<double> ComputeUncachedBatch(const std::vector<UncachedBatchLink>& links,
                                             Ptr<const SpectrumValue> txPsd);

    /**
     * Declare the region the links of later batches will come from, so that
     * one spatially consistent field covers all of it.
     *
     * The device draws its random fields over the bounds of the links of a
     * batch and keeps them while later batches stay inside. A caller that
     * splits one deployment into batches over different areas, as a radio
     * environment map does, would otherwise get an independent realization
     * per batch, joined at the batch edges.
     *
     * @param minX lowest x of the region (m)
     * @param maxX highest x of the region (m)
     * @param minY lowest y of the region (m)
     * @param maxY highest y of the region (m)
     */
    void SetRandomFieldExtent(double minX, double maxX, double minY, double maxY);

    // Per-RB variant of ComputeUncachedBatch.  Returns the beamformed power
    // sum_rx |sum_tx H[rx,tx,rb]|^2 for every (link, rb) pair as a flat,
    // link-major vector of length nLinks * numRbOut (so element [li*numRb + rb]
    // is link li's power on resource block rb).  numRbOut is set to the number
    // of RBs captured from @p txPsd.  This preserves the per-RB resolution the
    // scalar ComputeUncachedBatch collapses, which REM SINR/SNR math needs to
    // stay bit-identical to the per-point CPU path.  Empty (and numRbOut = 0)
    // when the GPU back-end is unavailable.
    std::vector<float> ComputeUncachedBatchPerRb(const std::vector<UncachedBatchLink>& links,
                                                 Ptr<const SpectrumValue> txPsd,
                                                 uint32_t& numRbOut);

    // Tx-port-0 variant for the initial-attachment maxRSRP sweep. Returns
    // sum_rx |H[rx, txPort0, rb]|^2 per (link, rb) -- all UE (rx) ports but only
    // the first gNB (tx) port -- NOT the all-tx-port sum sum_rx|sum_tx H|^2 that
    // ComputeUncachedBatchPerRb returns. This matches
    // NrInitialAssociation::ComputeRxPsd, which uses Elem(uePort, 0, rb) (tx
    // port 0 only) summed over UE ports. The all-tx-port sum is wrong for the
    // attachment's reconfigured dual-pol gNB: it coherently adds both
    // polarisation tx ports (which largely cancel, ~ -9 dB). REM gNB antennas
    // are single-tx-port so the two reductions coincide there.
    // Empty (and numRbOut = 0) when the GPU back-end is unavailable.
    std::vector<float> ComputeBeamSweepTxPort0PerRb(const std::vector<UncachedBatchLink>& links,
                                                    Ptr<const SpectrumValue> txPsd,
                                                    uint32_t& numRbOut);

    /**
     * Multi-beam variant of ComputeBeamSweepTxPort0PerRb: ONE link per
     * (gNB, UE panel) and the swept gNB beams ride the multibeam kernel as
     * variants of that single link. Removes the per-beam channel-matrix
     * redundancy of the one-link-per-beam sweep (the ray-sum is beam
     * independent, so the old layout recomputed it nBeams times per pair).
     *
     * @param links one link per (gNB, UE panel); the antenna's CURRENT beam is
     *              swept as beam 0
     * @param sBeamVariants per-link additional gNB beams (all links must carry
     *              the same count; count+1 <= 32, the WGSL SB_MAX_BEAMS bound)
     * @param txPsd representative PSD for RB-frequency capture
     * @param numRbOut number of resource blocks in the result rows
     * @param nBeamsOut beams per link in the result (variants + 1)
     * @return (link, beam)-major rows of per-RB forward power
     *         [ (l*nBeamsOut + b)*numRb ... ), empty on GPU unavailability
     */
    /**
     * Dedicated CellScan pair sweep: ONE dispatch computes
     * power(pair, txBeam, rxBeam) = sum_rb |sum_c (rxW.H_c.txW) ds_c(rb)|^2
     * from CPU-materialized element channels (uploaded per call, ~10 MB for
     * 210 links). Self-contained: no interaction with the deferred pipeline.
     *
     * @param chans per-pair element channel oriented (ueElems, gnbElems, clus)
     * @param delays per-pair cluster delays (seconds)
     * @param txW gNB candidate element-weight vectors (uniform arrays)
     * @param rxW UE candidate element-weight vectors
     * @param txPsd representative PSD for the RB grid
     * @param doppler per-pair per-cluster Doppler phasors (same order as delays);
     *                empty => no Doppler (ones). Applied to each cluster's
     *                long-term term, matching CalcBeamformingGain.
     * @param sPortOf with uPortOf, the port of every tx element: the beams are
     *        then full and the powers summed over every (rx port, tx port)
     *        pair (see SlsChanDataPlane::pairSweepPorts); nullptr for masked
     *        beams and uPorts
     * @param uPortOf the port of every rx element, with sPortOf
     * @return (pair, txBeam, rxBeam)-major powers; empty on failure
     */
    std::vector<float> ComputeBeamPairSweep(
        const std::vector<MatrixBasedChannelModel::Complex3DVector>& chans,
        const std::vector<std::vector<double>>& delays,
        const std::vector<PhasedArrayModel::ComplexVector>& txW,
        const std::vector<PhasedArrayModel::ComplexVector>& rxW,
        Ptr<const SpectrumValue> txPsd,
        uint32_t uPorts,
        const std::vector<PhasedArrayModel::ComplexVector>& doppler,
        const std::vector<uint32_t>* sPortOf = nullptr,
        const std::vector<uint32_t>* uPortOf = nullptr) const;

    /**
     * ComputeBeamPairSweep fed from the device: the element matrices of the
     * links are regenerated there from the resident cluster and ray state of
     * the refresh and swept where they are, never crossing to the host.
     *
     * @param linkKeys the antenna-pair keys of the links, site first
     * @param delays per link cluster delays [s]
     * @param txW tx candidate weights
     * @param rxW rx candidate weights
     * @param txPsd PSD giving the RB centre frequencies
     * @param uPorts rx ports
     * @param doppler per link per-cluster Doppler phasors
     * @param served out: per link, whether the device swept it; a link it did
     *        not (one the device grid does not hold in the sweep's orientation)
     *        is left at zero for the caller to sweep from the host
     * @param sPortOf the port of every tx element, as in ComputeBeamPairSweep
     * @param uPortOf the port of every rx element, as in ComputeBeamPairSweep
     * @return powers as ComputeBeamPairSweep, or empty when the device served
     *         no link
     */
    std::vector<float> ComputeBeamPairSweepOnDevice(
        const std::vector<uint64_t>& linkKeys,
        const std::vector<std::vector<double>>& delays,
        const std::vector<PhasedArrayModel::ComplexVector>& txW,
        const std::vector<PhasedArrayModel::ComplexVector>& rxW,
        Ptr<const SpectrumValue> txPsd,
        uint32_t uPorts,
        const std::vector<PhasedArrayModel::ComplexVector>& doppler,
        std::vector<bool>& served,
        const std::vector<uint32_t>* sPortOf = nullptr,
        const std::vector<uint32_t>* uPortOf = nullptr) const;

    std::vector<float> ComputeBeamSweepMultiTxPort0PerRb(
        const std::vector<UncachedBatchLink>& links,
        const std::vector<std::vector<PhasedArrayModel::ComplexVector>>& sBeamVariants,
        Ptr<const SpectrumValue> txPsd,
        uint32_t& numRbOut,
        uint32_t& nBeamsOut,
        bool txPort0Only = true);

    // Drop every cached channel matrix / channel params / link-endpoint / LSP
    // entry accumulated by ComputeUncachedBatch (via the base-class GetChannel).
    // The uncached batch path keeps reusing one mezzanine instance across many
    // grid-point chunks; without this the base maps would grow without bound
    // (one entry per unique antenna/node pair) and stale entries would suppress
    // the fresh per-chunk realizations.  Cheap: just clears the unordered_maps.
    void ClearChannelCaches();

  private:
    // -- UpdateChannel stage pipeline ----------------------------------
    // UpdateChannel() is an orchestrator over the stage methods below.
    // Per-refresh state that flows between stages lives in
    // RefreshWorkspace; per-antenna-bucket state lives in
    // BucketWorkspace. Both are defined in the .cc so that SlsChanWgpu
    // internals (CellParam, LinkParams, ActiveLink, ...) stay out of
    // this header -- the whole point of the mezzanine is to avoid
    // exposing WGPU channel model internals.

    /// Per-refresh scratch state shared by the UpdateChannel stages
    /// (runtime link list, GPU readback vectors, grid dimensions,
    /// fast-path flags). Defined in the .cc; see note above.
    struct RefreshWorkspace;
    /// Per-(sNAnt, uNAnt)-bucket scratch state for the matrix /
    /// longTerm / spectrum stages (active links, longTerm staging,
    /// chunk sizes). Defined in the .cc; see note above.
    struct BucketWorkspace;

    /// Topology-agnostic description of one BS->UE link to feed the GPU
    /// pipeline. Carries everything BuildWorkspaceFromDescriptors needs
    /// WITHOUT any pre-existing CPU channel matrix/params: the two
    /// mobilities, the two antennas (with whatever beam vectors are
    /// already set), the link's ChannelCondition (LOS/NLOS/O2I) and the
    /// UT velocity for Doppler. `s` is the BS/site/transmitter side,
    /// `u` the UE/UT/receiver side. Defined in the .cc; see note above.
    struct LinkDescriptor;

    /**
     * Give every link of a sparse refresh a slot of the device link table.
     * A link keeps its slot while it is in the refresh, so its realization
     * can be kept or drifted; a slot whose link left is reused by the next new
     * link, which then draws afresh. Fills ws.nSlots, ws.slots and each
     * link's lspReadIdx.
     *
     * @param ws The per-refresh workspace (links, cells, terminals built).
     * @param terminalCells cell indices whose transmitter is a terminal.
     */
    void AssignSparseSlots(RefreshWorkspace& ws, const std::vector<bool>& terminalCells);

    /**
     * Build the GPU RefreshWorkspace from an explicit list of link
     * descriptors (topology-agnostic core extracted from
     * CollectRefreshTopology).
     *
     * Constructs the GPU cell/UT/antenna-panel tables and the
     * runtimeLinks vector, groups links into (sNAnt, uNAnt) buckets,
     * assigns each link its lspReadIdx and computes the CRN grid bounds.
     * Unlike CollectRefreshTopology it does NOT read m_channelMatrixMap /
     * m_channelParamsMap: O2I comes from each descriptor's
     * ChannelCondition and velocity from the descriptor, so it can run
     * with no prior CPU channel draw. This is what lets REM (and any
     * future caller) generate channels entirely on the GPU.
     *
     * @param ws The per-refresh workspace to fill.
     * @param links The BS->UE links to model (s=BS side, u=UE side).
     * @return false when there are no usable links / antenna buckets.
     */
    bool BuildWorkspaceFromDescriptors(RefreshWorkspace& ws,
                                       const std::vector<LinkDescriptor>& links);

    /**
     * cu3gppchan (NVIDIA Aerial CUDA) replacement for the WGSL
     * LSP/cluster/matrix pipelines, selected at runtime with
     * MEZ_BACKEND=aerial. Generates the channel for every workspace link
     * on the GPU via statisChanModel and fills m_channelParamsMap /
     * m_channelMatrixMap directly from the Aerial CIR (taps-as-clusters).
     * The per-RB spectrum stage then runs on the CPU
     * (TryGenSpectrumChannelMatrix returns nullptr in aerial mode); the
     * interference-covariance batching is backend-agnostic and keeps
     * working. Defined only when NS3_CU3GPPCHAN is compiled in; the
     * constructor aborts if aerial mode is requested without it.
     */
    void RunAerialPipeline(RefreshWorkspace& ws);

    /**
     * Generate the links of a workspace with cu3gppchan, leaving the CIR on the
     * device: configure the generator if the topology changed, hand it the LOS
     * states and the site and terminal positions, and run it.
     *
     * @param ws the per-refresh workspace
     * @param uncached true for a batch of links that are evaluated once: every run
     *        draws independent small-scale parameters at the terminal positions, from
     *        random fields that stay the same between the batches, and the generator is
     *        kept as long as only the terminals move
     * @param copyCir whether to copy the CIR of every link to the host
     * @return wall time of the generator run, in ms
     */
    double GenerateAerialLinks(RefreshWorkspace& ws, bool uncached, bool copyCir);

    /**
     * @param sNodeId node of the site of a link
     * @param uNodeId node of its terminal
     * @param cell receives the generator cell index
     * @param ut receives the generator UT index
     * @return false if the generator does not know one of the nodes
     */
    bool AerialIndex(uint32_t sNodeId, uint32_t uNodeId, uint32_t& cell, uint32_t& ut) const;

    /**
     * RunUncachedGpuBatch on the cu3gppchan back-end: the generator draws the links and
     * the CUDA data plane evaluates them on the device, or the host does without it.
     *
     * @param ws the workspace of the batch
     * @param nLinks number of links of the batch
     * @param numRb number of resource blocks
     * @return power per link, in the input order, and resource block
     */
    std::vector<float> RunAerialUncachedBatch(RefreshWorkspace& ws, size_t nLinks, uint32_t numRb);

    /**
     * Run the full GPU channel pipeline (LSP -> cluster -> matrix ->
     * longTerm -> spectrum) for an explicit, uncached list of links and
     * return the per-link, per-RB beamformed forward power
     * (sum_rx |sum_tx H[rx,tx,rb]|^2). No per-link CPU channel draw is
     * performed: BuildWorkspaceFromDescriptors + PopulateChannelMaps
     * create all CPU cache entries from GPU output. The power is read
     * back from m_specPowFlat (slot 0; m_batchM is forced to 1 for the
     * duration of the call). Channel caches are cleared on entry.
     *
     * @param links The BS->UE links to evaluate.
     * @param txPsd Representative PSD providing the RB centre frequencies.
     * @param numRbOut Set to the number of RBs (0 on failure).
     * @return flat [nLinks * numRbOut] power, link-major; empty when the
     *         GPU back-end is unavailable.
     */
    std::vector<float> RunUncachedGpuBatch(const std::vector<LinkDescriptor>& links,
                                           Ptr<const SpectrumValue> txPsd,
                                           uint32_t& numRbOut,
                                           bool txPort0Only = false);

    /**
     * Stage 1: site/UT discovery and runtime-link construction
     * (sim-topology adapter over BuildWorkspaceFromDescriptors).
     *
     * Sweeps m_channelMatrixMap, classifies each node as BS or UE side
     * by NetDevice type name, resolves the per-link mobility/antenna/
     * condition/velocity into LinkDescriptors (UT velocity taken from the
     * cached params to preserve exact legacy behaviour), evicts stale
     * m_gpuChanSpctMap entries, then delegates the workspace build to
     * BuildWorkspaceFromDescriptors.
     *
     * @param ws The per-refresh workspace to fill.
     * @return false when there is nothing to do this refresh (no
     *         BS->UE runtime links or no usable antenna buckets), in
     *         which case UpdateChannel returns immediately.
     */
    bool CollectRefreshTopology(RefreshWorkspace& ws);

    /**
     * Stage 2: static-channel (m_updatePeriod=0) fast paths.
     *
     * Path A (no beams changed): extend the generatedTime stamps on all
     * cache entries, zero GPU work. Path B (beams changed): set
     * ws.skipLspCluster so the orchestrator skips the LSP/cluster
     * pipeline and only re-runs the matrix/LT/spec stages.
     *
     * @param ws The per-refresh workspace.
     * @return true when Path A fully handled the refresh (UpdateChannel
     *         returns immediately).
     */
    bool RunStaticFastPaths(RefreshWorkspace& ws);

    /**
     * Shadow fading variate of a link for the device large-scale parameters,
     * see ThreeGppChannelModel::GetAppliedShadowingVariate.
     *
     * @param condition The channel condition of the link.
     * @param siteMob The mobility model of the site endpoint.
     * @param termMob The mobility model of the terminal endpoint.
     * @return The variate, or kNoSfVariate without inter-UE spatial consistency,
     *         when the device draws it from its own field.
     */
    float AppliedShadowingVariate(Ptr<const ChannelCondition> condition,
                                  Ptr<const MobilityModel> siteMob,
                                  Ptr<const MobilityModel> termMob) const;

    /**
     * Stage 3: LSP pipeline (CRN generation + calLinkParam dispatch).
     *
     * Uploads cell/UT params and the scenario-correct TR 38.901
     * Table 7.5-6 LSP marginals + cross-correlations, forces the GPU
     * LOS state to agree with the CPU ChannelCondition verdict
     * (LOS-sync, opt out with MEZ_LOSSYNC=0), generates the correlated
     * random-number grids and dispatches cal_link_param.
     *
     * @param ws The per-refresh workspace (fills ws.tLos/tNlos/tO2i).
     */
    void RunLspPipeline(RefreshWorkspace& ws);

    /**
     * Stage 4: small-scale cluster pipeline (calClusterRay dispatch).
     *
     * Uploads the small-scale config / antenna panel tables / per-
     * condition Table 7.5-6 small-scale parameters, builds the spatial
     * consistency (TR 38.901 7.6.3.2 procedure A) skip mask, runs
     * calClusterRay for the full grid and applies the host-side
     * procedure-A drift for preserved links (opt out with MEZ_SC=0).
     *
     * @param ws The per-refresh workspace (consumes ws.tLos/tNlos/tO2i).
     */
    void RunClusterPipeline(RefreshWorkspace& ws);

    /**
     * Pick the LOS, NLOS and O2I parameter tables of the refresh from a
     * representative link.
     *
     * @param ws The per-refresh workspace (fills ws.tLos/tNlos/tO2i).
     */
    void SelectParamTables(RefreshWorkspace& ws) const;

    /**
     * Upload the small-scale inputs of the refresh topology: the OFDM-grid
     * config, the antenna panels, the table-driven small-scale parameters and
     * the per-cell and per-terminal small-scale parameters.
     *
     * @param ws The per-refresh workspace (consumes ws.tLos/tNlos/tO2i).
     */
    void UploadSmallScaleInputs(RefreshWorkspace& ws) const;

    /**
     * The workspace to replay the matrix stage of the refresh the grid holds.
     *
     * @return the cached workspace, rebuilt when the grid holds a newer refresh,
     *         or nullptr when its topology cannot be built
     */
    RefreshWorkspace* ReplayWorkspace() const;

    /**
     * Stage 5: GPU->CPU readback of link and cluster params.
     *
     * Compact read of LinkParams + ClusterParamsGpu for the full grid;
     * under MEZ_DIAG_H=1 additionally fetches the packed per-ray
     * angles/XPR/initial phases (~8 MB) so the hAB audit can rebuild
     * the matrix from the complete GPU draw. Marks the GPU cluster
     * params fresh for the static-channel fast paths.
     *
     * @param ws The per-refresh workspace (fills ws.linkParams,
     *           ws.clusterParams and the per-ray flat vectors).
     */
    void ReadbackClusterParams(RefreshWorkspace& ws);

    /**
     * Stage 6 (per bucket): bucket preparation.
     *
     * Builds the bucket's ActiveLink list, assembles the hop-relative
     * pre-gathered beam-weight staging arrays for the longTerm kernel,
     * derives the matrix/LT and spec chunk sizes from device limits and
     * sizes the per-thread matrix/longTerm accumulators.
     *
     * @param ws The per-refresh workspace.
     * @param bw The bucket workspace to fill.
     */
    void PrepareBucket(RefreshWorkspace& ws, BucketWorkspace& bw);

    /**
     * Stage 7 (per bucket): chunked channel-matrix + longTerm dispatch.
     *
     * Runs genChannelMatrixAndLongTermFused (or genChannelMatrix alone
     * when beamforming is disabled) chunk by chunk, reading the element
     * matrices and longTerm slabs back into the per-thread flat
     * accumulators.
     *
     * @param ws The per-refresh workspace.
     * @param bw The bucket workspace (consumes the LT staging arrays).
     */
    void GenerateMatricesAndLongTerm(RefreshWorkspace& ws, BucketWorkspace& bw);

    /**
     * Stage 8 (per bucket): write GPU results into the ns-3 caches.
     *
     * Full path: rebuild m_channelParamsMap / m_channelMatrixMap /
     * m_gpuLongTermMap entries from the GPU readbacks and fill the flat
     * delay + spatial-projection arrays consumed by the spectrum batch.
     * Path B (ws.skipLspCluster): only refresh matrix timestamps and
     * rebuild LT entries from the new longTerm output.
     *
     * @param ws The per-refresh workspace.
     * @param bw The bucket workspace.
     */
    void PopulateChannelMaps(RefreshWorkspace& ws, BucketWorkspace& bw);

    /**
     * Stage 9 (per bucket): batched spectrum-channel pre-computation.
     *
     * Dispatches genSpecBatch for M lookahead slots per chunk (Doppler
     * extrapolated per slot), scatters the per-port H and scalar power
     * readbacks into the bucket's disjoint regions of m_specHFlat /
     * m_specPowFlat and records per-link GpuChanSpctEntry metadata.
     *
     * @param ws The per-refresh workspace.
     * @param bw The bucket workspace.
     */
    void RunSpectrumBatch(RefreshWorkspace& ws, BucketWorkspace& bw);

    /**
     * Stage 10: MEZ_DIAG_H=1 diagnostic audits (pure instrumentation).
     *
     * Per-stage power audits (matrixPower/longTermPower), pattern and
     * LSP statistics, and the per-link GPU-vs-CPU comparators (ltAB,
     * hAB/hABel, cohAB, bfAB, angAB, bfPG, clusterPow, geom). No-op
     * unless the MEZ_DIAG_H environment variable is set to 1.
     *
     * @param ws The per-refresh workspace.
     */
    void RunDiagnosticAudits(RefreshWorkspace& ws);

    // -- TryGenSpectrumChannelMatrix serving paths ---------------------
    // TryGenSpectrumChannelMatrix() is an orchestrator over the helpers
    // below. The early-return order is load-bearing: bypass flag ->
    // batch-entry hit -> rb_freqs capture -> D-3b CPU-miss fill ->
    // env-gated per-eval GPU dispatch -> nullptr (PRX CPU GenSpec).

    /**
     * Serve a PRX eval from the batched spectrum cache (hit path).
     *
     * Looks up the beam-aware MixBeamKey(link, sW, uW) entry written by
     * RunSpectrumBatch (or by a previous ServeCpuMissEntry fill) and
     * validates it against the caller's generatedTime, port orientation
     * (forward = stored DL ports, reverse = swapped), numRb and rb-freqs
     * hash. On a valid hit it selects the M>1 lookahead slot covering
     * Simulator::Now() and builds the output: either the (1,1,numRb)
     * scalar amplitude matrix from the reduced power rows (scalarPsdOk
     * with one rx port) or the caller-oriented per-port
     * H * sqrt(inPsd[rb]) (reverse evals transpose the canonical DL
     * matrix). Repeat evals with an identical (batch, slot, PSD
     * fingerprint) triple return the previously built output Ptr
     * untouched through the entry's 2-deep HitOutCache ring.
     *
     * On an invalid or absent entry, the first probe of the eval (the
     * longTerm == nullptr call) records the miss reason via
     * SLS_PHASE_SCOPE (Mez::Miss::*) and nullptr is returned so the
     * orchestrator falls through to the CPU-miss / CPU GenSpec paths.
     *
     * @param channelMatrix The link's channel matrix (may be nullptr,
     *                      which is an immediate miss).
     * @param longTerm The caller's longTerm; only used to gate the
     *                 miss-reason accounting to the first probe per eval.
     * @param inPsd The transmit power spectral density.
     * @param numRb Number of resource blocks.
     * @param numRxPorts Receive ports in the caller's orientation.
     * @param numTxPorts Transmit ports in the caller's orientation.
     * @param isReverse True for uplink (reverse-orientation) evals.
     * @param sWBeamHash Hash of the s-antenna beamforming vector.
     * @param uWBeamHash Hash of the u-antenna beamforming vector.
     * @param scalarPsdOk True when the caller accepts the scalar
     *                    (1,1,numRb) power-only representation.
     * @return The spectrum channel matrix, or nullptr on cache miss.
     */
    Ptr<Complex3DVector> TryServeBatchEntry(Ptr<const ChannelMatrix> channelMatrix,
                                            Ptr<const Complex3DVector> longTerm,
                                            Ptr<const SpectrumValue> inPsd,
                                            uint32_t numRb,
                                            uint8_t numRxPorts,
                                            uint8_t numTxPorts,
                                            bool isReverse,
                                            uint64_t sWBeamHash,
                                            uint64_t uWBeamHash,
                                            bool scalarPsdOk) const;

    /**
     * Capture the RB subband centre frequencies from the first PSD seen.
     *
     * No-op unless m_batchRbFreqs is still empty. Fills m_batchRbFreqs
     * and m_batchRbFreqsHash from inPsd's band layout so the next
     * UpdateChannel can dispatch gen_spec_batch_kernel (and the D-3b
     * miss fill in the SAME eval already qualifies).
     *
     * @param inPsd The transmit power spectral density (may be nullptr).
     * @param numRb Number of resource blocks expected in the layout.
     */
    void MaybeCaptureBatchRbFreqs(Ptr<const SpectrumValue> inPsd, uint32_t numRb) const;

    /**
     * Phase D-3b: on-demand CPU fill of the spectrum cache (miss path).
     *
     * When the batched GenSpec path didn't pre-compute this link, run
     * the canonical contraction H[rx,tx,rb] = sum_c longTerm[c,rx,tx] *
     * delayT[c,rb] once on CPU, stash it (plus both scalar power
     * reductions) into the CPU-section flat arrays under the beam-aware
     * key, and return this eval's output built exactly like the hit
     * path (scalar or full-H, caller-oriented, HitOutCache stamped so
     * the next identical eval identity-hits). Wrapped in
     * SLS_PHASE_SCOPE "Mez::TryGenSpecCpuMiss".
     *
     * All shape preconditions (longTerm pages/ports vs channelMatrix
     * and caller orientation, delayT/sqrtVit sizes, non-empty
     * m_batchRbFreqs) are checked internally; returns nullptr when any
     * fails so the orchestrator can fall through.
     *
     * @param channelMatrix The link's channel matrix.
     * @param channelParams The link's channel params.
     * @param longTerm The longTerm matrix in canonical (DL) orientation.
     * @param inPsd The transmit power spectral density.
     * @param delayT Per-(cluster, rb) delay phasors.
     * @param sqrtVit Per-rb sqrt(Vit) scaling (precondition check only).
     * @param numRb Number of resource blocks.
     * @param numRxPorts Receive ports in the caller's orientation.
     * @param numTxPorts Transmit ports in the caller's orientation.
     * @param isReverse True for uplink (reverse-orientation) evals.
     * @param sWBeamHash Hash of the s-antenna beamforming vector.
     * @param uWBeamHash Hash of the u-antenna beamforming vector.
     * @param scalarPsdOk True when the caller accepts the scalar
     *                    (1,1,numRb) power-only representation.
     * @return The spectrum channel matrix, or nullptr when the
     *         preconditions don't hold.
     */
    Ptr<Complex3DVector> ServeCpuMissEntry(Ptr<const ChannelMatrix> channelMatrix,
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
                                           const std::vector<double>* dopplerPhase = nullptr) const;

    /**
     * Per-eval GPU GenSpec dispatch, disabled unless MEZ_GPU_SPEC=1.
     *
     * Kept as scaffolding for a future batched approach (see the
     * comment in the implementation for the measured per-dispatch
     * overhead that makes it a net loss today). When enabled, packs
     * delayT/sqrtVit to f32, dispatches gen_spec_chan_kernel against
     * the link's GPU longTerm slab and converts the readback to a
     * Complex3DVector.
     *
     * @param channelMatrix The link's channel matrix.
     * @param channelParams The link's channel params.
     * @param delayT Per-(cluster, rb) delay phasors.
     * @param sqrtVit Per-rb sqrt(Vit) scaling.
     * @param numRb Number of resource blocks.
     * @param numRxPorts Receive ports in the caller's orientation.
     * @param numTxPorts Transmit ports in the caller's orientation.
     * @param isReverse True for uplink (reverse-orientation) evals.
     * @return The spectrum channel matrix, or nullptr when disabled or
     *         the GPU entry is unavailable/stale.
     */
    Ptr<Complex3DVector> DispatchPerEvalGpuSpec(Ptr<const ChannelMatrix> channelMatrix,
                                                Ptr<const ChannelParams> channelParams,
                                                const std::vector<std::complex<double>>& delayT,
                                                const std::vector<double>& sqrtVit,
                                                uint32_t numRb,
                                                uint8_t numRxPorts,
                                                uint8_t numTxPorts,
                                                bool isReverse) const;

    // -- GPU back-end handle -------------------------------------------
    std::unique_ptr<SlsChanWgpu> m_wgpuChannel;
    /// cu3gppchan (Aerial CUDA) channel-generation backend, selected with
    /// MEZ_BACKEND=aerial (requires -DNS3_CU3GPPCHAN=ON). Type-erased
    /// (shared_ptr<void>) so this header stays CUDA-free and the class
    /// layout is identical whether or not the backend is compiled in.
    std::shared_ptr<void> m_aerialChannel;
    /// True when MEZ_BACKEND=aerial was requested via the environment.
    bool m_useAerialBackend{false};
    /// True when MEZ_LT_GEN=1 was set when this model was built: the long
    /// terms of a deferred evaluation are then generated on the device.
    bool m_ltGenOn{false};
    /// Long terms from the resident ray parameters (path D); MEZ_LT_RAY=0
    /// contracts the host matrix instead, as the route declined requests take.
    bool m_ltRayOn{true};
    /// MEZ_HOST_MATRIX: materialise the element matrix on the host even for a
    /// bucket the ray long-term kernel serves (tests compare against it); on
    /// by default without the channel hook, whose deliveries contract on the host
    bool m_hostMatrixAlways{false};
    /// MEZ_GRID_ALL: links from a transmitting terminal ride the device too,
    /// on a sparse link table (otherwise they take the host path).
    bool m_gridAll{false};
    /// Slots the last refresh drew afresh on the device (neither kept nor unused)
    uint32_t m_lastClusterDraws{0};
    /// Region the random fields cover at least (minX, maxX, minY, maxY), if set
    std::optional<std::array<double, 4>> m_fieldExtent;
    /// CUDA data plane (MEZ_BACKEND=aerial with MEZ_CUDA_PLANE=1, the
    /// default): the per-slot contract, covariance batch and pair sweep run
    /// on the device cu3gppchan generates into, fed from its CIR blocks.
    /// Type-erased like m_aerialChannel; null on the WebGPU plane.
    std::shared_ptr<void> m_cudaPlane;

    /// Aerial link index of a generated link, keyed by the antenna-pair key
    /// (the LT pair key), so a channel-ring slot can be gathered from the
    /// device CIR instead of uploaded from the host matrix.
    struct AerialLinkRef
    {
        uint32_t cell{0};      ///< generator cell index
        uint32_t ut{0};        ///< generator UT index
        uint32_t nTaps{0};     ///< pages the link carries
        uint32_t uRows{0};     ///< UE panel rows
        uint32_t uCols{0};     ///< UE panel cols
        uint32_t uPols{0};     ///< UE polarizations
        uint32_t sRows{0};     ///< BS panel rows
        uint32_t sCols{0};     ///< BS panel cols
        uint32_t sPols{0};     ///< BS polarizations
        uint64_t paramsKey{0}; ///< key of the link's channel parameters
    };

    std::unordered_map<uint64_t, AerialLinkRef> m_aerialLinkByPair;
    /// Channel-ring slots of the current wave gathered from the device CIR
    /// (the host-uploaded ones are in m_chUpOffsets / m_chUpArena).
    mutable std::vector<SlsChanDataPlane::ChanSlotSource> m_chDevSrc;

    /**
     * The device data plane serving the deferred contract, covariance
     * batch and pair sweep: the CUDA plane when active, else the WebGPU one.
     * @return the plane, or nullptr when no device is available
     */
    SlsChanDataPlane* DataPlane() const;
    /// ns-3 node id -> Aerial config index, frozen at aerial-configure time.
    /// CollectRefreshTopology sweeps an unordered map, so the workspace
    /// cid/uid assignment can RESHUFFLE between refreshes; the Aerial model
    /// keeps the configure-time ordering, so every per-link access must be
    /// translated through these stable node-id maps (otherwise links read
    /// each other's CIR after the first rehash).
    std::unordered_map<uint32_t, uint32_t> m_aerialCellIdxByNode;
    std::unordered_map<uint32_t, uint32_t> m_aerialUtIdxByNode;
    /// The generator was configured for uncached batches, not for refreshes
    bool m_aerialUncached{false};
    /// Sim time of the last aerial regeneration (freshness fast-path:
    /// within one refresh period the realization is valid -- parity with
    /// the WGSL Path A which skips work on intra-period refresh calls).
    std::optional<Time> m_lastAerialRegenTime;
    /// Most-recent GPU-enabled instance, for GetActiveGpuInstance() (Lever B).
    static ThreeGppChannelModelWgpuMezzanine* s_activeGpuInstance;
    mutable std::unordered_map<uint32_t, Ptr<const PhasedArrayModel>> m_antennaIdToObjectMap;

    /// Nodes that carry no NetDevice and were registered as the transmitting
    /// end of a prepared link. The refresh tells the two ends of a link apart
    /// by NetDevice type name, which a scenario built directly on the spectrum
    /// module (a calibration harness, a unit test) does not have; there this
    /// stands in. Nodes that do have a NetDevice are classified by it as
    /// before, so a simulation carrying devices is unaffected.
    mutable std::unordered_set<uint32_t> m_deviceFreeTxNodes;

    /// Antenna-pair keys of the links the device actually models. The topology
    /// keeps gNB-gNB and UE-UE pairs off the device on purpose and leaves them
    /// to the CPU, so a deferral taken for one of them is never filled in: the
    /// reduction then returns the input power untouched and the interferer
    /// arrives with no channel applied at all.
    mutable std::unordered_set<uint64_t> m_deviceLinkKeys;

    /// The channel's wraparound model, when it has one. The device topology
    /// holds one position per node, so a link whose transmitter is wrapped has
    /// to have that position asked for per receiver rather than read off the
    /// node.
    Ptr<WraparoundModel> m_wraparound;
    // Dedup the per-link EnsureBatchFresh calls within the same
    // simulator tick so the small-scale GPU work runs at most once per
    // tick instead of once per link. std::optional so the very first
    // tick still triggers a refresh (Time::Zero() is a valid tick).
    std::optional<Time> m_lastMezBatchTime;

    // Phase D: periodic-refresh state.
    // Period at which PeriodicRefresh runs. Defaults to the channel
    // update period (m_updatePeriod) on the base, but is decoupled --
    // setting MezRefreshPeriod=0 disables the periodic loop and falls
    // back to the on-demand EnsureBatchFresh path.
    Time m_refreshPeriod;

    /**
     * Effective refresh period for the periodic GPU loop.
     *
     * A negative MezRefreshPeriod (the default) means "track UpdatePeriod":
     * the GPU refresh cadence follows the channel-expiry cadence with no
     * second knob to keep in sync. UpdatePeriod=0 (static channel) falls
     * back to 100 ms, matching the effectivePeriod rule in EnsureBatchFresh.
     * An explicitly non-negative MezRefreshPeriod overrides (0 disables the
     * periodic loop entirely, as before).
     *
     * @return the period the periodic refresh loop should use
     */
    Time RefreshPeriod() const
    {
        if (m_refreshPeriod.IsNegative())
        {
            // Track UpdatePeriod exactly: a zero period is a STATIC channel on
            // the CPU model (generated once, never updated), so the refresh
            // loop stays off. (Mapping it to 100 ms re-stamped every matrix
            // each 100 ms and re-drew beam-dependent state on a frozen
            // scenario -- the beam-selection parity flaked and the
            // period-0 A/D equivalence example ran a non-static GPU channel.)
            return m_updatePeriod;
        }
        return m_refreshPeriod;
    }

    bool m_periodicRefreshScheduled = false;

    // Opt H: multi-tick UpdateChannel reuse.
    // EnsureBatchFresh calls UpdateChannel only once every m_ucPeriod
    // simulator ticks. Default=1 (every tick, same as before). Higher
    // values amortize the UC cost over more PRX evals at the cost of
    // using a stale channel for up to (m_ucPeriod-1) ticks.
    uint32_t m_ucPeriod{1};
    uint32_t m_ucTickCount{0};
    // UpdateChannel simtime gate.
    // Mirrors base-class semantics: m_updatePeriod=0 means static channel
    // (UpdateChannel fires exactly ONCE, at the first non-empty tick), and
    // m_updatePeriod>0 fires every m_updatePeriod of simulated time.
    // Negative sentinel means "never fired yet" so the first call always
    // triggers a dispatch regardless of m_updatePeriod.
    // This prevents staging-buffer accumulation when EnsureBatchFresh is
    // called thousands of times per simtime-second (NR with many UEs).
    Time m_lastUCSimTime{Seconds(-1.0)};

    // GPU-built longTerm cache. Keyed by (sAntId, uAntId) the same way
    // m_channelMatrixMap is. Each entry holds the longTerm matrix the
    // GPU kernel produced this tick + the snapshot of (sW, uW) that
    // went into it -- GetCachedLongTerm only returns a hit when both
    // the channelMatrix m_generatedTime matches AND the caller's beam
    // weights still equal the snapshot.
    struct GpuLongTermEntry
    {
        Ptr<const Complex3DVector> longTerm;
        // Hash the beam-weight snapshot rather than copying the
        // ComplexVector. The CPU PRX::GetLongTerm cache stores the
        // full vector (it needs operator!= for the equality check),
        // but in this back-end we control both ends -- we hash the
        // current sW/uW at insertion and re-hash at lookup time. A
        // 64-bit collision on two distinct beam vectors yielding a
        // false-positive cache hit is ~1 in 1.8e19 and not a concern
        // for any realistic sim. Avoids the 1900 x (sW+uW copy) per
        // tick the populate loop was paying in Debug.
        uint64_t sWHash{0};
        uint64_t uWHash{0};
        size_t sWSize{0};
        size_t uWSize{0};
        Time generatedTime;
        // Index into SlsChanWgpu's longTermOutBuf_ for this link, so
        // the GenSpec hook can address the per-link slab.
        uint32_t gpuLinkIdx{0};
        // longTerm shape -- the GenSpec kernel needs these to walk
        // the longTerm buffer's column-major layout correctly. uPorts
        // and sPorts come from the BS/UE antenna geometry at the
        // moment of dispatch, so they're stable for the lifetime of
        // the entry.
        uint32_t ltUPorts{0};
        uint32_t ltSPorts{0};
    };

    mutable std::unordered_map<uint64_t, GpuLongTermEntry> m_gpuLongTermMap;

    /**
     * Multi-beam longTerm cache (A1). m_gpuLongTermMap holds ONE entry per
     * link, for the beam the link happened to carry when UpdateChannel ran
     * (the "snapshot" beam). Measurement (SLS_LT_STATS) showed that beam is
     * essentially never the one PRX later evaluates: snapshot hit rate 0.0%
     * over 2.75M calls, 86% of misses because the beam differs (hash) and 14%
     * because the link was not batched (noEntry). Every miss falls through to
     * a serial CPU CalcLongTerm -- 148.5 s, 18% of a 10 ms-update run.
     *
     * 92.3% of those misses ask for a (link, beam) pair that was already seen
     * on a PRIOR tick, so recording the pairs on tick N and batching them onto
     * the GPU at tick N+1's refresh serves them from cache instead.
     *
     * Keyed by MixBeamKey(linkKey, sWHash, uWHash) so several beams per link
     * coexist. NOT a memo across refreshes: longTerm depends on the channel
     * matrix, so every entry is rebuilt each refresh -- the recorded set only
     * says WHICH pairs to compute, never that an old value may be reused.
     */
    mutable std::unordered_map<uint64_t, GpuLongTermEntry> m_gpuLongTermMultiMap;

    /// A (link, beam pair) that missed the cache and should be batched onto
    /// the GPU at the next refresh. Holds the beam vectors themselves because
    /// the refresh must recompute longTerm from the new channel matrix.
    struct WantedBeam
    {
        uint64_t linkKey{0};                ///< MatrixBasedChannelModel::GetKey(sAntId, uAntId)
        PhasedArrayModel::ComplexVector sW; ///< gNB-side beam weights
        PhasedArrayModel::ComplexVector uW; ///< UE-side beam weights
        uint64_t sWHash{0};                 ///< hash of sW at record time
        uint64_t uWHash{0};                 ///< hash of uW at record time
    };

    /// Pairs recorded this tick, keyed by MixBeamKey; consumed by the next
    /// refresh. Bounded by m_ltMultiBeamCap to keep the batch (and memory)
    /// finite when a scenario churns beams.
    mutable std::unordered_map<uint64_t, WantedBeam> m_wantedBeams;

    /// Authoritative per-slot work list published by the scheduler via
    /// RegisterSlotWanted. When non-empty and SlotDrivenEnabled(), the refresh
    /// builds m_wantedByLink from THIS rather than ranking m_wantedBeams by use
    /// count: no prediction, hence no staleness lag and no coverage miss.
    mutable std::unordered_map<uint32_t,
                               std::vector<std::pair<PhasedArrayModel::ComplexVector, uint64_t>>>
        m_slotBeams;

    /// Per-link beam variants for ONE uncached multi-beam sweep call, keyed by
    /// MatrixBasedChannelModel::GetKey(sAntId, uAntId). Consumed (moved into
    /// m_wantedByLink) by the next BuildWorkspaceFromDescriptors.
    mutable std::unordered_map<uint64_t, std::vector<WantedBeam>> m_uncachedBeamVariants;

    /// Non-zero while a ComputeBeamSweepMultiTxPort0PerRb call is in flight:
    /// the number of beam variants to force through the LT/spectrum variant
    /// pipeline regardless of the MEZ_LT_MULTIBEAM / MEZ_SPEC_VARIANTS envs.
    uint32_t m_forceBeamVariants{0};

    /// One deferred spectrum request (MEZ_DEFER_H=1).
    struct DeferredSpecReq
    {
        uint32_t ltOff{0};          ///< f32 offset: LT arena, or GPU LT-cache slot (M4)
        uint32_t ltLen{0};          ///< complex elements (numCluster * rxtx)
        std::vector<double> delays; ///< per-cluster delays (s), double: see m_batchRbFreqsD
        std::vector<std::complex<float>> dop; ///< eval-time Doppler phasors
        std::vector<double> sqrtVit;          ///< per-RB sqrt(input PSD)
        uint32_t numRb{0};                    ///< resource blocks
        uint8_t numRxPorts{0};                ///< rows of h
        uint8_t numTxPorts{0};                ///< cols of h
        Ptr<Complex3DVector> h;               ///< fill target
        Ptr<SpectrumValue> psd;               ///< PSD rewrite target
        uint32_t auditLtOff{UINT32_MAX};      ///< audit: arena copy of LT
        bool ltFresh{false};                  ///< audit: slot uploaded this wave
        bool pooled{false};                   ///< the target pool also holds h
    };

    mutable std::vector<DeferredSpecReq> m_deferredSpecQueue; ///< pending requests
    /// Retired queue storage from the previous flush; swapped back at enqueue
    /// so the per-request vectors keep their capacity (the per-req
    /// delays/dop/sqrtVit allocations were ~1M mallocs per data leg).
    mutable std::vector<DeferredSpecReq> m_deferredSpecSpare;
    /// f32 LT arena for the CURRENT wave: PRX's longTermT is packed here at
    /// defer time (no per-eval allocation); cleared after each flush.
    mutable std::vector<std::complex<float>> m_deferredLtArena;

    /// GPU LT-cache directory (M4, MEZ_LT_RESIDENT=1): (pairKey^beams, gen)
    /// -> slot offset (complex elements). Slots are fixed-size, allocated by a
    /// ring cursor; stale entries are overwritten by allocation order.
    struct GpuLtSlot
    {
        uint32_t offElems{0}; ///< slot offset in complex elements
        Time gen;             ///< matrix generation stamp at upload
    };

    mutable std::unordered_map<uint64_t, GpuLtSlot> m_gpuLtDir;
    mutable std::vector<uint64_t> m_gpuLtSlotKey; ///< slot -> directory key
    mutable uint32_t m_gpuLtCursor{0};            ///< ring allocation cursor
    mutable uint32_t m_gpuLtCursorB{0};           ///< class-B (psd-only) ring cursor
    mutable uint32_t m_gpuLtCursorW{0};           ///< wide-slot ring cursor

    /// Long-term cache geometry: narrow slots for ordinary links and wide
    /// slots for port-rich ones (gNB to gNB), in the one cache buffer.
    struct LtRingGeometry
    {
        uint32_t narrowElems{0}; ///< complex elements per narrow slot
        uint32_t wideElems{0};   ///< complex elements per wide slot
        uint32_t nNarrow{0};     ///< narrow slots, at the start of the cache
        uint32_t nWide{0};       ///< wide slots, after the narrow ones
    };

    /**
     * @return the cache geometry (MEZ_LT_CACHE_MB, MEZ_LT_WIDE_MB,
     * MEZ_LT_WIDE_RXTX), read once
     */
    static const LtRingGeometry& LtRing();
    /**
     * Take a slot for a long term, evicting the ring's oldest entry, and
     * enter it in the directory.
     * @param key directory key (pair and beams)
     * @param gen realisation stamp
     * @param ltElems long-term length in complex elements
     * @param classB true for a psd-only (class-B) entry
     * @return the slot offset in complex elements, or UINT32_MAX when no slot
     * is free this wave or the entry does not fit
     */
    uint32_t AllocLtSlot(uint64_t key, Time gen, uint32_t ltElems, bool classB) const;
    /**
     * @param offElems a slot offset in complex elements
     * @return its slot index (narrow slots first, then wide)
     */
    static uint32_t LtSlotIndexOf(uint32_t offElems);
    mutable std::vector<uint64_t> m_ltSlotWaveStamp; ///< slot -> last wave epoch referencing it
    /// Slots of each long-term ring region (narrow class A, narrow class B,
    /// wide) referenced by the current wave: {wave epoch, count}. A full
    /// region refuses an allocation without scanning it.
    mutable std::array<std::pair<uint64_t, uint32_t>, 3> m_ltRegionUse{};
    /// Channel-ring slots referenced by the current wave: {wave epoch, count}.
    mutable std::pair<uint64_t, uint32_t> m_chanSlotUse{0, 0};

    /**
     * Mark a long-term slot referenced by the current wave.
     * @param slot the slot index
     */
    void StampLtSlot(uint32_t slot) const;

    /**
     * Mark a channel-ring slot referenced by the current wave.
     * @param slot the slot index
     */
    void StampChanSlot(uint32_t slot) const;

    /// One started contraction of a queued wave, read at completion.
    struct PendingDeferredChunk
    {
        std::vector<size_t> idxs;    ///< requests of the wave in this chunk
        std::vector<uint32_t> hOffs; ///< their H offsets in the output wave
        uint32_t numRb{0};           ///< resource blocks of the chunk
        uint64_t waveId{0};          ///< resident output wave
        uint64_t ticket{0};          ///< data plane ticket
    };

    /// A queued wave whose contractions were started but not yet read.
    struct PendingDeferredWave
    {
        std::vector<DeferredSpecReq> work;        ///< the wave's requests
        std::vector<PendingDeferredChunk> chunks; ///< its started contractions
    };

    mutable std::deque<PendingDeferredWave> m_pendingWaves; ///< started, in submission order
    size_t m_subWaveRequests{kSubWaveRequests};             ///< queue length that starts a sub-wave
    mutable uint64_t m_subWavesStarted{0};                  ///< sub-waves started before the flush

    /**
     * Start the queued requests on the device. With resident H and long
     * terms, the contractions are started without waiting and the wave is
     * kept until CompleteDeferredWaves; otherwise the wave is completed here.
     */
    void SubmitDeferredWave() const;

    /// Read every started wave, in submission order, and finish its requests.
    void CompleteDeferredWaves() const;

    /**
     * Serve the requests that no contraction served on the host, and recycle
     * the wave's request objects.
     * @param work the wave's requests
     */
    void FinishDeferredWaveOnHost(std::vector<DeferredSpecReq>& work) const;

    /**
     * Write the results of one contraction into its requests.
     * @param work the wave's requests
     * @param idxs requests of the wave in the contraction
     * @param hOffs their H offsets in the output wave
     * @param numRb resource blocks
     * @param waveId the resident output wave
     * @param hOut the H wave, when it was read back
     * @param psdRows the PSD per (request, rb)
     * @param registerResident record the matrices as resident on the device
     * @param served receives the requests served
     */
    void FinishDeferredChunk(std::vector<DeferredSpecReq>& work,
                             const std::vector<size_t>& idxs,
                             const std::vector<uint32_t>& hOffs,
                             uint32_t numRb,
                             uint64_t waveId,
                             const std::vector<std::complex<float>>& hOut,
                             const std::vector<float>& psdRows,
                             bool registerResident,
                             std::vector<size_t>& served) const;

    /**
     * Dispatch the requests queued so far when a ring has no slot left for
     * this wave, so the rest of the wave continues in the freed rings instead
     * of falling back to the host.
     *
     * @return true if a queued wave was dispatched
     */
    bool SplitWave() const;
    mutable uint64_t m_waveSplits{0}; ///< waves dispatched early because a ring was full
    uint32_t m_ltRegionCap{0};        ///< slots per long-term ring region, if nonzero (tests)

    /// Element-channel resident ring (GPU-LT-on-miss): pairKey -> slot.
    struct GpuChanSlot
    {
        uint32_t offElems{0}; ///< slot offset in the channel ring (elements)
        Time gen;             ///< realization the slot content belongs to
    };

    mutable std::unordered_map<uint64_t, GpuChanSlot> m_gpuChanDir; ///< chan ring directory
    mutable std::vector<uint64_t> m_gpuChanSlotKey;                 ///< chan slot -> directory key
    mutable std::vector<uint64_t> m_chanSlotWaveStamp;              ///< chan slot -> wave epoch
    mutable uint32_t m_gpuChanCursor{0};                            ///< chan ring cursor
    mutable std::vector<uint64_t> m_chUpOffsets;                    ///< staged chan uploads (bytes)
    mutable std::vector<uint32_t> m_chUpLens;                       ///< staged chan upload lengths
    mutable std::vector<std::complex<float>> m_chUpArena;           ///< staged chan payload
    mutable std::vector<uint32_t> m_ltGenMeta;         ///< staged lt-gen meta (12 u32/req)
    mutable std::vector<uint32_t> m_ltGenMaps;         ///< staged port-element maps
    mutable std::vector<std::complex<float>> m_ltGenW; ///< staged beam templates

    /// CPU fallback inputs per staged lt-gen request (dispatch failure only).
    struct LtGenFb
    {
        Ptr<const ChannelMatrix> chan; ///< holder of the element channel
        uint32_t metaBase{0};          ///< offset of this request in m_ltGenMeta
    };

    mutable std::vector<LtGenFb> m_ltGenFb; ///< per-request fallback handles

    /// Grid slot of a link at the last refresh, for the ray long-term kernel.
    struct RayLinkSlot
    {
        uint32_t lspReadIdx{0}; ///< index into the grid's link/cluster/ray buffers
        uint32_t cid{0};        ///< site index (transmit-side panel)
        uint32_t uid{0};        ///< terminal index (receive-side panel)
    };

    /// paramsKey -> grid slot, rebuilt by every refresh
    std::unordered_map<uint64_t, RayLinkSlot> m_rayLinkSlot;
    Time m_rayGridGen{Seconds(-1)}; ///< stamp of the refresh the grid holds
    /// Topology of the refresh the grid holds, for replays of its matrix stage
    /// (MaterializeHostMatrices, ComputeBeamPairSweepOnDevice); built once per
    /// refresh, as rebuilding it walks every link.
    mutable std::shared_ptr<RefreshWorkspace> m_replayWs;
    mutable Time m_replayWsGen{Seconds(-1)};           ///< m_rayGridGen m_replayWs was built for
    uint32_t m_rayNRays{0};                            ///< rays per cluster on the grid
    mutable std::vector<uint32_t> m_ltRayMeta;         ///< staged lt-ray meta (16 u32/req)
    mutable std::vector<uint32_t> m_ltRayMaps;         ///< staged port-element maps
    mutable std::vector<std::complex<float>> m_ltRayW; ///< staged beam templates
    mutable std::vector<LtGenFb> m_ltRayFb;            ///< per-request fallback handles
    mutable std::vector<uint32_t> m_ltRayLinks; ///< [lsp, cid, uid, 0] per distinct wave link
    mutable std::unordered_map<uint32_t, uint32_t> m_ltRayLinkIdx;     ///< lspReadIdx -> wave link
    mutable std::unordered_map<uint32_t, uint32_t> m_ltRayMapOffByAnt; ///< antenna id -> map offset

    /// MEZ_SC_AUDIT: host-drifted vectors awaiting comparison with the GPU drift
    struct ScAuditRef
    {
        uint32_t nClus{0};    ///< reduced cluster count
        DoubleVector delay;   ///< drifted normalised delays (s)
        DoubleVector power;   ///< drifted cluster powers
        Double2DVector angle; ///< drifted cluster angles (deg)
    };

    mutable std::unordered_map<uint64_t, ScAuditRef> m_scAuditRef;
    mutable uint64_t m_ltWaveEpoch{1};                    ///< current defer-wave epoch
    mutable std::vector<uint64_t> m_ltUpOffsets;          ///< staged upload offsets (bytes)
    mutable std::vector<uint32_t> m_ltUpLens;             ///< staged payload lengths (elems)
    mutable std::vector<std::complex<float>> m_ltUpArena; ///< staged payload pool

    /**
     * Open-addressing pointer set (linear probing, backward-shift erase) for
     * the matrices awaiting a deferred fill: one insert + one erase per
     * evaluation, ~140M per simulated second, which as an unordered_set was a
     * node allocation and free each time (3.8% of the golden GPU run).
     */
    class PendingPtrSet
    {
      public:
        /// @param p pointer to add
        void Insert(const void* p)
        {
            if ((m_count + 1) * 2 > m_slots.size())
            {
                Grow();
            }
            size_t i = Slot(p);
            while (m_slots[i] != nullptr)
            {
                if (m_slots[i] == p)
                {
                    return;
                }
                i = (i + 1) & m_mask;
            }
            m_slots[i] = p;
            ++m_count;
        }

        /// @param p pointer to remove (no-op if absent)
        void Erase(const void* p)
        {
            if (m_slots.empty())
            {
                return;
            }
            size_t i = Slot(p);
            while (m_slots[i] != nullptr && m_slots[i] != p)
            {
                i = (i + 1) & m_mask;
            }
            if (m_slots[i] == nullptr)
            {
                return;
            }
            // backward-shift deletion keeps probe chains intact without tombstones
            size_t j = i;
            while (true)
            {
                j = (j + 1) & m_mask;
                if (m_slots[j] == nullptr)
                {
                    break;
                }
                const size_t k = Slot(m_slots[j]);
                // does the element at j belong to a chain that passes through i?
                const bool moveIt = (i <= j) ? (k <= i || k > j) : (k <= i && k > j);
                if (moveIt)
                {
                    m_slots[i] = m_slots[j];
                    i = j;
                }
            }
            m_slots[i] = nullptr;
            --m_count;
        }

        /// @param p pointer to test
        /// @return true if present
        bool Contains(const void* p) const
        {
            if (m_slots.empty())
            {
                return false;
            }
            size_t i = Slot(p);
            while (m_slots[i] != nullptr)
            {
                if (m_slots[i] == p)
                {
                    return true;
                }
                i = (i + 1) & m_mask;
            }
            return false;
        }

        /// @return number of stored pointers
        size_t Size() const
        {
            return m_count;
        }

        /// @return true if no pointer is stored
        bool Empty() const
        {
            return m_count == 0;
        }

      private:
        /// @param p pointer
        /// @return home slot of p
        size_t Slot(const void* p) const
        {
            uint64_t x = reinterpret_cast<uintptr_t>(p);
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33;
            return static_cast<size_t>(x) & m_mask;
        }

        /// Double the capacity (initial 4096 slots) and reinsert.
        void Grow()
        {
            std::vector<const void*> old;
            old.swap(m_slots);
            m_slots.assign(old.empty() ? 4096 : old.size() * 2, nullptr);
            m_mask = m_slots.size() - 1;
            m_count = 0;
            for (const void* p : old)
            {
                if (p)
                {
                    Insert(p);
                }
            }
        }

        std::vector<const void*> m_slots; ///< slots (nullptr = empty)
        size_t m_mask{0};                 ///< capacity - 1 (capacity is a power of two)
        size_t m_count{0};                ///< stored pointers
    };

    mutable PendingPtrSet m_deferredPending; ///< matrices awaiting fill

    /// GPU residency record for a deferred-H matrix: where its f32 image lives
    /// inside a pooled wave buffer. Lets the covariance batch consume H via
    /// GPU-to-GPU copies instead of the CPU round trip.
    struct ResidentH
    {
        uint64_t waveId{0};     ///< SlsChanWgpu wave buffer id
        uint64_t byteOffset{0}; ///< offset of this matrix inside the wave
        uint32_t numRb{0};      ///< pages
        uint32_t rxtx{0};       ///< rows*cols
    };

    /// PeekPointer(Complex3DVector) -> residency; entries lazily dropped when
    /// the wave has been evicted from the pool.
    /// Open-addressing pointer map for the residency records (the
    /// std::unordered_map it replaces cost ~3% of a run in insert/find/erase
    /// node churn at one record per deferred request).
    class ResidentHMap
    {
      public:
        /// @param p matrix pointer
        /// @return the record, or nullptr when absent
        ResidentH* Find(const void* p)
        {
            if (m_keys.empty())
            {
                return nullptr;
            }
            size_t i = Slot(p);
            while (m_keys[i] != nullptr)
            {
                if (m_keys[i] == p)
                {
                    return &m_vals[i];
                }
                i = (i + 1) & m_mask;
            }
            return nullptr;
        }

        /// Insert or overwrite.
        /// @param p matrix pointer
        /// @param v record
        void Assign(const void* p, const ResidentH& v)
        {
            if ((m_count + 1) * 2 > m_keys.size())
            {
                Grow();
            }
            size_t i = Slot(p);
            while (m_keys[i] != nullptr && m_keys[i] != p)
            {
                i = (i + 1) & m_mask;
            }
            if (m_keys[i] == nullptr)
            {
                m_keys[i] = p;
                ++m_count;
            }
            m_vals[i] = v;
        }

        /// @param p matrix pointer to remove (no-op if absent)
        void Erase(const void* p)
        {
            if (m_keys.empty())
            {
                return;
            }
            size_t i = Slot(p);
            while (m_keys[i] != nullptr && m_keys[i] != p)
            {
                i = (i + 1) & m_mask;
            }
            if (m_keys[i] == nullptr)
            {
                return;
            }
            size_t j = i;
            while (true)
            {
                j = (j + 1) & m_mask;
                if (m_keys[j] == nullptr)
                {
                    break;
                }
                const size_t k = Slot(m_keys[j]);
                const bool moveIt = (i <= j) ? (k <= i || k > j) : (k <= i && k > j);
                if (moveIt)
                {
                    m_keys[i] = m_keys[j];
                    m_vals[i] = m_vals[j];
                    i = j;
                }
            }
            m_keys[i] = nullptr;
            --m_count;
        }

        /// @return true if no record is stored
        bool Empty() const
        {
            return m_count == 0;
        }

      private:
        /// @param p pointer
        /// @return home slot
        size_t Slot(const void* p) const
        {
            uint64_t x = reinterpret_cast<uintptr_t>(p);
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33;
            return static_cast<size_t>(x) & m_mask;
        }

        /// Double the capacity (initial 4096 slots) and reinsert.
        void Grow()
        {
            std::vector<const void*> oldKeys;
            std::vector<ResidentH> oldVals;
            oldKeys.swap(m_keys);
            oldVals.swap(m_vals);
            const size_t n = oldKeys.empty() ? 4096 : oldKeys.size() * 2;
            m_keys.assign(n, nullptr);
            m_vals.assign(n, ResidentH{});
            m_mask = n - 1;
            m_count = 0;
            for (size_t i = 0; i < oldKeys.size(); ++i)
            {
                if (oldKeys[i] != nullptr)
                {
                    Assign(oldKeys[i], oldVals[i]);
                }
            }
        }

        std::vector<const void*> m_keys; ///< slot keys (nullptr = empty)
        std::vector<ResidentH> m_vals;   ///< slot values
        size_t m_mask{0};                ///< capacity - 1
        size_t m_count{0};               ///< stored records
    };

    mutable ResidentHMap m_residentH;

    /// The test plants a resident target whose wave the pool evicted unsaved.
    friend class ::ThreeGppGpuMultiCellTest;
    friend class ::ThreeGppGpuMatrixRegistrationTest;
    friend class ::ThreeGppGpuWaveSplitTest;
    friend class ::ThreeGppGpuPrecodedCovarianceTest;
    friend class ::ThreeGppGpuSubWaveTest;
    friend class ::ThreeGppGpuIdleWaveReleaseTest;
    friend class ::ThreeGppGpuGridResizeTest;
    friend class ::ThreeGppGpuHostUpdateShapeTest;
    friend class ::ThreeGppGpuSubClusterDelayTest;
    friend class ::ThreeGppGpuSparseTableTest;
    friend class ::ThreeGppGpuSharedSiteFieldTest;
    friend class ::ThreeGppGpuStableFieldTest;
    friend class ::ThreeGppGpuContinuousFieldTest;
    friend class ::ThreeGppGpuFieldExtentTest;
    friend class ::ThreeGppGpuSmallScaleFieldTest;
    friend class ::ThreeGppGpuUnusedSlotTest;
    friend struct ::SparseTableFixture;
    friend class ::ThreeGppGpuMovingTransmitterTest;
    friend class ::ThreeGppGpuLosDriftTest;

    /// Recycled deferred-H target matrices. Every request used to
    /// Create<Complex3DVector> (54 KB zero-init valarray) -- measured as the
    /// memset/malloc share of the deferred profile. A pool entry is reusable
    /// once only the pool holds it (GetReferenceCount()==1); the ring cursor
    /// amortizes the scan.
    mutable std::vector<Ptr<Complex3DVector>> m_matrixPool;
    /// Most targets the cohort pool tracks, issued or free per shape.
    static constexpr size_t kHIssuedCap = 262144;
    /// Cohort-sweep pool (MEZ_DH_POOL=2): issued targets awaiting release.
    mutable std::deque<Ptr<Complex3DVector>> m_hIssued;
    /// Per-dims freelists, keyed rows | cols<<16 | pages<<32.
    mutable std::unordered_map<uint64_t, std::vector<Ptr<Complex3DVector>>> m_hFree;
    mutable size_t m_matrixPoolCursor{0};  ///< ring scan position
    mutable uint64_t m_poolHits{0};        ///< recycled acquisitions
    mutable uint64_t m_poolMisses{0};      ///< fresh Create<> acquisitions
    mutable size_t m_hIssuedSinceSweep{0}; ///< MEZ_DH_POOL=3: adaptive sweep size

    /// A resident target of a device wave, held until the wave is evicted.
    struct WaveTarget
    {
        Ptr<Complex3DVector> h; ///< the target
        bool pooled{false};     ///< the target pool holds a reference too
    };

    /// Per device wave: the targets it serves, so that the ones a receiver
    /// still holds are read back before the wave pool evicts the wave, and the
    /// wave is released once none is held.
    mutable std::unordered_map<uint64_t, std::deque<WaveTarget>> m_waveTargets;
    mutable uint64_t m_idleWaveReleases{0};  ///< waves released once no receiver held them
    mutable size_t m_waveTargetsAdded{0};    ///< targets registered since the last sweep
    mutable uint64_t m_releaseCursor{0};     ///< wave the next sweep starts from
    mutable uint64_t m_evictionReadbacks{0}; ///< targets read back ahead of an eviction
    mutable uint64_t m_deadResidentH{0};     ///< resident targets found evicted unsaved when read

    /**
     * Read back, to their host matrices, the targets of the waves a dispatch
     * is about to evict that a receiver still holds, and forget those waves.
     * @param victims the waves the next dispatch evicts
     */
    void SaveEvictedTargets(const std::vector<uint64_t>& victims) const;

    /**
     * Release the device waves no receiver will read again, and the host
     * targets their lists hold, so that the wave pool and the host matrices
     * follow what the receivers hold rather than the pool ceiling. A sweep
     * checks about twice the targets registered since the previous one,
     * resuming where that one stopped, so its cost follows the request rate.
     */
    void ReleaseIdleWaves() const;
    mutable bool m_deferredFlushScheduled{false}; ///< a flush event is queued

    mutable uint64_t m_slotRegCount{0};   ///< pairs registered by the scheduler
    mutable uint64_t m_slotSelCount{0};   ///< refreshes served from the slot list
    mutable uint64_t m_slotBuildCount{0}; ///< times the selection block ran

    /// Max VIRTUAL links batched per refresh (env MEZ_LT_MULTIBEAM_CAP).
    /// Batching every recorded pair does not pay: per-entry GPU cost (~54 us)
    /// equals the CPU CalcLongTerm it replaces, so covering everything buys
    /// hits at exactly the price it saves. Only pairs used MANY times per
    /// tick are worth precomputing, hence the hot-set selection below.
    uint32_t m_ltMultiBeamCap{1024};

    /// Per-(link,beam) use counter driving hot-set selection. Survives across
    /// refreshes (halved each time) so a beam must be used repeatedly before
    /// it earns a slot in the batch, and cools off once the scheduler stops
    /// using it.
    mutable std::unordered_map<uint64_t, uint32_t> m_beamUseCount;

    /// Recorded beams grouped BY LINK, rebuilt each refresh from the hot set.
    /// Pass k of the K-pass LT-only sweep gives each link its k-th entry, so
    /// grouping (rather than the flat m_wantedBeams) is what the sweep needs.
    mutable std::unordered_map<uint64_t, std::vector<WantedBeam>> m_wantedByLink;

    /// Antennas per link, captured at refresh so the eval-time miss site can
    /// read the CURRENT beam vectors (the ones being evaluated) without
    /// widening the TryGenSpectrumChannelMatrix signature.
    mutable std::unordered_map<uint64_t,
                               std::pair<Ptr<const PhasedArrayModel>, Ptr<const PhasedArrayModel>>>
        m_antennasByKey;

    /// Guard counters for beam recording: accepted vs rejected because the
    /// antenna's current beam hash did not match the hash the caller keyed on.
    /// Miss-path forensics (MEZ_LT_MULTIBEAM_DIAG=1): why does a spectrum
    /// miss happen even though 485k of 511k predicted entries are "used"?
    /// Counts, per miss, whether an entry for the exact key existed and which
    /// validation rejected it.
    mutable uint64_t m_missNoEntry{0}; ///< no entry at all for this key
    mutable uint64_t m_missGenTime{0}; ///< entry existed, stale channel matrix
    mutable uint64_t m_missPorts{0};   ///< entry existed, port shape mismatch
    mutable uint64_t m_missNumRb{0};   ///< entry existed, RB count mismatch
    mutable uint64_t m_missRbHash{0};  ///< entry existed, rb-frequency hash differs
    mutable uint64_t m_missWasVariant{0};
    mutable uint64_t m_missEntryOlder{0};    ///< stale by design (post-refresh)
    mutable uint64_t m_missEntryNewer{0};    ///< entry newer/equal => stamping bug
    mutable int64_t m_missPredDeltaNsSum{0}; ///< mean age of rejected predictions
    mutable uint64_t m_missPredDeltaN{0};    ///< of the above, entry was a PREDICTED one
    mutable uint64_t m_varRegistered{0};     ///< variant entries pre-computed
    mutable uint64_t m_varUsed{0};           ///< of those, ever consumed by an eval
    mutable uint64_t m_varHits{0};           ///< total evals served from variants
    mutable uint64_t m_beamRecOk{0};
    mutable uint64_t m_beamRecReject{0};

    /// Per-variant longTerm, produced in the MATRIX region (where the channel
    /// matrix is resident) and consumed in the SPECTRUM region via
    /// uploadLongTermBatch. Indexed [variant][bucketLinkIdx * perLinkLT].
    /// Bucket-wide indexing so the matrix and spectrum regions' different
    /// chunkings (chunkSize vs chunkSizeSpec) both address it correctly.
    mutable std::vector<std::vector<std::complex<float>>> m_ltVariantFlat;

    /// Where a predicted (link, beam) lives inside m_ltVariantFlat:
    /// MixBeamKey -> (variant index, bucket link index). Lets
    /// GetCachedLongTerm materialise a longTerm ON DEMAND from the flat GPU
    /// readback instead of allocating one per predicted pair up front --
    /// 52k pairs are predicted per refresh but only the ones actually
    /// evaluated need a Complex3DVector.
    struct LtVariantLoc
    {
        uint32_t variant{0};
        uint32_t bucketLink{0};
        uint16_t uPorts{0};
        uint16_t sPorts{0};
        uint16_t pages{0};
        size_t perLink{0};
    };

    mutable std::unordered_map<uint64_t, LtVariantLoc> m_ltVariantIndex;

    /// Upper bound on LT-only passes per refresh (env MEZ_LT_MAX_PASSES).
    /// Each pass costs ~5.1 us/link and covers one extra beam per link.
    uint32_t m_ltMaxPasses{16};

    static uint64_t HashComplexVector(const PhasedArrayModel::ComplexVector& v);

    /**
     * @brief Canonical beam identity. Use this for EVERY beam-keyed cache.
     *
     * Beam identity was previously computed three different ways in this
     * back-end -- PhasedArrayModel::GetBeamformingVectorHash() (byte-wise
     * FNV-1a), HashComplexVector() (the same FNV-1a but over 8-byte words),
     * and ad-hoc recomputation. FNV-1a mixes per processed unit, so the first
     * two produce DIFFERENT digests for identical weights. Every mismatch is
     * silent: nothing crashes, results stay correct, and you simply pay for a
     * cache that can never hit. Three separate bugs traced to this.
     *
     * This overload returns the antenna's own memoised hash, which is the key
     * the spectrum cache uses, and is free after the first call.
     *
     * @param ant antenna whose current beam identifies the entry.
     * @return canonical 64-bit beam hash.
     */
    static uint64_t CanonicalBeamHash(const PhasedArrayModel& ant)
    {
        return ant.GetBeamformingVectorHash();
    }

    /**
     * @brief Canonical beam identity for a beam vector that is not (yet) set
     *        on an antenna.
     *
     * Byte-wise FNV-1a, bit-identical to PhasedArrayModel::
     * GetBeamformingVectorHash(). Prefer the antenna overload when one is in
     * scope: this one is ~8x slower because it walks bytes rather than words,
     * and it exists only for beams held outside an antenna (overrides,
     * recorded predictions).
     *
     * @param v beam weights.
     * @return canonical 64-bit beam hash.
     */
    static uint64_t CanonicalBeamHash(const PhasedArrayModel::ComplexVector& v);

    /**
     * @brief Canonical beam identity honouring a per-link override.
     *
     * The GPU pipeline lets a link carry a beam that differs from its
     * antenna's current one (sBeamVec / uBeamVec, used by the maxRSRP sweep
     * and the multi-beam paths). Hashing the antenna in that case names the
     * WRONG beam. This overload applies the rule once, in one place.
     *
     * @param ant      antenna providing the default beam.
     * @param override per-link override; empty means "use the antenna's beam".
     * @return canonical 64-bit beam hash.
     */
    static uint64_t CanonicalBeamHash(const PhasedArrayModel& ant,
                                      const PhasedArrayModel::ComplexVector& override)
    {
        return override.GetSize() ? CanonicalBeamHash(override) : CanonicalBeamHash(ant);
    }

    // Captured RB band layout for the batched GenSpec path. The first
    // PRX eval ever runs through the per-eval hook with inPsd in hand;
    // we snapshot the subband centre frequencies, as offsets from the
    // carrier, into m_batchRbFreqs there, return nullptr (so PRX uses
    // CPU GenSpec for that one eval), and the NEXT UpdateChannel uses
    // the snapshot to dispatch gen_spec_batch_kernel once for all
    // active links. Subsequent
    // evals look up their pre-built chanSpct_unscaled, multiply by
    // sqrt(PSD[rb]), and return. RB freqs are checked for drift on
    // every cache lookup -- mismatch -> fall back to CPU.
    mutable std::vector<float> m_batchRbFreqs;
    /// The same RB centre frequency offsets in double precision, which the
    /// delay phasors of the deferred path are built from.
    mutable std::vector<double> m_batchRbFreqsD;
    mutable uint64_t m_batchRbFreqsHash{0};

    // Per-link chanSpct_unscaled metadata indexed by matrixKey.
    // The actual float data lives in m_specBatchFlat[batchIdx * m_specBatchPerLink].
    // Storing only the index (not the data) avoids a full second copy of the
    // 4+ GB spectrum-channel flat buffer.
    struct GpuChanSpctEntry
    {
        /// Plain antenna-pair key (un-mixed). The map itself is keyed by
        /// MixBeamKey(matrixKey, sWHash, uWHash); this field lets the
        /// eviction sweep and per-link invalidation find a link's entries.
        uint64_t matrixKey{0};
        /// Start COMPLEX-element index into the owning flat H array for slot 0.
        uint32_t specHBaseIdx{0};
        uint32_t numRxPorts{0};
        uint32_t numTxPorts{0};
        uint32_t numRb{0};
        Time generatedTime;
        uint64_t rbFreqsHash{0};
        /// Prediction-accuracy instrumentation (MEZ_LT_MULTIBEAM_DIAG=1):
        /// non-zero marks an entry pre-computed for a PREDICTED beam, and
        /// wasUsed records whether any eval ever consumed it. The ratio of
        /// used to registered is the precision of the beam prediction --
        /// v8 measured only 0.26 evals consumed per spectrum computed, so
        /// this separates "predicted the wrong beam" from "predicted the
        /// right beam but it was evaluated only once".
        uint8_t variantIdx{0};
        mutable bool wasUsed{false};

        /// Doppler-binned de-frozen serve (MEZ_DOPPLER_BINS > 0, cpu-section
        /// entries only). The fill stores nBins partial sums (clusters grouped
        /// by Doppler rate) after the collapsed region; the serve re-collapses
        /// them at eval time as sum_b partial_b * exp(j * binRates[b] * (t -
        /// fillTimeSec)), so the served H tracks per-cluster rotation instead
        /// of staying frozen at fill time.
        uint8_t nBins{0};
        float binRates[8]{};             ///< bin centroid rates (rad/s)
        double fillTimeSec{0.0};         ///< when the partials were summed
        mutable double lastRotSec{-1.0}; ///< last re-collapse time (quantized)

        /// Identity-cached output state for one (representation, direction)
        /// combination of this entry. Repeat evaluations of a link within a
        /// slot overwhelmingly carry the SAME input PSD (full-buffer data
        /// with the pathloss frozen for the loss-cache period), so when the
        /// (batch, slot, psd-fingerprint) triple matches the previous build
        /// the cached output Ptr is returned untouched -- a ~0.05 us pointer
        /// return instead of a 0.4-6.8 us rebuild. Rebuilds rotate through a
        /// 2-deep ring so an output Ptr still referenced by a LIVE signal in
        /// NrInterference (which holds spectrumChannelMatrix for the whole
        /// signal duration) is not overwritten by the very next rebuild.
        struct HitOutCache
        {
            std::array<Ptr<MatrixBasedChannelModel::Complex3DVector>, 2> ring;
            uint8_t ringIdx{0};
            uint32_t lastSlot{0xFFFFFFFFu}; ///< slot of the cached build
            Time lastBatch;                 ///< entry generatedTime at build
            double lastRot{-1.0};           ///< entry lastRotSec this build used
            double p0{-1.0};                ///< inPsd fingerprint: first RB
            double pm{-1.0};                ///< inPsd fingerprint: middle RB
            double pl{-1.0};                ///< inPsd fingerprint: last RB
        };

        /// Full per-port H outputs (DL orientation / UL transpose).
        mutable HitOutCache outFwd;
        mutable HitOutCache outRev;
        /// (1,1,numRb) scalar-power outputs for 1-rx-port, no-precoding
        /// evals: H[0,0,rb] = sqrt(pow[rb] * inPsd[rb] / numTxCaller).
        mutable HitOutCache outScalarFwd;
        mutable HitOutCache outScalarRev;
        /// Start FLOAT index of this link's slot-0 scalar-power row in the
        /// owning pow array (batch: m_specPowFlat/m_specPowRevFlat with
        /// powPerSlotStride; CPU section: m_specPowCpuFlat/...RevFlat).
        uint32_t powBaseIdx{0};
        /// FLOAT elements between consecutive slots in the batch pow
        /// arrays: nBucketLinks * numRb.
        uint32_t powPerSlotStride{0};
        /// M>1 batched-slot metadata. batchM=1 means only slot 0 is valid.
        uint32_t batchM{1};
        /// perSlotStride is the number of COMPLEX elements between
        /// consecutive slots in m_specHFlat: stride = nBucketLinks * numRb * rxtx.
        uint32_t perSlotStride{0};
        /// Simulation time (seconds) at which slot 0 was computed.
        double batchStartTimeSec{-1.0};
        /// Duration of one slot in seconds (= MezSlotDuration attribute).
        double slotDurationSec{0.0};
        /// True when specHBaseIdx indexes the CPU-miss (D-3b) flat
        /// arrays rather than the GPU batch arrays. CPU-miss entries get
        /// disjoint storage so they can never collide with the batch
        /// scatter regions (the old shared-array scheme allocated by map
        /// size and silently corrupted slot 1..M-1 sections when batchM > 1,
        /// and stale rebucketed entries could overwrite live batch data).
        bool cpuSection{false};
    };

    mutable std::unordered_map<uint64_t, GpuChanSpctEntry> m_gpuChanSpctMap;
    /// Per-link, per-slot complex per-port channel matrices in canonical
    /// (DL) orientation: H[rx,tx,rb] with the Complex3DVector page layout
    /// (rb pages, rx-fast columns). One matrix serves both orientations
    /// (UL is the transpose). Layout: slot s, bucket link bi ->
    /// m_specHFlat[s*perSlotStride + bi*numRb*rxtx + rb*rxtx + tx*nRx + rx].
    mutable std::vector<std::complex<float>> m_specHFlat;
    /// CPU-miss (D-3b) section, disjoint from the batch array above.
    /// Layout: cpu slot i -> [i*numRb*rxtx .. (i+1)*numRb*rxtx).
    mutable std::vector<std::complex<float>> m_specHCpuFlat;
    /// Scalar beamformed power per (link, slot, rb): fwd = sum_rx|sum_tx H|^2,
    /// rev = sum_tx|sum_rx H|^2. Batch arrays use per-bucket regions
    /// (m_powBucketBase allocator); CPU arrays use a running offset.
    mutable std::vector<float> m_specPowFlat;
    mutable std::vector<float> m_specPowRevFlat;
    mutable std::vector<float> m_specPowCpuFlat;
    mutable std::vector<float> m_specPowCpuRevFlat;
    /// Per-refresh running base offsets (reset alongside m_specHBucketBase).
    size_t m_powBucketBase{0};
    /// Running offset for CPU-miss pow rows.
    mutable size_t m_cpuMissPowOffset{0};
    /// Spatial consistency: grid slot (lspReadIdx) that produced each
    /// paramsKey's channel params at the previous refresh. A drift
    /// (procedure A) is only valid when the slot mapping is unchanged.
    std::unordered_map<uint64_t, uint32_t> m_prevLspReadIdx;
    /// Grid dimensions (sites, terminals) the device buffers held at the last refresh.
    std::pair<uint32_t, uint32_t> m_prevGridDims{0, 0};
    /// Sparse link table: slot of each (site node, terminal node) pair.
    std::unordered_map<uint64_t, uint32_t> m_sparseSlotOf;
    /// Sparse link table: pair held by each slot, kFreeSlot when none.
    std::vector<uint64_t> m_sparseSlotKey;
    /// Matrix keys whose ns-3 ChannelMatrix VALUES have been materialised
    /// (float->double copied) at least once. Under MEZ_SKIP_MATCOPY the
    /// per-element matrix is only needed for the very first fill of each
    /// link (after that PRX's CalcLongTerm reuses the first realisation);
    /// once every link in a chunk is in here, the GPU->CPU matrix readback
    /// that feeds the copy is also skipped (cmDst=nullptr) -- the same
    /// readback elision the REM/uncached lite path uses. genLongTerm still
    /// reads channelMatrixBuf_ on the GPU, so longTerm is unaffected.
    mutable std::unordered_map<uint64_t, Time> m_matValuesFilled;
    /// Next free element offset in m_specHCpuFlat. Slots vary in size
    /// (numRb * rxtx differs per antenna bucket), so allocation is a
    /// running offset rather than fixed-size slots.
    mutable size_t m_cpuMissNextOffset{0};
    /// Per-refresh running base offset into m_specHFlat: each antenna
    /// bucket claims a disjoint region (reset at the top of UpdateChannel's
    /// bucket loop). Without this, multi-bucket scenarios clobbered each
    /// other's slabs.
    size_t m_specHBucketBase{0};
    mutable uint32_t m_reducedPowNumRb{0}; ///< numRb for the current batch

    static uint64_t HashFloatVector(const std::vector<float>& v);

    /// Number of future slots to pre-compute per PeriodicRefresh tick.
    /// Default 1 = current behaviour (only the current slot).
    /// M>1 dispatches genSpecBatch M times with Doppler extrapolated
    /// M-1 slots ahead, caching M reducedPow arrays per link.
    uint32_t m_batchM{1};
    /// Duration of one NR slot for M>1 lookahead. Default 0.5 ms (mu=1).
    Time m_slotDuration{MicroSeconds(500)};
    /// When true, skip GPU batch dispatch and all cache lookups/writes.
    /// Set during phases (initial attachment, REM maps) that use temporary
    /// antenna objects so they do not pollute the batch cache.
    /// True only during phases that must not touch batch generation at all
    /// (attach/REM temporary antennas). Distinct from m_bypassGpuBatch, which
    /// (via MEZ_BYPASS_SPEC_CACHE) must bypass only the SPEC RESULT cache --
    /// coupling that env to generation silently forced every per-UpdatePeriod
    /// realization onto the lazy CPU path (the M3 cost).
    bool m_bypassBatchGen{false};
    bool m_bypassGpuBatch{[]() {
        // MEZ_BYPASS_SPEC_CACHE=1: serve every spectrum eval through the plain
        // CPU contraction instead of the (link,beam,window) cache. The cache
        // freezes Doppler at fill time for up to a whole update window; this
        // knob isolates that staleness as an accuracy suspect (A/B vs cpu leg).
        const char* e = std::getenv("MEZ_BYPASS_SPEC_CACHE");
        return e && e[0] == '1' && e[1] == '\0';
    }()};

    /// True after a full LSP/cluster pipeline run with m_updatePeriod=0
    /// (static channel). Cleared on topology changes. Enables Path A/B
    /// fast paths in UpdateChannel that skip expensive re-runs.
    bool m_gpuClusterParamsFresh{false};
    /// Number of runtimeLinks at the time m_gpuClusterParamsFresh was set.
    /// Path A/B are only active when the current link count matches this.
    uint32_t m_lastRuntimeLinksCount{0};
};

} // namespace ns3

#endif // THREE_GPP_CHANNEL_MODEL_WGPU_MEZZANINE_H
