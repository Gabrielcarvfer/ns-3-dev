/*
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * SlsChanAerial -- thin adapter around NVIDIA cu3gppchan's
 * statisChanModel<float, cuComplex> ("Aerial" CUDA TR 38.901 channel
 * library), used by ThreeGppChannelModelWgpuMezzanine as an alternative
 * channel-GENERATION backend (env MEZ_BACKEND=aerial).
 *
 * This header is deliberately CUDA-free (pimpl): only sls-chan-aerial.cc
 * includes chanModelsApi.hpp / cuda_runtime.h, so the spectrum module's
 * public surface stays unchanged. Compiled only when the CMake option
 * NS3_CU3GPPCHAN is ON (see src/spectrum/CMakeLists.txt).
 *
 * Conventions (matching the Mezzanine's ns-3 batch topology):
 *  - every ns-3 cell is modelled as its own single-sector Aerial "site"
 *    (n_sector_per_site = 1), so linkIdx = cell * NUts() + ut;
 *  - one global BS panel (index 0) and one global UE panel (index 1);
 *  - pathloss/shadowing are DISABLED in the library
 *    (disable_pl_shadowing=1): ns-3's propagation-loss models own them,
 *    and the CIR taps are pure unit-power fast fading;
 *  - LOS/NLOS is forced per link from ns-3's ChannelCondition via
 *    statisChanModel::setLosOverride() so fading conditions always agree
 *    with the pathloss the CPU side applies.
 */

#ifndef SLS_CHAN_AERIAL_H
#define SLS_CHAN_AERIAL_H

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

namespace ns3
{

class SlsChanAerial
{
  public:
    /// Antenna panel geometry, mirrored from the Mezzanine's
    /// AntPanelConfigGPU (itself a port of the Aerial AntPanelConfig).
    struct PanelCfg
    {
        uint32_t nAnt{0};
        uint32_t antModel{0};      ///< 0=isotropic, 1=directional (3GPP element)
        uint32_t antSize[5]{};     ///< Mg, Ng, M(rows), N(cols), P
        float antSpacing[4]{};     ///< dgh, dgv, dh, dv (wavelengths)
        float antPolarAngles[2]{}; ///< polarization roll angles (deg)
        bool operator==(const PanelCfg&) const = default;
    };

    struct CellCfg
    {
        float pos[3]{};    ///< site position (m)
        float thetaDeg{0}; ///< downtilt (Aerial orientation theta), degrees
        float phiDeg{0};   ///< bearing  (Aerial orientation phi), degrees
        bool operator==(const CellCfg&) const = default;
    };

    struct UtCfg
    {
        float pos[3]{};
        uint8_t outdoorInd{1}; ///< 1=outdoor, 0=indoor (O2I)
        /// The Aerial LOS path divides by UE speed; keep an epsilon
        /// velocity for static UEs to avoid NaN coefficients (same
        /// workaround as the REM adapter).
        float vel[3]{1.0e-3f, 0.0f, 0.0f};
        /// UE panel orientation. Aerial's UT convention stores the boresight
        /// ZENITH angle in [0] (90 = horizontal boresight; ns-3 downtilt beta
        /// maps to 90 + beta) and the bearing in [1]. Leaving the zenith at 0
        /// points the panel at the sky and decoheres the UE-side element
        /// phasing against the ns-3 beamforming vectors.
        float zenithDeg{90.f};
        float bearingDeg{0.f};
        bool operator==(const UtCfg&) const = default;
    };

    struct Config
    {
        uint32_t scenario{0}; ///< 0=UMa, 1=UMi, 2=RMa
        double centerFreqHz{3.5e9};
        double bandwidthHz{100e6};
        double scSpacingHz{30e3};
        uint32_t fftSize{4096};
        uint32_t nPrb{273};
        float isd{500.0f};
        uint32_t seed{1};
        /// Continuous-fading mode (MEZ_AERIAL_CONTINUOUS=1): keep LSPs and
        /// cluster/ray geometry fixed for the whole drop (TR 38.901 drop
        /// semantics) and let run(t) evolve only the Doppler phases, driven
        /// by virtual 3 km/h UE velocities. No per-refresh teleport redraw.
        /// Default false = full redraw per refresh (ns-3 CPU-reference
        /// block-fading semantics, used for the acceptance comparisons).
        bool continuousFading{false};
        /// Frozen mode (MEZ_AERIAL_FROZEN=1): one realization for the whole
        /// run -- LSPs/clusters/coefficients drawn once, never regenerated
        /// (epsilon velocity, no teleport). This matches this benchmark's
        /// actual CPU-reference semantics (the calibration example forces
        /// UpdatePeriod=0) and the WGSL backend's behavior. Mutually
        /// exclusive with continuousFading (frozen wins if both set).
        bool frozenFading{false};
        /// TR 38.901 7.6.3.2 Procedure A (the default, MEZ_AERIAL_REDRAW=1 turns it off):
        /// the drop's LSPs stay fixed, its clusters drift with the UEs' real velocities
        /// and positions (SetUtLocations) and the Doppler phases stay continuous.
        /// Ignored when continuousFading or frozenFading is set.
        bool procedureA{false};
        /// Rotate all rays of a cluster at the Doppler rate of the cluster center, as the
        /// ns-3 channel model does, so that a caller can continue the phases of the taps
        /// between two runs; otherwise every ray rotates at its own rate. Each cluster or
        /// sub-cluster then has a tap of its own instead of sharing those of the delay grid.
        bool clusterDoppler{false};
        std::vector<CellCfg> cells;
        std::vector<UtCfg> uts;
        PanelCfg bsPanel;
        PanelCfg uePanel;
        bool operator==(const Config&) const = default;
    };

    SlsChanAerial();
    ~SlsChanAerial();
    SlsChanAerial(const SlsChanAerial&) = delete;
    SlsChanAerial& operator=(const SlsChanAerial&) = delete;

    /// (Re)build the underlying statisChanModel. Heavy (initial drop +
    /// GPU allocations); call once, or again only on topology change.
    /// Returns false (and leaves the object unconfigured) on failure.
    bool Configure(const Config& cfg);
    bool IsConfigured() const;

    /**
     * Whether this generator can draw the links of a configuration by moving its UTs:
     * the two differ in the UT positions only, and it has at least as many UTs.
     *
     * @param cfg the configuration
     * @return true if Configure() is not needed
     */
    bool CanServe(const Config& cfg) const;

    uint32_t NCells() const;
    uint32_t NUts() const;
    uint32_t NBsAnt() const;
    uint32_t NUeAnt() const;
    uint32_t MaxTaps() const;
    /// CIR tap grid sample rate (Hz) = sc_spacing * fft_size; tap delay
    /// [s] = TapIdx()/SampleRateHz().
    double SampleRateHz() const;

    /// Per-link LOS force, indexed cell*NUts()+ut: 1=LOS, 0=NLOS,
    /// 0xFF=let the model draw. Arms a full LOS/LSP/cluster regeneration
    /// at the next Run().
    void SetLosOverride(const std::vector<uint8_t>& losInd);

    /// Per-link site position (x, y), indexed cell*NUts()+ut, two floats per
    /// link: under wraparound each terminal sees the wrapped copy of a site.
    /// An empty vector restores the cells' own positions. Regenerates the
    /// large-scale state at the next Run() only when the positions change.
    void SetLinkSiteLocations(const std::vector<float>& siteXy);

    /// Current UE positions (x, y, z), three floats per UE, used by the next Run() under
    /// Config::procedureA. Ignored in the other modes.
    void SetUtLocations(const std::vector<float>& xyz);

    /// Generate the channel for every (cell, ut) link at simulation time
    /// timeSec and copy the tap delays and counts to host mirrors.
    /// @param timeSec simulation time, seconds
    /// @param copyCir also copy every link's CIR coefficients; otherwise
    ///        Cir() copies a link's coefficients the first time it is read
    void Run(double timeSec, bool copyCir = true);

    // -- Post-Run per-link accessors ---------------------------------
    struct LinkLsp
    {
        double dsSec{0}; ///< delay spread, seconds
        double kDb{0};   ///< Ricean K-factor, dB (0 for NLOS)
        bool los{false};
        double asdDeg{0}; ///< azimuth spread of departure, degrees
        double asaDeg{0}; ///< azimuth spread of arrival, degrees
        double zsdDeg{0}; ///< zenith spread of departure, degrees
        double zsaDeg{0}; ///< zenith spread of arrival, degrees
    };

    LinkLsp Lsp(uint32_t cell, uint32_t ut) const;

    uint16_t Ntaps(uint32_t cell, uint32_t ut) const;
    /// MaxTaps() entries; tap t's normalized delay index is TapIdx(...)[t].
    const uint16_t* TapIdx(uint32_t cell, uint32_t ut) const;
    /// nUeAnt*nBsAnt*MaxTaps() complex entries for this link, indexed
    /// ((u * NBsAnt()) + s) * MaxTaps() + t   (u=UE elem, s=BS elem).
    /// Copies the link from the device when the last Run() did not.
    const std::complex<float>* Cir(uint32_t cell, uint32_t ut) const;
    /// Device address of this cell's CIR block (the buffer the library
    /// generates into; same per-link layout as Cir()). Lets a CUDA data
    /// plane consume the channel without the host mirror.
    /// @param cell cell index
    /// @return device pointer (nullptr when not in GPU mode)
    const void* DeviceCir(uint32_t cell) const;

    /// Per-cluster angles (degrees) from the library's TR 38.901 steps
    /// 5-10, for filling ns-3's ChannelParams Doppler terms.
    struct TapAngles
    {
        uint16_t nCluster{0};
        uint16_t nRayPerCluster{0};
        const float* aoaDeg{nullptr};
        const float* aodDeg{nullptr};
        const float* zoaDeg{nullptr};
        const float* zodDeg{nullptr};
        /// The library's TR 38.901 cluster stage (steps 5-9), for the
        /// channel-parameter calibration rows: cluster delays [ns] and
        /// normalised powers (nCluster entries each), per-ray XPR
        /// (nCluster*nRayPerCluster, linear).
        const float* delaysNs{nullptr};
        const float* powers{nullptr};
        const float* xpr{nullptr};
    };

    TapAngles Clusters(uint32_t cell, uint32_t ut) const;

    /// The path that carries most of the power of a CIR tap
    struct TapPath
    {
        uint16_t cluster{0}; ///< cluster of the path
        double delaySec{0};  ///< delay of the path before the rounding to the tap grid, seconds
    };

    /**
     * The strongest path of each CIR tap. The generator spreads each of the two strongest
     * clusters over the sub-cluster delays of TR 38.901 Table 7.5-5 and, unless
     * Config::clusterDoppler is set, adds the paths that fall on one sample of the delay
     * grid.
     *
     * @param cell the cell index
     * @param ut the UT index
     * @return one path per tap, in the order of TapIdx(); empty before Run()
     */
    std::vector<TapPath> TapPaths(uint32_t cell, uint32_t ut) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace ns3

#endif // SLS_CHAN_AERIAL_H
