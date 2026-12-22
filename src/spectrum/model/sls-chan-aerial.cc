/*
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Implementation of the SlsChanAerial adapter. This is the only spectrum
 * translation unit that includes the cu3gppchan / CUDA headers.
 */

#include "sls-chan-aerial.h"

#include <ns3/abort.h>
#include <ns3/log.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

// The generator's API (brings in sls_chan.cuh: SimConfig,
// SystemLevelConfig, LinkLevelConfig, ExternalConfig, CellParam,
// UtParamCfg, AntPanelConfig, LinkParams, ClusterParams, N_MAX_TAPS,
// SLS_LOS_OVERRIDE_NONE, statisChanModel). The Aerial SDK releases it as
// gpu3GPPChan; the standalone cu3gppchan it grew from names the header
// chanModelsApi.hpp and suffixes three accessors with "Float".
#if __has_include("gpu3gppchanApi.hpp")
#include "gpu3gppchanApi.hpp"
#define NS3_GPU3GPPCHAN_API 1
#else
#include "chanModelsApi.hpp"
#endif

#include <cuda_runtime.h>

namespace
{

/**
 * Apply a per-link LOS override, under either API name.
 * @param model the channel model
 * @param losInd per-link LOS indicators
 * @param nLinks number of links
 * @return whether the model accepted the override
 */
bool
ApplyLosOverride(StatisChanModelFloat* model, const uint8_t* losInd, size_t nLinks)
{
#ifdef NS3_GPU3GPPCHAN_API
    return setStatisChanModelLosOverride(model, losInd, nLinks);
#else
    setStatisChanModelFloatLosOverride(model, losInd, nLinks);
    return true;
#endif
}

/**
 * @param model the channel model
 * @return the host copy of the per-link large-scale parameters, or nullptr
 */
const LinkParams*
GetLinkParamsHost(const StatisChanModelFloat* model)
{
#ifdef NS3_GPU3GPPCHAN_API
    return getStatisChanModelLinkParamsHost(model);
#else
    return getStatisChanModelFloatLinkParamsHost(model);
#endif
}

/**
 * @param model the channel model
 * @return the host copy of the per-link cluster parameters, or nullptr
 */
const ClusterParams*
GetClusterParamsHost(const StatisChanModelFloat* model)
{
#ifdef NS3_GPU3GPPCHAN_API
    return getStatisChanModelClusterParamsHost(model);
#else
    return getStatisChanModelFloatClusterParamsHost(model);
#endif
}

} // namespace

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("SlsChanAerial");

namespace
{

struct AerialModelDeleter
{
    void operator()(StatisChanModelFloat* model) const noexcept
    {
        destroyStatisChanModelFloat(model);
    }
};

/**
 * Select per-cluster or per-ray Doppler, for a generator that offers the choice (the one
 * ns-3 fetches does).
 * @param cfg the system-level configuration
 * @param on whether the rays rotate at the rate of their cluster
 * @return whether the generator uses per-cluster Doppler, with one tap per path
 */
template <typename Cfg>
bool
SetClusterDoppler(Cfg& cfg, bool on)
{
    if constexpr (requires { cfg.enable_cluster_doppler; })
    {
        cfg.enable_cluster_doppler = on ? 1 : 0;
        return on;
    }
    else
    {
        return false;
    }
}

} // namespace

struct SlsChanAerial::Impl
{
    // Configuration objects must outlive the model: statisChanModel
    // stores the pointers it is constructed with.
    SimConfig simCfg{};
    SystemLevelConfig sysCfg{};
    LinkLevelConfig linkCfg{};
    std::vector<CellParam> cellCfg;
    std::vector<UtParamCfg> utCfg;
    std::vector<AntPanelConfig> panels;
    std::unique_ptr<ExternalConfig> extCfg;
    std::unique_ptr<StatisChanModelFloat, AerialModelDeleter> model;
    SlsChanAerial::Config cfg; ///< configuration of the model

    uint32_t nCells{0};
    uint32_t nUts{0};
    uint32_t nBsAnt{0};
    uint32_t nUeAnt{0};
    uint32_t maxTaps{N_MAX_TAPS};
    double sampleRateHz{0.0};
    bool tapPerPath{false}; ///< every path has a tap of its own, in cluster order

    // All-links active sets (identity), passed to every run().
    std::vector<uint16_t> activeCells;
    std::vector<std::vector<uint16_t>> activeUtByCell;

    // Caller-owned per-cell CIR buffers the library writes into
    // (device memory in GPU mode), plus their host mirrors.
    std::vector<cuComplex*> devCoe;
    std::vector<uint16_t*> devIdx;
    std::vector<uint16_t*> devNtaps;

    // UT positions passed as utNewLoc on EVERY run(): a teleport-in-place.
    // cu3gppchan regenerates per-link small-scale state only when utNewLoc
    // is provided (the REM adapter redraws per batch this way); without it
    // the fading realization freezes across refreshes, unlucky deep-faded
    // links never recover, and the NR link loop destabilizes. The LOS
    // override pins LOS across these redraws, matching ns-3's fixed
    // channel-condition + per-UpdatePeriod refading semantics.
    // (Not used in continuous-fading mode, where phases evolve instead.)
    std::vector<Coordinate> utLocs;
    bool continuousFading{false};
    bool procedureA{false};
    bool frozenFading{false};
    // Last LOS override content: skip the lib call (which arms a full
    // LSP/cluster regeneration) when nothing changed -- REQUIRED in
    // continuous mode, harmless dedup in redraw mode.
    std::vector<uint8_t> lastLosOverride;
    std::vector<float> lastLinkSites; ///< last per-link site positions handed over
    std::vector<std::vector<std::complex<float>>> hostCoe;
    std::vector<uint8_t> hostCoeFresh; ///< per link (cell*nUts+ut): mirror holds the last Run()
    std::vector<std::vector<uint16_t>> hostIdx;
    std::vector<std::vector<uint16_t>> hostNtaps;
    size_t coePerCell{0};
    size_t idxPerCell{0};

    /// Allocate the host mirror of a cell's CIR at its first use
    /// @param c the cell index
    void EnsureHostCoe(uint32_t c)
    {
        if (hostCoe[c].size() != coePerCell)
        {
            hostCoe[c].resize(coePerCell);
        }
    }

    void FreeDeviceBuffers()
    {
        for (auto* p : devCoe)
        {
            if (p)
            {
                cudaFree(p);
            }
        }
        for (auto* p : devIdx)
        {
            if (p)
            {
                cudaFree(p);
            }
        }
        for (auto* p : devNtaps)
        {
            if (p)
            {
                cudaFree(p);
            }
        }
        devCoe.clear();
        devIdx.clear();
        devNtaps.clear();
    }

    ~Impl()
    {
        // Destroy the model before freeing the external buffers it may
        // still reference.
        model.reset();
        FreeDeviceBuffers();
    }
};

namespace
{

AntPanelConfig
MakeAerialPanel(const SlsChanAerial::PanelCfg& p)
{
    AntPanelConfig cfg;
    cfg.nAnt = static_cast<uint16_t>(p.nAnt);
    for (int i = 0; i < 5; ++i)
    {
        cfg.antSize[i] = static_cast<uint16_t>(p.antSize[i]);
    }
    for (int i = 0; i < 4; ++i)
    {
        cfg.antSpacing[i] = p.antSpacing[i];
    }
    cfg.antPolarAngles[0] = p.antPolarAngles[0];
    cfg.antPolarAngles[1] = p.antPolarAngles[1];
    // The Mezzanine's WGSL panels use antModel 2 (direct per-degree
    // tables) that encode the standard TR 38.901 directive element;
    // Aerial's built-in antModel 1 is that same element analytically.
    // Isotropic stays isotropic.
    cfg.antModel = (p.antModel == 0) ? 0 : 1;
    return cfg;
}

} // namespace

SlsChanAerial::SlsChanAerial()
    : m_impl(std::make_unique<Impl>())
{
}

SlsChanAerial::~SlsChanAerial() = default;

bool
SlsChanAerial::Configure(const Config& cfg)
{
    Impl& im = *m_impl;
    im.model.reset();
    im.FreeDeviceBuffers();
    im.cfg = cfg;
    im.lastLosOverride.clear();
    im.lastLinkSites.clear();

    im.nCells = static_cast<uint32_t>(cfg.cells.size());
    im.nUts = static_cast<uint32_t>(cfg.uts.size());
    im.nBsAnt = cfg.bsPanel.nAnt;
    im.nUeAnt = cfg.uePanel.nAnt;
    im.maxTaps = N_MAX_TAPS;
    im.sampleRateHz = cfg.scSpacingHz * static_cast<double>(cfg.fftSize);
    if (im.nCells == 0 || im.nUts == 0 || im.nBsAnt == 0 || im.nUeAnt == 0)
    {
        NS_LOG_ERROR("SlsChanAerial::Configure: empty topology");
        return false;
    }

    // -- system / sim configs (template: the calibrated REM adapter) --
    im.sysCfg = SystemLevelConfig{};
    im.sysCfg.scenario = (cfg.scenario == 1)   ? Scenario::UMi
                         : (cfg.scenario == 2) ? Scenario::RMa
                                               : Scenario::UMa;
    im.sysCfg.isd = cfg.isd;
    im.sysCfg.n_site = static_cast<uint16_t>(im.nCells); // 1 sector/site: cell == site
    im.sysCfg.n_sector_per_site = 1;
    im.sysCfg.n_ut = static_cast<uint16_t>(im.nUts);
    im.sysCfg.o2i_building_penetr_loss_ind = 0;
    im.sysCfg.enable_ue_mobility_wraparound = 0;
    im.sysCfg.aerial_ue_ratio = 0.0f;
    // Redraw mode (default): mode 2 + per-refresh teleport regenerates a
    // fresh realization per link each refresh, matching ns-3's CPU-model
    // block-fading semantics (UpdatePeriod redraw): static UEs get time
    // diversity and deep-faded links recover.
    // Continuous mode: mode 0 keeps the drop's LSPs/clusters fixed and
    // run(t) evolves only the Doppler phases; the time diversity then
    // comes from the virtual 3 km/h UE velocities (see below). Without
    // real velocities mode 0 freezes the realization (the original
    // frozen-fade bug), so continuous mode REQUIRES the velocity setup.
    // Procedure A mode: mode 0 keeps the drop's LSPs and the generator moves its clusters
    // between calls with the UEs' real velocities and positions.
    im.continuousFading = cfg.continuousFading && !cfg.frozenFading;
    im.frozenFading = cfg.frozenFading;
    im.procedureA = cfg.procedureA && !im.continuousFading && !im.frozenFading;
    im.sysCfg.enable_per_tti_lsp =
        (cfg.continuousFading || cfg.frozenFading || im.procedureA) ? 0 : 2;
    im.sysCfg.enable_procedure_a = im.procedureA ? 1 : 0;
    im.tapPerPath = SetClusterDoppler(im.sysCfg, cfg.clusterDoppler);
    im.sysCfg.disable_small_scale_fading = 0;
    // ns-3's propagation-loss models own pathloss + shadowing; the CIR
    // must be pure unit-power fast fading.
    im.sysCfg.disable_pl_shadowing = 1;

    im.linkCfg = LinkLevelConfig{};
    im.linkCfg.velocity[0] = 1.0e-3f; // epsilon: LOS path divides by speed
    im.linkCfg.velocity[1] = 0.0f;
    im.linkCfg.velocity[2] = 0.0f;

    im.simCfg = SimConfig{};
    im.simCfg.center_freq_hz = static_cast<float>(cfg.centerFreqHz);
    // MEZ_AERIAL_CPU=1: run cu3gppchan's own CPU reference path for the LSP,
    // cluster and CIR stages (calibration A/B against its GPU kernels).
    static const bool s_aerialCpu = []() {
        const char* e = std::getenv("MEZ_AERIAL_CPU");
        return e && e[0] == '1';
    }();
    im.simCfg.bandwidth_hz = static_cast<float>(cfg.bandwidthHz);
    im.simCfg.sc_spacing_hz = static_cast<float>(cfg.scSpacingHz);
    im.simCfg.fft_size = static_cast<uint16_t>(cfg.fftSize);
    im.simCfg.n_prb = static_cast<uint16_t>(cfg.nPrb);
    im.simCfg.n_prbg = static_cast<uint16_t>(cfg.nPrb);
    im.simCfg.n_snapshot_per_slot = 1;
    im.simCfg.run_mode = 0; // CIR only; ns-3 computes the spectrum itself
    im.simCfg.internal_memory_mode = 2;
    im.simCfg.freq_convert_type = 1;
    im.simCfg.sc_sampling = 1;
    im.simCfg.optional_cfr_dim = 0;
    im.simCfg.cpu_only_mode = s_aerialCpu ? 1 : 0; // MEZ_AERIAL_CPU=1 -> library CPU reference path

    // -- topology -----------------------------------------------------
    im.cellCfg.clear();
    im.cellCfg.reserve(im.nCells);
    for (uint32_t c = 0; c < im.nCells; ++c)
    {
        const CellCfg& in = cfg.cells[c];
        CellParam cell(c, c, Coordinate(in.pos[0], in.pos[1], in.pos[2]), /*antPanelIdx=*/0);
        cell.antPanelOrientation[0] = in.thetaDeg; // downtilt
        cell.antPanelOrientation[1] = in.phiDeg;   // bearing
        cell.antPanelOrientation[2] = 0.0f;
        im.cellCfg.push_back(cell);
    }

    im.utCfg.clear();
    im.utCfg.reserve(im.nUts);
    im.utLocs.clear();
    im.utLocs.reserve(im.nUts);
    for (uint32_t u = 0; u < im.nUts; ++u)
    {
        const UtCfg& in = cfg.uts[u];
        UtParamCfg ut(u,
                      Coordinate(in.pos[0], in.pos[1], in.pos[2]),
                      in.outdoorInd,
                      /*antPanelIdx=*/1);
        if (cfg.continuousFading && !cfg.frozenFading)
        {
            // Virtual 3 km/h velocity (the 3GPP calibration assumption),
            // deterministic per-UE bearing (golden-angle spacing). Drives
            // the continuous Doppler evolution; ns-3's own mobility stays
            // static so ns-3's Doppler term remains zero (no double count).
            constexpr double kSpeed = 3.0 / 3.6;      // 3 km/h in m/s
            const double ang = 2.399963229728653 * u; // golden angle * uid
            ut.velocity[0] = static_cast<float>(kSpeed * std::cos(ang));
            ut.velocity[1] = static_cast<float>(kSpeed * std::sin(ang));
            ut.velocity[2] = 0.0f;
        }
        else
        {
            ut.velocity[0] = in.vel[0];
            ut.velocity[1] = in.vel[1];
            ut.velocity[2] = in.vel[2];
        }
        ut.antPanelOrientation[0] = in.zenithDeg;  // boresight zenith (90 = horizontal)
        ut.antPanelOrientation[1] = in.bearingDeg; // bearing
        ut.antPanelOrientation[2] = 0.0f;
        im.utCfg.push_back(ut);
        im.utLocs.emplace_back(in.pos[0], in.pos[1], in.pos[2]);
    }

    im.panels.clear();
    im.panels.push_back(MakeAerialPanel(cfg.bsPanel)); // panel 0 = BS
    im.panels.push_back(MakeAerialPanel(cfg.uePanel)); // panel 1 = UE

    im.extCfg = std::make_unique<ExternalConfig>(im.cellCfg, im.utCfg, im.panels);

    // -- external CIR buffers (device) + host mirrors -----------------
    im.coePerCell = static_cast<size_t>(im.nUts) * 1u * im.nUeAnt * im.nBsAnt * im.maxTaps;
    im.idxPerCell = static_cast<size_t>(im.nUts) * im.maxTaps;
    im.devCoe.assign(im.nCells, nullptr);
    im.devIdx.assign(im.nCells, nullptr);
    im.devNtaps.assign(im.nCells, nullptr);
    im.hostCoe.assign(im.nCells, {});
    im.hostIdx.assign(im.nCells, std::vector<uint16_t>(im.idxPerCell));
    im.hostNtaps.assign(im.nCells, std::vector<uint16_t>(im.nUts));
    for (uint32_t c = 0; c < im.nCells; ++c)
    {
        if (cudaMalloc(reinterpret_cast<void**>(&im.devCoe[c]),
                       im.coePerCell * sizeof(cuComplex)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&im.devIdx[c]), im.idxPerCell * sizeof(uint16_t)) !=
                cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&im.devNtaps[c]), im.nUts * sizeof(uint16_t)) !=
                cudaSuccess)
        {
            NS_LOG_ERROR("SlsChanAerial: CIR device buffer allocation failed");
            im.FreeDeviceBuffers();
            return false;
        }
    }

    im.activeCells.resize(im.nCells);
    for (uint32_t c = 0; c < im.nCells; ++c)
    {
        im.activeCells[c] = static_cast<uint16_t>(c);
    }
    std::vector<uint16_t> allUts(im.nUts);
    for (uint32_t u = 0; u < im.nUts; ++u)
    {
        allUts[u] = static_cast<uint16_t>(u);
    }
    im.activeUtByCell.assign(im.nCells, allUts);

    im.model.reset(createStatisChanModelFloat(&im.simCfg,
                                              &im.sysCfg,
                                              &im.linkCfg,
                                              im.extCfg.get(),
                                              cfg.seed,
                                              /*strm=*/nullptr));
    NS_LOG_INFO("SlsChanAerial configured: " << im.nCells << " cells x " << im.nUts << " UTs, "
                                             << im.nBsAnt << "x" << im.nUeAnt << " elems, maxTaps "
                                             << im.maxTaps);
    return true;
}

bool
SlsChanAerial::IsConfigured() const
{
    return m_impl->model != nullptr;
}

bool
SlsChanAerial::CanServe(const Config& cfg) const
{
    const auto& own = m_impl->cfg.uts;
    if (!IsConfigured() || cfg.uts.size() > own.size())
    {
        return false;
    }
    Config moved = cfg;
    for (size_t u = 0; u < moved.uts.size(); ++u)
    {
        std::copy_n(own[u].pos, 3, moved.uts[u].pos);
    }
    moved.uts.insert(moved.uts.end(), own.begin() + cfg.uts.size(), own.end());
    return moved == m_impl->cfg;
}

uint32_t
SlsChanAerial::NCells() const
{
    return m_impl->nCells;
}

uint32_t
SlsChanAerial::NUts() const
{
    return m_impl->nUts;
}

uint32_t
SlsChanAerial::NBsAnt() const
{
    return m_impl->nBsAnt;
}

uint32_t
SlsChanAerial::NUeAnt() const
{
    return m_impl->nUeAnt;
}

uint32_t
SlsChanAerial::MaxTaps() const
{
    return m_impl->maxTaps;
}

double
SlsChanAerial::SampleRateHz() const
{
    return m_impl->sampleRateHz;
}

void
SlsChanAerial::SetLosOverride(const std::vector<uint8_t>& losInd)
{
    NS_ABORT_MSG_IF(!m_impl->model, "SlsChanAerial::SetLosOverride before Configure");
    // setLosOverride arms a full LOS/LSP/cluster regeneration in the lib;
    // only call it when the override content actually changed. In
    // continuous-fading mode an unconditional call would re-randomize the
    // clusters every refresh, defeating the phase-evolution semantics.
    if (losInd == m_impl->lastLosOverride)
    {
        return;
    }
    NS_ABORT_MSG_IF(!ApplyLosOverride(m_impl->model.get(), losInd.data(), losInd.size()),
                    "the CUDA generator rejected the LOS override");
    m_impl->lastLosOverride = losInd;
}

void
SlsChanAerial::SetLinkSiteLocations(const std::vector<float>& siteXy)
{
    NS_ABORT_MSG_IF(!m_impl->model, "SlsChanAerial::SetLinkSiteLocations before Configure");
    if (siteXy == m_impl->lastLinkSites)
    {
        return;
    }
#ifdef NS3_CU3GPPCHAN_LINK_SITES
    NS_ABORT_MSG_IF(!setStatisChanModelLinkSiteLocations(m_impl->model.get(),
                                                         siteXy.empty() ? nullptr : siteXy.data(),
                                                         siteXy.size() / 2),
                    "the CUDA generator rejected the per-link site positions");
#else
    NS_ABORT_MSG_IF(!siteXy.empty(),
                    "this gpu3GPPChan cannot place a site per link, which wraparound needs; "
                    "build it from ns-3's fetch (leave CU3GPPCHAN_ROOT empty)");
#endif
    m_impl->lastLinkSites = siteXy;
}

void
SlsChanAerial::SetUtLocations(const std::vector<float>& xyz)
{
    Impl& im = *m_impl;
    NS_ABORT_MSG_IF(xyz.size() != 3 * static_cast<size_t>(im.nUts),
                    "SlsChanAerial::SetUtLocations needs three coordinates per UE");
    for (uint32_t u = 0; u < im.nUts; ++u)
    {
        im.utLocs[u] = Coordinate(xyz[3 * u], xyz[3 * u + 1], xyz[3 * u + 2]);
    }
}

void
SlsChanAerial::Run(double timeSec, bool copyCir)
{
    Impl& im = *m_impl;
    NS_ABORT_MSG_IF(!im.model, "SlsChanAerial::Run before Configure");

    // Redraw mode: teleport-in-place (utNewLoc) triggers the full per-link
    // regeneration each call. Procedure A: utNewLoc is the UEs' trajectory and the
    // drop's clusters drift along it. Continuous mode: no teleport -- the drop's
    // clusters persist and only the Doppler phases advance with timeSec.
    static const std::vector<Coordinate> kNoTeleport{};
    const bool noTeleport = im.continuousFading || im.frozenFading;
    im.model->run(static_cast<float>(timeSec),
                  /*continuous_fading=*/1,
                  im.activeCells,
                  im.activeUtByCell,
                  /*utNewLoc=*/noTeleport ? kNoTeleport : im.utLocs,
                  /*utNewVelocity=*/{},
                  im.devCoe,
                  im.devIdx,
                  im.devNtaps);

    im.hostCoeFresh.assign(static_cast<size_t>(im.nCells) * im.nUts, copyCir ? 1 : 0);
    for (uint32_t c = 0; c < im.nCells; ++c)
    {
        cudaError_t st = cudaSuccess;
        if (copyCir)
        {
            im.EnsureHostCoe(c);
            st = cudaMemcpy(im.hostCoe[c].data(),
                            im.devCoe[c],
                            im.coePerCell * sizeof(cuComplex),
                            cudaMemcpyDeviceToHost);
            NS_ABORT_MSG_IF(st != cudaSuccess,
                            "SlsChanAerial CIR coeff D2H failed: " << cudaGetErrorString(st));
        }
        st = cudaMemcpy(im.hostIdx[c].data(),
                        im.devIdx[c],
                        im.idxPerCell * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost);
        NS_ABORT_MSG_IF(st != cudaSuccess,
                        "SlsChanAerial CIR delay D2H failed: " << cudaGetErrorString(st));
        st = cudaMemcpy(im.hostNtaps[c].data(),
                        im.devNtaps[c],
                        im.nUts * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost);
        NS_ABORT_MSG_IF(st != cudaSuccess,
                        "SlsChanAerial CIR nTaps D2H failed: " << cudaGetErrorString(st));
    }
}

SlsChanAerial::LinkLsp
SlsChanAerial::Lsp(uint32_t cell, uint32_t ut) const
{
    const Impl& im = *m_impl;
    LinkLsp out;
    const LinkParams* lp = im.model ? GetLinkParamsHost(im.model.get()) : nullptr;
    if (!lp)
    {
        return out;
    }
    const size_t linkIdx = static_cast<size_t>(cell) * im.nUts + ut;
    const LinkParams& l = lp[linkIdx];
    out.dsSec = static_cast<double>(l.DS) * 1e-9; // library stores DS in ns
    out.los = l.losInd != 0;
    out.kDb = out.los ? static_cast<double>(l.K) : 0.0; // the library stores K in dB
    out.asdDeg = l.ASD;
    out.asaDeg = l.ASA;
    out.zsdDeg = l.ZSD;
    out.zsaDeg = l.ZSA;
    return out;
}

uint16_t
SlsChanAerial::Ntaps(uint32_t cell, uint32_t ut) const
{
    const Impl& im = *m_impl;
    const uint16_t n = im.hostNtaps[cell][ut];
    return std::min<uint16_t>(n, static_cast<uint16_t>(im.maxTaps));
}

const uint16_t*
SlsChanAerial::TapIdx(uint32_t cell, uint32_t ut) const
{
    const Impl& im = *m_impl;
    return im.hostIdx[cell].data() + static_cast<size_t>(ut) * im.maxTaps;
}

const std::complex<float>*
SlsChanAerial::Cir(uint32_t cell, uint32_t ut) const
{
    Impl& im = *m_impl;
    // Layout per link: [nSnapshot=1][nUeAnt][nBsAnt][maxTaps]
    const size_t perLink = static_cast<size_t>(im.nUeAnt) * im.nBsAnt * im.maxTaps;
    const size_t base = static_cast<size_t>(ut) * perLink;
    const size_t link = static_cast<size_t>(cell) * im.nUts + ut;
    im.EnsureHostCoe(cell);
    if (link < im.hostCoeFresh.size() && !im.hostCoeFresh[link])
    {
        const cudaError_t st = cudaMemcpy(im.hostCoe[cell].data() + base,
                                          im.devCoe[cell] + base,
                                          perLink * sizeof(cuComplex),
                                          cudaMemcpyDeviceToHost);
        NS_ABORT_MSG_IF(st != cudaSuccess,
                        "SlsChanAerial CIR link D2H failed: " << cudaGetErrorString(st));
        im.hostCoeFresh[link] = 1;
    }
    return im.hostCoe[cell].data() + base;
}

const void*
SlsChanAerial::DeviceCir(uint32_t cell) const
{
    const Impl& im = *m_impl;
    return cell < im.devCoe.size() ? im.devCoe[cell] : nullptr;
}

SlsChanAerial::TapAngles
SlsChanAerial::Clusters(uint32_t cell, uint32_t ut) const
{
    const Impl& im = *m_impl;
    TapAngles out;
    const ClusterParams* cp = im.model ? GetClusterParamsHost(im.model.get()) : nullptr;
    if (!cp)
    {
        return out;
    }
    const size_t linkIdx = static_cast<size_t>(cell) * im.nUts + ut;
    const ClusterParams& c = cp[linkIdx];
    out.nCluster = c.nCluster;
    out.nRayPerCluster = c.nRayPerCluster;
    out.aoaDeg = c.phi_n_AoA;
    out.aodDeg = c.phi_n_AoD;
    out.zoaDeg = c.theta_n_ZOA;
    out.zodDeg = c.theta_n_ZOD;
    out.delaysNs = c.delays;
    out.powers = c.powers;
    out.xpr = c.xpr;
    return out;
}

std::vector<SlsChanAerial::TapPath>
SlsChanAerial::TapPaths(uint32_t cell, uint32_t ut) const
{
    const Impl& im = *m_impl;
    const ClusterParams* cp = im.model ? GetClusterParamsHost(im.model.get()) : nullptr;
    const LinkParams* lp = im.model ? GetLinkParamsHost(im.model.get()) : nullptr;
    if (!cp || !lp)
    {
        return {};
    }
    const size_t linkIdx = static_cast<size_t>(cell) * im.nUts + ut;
    const ClusterParams& c = cp[linkIdx];
    const LinkParams& l = lp[linkIdx];
    const bool o2i = im.utCfg[ut].outdoor_ind == 0;
    const bool los = l.losInd && !o2i;

    // Cluster delay spread c_DS of TR 38.901 Table 7.5-6, in ns; RMa has no sub-clusters
    double cDs = 0.0;
    if (im.sysCfg.scenario == Scenario::UMa)
    {
        cDs = o2i ? 11.0
                  : std::max(0.25, 6.5622 - 3.4084 * std::log10(im.simCfg.center_freq_hz / 1e9));
    }
    else if (im.sysCfg.scenario == Scenario::UMi)
    {
        cDs = los ? 5.0 : 11.0;
    }

    const uint16_t nTaps = Ntaps(cell, ut);
    const uint16_t* tapIdx = TapIdx(cell, ut);
    std::vector<TapPath> strongest(nTaps);
    for (uint16_t t = 0; t < nTaps; ++t)
    {
        strongest[t].delaySec = tapIdx[t] / im.sampleRateHz;
    }
    std::vector<double> strongestPower(nTaps, 0.0);
    const double offsetSec = im.sysCfg.enable_propagation_delay ? l.d3d / 3.0e8 + l.delta_tau : 0.0;
    const double kLinear = los ? std::pow(10.0, l.K / 10.0) : 0.0;
    uint16_t nPaths = 0;
    auto addPath = [&](uint16_t cluster, double delayNs, double power) {
        const double delaySec = delayNs * 1e-9 + offsetSec;
        if (im.tapPerPath)
        {
            if (nPaths < nTaps)
            {
                strongest[nPaths++] = {cluster, delaySec};
            }
            return;
        }
        const double idx = delaySec * im.sampleRateHz;
        // The generator rounds in single precision, so take the nearest tap
        uint16_t nearest = 0;
        for (uint16_t t = 1; t < nTaps; ++t)
        {
            if (std::abs(tapIdx[t] - idx) < std::abs(tapIdx[nearest] - idx))
            {
                nearest = t;
            }
        }
        if (nTaps > 0 && power > strongestPower[nearest])
        {
            strongestPower[nearest] = power;
            strongest[nearest] = {cluster, delaySec};
        }
    };
    if (los && !im.tapPerPath)
    {
        addPath(0, c.delays[0], kLinear / (kLinear + 1.0));
    }
    for (uint16_t n = 0; n < c.nCluster; ++n)
    {
        const double power = c.powers[n] / (kLinear + 1.0);
        if (n == c.strongest2clustersIdx[0] || n == c.strongest2clustersIdx[1])
        {
            addPath(n, c.delays[n], power * 10.0 / 20.0);
            addPath(n, c.delays[n] + 1.28 * cDs, power * 6.0 / 20.0);
            addPath(n, c.delays[n] + 2.56 * cDs, power * 4.0 / 20.0);
        }
        else
        {
            addPath(n, c.delays[n], power);
        }
    }
    return strongest;
}

} // namespace ns3
