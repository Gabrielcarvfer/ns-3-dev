/*
 * Copyright (c) 2026 Centre Tecnologic de Telecomunicacions de Catalunya (CTTC)
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#ifndef SLS_CHAN_CUDA_H
#define SLS_CHAN_CUDA_H

#include "sls-chan-data-plane.h"

#include <deque>
#include <map>
#include <memory>

namespace ns3
{

/**
 * @ingroup spectrum
 *
 * CUDA implementation of the mezzanine data plane. The kernels are the
 * WGSL ones of three-gpp-channel-model-wgpu.wgsl translated one to one (lt_gen,
 * deferred_spec, gen_interf_cov, gen_interf_cov_batch, pair_sweep) plus a
 * gather that fills a channel-ring slot straight from the cu3gppchan CIR
 * block on the device, so an Aerial-generated channel is consumed where it
 * was generated. Kernels are compiled at start-up with NVRTC for the
 * device the generator runs on; no CUDA compiler is needed to build ns-3.
 *
 * The class is only compiled with the cu3gppchan back-end enabled.
 */
class SlsChanCuda : public SlsChanDataPlane
{
  public:
    SlsChanCuda();
    ~SlsChanCuda() override;

    /// @return true when the device and the kernels are usable
    bool IsReady() const;

    /**
     * Register the generator's per-cell CIR blocks for slot gathers.
     * @param cellCir device pointer per cell ([ut][uAnt][sAnt][maxTaps] complex f32)
     * @param nUeAnt UE elements per link in the block
     * @param nBsAnt BS elements per link in the block
     * @param maxTaps taps per element pair in the block
     */
    void SetGeneratorCir(const std::vector<const void*>& cellCir,
                         uint32_t nUeAnt,
                         uint32_t nBsAnt,
                         uint32_t maxTaps);

    /// A link of the generator evaluated by LinkPowerPerRb
    struct PowerLink
    {
        uint32_t cell{0};   ///< generator cell index
        uint32_t ut{0};     ///< generator UT index
        uint32_t nTaps{0};  ///< taps of the link
        uint32_t uRows{0};  ///< UE panel rows
        uint32_t uCols{0};  ///< UE panel cols
        uint32_t uPols{0};  ///< UE polarizations
        uint32_t sRows{0};  ///< BS panel rows
        uint32_t sCols{0};  ///< BS panel cols
        uint32_t sPols{0};  ///< BS polarizations
        uint32_t uPorts{0}; ///< UE ports
        uint32_t sPorts{0}; ///< BS ports
        uint32_t uPe{0};    ///< UE elements per port
        uint32_t sPe{0};    ///< BS elements per port
        /// Offset in the maps of the ns-3 element of every (port, element of
        /// the port), UE ports first
        uint32_t mapOff{0};
        uint32_t wOff{0};     ///< offset in the weights of the UE ones, then the BS ones
        uint32_t delayOff{0}; ///< offset in the delays of the first tap, in taps
    };

    /**
     * Power of every resource block of links of the last generator run, read where
     * the generator left them: sum over the port pairs of
     * |sum_t exp(-j 2 pi f tau_t) sum_k sum_j uW[k] H_t[u_k, s_j] sW[j]|^2.
     * The channel hook evaluates receptions in waves instead; this serves the
     * batches of links that are drawn, evaluated once and dropped.
     *
     * @param links the links
     * @param maps element maps the links point into
     * @param weights weights of the elements of a port the links point into
     * @param delayFlat per tap: {fractional phase at the first resource block, delay}
     * @param rbfRel centre frequencies of the resource blocks relative to the first
     * @return powers [link * rbfRel.size() + rb], empty on failure
     */
    std::vector<float> LinkPowerPerRb(const std::vector<PowerLink>& links,
                                      const std::vector<uint32_t>& maps,
                                      const std::vector<std::complex<float>>& weights,
                                      const std::vector<float>& delayFlat,
                                      const std::vector<float>& rbfRel);

    uint64_t chanRingCapElems() override;
    uint64_t getMaxStorageBufferBindingSize() const override;
    uint64_t ltCacheBytes() const override;

    bool supportsDeviceChanSources() const override
    {
        return true;
    }

    bool ltGenDispatch(const std::vector<uint64_t>& chanUpOffsets,
                       const std::vector<uint32_t>& chanUpLens,
                       const std::vector<std::complex<float>>& chanUpArena,
                       const std::vector<uint32_t>& meta,
                       const std::vector<uint32_t>& maps,
                       const std::vector<std::complex<float>>& weights,
                       uint32_t nReq,
                       uint32_t maxClus,
                       const std::vector<ChanSlotSource>* devSources = nullptr) override;
    bool uploadLtSlotsFlat(const std::vector<uint64_t>& offsets,
                           const std::vector<uint32_t>& lens,
                           const std::vector<std::complex<float>>& arena) override;
    bool readLtSlots(const std::vector<uint64_t>& offsets,
                     const std::vector<uint64_t>& bytes,
                     std::vector<std::complex<float>>& out) override;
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
    bool isWaveAlive(uint64_t waveId) const override;
    std::vector<uint64_t> wavesEvictedBy(uint64_t outBytes) const override;
    void releaseWave(uint64_t waveId) override;
    using SlsChanDataPlane::readWaveSlabs;
    bool readWaveSlabs(const std::vector<SlabReadSpec>& slabs,
                       std::vector<std::complex<float>>& out) override;
    std::vector<float> computeInterfCovBatchResident(const std::vector<CovCopySpec>& copies,
                                                     uint64_t chanBytes,
                                                     const std::vector<uint32_t>& desc,
                                                     const std::vector<float>& noiseFlat,
                                                     uint32_t nChunks,
                                                     uint32_t nRxPorts,
                                                     uint32_t nTxPorts,
                                                     uint32_t nRb) override;
    std::vector<float> computeInterfCov(const std::vector<float>& chanFlat,
                                        const std::vector<float>& noisePerRb,
                                        uint32_t nRxPorts,
                                        uint32_t nTxPorts,
                                        uint32_t nRb,
                                        uint32_t nInterferers) override;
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

    /**
     * Name the generator links the next pairSweepDeviceH gathers: pair p's
     * matrix comes from sources[p], at byte offset dstOffset of the sweep
     * buffer (meta[p][0] in elements).
     * @param sources one per pair
     */
    void SetSweepSources(std::vector<ChanSlotSource> sources);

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

  private:
    struct Impl; ///< CUDA state (kept out of the header: no CUDA types leak)
    std::unique_ptr<Impl> m_impl;
};

} // namespace ns3

#endif // SLS_CHAN_CUDA_H
