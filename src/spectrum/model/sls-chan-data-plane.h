/*
 * Copyright (c) 2026 Centre Tecnologic de Telecomunicacions de Catalunya (CTTC)
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#ifndef SLS_CHAN_DATA_PLANE_H
#define SLS_CHAN_DATA_PLANE_H

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace ns3
{

/**
 * @ingroup spectrum
 *
 * Device-side data plane of the mezzanine channel: the per-slot contract
 * (resident element channels, long-term slots, the deferred spectrum
 * kernel and its resident output waves), the interference covariance
 * batch and the ideal-beamforming pair sweep. The WebGPU back-end
 * (SlsChanWgpu) implements it on the Dawn device; the CUDA back-end
 * (SlsChanCuda) implements it on the device that cu3gppchan generates
 * into, so an Aerial-generated channel never round-trips through the
 * host between generation and consumption.
 *
 * Every offset is in bytes unless a name says otherwise; every complex
 * value is interleaved f32 (re, im).
 */
class SlsChanDataPlane
{
  public:
    virtual ~SlsChanDataPlane() = default;

    /// One device-to-device region copy assembling a resident interferer H
    /// into the covariance input buffer (byte units, 4-byte aligned).
    struct CovCopySpec
    {
        uint64_t waveId;    ///< source wave buffer (from deferredContract)
        uint64_t srcOffset; ///< byte offset inside the wave buffer
        uint64_t dstOffset; ///< byte offset inside the assembled chan buffer
        uint64_t bytes;     ///< region length
    };

    /// One resident-H slab to read back on demand (byte units).
    struct SlabReadSpec
    {
        uint64_t waveId;    ///< source wave
        uint64_t srcOffset; ///< offset inside the wave
        uint64_t bytes;     ///< slab length
    };

    /**
     * Element-channel slot filled from a channel the generator left on
     * the device (no host payload): the back-end gathers the link's
     * per-tap element matrix straight into the channel ring, permuting the
     * generator's element order into ns-3's. Only back-ends that share a
     * device with the generator accept these (see supportsDeviceChanSources).
     */
    struct ChanSlotSource
    {
        uint64_t dstOffset{0}; ///< byte offset of the slot in the channel ring
        uint32_t cell{0};      ///< generator cell index
        uint32_t ut{0};        ///< generator UT index
        uint32_t nTaps{0};     ///< pages to gather
        uint32_t uE{0};        ///< UE elements (ns-3 order rows)
        uint32_t sE{0};        ///< BS elements (ns-3 order cols)
        uint32_t uRows{0};     ///< UE panel rows
        uint32_t uCols{0};     ///< UE panel cols
        uint32_t uPols{0};     ///< UE polarizations
        uint32_t sRows{0};     ///< BS panel rows
        uint32_t sCols{0};     ///< BS panel cols
        uint32_t sPols{0};     ///< BS polarizations
    };

    /// @return capacity of the element-channel ring in ELEMENTS (0 = no device)
    virtual uint64_t chanRingCapElems() = 0;

    /// @return largest storage binding the device accepts, in bytes (0 = unknown)
    virtual uint64_t getMaxStorageBufferBindingSize() const = 0;

    /// @return byte capacity of the LT cache (0 until first use)
    virtual uint64_t ltCacheBytes() const = 0;

    /// @return true when ltGenDispatch accepts ChanSlotSource entries
    virtual bool supportsDeviceChanSources() const
    {
        return false;
    }

    /**
     * LT generation on directory miss: upload (or gather) NEW element-channel
     * slots into the resident channel ring, then one lt_gen dispatch writes
     * the requested LT slots in the LT cache, queue-ordered before any
     * subsequent deferredContract dispatch reads them.
     *
     * @param chanUpOffsets byte offsets of channel slots to upload
     * @param chanUpLens element counts per upload
     * @param chanUpArena concatenated upload payload
     * @param meta 12 u32s per request (see lt_gen_kernel)
     * @param maps port-element index tables (wave-local, offsets in meta)
     * @param weights conj'd u templates + s templates (wave-local)
     * @param nReq requests in meta
     * @param maxClus dispatch cluster bound (>= every request's nClus)
     * @param devSources slots gathered from the generator's device buffers
     * @return false when the dispatch could not run (caller must CPU-fill)
     */
    virtual bool ltGenDispatch(const std::vector<uint64_t>& chanUpOffsets,
                               const std::vector<uint32_t>& chanUpLens,
                               const std::vector<std::complex<float>>& chanUpArena,
                               const std::vector<uint32_t>& meta,
                               const std::vector<uint32_t>& maps,
                               const std::vector<std::complex<float>>& weights,
                               uint32_t nReq,
                               uint32_t maxClus,
                               const std::vector<ChanSlotSource>* devSources = nullptr) = 0;

    /**
     * Materialise long-term slots straight from the resident ray parameters
     * of the last refresh (lt_ray_kernel), without an element channel.
     * @param metaMaps 16 u32s per request followed by the port-element maps
     * @param weights conj'd u templates + s templates (wave-local)
     * @param links [lspReadIdx, cid, uid, 0] per distinct link; meta[14] indexes it
     * @param nReq requests in metaMaps
     * @param maxPages dispatch page bound (>= every request's overall clusters)
     * @param maxPp dispatch port-pair bound (>= every request's uPorts*sPorts)
     * @param nRays rays per cluster of the realisation
     * @param rayDoppler apply the per-ray Doppler phase of the grid at nowSec
     * @param nowSec evaluation time of the wave, in seconds
     * @return false when the dispatch could not run (caller must CPU-fill)
     */
    virtual bool ltRayDispatch(const std::vector<uint32_t>& metaMaps,
                               const std::vector<std::complex<float>>& weights,
                               const std::vector<uint32_t>& links,
                               uint32_t nReq,
                               uint32_t maxPages,
                               uint32_t maxPp,
                               uint32_t nRays,
                               bool rayDoppler = false,
                               float nowSec = 0.0f)
    {
        return false;
    }

    /// @return how many distinct links one ltRayDispatch may carry (0 = no GPU)
    virtual uint32_t ltRayMaxLinks()
    {
        return 0;
    }

    /**
     * Upload new long-term entries into the persistent LT cache.
     * @param offsets per-entry byte offsets into the LT cache
     * @param lens per-entry element counts
     * @param arena concatenated payloads
     * @return false when the cache buffer cannot be created
     */
    virtual bool uploadLtSlotsFlat(const std::vector<uint64_t>& offsets,
                                   const std::vector<uint32_t>& lens,
                                   const std::vector<std::complex<float>>& arena) = 0;

    /**
     * Rare-path readback of LT cache slots.
     * @param offsets per-slot byte offsets
     * @param bytes per-slot lengths
     * @param out concatenated payloads in request order
     * @return true on success
     */
    virtual bool readLtSlots(const std::vector<uint64_t>& offsets,
                             const std::vector<uint64_t>& bytes,
                             std::vector<std::complex<float>>& out) = 0;

    /**
     * Deferred flush contraction: one dispatch for a wave of independent
     * LT x delay-phasor contractions with per-request cluster counts.
     *
     * @param nReq requests
     * @param numRb resource blocks (uniform)
     * @param rxtx rx*tx port product (uniform)
     * @param meta per-request {ltOff, dtOff, nCluster | nRx<<16, hOff} in complex units
     * @param ltFlat concatenated longTermT per request (ignored when ltResident)
     * @param delayFlat per-cluster (frac(f0*d), d) pairs
     * @param dopFlat per-cluster eval-time Doppler phasors
     * @param rbFreqs RB centre frequencies as offsets from f0
     * @param svitFlat per-request per-RB sqrtVit
     * @param hOut receives the H wave (or a 256 B probe when skipReadback)
     * @param waveIdOut id of the resident output wave (0 = not retained)
     * @param skipReadback keep H on the device
     * @param ltResident read LT from the LT cache at absolute offsets
     * @param psdOut when set, the in-kernel no-precoding PSD per (req, rb)
     * @return true on success (false: caller falls back)
     */
    virtual bool deferredContract(uint32_t nReq,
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
                                  std::vector<float>* psdOut = nullptr) = 0;

    /**
     * Start a deferred contraction that keeps H on the device, without
     * waiting for it; deferredContractFinish waits for it and returns its
     * probe and PSD. Starts complete in submission order. The arguments are
     * deferredContract's with skipReadback set.
     *
     * @param nReq requests
     * @param numRb resource blocks (uniform)
     * @param rxtx rx*tx port product (uniform)
     * @param meta per-request {ltOff, dtOff, nCluster | nRx<<16, hOff} in complex units
     * @param ltFlat concatenated longTermT per request (ignored when ltResident)
     * @param delayFlat per-cluster (frac(f0*d), d) pairs
     * @param dopFlat per-cluster eval-time Doppler phasors
     * @param rbFreqs RB centre frequencies as offsets from f0
     * @param svitFlat per-request per-RB sqrtVit
     * @param waveIdOut id of the resident output wave
     * @param ltResident read LT from the LT cache at absolute offsets
     * @param wantPsd also produce the in-kernel no-precoding PSD
     * @param ticketOut receives the ticket for deferredContractFinish
     * @return false if the contraction could not start (caller falls back)
     */
    virtual bool deferredContractStart(uint32_t nReq,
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
        StartedContract r;
        if (!deferredContract(nReq,
                              numRb,
                              rxtx,
                              meta,
                              ltFlat,
                              delayFlat,
                              dopFlat,
                              rbFreqs,
                              svitFlat,
                              r.probe,
                              waveIdOut,
                              true,
                              ltResident,
                              wantPsd ? &r.psd : nullptr))
        {
            return false;
        }
        ticketOut = ++m_lastTicket;
        m_started.emplace(ticketOut, std::move(r));
        return true;
    }

    /**
     * Wait for a started contraction.
     * @param ticket the ticket deferredContractStart returned
     * @param probe receives the 256 B sentinel window of the output wave
     * @param psdOut receives the PSD per (req, rb) when it was requested
     * @return false if the contraction failed (caller falls back)
     */
    virtual bool deferredContractFinish(uint64_t ticket,
                                        std::vector<std::complex<float>>& probe,
                                        std::vector<float>* psdOut)
    {
        auto it = m_started.find(ticket);
        if (it == m_started.end())
        {
            return false;
        }
        probe = std::move(it->second.probe);
        if (psdOut)
        {
            *psdOut = std::move(it->second.psd);
        }
        m_started.erase(it);
        return !probe.empty();
    }

    /**
     * @param waveId id returned by deferredContract
     * @return true while the wave buffer is resident
     */
    virtual bool isWaveAlive(uint64_t waveId) const = 0;

    /**
     * The waves that a dispatch keeping @p outBytes of output resident would
     * evict from the wave pool, so that the caller can read back what is
     * still needed from them first.
     *
     * @param outBytes bytes of resident output of the next dispatch
     * @return the ids of the waves it would evict, oldest first
     */
    virtual std::vector<uint64_t> wavesEvictedBy(uint64_t outBytes) const
    {
        return {};
    }

    /**
     * Return a wave buffer to the pool ahead of its eviction, once nothing
     * will read it again. Unknown or already evicted ids are ignored.
     *
     * @param waveId id returned by deferredContract
     */
    virtual void releaseWave(uint64_t waveId)
    {
    }

    /**
     * Batched on-demand readback of resident H slabs.
     * @param slabs slabs to fetch (any evicted wave fails the whole call)
     * @param out receives the concatenated slab payloads in request order
     * @return true on success
     */
    virtual bool readWaveSlabs(const std::vector<SlabReadSpec>& slabs,
                               std::vector<std::complex<float>>& out) = 0;

    /// Receives the concatenated slab payloads of a readback: data, element count.
    using SlabConsumer = std::function<void(const std::complex<float>*, uint64_t)>;

    /**
     * Batched on-demand readback of resident H slabs, handed to a consumer
     * without a host copy where the back-end can map them.
     * @param slabs slabs to fetch (any evicted wave fails the whole call)
     * @param consume receives the concatenated slab payloads in request order
     * @return true on success
     */
    virtual bool readWaveSlabs(const std::vector<SlabReadSpec>& slabs, const SlabConsumer& consume)
    {
        std::vector<std::complex<float>> flat;
        if (!readWaveSlabs(slabs, flat))
        {
            return false;
        }
        consume(flat.data(), flat.size());
        return true;
    }

    /**
     * Covariance batch fed from resident H waves (device-side assembly).
     * @param copies region copies building the flattened channel input
     * @param chanBytes total bytes of the assembled channel input
     * @param desc per-chunk [complex offset, interferer count] pairs
     * @param noiseFlat per-chunk per-RB noise
     * @param nChunks receivers in the batch
     * @param nRxPorts rows of each H
     * @param nTxPorts cols of each H
     * @param nRb resource blocks
     * @return per-chunk covariances as interleaved f32 (empty on failure)
     */
    virtual std::vector<float> computeInterfCovBatchResident(const std::vector<CovCopySpec>& copies,
                                                             uint64_t chanBytes,
                                                             const std::vector<uint32_t>& desc,
                                                             const std::vector<float>& noiseFlat,
                                                             uint32_t nChunks,
                                                             uint32_t nRxPorts,
                                                             uint32_t nTxPorts,
                                                             uint32_t nRb) = 0;

    /**
     * Out-of-cell covariances from raw interferer channels and precoder Gram
     * matrices: per chunk and RB, noise + sum_i H_i G_i H_i^H. The channel
     * input is assembled from resident waves (copies) and a host part
     * written at hostChanOffset.
     * @param copies region copies of resident channels into the input
     * @param hostChan channels held on the host, interleaved f32
     * @param hostChanOffset byte offset of hostChan inside the input
     * @param chanBytes total bytes of the channel input
     * @param chunkDesc per chunk [first interferer, interferer count]
     * @param intfDesc per interferer [channel complex offset, Gram complex
     *        offset or UINT32_MAX for an interferer without a precoder]
     * @param gramFlat Gram matrices [nTxPorts x nTxPorts x nRb], interleaved f32
     * @param noiseFlat per-chunk per-RB noise
     * @param nChunks receivers in the batch
     * @param nRxPorts rows of each H
     * @param nTxPorts cols of each H
     * @param nRb resource blocks
     * @return per-chunk covariances as interleaved f32 (empty if unsupported or on failure)
     */
    virtual std::vector<float> computeInterfCovPrecoded(const std::vector<CovCopySpec>& copies,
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
        return {};
    }

    /**
     * Single-receiver covariance from host-packed interferer channels.
     * @param chanFlat interferer channels, interleaved f32
     * @param noisePerRb per-RB noise
     * @param nRxPorts rows of each H
     * @param nTxPorts cols of each H
     * @param nRb resource blocks
     * @param nInterferers interferers in chanFlat
     * @return covariance [nRxPorts x nRxPorts x nRb] interleaved f32 (empty on failure)
     */
    virtual std::vector<float> computeInterfCov(const std::vector<float>& chanFlat,
                                                const std::vector<float>& noisePerRb,
                                                uint32_t nRxPorts,
                                                uint32_t nTxPorts,
                                                uint32_t nRb,
                                                uint32_t nInterferers) = 0;

    /**
     * Ideal-beamforming pair sweep: power(pair, txBeam, rxBeam) from
     * element-level cluster channels, per-cluster Doppler included.
     * @param nPairs links
     * @param nTx tx beams
     * @param nRx rx beams
     * @param numRb resource blocks
     * @param sElems BS elements
     * @param uElems UE elements
     * @param uPorts UE ports (incoherent sum)
     * @param meta per pair (hOff, dOff, nClus, 0) in complex units
     * @param hFlat element channels [hOff + c*uE*sE + u + uE*s]
     * @param delayFlat per-cluster (frac(f0*d), d)
     * @param rbfRel RB centre frequencies as offsets from f0
     * @param txwFlat tx weights [bt*sE + e]
     * @param rxwFlat rx weights [br*uE + e], pre-conjugated
     * @param dopFlat per-cluster Doppler phasors, parallel to delayFlat
     * @return powers [(p*nTx + bt)*nRx + br] (empty on failure)
     */
    virtual std::vector<float> pairSweep(uint32_t nPairs,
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
                                         const std::vector<std::complex<float>>& dopFlat) = 0;

    /**
     * pairSweep on the element matrices the matrix kernel left on the device
     * (no host upload): meta[p][0] is the offset of pair p's matrix in that
     * buffer, in complex elements. Back-ends without such a buffer decline.
     *
     * @param nPairs links
     * @param nTx tx candidate weights
     * @param nRx rx candidate weights (per rx port)
     * @param numRb resource blocks
     * @param sElems tx elements
     * @param uElems rx elements
     * @param uPorts rx ports
     * @param meta per pair: {H offset, delay offset, clusters, 0}
     * @param delayFlat per cluster: {fractional f0 delay phase, delay}
     * @param rbfRel RB centre frequencies relative to the first
     * @param txwFlat tx weights, nTx x sElems
     * @param rxwFlat rx weights, nRx x uElems
     * @param dopFlat per-cluster Doppler phasors, parallel to the delays
     * @return powers [(p*nTx + bt)*nRx + br], empty when declined
     */
    virtual std::vector<float> pairSweepDeviceH(uint32_t nPairs,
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
        return {};
    }

    /**
     * Beam sweep with the antenna ports resolved: the power of a (tx beam, rx
     * beam) pair is summed over every (rx port, tx port) pair, incoherently,
     * each port contributing only through its own elements:
     *   sum_{up,sp} sum_rb |sum_c (sum_{u in up} rxW_u sum_{s in sp} H_c[u,s] txW_s) dop_c
     * ds_c(rb)|^2 This default expands every beam into one masked vector per port and calls
     * pairSweep (or pairSweepDeviceH), summing the port blocks.
     *
     * @param nPairs links
     * @param nTx tx beams
     * @param nRx rx beams
     * @param numRb resource blocks
     * @param sElems tx elements
     * @param uElems rx elements
     * @param sPortOf tx port of every tx element
     * @param uPortOf rx port of every rx element
     * @param meta per pair: {H offset, delay offset, clusters, 0}
     * @param hFlat element channels to upload, or nullptr for those the matrix
     *        kernel left on the device (as pairSweepDeviceH)
     * @param delayFlat per cluster: {fractional f0 delay phase, delay}
     * @param rbfRel RB centre frequencies relative to the first
     * @param txwFlat tx beams, nTx x sElems
     * @param rxwFlat rx beams, nRx x uElems
     * @param dopFlat per-cluster Doppler phasors, parallel to the delays
     * @return powers [(p*nTx + bt)*nRx + br], empty on failure
     */
    virtual std::vector<float> pairSweepPorts(uint32_t nPairs,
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
        if (sPortOf.size() != sElems || uPortOf.size() != uElems ||
            txwFlat.size() != size_t(nTx) * sElems || rxwFlat.size() != size_t(nRx) * uElems)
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
        std::vector<std::complex<float>> txm(size_t(nTx) * sPorts * sElems);
        for (uint32_t bt = 0; bt < nTx; ++bt)
        {
            for (uint32_t e = 0; e < sElems; ++e)
            {
                txm[(size_t(bt) * sPorts + sPortOf[e]) * sElems + e] =
                    txwFlat[size_t(bt) * sElems + e];
            }
        }
        std::vector<std::complex<float>> rxm(size_t(nRx) * uPorts * uElems);
        for (uint32_t br = 0; br < nRx; ++br)
        {
            for (uint32_t e = 0; e < uElems; ++e)
            {
                rxm[(size_t(br) * uPorts + uPortOf[e]) * uElems + e] =
                    rxwFlat[size_t(br) * uElems + e];
            }
        }
        const uint32_t nTxM = nTx * sPorts;
        const uint32_t nRxM = nRx * uPorts;
        const std::vector<float> masked = hFlat ? pairSweep(nPairs,
                                                            nTxM,
                                                            nRxM,
                                                            numRb,
                                                            sElems,
                                                            uElems,
                                                            1,
                                                            meta,
                                                            *hFlat,
                                                            delayFlat,
                                                            rbfRel,
                                                            txm,
                                                            rxm,
                                                            dopFlat)
                                                : pairSweepDeviceH(nPairs,
                                                                   nTxM,
                                                                   nRxM,
                                                                   numRb,
                                                                   sElems,
                                                                   uElems,
                                                                   1,
                                                                   meta,
                                                                   delayFlat,
                                                                   rbfRel,
                                                                   txm,
                                                                   rxm,
                                                                   dopFlat);
        if (masked.size() != size_t(nPairs) * nTxM * nRxM)
        {
            return {};
        }
        std::vector<float> out(size_t(nPairs) * nTx * nRx, 0.0f);
        for (uint32_t p = 0; p < nPairs; ++p)
        {
            for (uint32_t bt = 0; bt < nTx; ++bt)
            {
                for (uint32_t br = 0; br < nRx; ++br)
                {
                    double acc = 0.0;
                    for (uint32_t sp = 0; sp < sPorts; ++sp)
                    {
                        const float* row =
                            masked.data() + (size_t(p) * nTxM + bt * sPorts + sp) * nRxM;
                        for (uint32_t up = 0; up < uPorts; ++up)
                        {
                            acc += row[br * uPorts + up];
                        }
                    }
                    out[(size_t(p) * nTx + bt) * nRx + br] = static_cast<float>(acc);
                }
            }
        }
        return out;
    }

  private:
    /// Results of a contraction the default deferredContractStart ran at once.
    struct StartedContract
    {
        std::vector<std::complex<float>> probe; ///< sentinel window
        std::vector<float> psd;                 ///< PSD per (req, rb)
    };

    std::unordered_map<uint64_t, StartedContract> m_started; ///< ticket -> results
    uint64_t m_lastTicket{0};                                ///< last ticket issued
};

/**
 * @ingroup spectrum
 *
 * Handler for an unrecoverable device error (out of memory, validation
 * failure, device loss). After such an error dispatches are dropped and
 * readbacks return stale or zero data, so the default handler aborts the
 * process rather than let a simulation finish with corrupted results.
 */
using SlsDeviceErrorHandler = void (*)(const char* message);

/**
 * Install the handler called on an unrecoverable device error.
 *
 * @param handler the new handler; nullptr restores the aborting default
 * @return the previously installed handler
 */
SlsDeviceErrorHandler SetSlsDeviceErrorHandler(SlsDeviceErrorHandler handler);

/**
 * Report an unrecoverable device error to the installed handler.
 *
 * @param message description of the error
 */
void ReportSlsDeviceError(const char* message);

/**
 * Size of the device long-term ring, shared by the ring geometry and every
 * data plane. MEZ_LT_CACHE_MB overrides it; otherwise it grows with the
 * device's storage binding limit, from 120 MB to 1 GB, so that a large wave
 * still fits in one ring instead of falling back to the host.
 *
 * @return the ring size in bytes
 */
uint64_t SlsLtCacheBytes();

/**
 * Provoke a validation error on the shared WebGPU device, so that tests can
 * check that device errors reach the installed handler.
 */
void RaiseSlsDeviceValidationErrorForTesting();

} // namespace ns3

#endif // SLS_CHAN_DATA_PLANE_H
