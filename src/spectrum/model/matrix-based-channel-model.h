/*
 * Copyright (c) 2020 SIGNET Lab, Department of Information Engineering,
 * University of Padova
 * Copyright (c) 2020 Institute for the Wireless Internet of Things,
 * Northeastern University
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#ifndef MATRIX_BASED_CHANNEL_H
#define MATRIX_BASED_CHANNEL_H

// #include <complex>
#include "ns3/matrix-array.h"
#include "ns3/nstime.h"
#include "ns3/object.h"
#include "ns3/phased-array-model.h"
#include "ns3/vector.h"

#include <limits>
#include <tuple>
#include <vector>

namespace ns3
{

class WraparoundModel;

class MobilityModel;
class SpectrumValue;

/**
 * @ingroup spectrum
 *
 * This is an interface for a channel model that can be described
 * by a channel matrix, e.g., the 3GPP Spatial Channel Models,
 * which is generally used in combination with antenna arrays
 */
class MatrixBasedChannelModel : public Object
{
  public:
    /**
     * Destructor for MatrixBasedChannelModel
     */
    ~MatrixBasedChannelModel() override;

    /// Type definition for vectors of doubles
    using DoubleVector = std::vector<double>;

    /// Type definition for matrices of doubles
    using Double2DVector = std::vector<DoubleVector>;

    /// Type definition for 3D matrices of doubles
    using Double3DVector = std::vector<Double2DVector>;

    using Complex2DVector = ComplexMatrixArray; //!< Create an alias for 2D complex vectors
    using Complex3DVector = ComplexMatrixArray; //!< Create an alias for 3D complex vectors

    /**
     * Data structure that stores a channel realization
     */
    struct ChannelMatrix : public SimpleRefCount<ChannelMatrix>
    {
        /**
         * Channel matrix H[u][s][n].
         */
        Complex3DVector m_channel;

        /**
         * Generation time.
         */
        Time m_generatedTime;

        /**
         * The first element is the ID of the antenna of the s-node (the
         * antenna of the transmitter when the channel was generated), the
         * second element is ID of the antenna of the u-node antenna (the
         * antenna of the receiver when the channel was generated).
         */
        std::pair<uint32_t, uint32_t> m_antennaPair;

        /**
         * The first element is the s-node ID (the transmitter when the channel was
         * generated), the second element is the u-node ID (the receiver when the
         * channel was generated).
         */
        std::pair<uint32_t, uint32_t> m_nodeIds;

        /**
         * Returns true if the ChannelMatrix object was generated
         * considering node b as transmitter and node a as receiver.
         * @param aAntennaId the ID of the antenna array of the a node
         * @param bAntennaId the ID of the antenna array of the b node
         * @return true if b is the rx and a is the tx, false otherwise
         */
        bool IsReverse(uint32_t aAntennaId, uint32_t bAntennaId) const
        {
            uint32_t sAntennaId;
            uint32_t uAntennaId;
            std::tie(sAntennaId, uAntennaId) = m_antennaPair;
            NS_ASSERT_MSG((sAntennaId == aAntennaId && uAntennaId == bAntennaId) ||
                              (sAntennaId == bAntennaId && uAntennaId == aAntennaId),
                          "This channel matrix does not represent the channel among the antenna "
                          "arrays for which are provided IDs.");
            return (sAntennaId == bAntennaId && uAntennaId == aAntennaId);
        }
    };

    /**
     * Data structure that stores channel parameters
     */
    struct ChannelParams : public SimpleRefCount<ChannelParams>
    {
        /**
         * Doppler phase of each cluster accumulated up to m_dopplerPhaseTime, in
         * radians (TR 38.901 Sec. 7.6.6). The spectrum model advances it at every
         * evaluation of the link, so it stays continuous across the updates of
         * Procedure A; it is empty until the first evaluation.
         */
        mutable std::vector<double> m_dopplerPhase;
        mutable Time m_dopplerPhaseTime; ///< time the Doppler phases were last advanced to
        /**
         * Doppler rate of each cluster, in rad/s, given by the angles of the
         * realization in effect when the phase was last advanced. Used only when the
         * phase is held between channel updates, to advance it over a whole update
         * period at the rate the cluster had during that period.
         */
        mutable std::vector<double> m_dopplerRate;
        /**
         * Generation time.
         */
        Time m_generatedTime;

        /**
         * Cluster delay in nanoseconds.
         */
        DoubleVector m_delay;

        /**
         * Cluster angle angle[direction][n], where direction = 0(AOA), 1(ZOA), 2(AOD), 3(ZOD)
         * in degree.
         */
        Double2DVector m_angle;

        /**
         * Sin/cos of cluster angle angle[direction][n], where direction = 0(AOA), 1(ZOA), 2(AOD),
         * 3(ZOD) in degree.
         */
        std::vector<std::vector<std::pair<double, double>>> m_cachedAngleSincos;

        /**
         * Alpha term per cluster as described in 3GPP TR 37.885 v15.3.0, Sec. 6.2.3
         * for calculating doppler.
         */
        DoubleVector m_alpha;

        /**
         * D term per cluster as described in 3GPP TR 37.885 v15.3.0, Sec. 6.2.3
         * for calculating doppler.
         */
        DoubleVector m_D;

        /**
         * The first element is the s-node ID (the transmitter when the channel params were
         * generated), the second element is the u-node ID (the receiver when the channel params
         * were generated generated).
         */
        std::pair<uint32_t, uint32_t> m_nodeIds;

        /**
         * Auxiliary variable to m_cachedDelaySincos
         *
         * It is used to determine RB width (12*SCS) changes due to numerology,
         * in case the number of the RBs in the channel remains constant.
         */
        mutable double m_cachedRbWidth = 0.0;

        /**
         * Content key of m_cachedDelaySincos: the sum of m_delay at fill time.
         *
         * The dimensions alone miss an in-place rewrite of the delays on a reused
         * ChannelParams object (same cluster count, new realization); comparing
         * the sum forces a refill whenever the delays change.
         */
        mutable double m_cachedDelaySum = std::numeric_limits<double>::quiet_NaN();

        /**
         * Matrix array that holds the precomputed delay sincos
         */
        mutable ComplexMatrixArray m_cachedDelaySincos;

        /**
         * Destructor for ChannelParams
         */
        virtual ~ChannelParams() = default;
    };

    /**
     * Returns a matrix with a realization of the channel between
     * the nodes with mobility objects passed as input parameters.
     *
     * We assume channel reciprocity between each node pair (i.e., H_ab = H_ba^T),
     * therefore GetChannel (a, b) and GetChannel (b, a) will return the same
     * ChannelMatrix object.
     * To understand if the channel matrix corresponds to H_ab or H_ba, we provide
     * the method ChannelMatrix::IsReverse. For instance, if the channel
     * matrix corresponds to H_ab, a call to IsReverse (idA, idB) will return
     * false, conversely, IsReverse (idB, idA) will return true.
     *
     * @param aMob mobility model of the a device
     * @param bMob mobility model of the b device
     * @param aAntenna antenna of the a device
     * @param bAntenna antenna of the b device
     * @return the channel matrix
     */
    virtual Ptr<const ChannelMatrix> GetChannel(Ptr<const MobilityModel> aMob,
                                                Ptr<const MobilityModel> bMob,
                                                Ptr<const PhasedArrayModel> aAntenna,
                                                Ptr<const PhasedArrayModel> bAntenna) = 0;

    /**
     * Returns a channel parameters structure used to obtain the channel between
     * the nodes with mobility objects passed as input parameters.
     *
     * @param aMob mobility model of the a device
     * @param bMob mobility model of the b device
     * @return the channel matrix
     */
    virtual Ptr<const ChannelParams> GetParams(Ptr<const MobilityModel> aMob,
                                               Ptr<const MobilityModel> bMob) const = 0;

    /**
     * One link of a wave, as seen by the propagation loss model.
     */
    struct LinkSpec
    {
        Ptr<const MobilityModel> a;           ///< first node mobility
        Ptr<const MobilityModel> b;           ///< second node mobility
        Ptr<const PhasedArrayModel> aAntenna; ///< first node antenna array
        Ptr<const PhasedArrayModel> bAntenna; ///< second node antenna array
    };

    /**
     * Prepare every link of a wave before the per-link GetChannel calls:
     * a batching back-end generates or refreshes all of them in one pass,
     * at the antenna geometry the wave will evaluate them with. Default:
     * no-op (the per-link GetChannel generates lazily).
     *
     * @param links The distinct links of the wave, in first-encounter order.
     */
    virtual void PrepareLinks([[maybe_unused]] const std::vector<LinkSpec>& links)
    {
    }

    /**
     * Optional opt-in hook for back-ends that want to refresh many links'
     * channel parameters in a single batch (e.g. a GPU pipeline) rather
     * than regenerating them lazily inside `GetChannel`. The
     * `ThreeGppSpectrumPropagationLossModel` calls this once at the top
     * of `DoCalcRxPowerSpectralDensity` so a derived class that knows
     * how to batch can refresh everything in one shot before the
     * per-link `GetChannel` calls start running. Default implementation
     * is a no-op so existing back-ends keep working unchanged.
     */
    virtual void EnsureBatchFresh()
    {
    }

    /**
     * Optional opt-in hook for back-ends that want to provide a
     * pre-computed PRX-style long-term beamforming vector instead of
     * forcing PRX::GetLongTerm to run CalcLongTerm on the CPU. The
     * `ThreeGppSpectrumPropagationLossModel::GetLongTerm` checks this
     * before computing; on a non-null return that matches the current
     * (channelMatrix.m_generatedTime, sW, uW), PRX populates its
     * m_longTermMap with the cached value and skips the CPU compute.
     *
     * Back-ends that don't implement this return nullptr (the default)
     * and PRX falls through to its existing path. The Wgpu-mezzanine
     * subclass overrides this to surface the result of its on-GPU
     * gen_long_term_kernel.
     *
     * Returns nullptr when the back-end has nothing cached for this
     * (sAnt, uAnt) pair, or when its snapshot's beam weights no longer
     * match the caller's. The (sW, uW) arguments are passed by
     * `Ptr<>` so callers don't pay a vector copy when the channel
     * model can't accept the hook anyway.
     */
    virtual Ptr<const Complex3DVector> GetCachedLongTerm(
        [[maybe_unused]] Ptr<const ChannelMatrix> channelMatrix,
        [[maybe_unused]] Ptr<const PhasedArrayModel> sAnt,
        [[maybe_unused]] Ptr<const PhasedArrayModel> uAnt,
        [[maybe_unused]] const PhasedArrayModel::ComplexVector& sW,
        [[maybe_unused]] const PhasedArrayModel::ComplexVector& uW) const
    {
        return nullptr;
    }

    /**
     * Optional opt-in hook for back-ends that want to compute the
     * per-RB spectrum channel matrix (PRX::GenSpectrumChannelMatrix
     * output) on the GPU instead of forcing PRX to run the per-cluster
     * outer-product on the CPU. The mezzanine WebGPU subclass overrides
     * this to dispatch gen_spec_chan_kernel against the longTerm
     * matrix that's already resident on GPU from gen_long_term_kernel.
     *
     * Inputs:
     *   - channelMatrix / channelParams: provide cluster count + delays
     *   - longTerm: the (rxPorts, txPorts, nCluster) reduced matrix
     *     PRX just got from GetLongTerm
     *   - sAnt / uAnt: the (sAntenna, uAntenna) PRX::GetLongTerm
     *     selected (i.e. already swapped for isReverse)
     *   - delayT: [nCluster * numRb] vec2<f64> = doppler * delaySincos,
     *     packed by the caller because it's the smallest thing varying
     *     per eval
     *   - sqrtVit: [numRb] f64 = sqrt(inPsd[rb])
     *   - numRb / numRxPorts / numTxPorts / isReverse
     *
     * Returns nullptr when the back-end has nothing to offer (no
     * cached longTerm for this link, no GPU pipeline, etc.) and PRX
     * falls through to the CPU GenSpectrumChannelMatrix.
     */
    virtual Ptr<Complex3DVector> TryGenSpectrumChannelMatrix(
        [[maybe_unused]] Ptr<const ChannelMatrix> channelMatrix,
        [[maybe_unused]] Ptr<const ChannelParams> channelParams,
        [[maybe_unused]] Ptr<const Complex3DVector> longTerm,
        [[maybe_unused]] Ptr<const SpectrumValue> inPsd,
        [[maybe_unused]] const std::vector<std::complex<double>>& delayT,
        [[maybe_unused]] const std::vector<double>& sqrtVit,
        [[maybe_unused]] uint32_t numRb,
        [[maybe_unused]] uint8_t numRxPorts,
        [[maybe_unused]] uint8_t numTxPorts,
        [[maybe_unused]] bool isReverse,
        [[maybe_unused]] uint64_t sWBeamHash = 0,
        [[maybe_unused]] uint64_t uWBeamHash = 0,
        [[maybe_unused]] bool scalarPsdOk = false,
        [[maybe_unused]] const std::vector<double>* dopplerPhase = nullptr) const
    {
        return nullptr;
    }

    /**
     * @param ltPairKey key of the antenna pair of the long term
     * @param ltBeamsKey key of the beam pair of the long term
     * @param ltGeneratedTime generation time of the channel the long term belongs to
     * @return true when a resident long-term entry exists for this
     *         (pair, beams, generation) so the caller may defer without
     *         materializing the flattened long-term matrix. Default: no.
     */
    virtual bool DeferLtProbe([[maybe_unused]] uint64_t ltPairKey,
                              [[maybe_unused]] uint64_t ltBeamsKey,
                              [[maybe_unused]] Time ltGeneratedTime) const
    {
        return false;
    }

    /**
     * Offer the spectrum-matrix computation for DEFERRED, batched execution.
     *
     * When the back-end accepts (returns a matrix), it takes ownership of the
     * packed inputs, fills the returned matrix and rewrites the values of
     * @p psd (the no-precoding PSD reduction) at a same-timestamp flush event
     * scheduled by the back-end -- before any value-sensitive consumer runs at
     * a later simulation time. The caller must then SKIP its own contraction
     * and PSD reduction and treat the matrix as pending. Default: decline.
     *
     * @param longTermT caller-oriented long term, c-fast [c * rxtx + i]
     * @param clusterDelays cluster delays [s]
     * @param doppler per-cluster Doppler phasors at the CURRENT eval time
     * @param sqrtVit per-RB sqrt of the input PSD
     * @param numRb number of resource blocks
     * @param numRxPorts rows of the target matrix
     * @param numTxPorts cols of the target matrix
     * @param psd target PSD (caller writes the synchronous fast-path values)
     * @param ltPairKey key of the antenna pair of a resident long term, or 0
     * @param ltBeamsKey key of the beam pair of a resident long term, or 0
     * @param ltGeneratedTime generation time of the channel of a resident long term
     * @param ltLenOverride length of the resident long term when @p longTermT is empty
     * @return the pending target matrix (filled at flush), or nullptr when the
     *         request was declined and the caller must compute synchronously
     */
    virtual Ptr<Complex3DVector> TryDeferSpectrumChannelMatrix(
        [[maybe_unused]] const std::vector<std::complex<double>>& longTermT,
        [[maybe_unused]] const std::vector<double>& clusterDelays,
        [[maybe_unused]] const std::vector<std::complex<double>>& doppler,
        [[maybe_unused]] const std::vector<double>& sqrtVit,
        [[maybe_unused]] uint32_t numRb,
        [[maybe_unused]] uint8_t numRxPorts,
        [[maybe_unused]] uint8_t numTxPorts,
        [[maybe_unused]] Ptr<SpectrumValue> psd,
        [[maybe_unused]] uint64_t ltPairKey = 0,
        [[maybe_unused]] uint64_t ltBeamsKey = 0,
        [[maybe_unused]] Time ltGeneratedTime = Time(),
        [[maybe_unused]] uint32_t ltLenOverride = 0) const
    {
        return nullptr;
    }

    /**
     * Whether @p mat is a deferred spectrum matrix whose fill has not run yet.
     * Callers holding a pending matrix must not reduce/consume its values.
     *
     * @param mat matrix identity (PeekPointer of the Ptr handed out earlier)
     * @return true while the matrix awaits its deferred fill
     */
    virtual bool IsDeferredSpecPending([[maybe_unused]] const void* mat) const
    {
        return false;
    }

    /**
     * Tell the model which wraparound model the channel applies, if any.
     *
     * A model that keeps its own topology cannot recover a wrapped link
     * geometry from a node's mobility, because the wrapping is a property of
     * the pair: it has to ask the wraparound model for the transmitter's
     * virtual position, receiver by receiver. The channel sets this so the
     * model does not have to infer it from whichever handles it was last
     * given, which depends on the order calls happen to arrive in.
     *
     * @param wraparound the channel's wraparound model, or nullptr for none
     */
    virtual void SetWraparoundModel([[maybe_unused]] Ptr<WraparoundModel> wraparound)
    {
    }

    /**
     * FNV-1a hash of a beamforming vector, used by beam-aware spectrum
     * caches: a cached spectrum channel embeds the TX/RX beam pair it was
     * computed with, and evals must only consume entries whose beams match
     * (the beams change per scheduled UE, many times within a channel
     * update period).
     * @param v the beamforming vector
     * @return 64-bit hash of the complex weights
     */
    static uint64_t HashBeamVector(const PhasedArrayModel::ComplexVector& v)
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

    /**
     * Generate a unique value for the pair of unsigned integer of 32 bits,
     * where the order does not matter, i.e., the same value will be returned for (a,b) and (b,a).
     * @param a the first value
     * @param b the second value
     * @return return an integer representing a unique value for the pair of values
     */
    static uint64_t GetKey(uint32_t a, uint32_t b)
    {
        return (uint64_t)std::min(a, b) << 32 | std::max(a, b);
    }

    static const uint8_t AOA_INDEX = 0; //!< index of the AOA value in the m_angle array
    static const uint8_t ZOA_INDEX = 1; //!< index of the ZOA value in the m_angle array
    static const uint8_t AOD_INDEX = 2; //!< index of the AOD value in the m_angle array
    static const uint8_t ZOD_INDEX = 3; //!< index of the ZOD value in the m_angle array
};

}; // namespace ns3

#endif // MATRIX_BASED_CHANNEL_H
