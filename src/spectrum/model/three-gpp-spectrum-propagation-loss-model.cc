/*
 * Copyright (c) 2015, NYU WIRELESS, Tandon School of Engineering,
 * New York University
 * Copyright (c) 2019 SIGNET Lab, Department of Information Engineering,
 * University of Padova
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 */

#include "three-gpp-spectrum-propagation-loss-model.h"

#include "sls-phase-timer.h"
#include "spectrum-signal-parameters.h"
#include "three-gpp-channel-model.h"
#include "wraparound-model.h"

#ifdef NS3_3GPP_GPU
#include "three-gpp-channel-model-wgpu-mezzanine.h"
#endif

#include "ns3/boolean.h"
#include "ns3/double.h"
#include "ns3/log.h"
#include "ns3/node.h"
#include "ns3/pointer.h"
#include "ns3/simulator.h"
#include "ns3/string.h"

#include <chrono>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <typeinfo>
#include <unordered_set>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("ThreeGppSpectrumPropagationLossModel");

NS_OBJECT_ENSURE_REGISTERED(ThreeGppSpectrumPropagationLossModel);

namespace
{
thread_local bool g_inChannelDeliveryContext = false;
thread_local ThreeGppSpectrumPropagationLossModel::BfCaptureMode g_bfCaptureMode =
    ThreeGppSpectrumPropagationLossModel::BfCaptureMode::Off;
thread_local ThreeGppSpectrumPropagationLossModel::BfCaptureSink* g_bfCaptureSink = nullptr;
} // namespace

void
ThreeGppSpectrumPropagationLossModel::SetBeamformingCaptureContext(BfCaptureSink* sink,
                                                                   BfCaptureMode mode)
{
    g_bfCaptureSink = (mode == BfCaptureMode::Off) ? nullptr : sink;
    g_bfCaptureMode = (sink == nullptr) ? BfCaptureMode::Off : mode;
}

ThreeGppSpectrumPropagationLossModel::BfCaptureMode
ThreeGppSpectrumPropagationLossModel::GetBeamformingCaptureMode()
{
    return g_bfCaptureMode;
}

void
ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(bool in)
{
    g_inChannelDeliveryContext = in;
}

bool
ThreeGppSpectrumPropagationLossModel::InChannelDeliveryContext()
{
    return g_inChannelDeliveryContext;
}

namespace
{
thread_local bool g_exclusiveParamsContext = false;
}

void
ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(bool in)
{
    g_exclusiveParamsContext = in;
}

bool
ThreeGppSpectrumPropagationLossModel::InExclusiveParamsContext()
{
    return g_exclusiveParamsContext;
}

PhasedArrayModel::ComplexVector
ThreeGppSpectrumPropagationLossModel::ComputeClusterDoppler(
    Ptr<const MatrixBasedChannelModel::ChannelMatrix> channelMatrix,
    Ptr<const MatrixBasedChannelModel::ChannelParams> channelParams,
    const Vector& sSpeed,
    const Vector& uSpeed) const
{
    // Mirror CalcBeamformingGain's DopplerLoop EXACTLY so the GPU beam-sweep
    // stays calibrated with the CPU CellScan (three-gpp-spectrum-propagation-
    // loss-model.cc DopplerLoop). Any drift here re-opens the +0.6 dB gap.
    const size_t numCluster = channelMatrix->m_channel.GetNumPages();
    const double slotTime = Simulator::Now().GetSeconds();
    const double factor = 2 * M_PI * slotTime * GetFrequency() / 3e8;
    PhasedArrayModel::ComplexVector doppler(numCluster);

    // Angles come from the params; if the params were generated in the opposite
    // direction to the channel matrix, arrival/departure zenith/azimuth flip.
    const bool isSameDir = channelParams->m_nodeIds == channelMatrix->m_nodeIds;
    using DPV = std::vector<std::pair<double, double>>;
    const auto& cachedAngleSincos = channelParams->m_cachedAngleSincos;
    const DPV& zoa = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::ZOA_INDEX
                                                 : MatrixBasedChannelModel::ZOD_INDEX];
    const DPV& zod = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::ZOD_INDEX
                                                 : MatrixBasedChannelModel::ZOA_INDEX];
    const DPV& aoa = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::AOA_INDEX
                                                 : MatrixBasedChannelModel::AOD_INDEX];
    const DPV& aod = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::AOD_INDEX
                                                 : MatrixBasedChannelModel::AOA_INDEX];
    for (size_t cIndex = 0; cIndex < numCluster; cIndex++)
    {
        const double alpha = channelParams->m_alpha[cIndex];
        const double D = channelParams->m_D[cIndex];
        const double tempDoppler =
            factor *
            (zoa[cIndex].first * aoa[cIndex].second * uSpeed.x +
             zoa[cIndex].first * aoa[cIndex].first * uSpeed.y + zoa[cIndex].second * uSpeed.z +
             (zod[cIndex].first * aod[cIndex].second * sSpeed.x +
              zod[cIndex].first * aod[cIndex].first * sSpeed.y + zod[cIndex].second * sSpeed.z) +
             2 * alpha * D);
        doppler[cIndex] = std::polar(1.0, tempDoppler);
    }
    return doppler;
}

ThreeGppSpectrumPropagationLossModel::ThreeGppSpectrumPropagationLossModel()
{
    NS_LOG_FUNCTION(this);
}

ThreeGppSpectrumPropagationLossModel::~ThreeGppSpectrumPropagationLossModel()
{
    NS_LOG_FUNCTION(this);
}

void
ThreeGppSpectrumPropagationLossModel::DoDispose()
{
    m_longTermMap.clear();
    m_channelModel = nullptr;
}

TypeId
ThreeGppSpectrumPropagationLossModel::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::ThreeGppSpectrumPropagationLossModel")
            .SetParent<PhasedArraySpectrumPropagationLossModel>()
            .SetGroupName("Spectrum")
            .AddConstructor<ThreeGppSpectrumPropagationLossModel>()
            .AddAttribute(
                "ChannelModel",
                "The channel model. It needs to implement the MatrixBasedChannelModel interface",
                StringValue("ns3::ThreeGppChannelModel"),
                MakePointerAccessor(&ThreeGppSpectrumPropagationLossModel::SetChannelModel,
                                    &ThreeGppSpectrumPropagationLossModel::GetChannelModel),
                MakePointerChecker<MatrixBasedChannelModel>())
            .AddAttribute(
                "InPlaceParams",
                "Mutate the input SpectrumSignalParameters in place inside "
                "CalcBeamformingGain instead of deep-copying them (psd, "
                "PacketBurst, tags). ONLY safe when the spectrum channel "
                "passes an exclusively-owned per-receiver copy, as "
                "MultiModelSpectrumChannel does. Profiling at NR-calibration "
                "densities showed the deep copy was ~20% of the per-eval "
                "cost. Default false to preserve the const contract for "
                "channels that share params between receivers.",
                BooleanValue(false),
                MakeBooleanAccessor(&ThreeGppSpectrumPropagationLossModel::m_inPlaceParams),
                MakeBooleanChecker());
    return tid;
}

void
ThreeGppSpectrumPropagationLossModel::SetChannelModel(Ptr<MatrixBasedChannelModel> channel)
{
    m_channelModel = channel;
    m_frequencyCached = false; // re-read Frequency from the new model
}

void
ThreeGppSpectrumPropagationLossModel::SetWraparoundModel(Ptr<WraparoundModel> wraparound)
{
    if (m_channelModel)
    {
        m_channelModel->SetWraparoundModel(wraparound);
    }
}

Ptr<MatrixBasedChannelModel>
ThreeGppSpectrumPropagationLossModel::GetChannelModel() const
{
    return m_channelModel;
}

double
ThreeGppSpectrumPropagationLossModel::GetFrequency() const
{
    NS_ASSERT_MSG(m_channelModel != nullptr, "Channel model is not set");
    // Memoised: this is called from CalcBeamformingGain's Doppler term, i.e.
    // once per CPU-miss evaluation. A malloc census measured
    // TypeId::LookupAttributeByName at ~39M allocations -- a string-keyed
    // attribute lookup (allocating the string and an AttributeValue, then
    // walking the TypeId table) for a value that is fixed for the run.
    // Invalidated by SetChannelModel.
    if (m_frequencyCached)
    {
        return m_frequencyHz;
    }
    DoubleValue freq;
    m_channelModel->GetAttribute("Frequency", freq);
    m_frequencyHz = freq.Get();
    m_frequencyCached = true;
    return m_frequencyHz;
}

void
ThreeGppSpectrumPropagationLossModel::SetChannelModelAttribute(const std::string& name,
                                                               const AttributeValue& value)
{
    NS_ASSERT_MSG(m_channelModel != nullptr, "Channel model is not set");
    m_channelModel->SetAttribute(name, value);
}

void
ThreeGppSpectrumPropagationLossModel::GetChannelModelAttribute(const std::string& name,
                                                               AttributeValue& value) const
{
    NS_ASSERT_MSG(m_channelModel != nullptr, "Channel model is not set");
    m_channelModel->GetAttribute(name, value);
}

namespace
{

/**
 * Compute the array-index offsets, relative to a port's first element, of all
 * elements belonging to one port of a phased array.
 *
 * The sub-array partition model is adopted for TXRU virtualization, as
 * described in Section 5.2.2 of 3GPP TR 36.897: each port drives a rectangular
 * sub-grid of elements (with equal beam weights for all ports), so consecutive
 * elements of a port walk a sub-grid row and then jump to the next array row.
 * The resulting offsets are the same for every port of the array, which lets
 * the caller compute them once and reuse them across ports.
 * Support of the full-connection model for TXRU virtualization would need
 * extensions.
 *
 * @param antenna the phased array
 * @return offsets of a port's elements, relative to the port's first element
 */
std::vector<size_t>
PortElementOffsets(Ptr<const PhasedArrayModel> antenna)
{
    const size_t portElems = antenna->GetNumElemsPerPort();
    const size_t hElemsPerPort = antenna->GetHElemsPerPort();
    const size_t rowStride = antenna->GetNumColumns();
    std::vector<size_t> offsets(portElems);
    for (size_t i = 0; i < portElems; ++i)
    {
        // Element i of a port sits at sub-grid row (i / hElemsPerPort) and
        // column (i % hElemsPerPort); rows are rowStride elements apart.
        offsets[i] =
            (hElemsPerPort > 0) ? (i / hElemsPerPort) * rowStride + (i % hElemsPerPort) : i;
    }
    return offsets;
}

} // namespace

Ptr<const MatrixBasedChannelModel::Complex3DVector>
ThreeGppSpectrumPropagationLossModel::CalcLongTerm(
    Ptr<const MatrixBasedChannelModel::ChannelMatrix> channelMatrix,
    Ptr<const PhasedArrayModel> sAnt,
    Ptr<const PhasedArrayModel> uAnt,
    const PhasedArrayModel::ComplexVector& sW,
    const PhasedArrayModel::ComplexVector& uW) const
{
    NS_LOG_FUNCTION(this);

    NS_ASSERT_MSG(sAnt != nullptr && uAnt != nullptr, "Improper call to the method");
    NS_ASSERT(uW.GetSize() == channelMatrix->m_channel.GetNumRows());
    NS_ASSERT(sW.GetSize() == channelMatrix->m_channel.GetNumCols());
    const size_t numClusters = channelMatrix->m_channel.GetNumPages();
    const auto sPorts = static_cast<uint16_t>(sAnt->GetNumPorts());
    const auto uPorts = static_cast<uint16_t>(uAnt->GetNumPorts());
    Ptr<MatrixBasedChannelModel::Complex3DVector> longTerm =
        Create<MatrixBasedChannelModel::Complex3DVector>(uPorts, sPorts, numClusters);

    // Calculate the long term uW^T * Husn * sW for each port pair and cluster;
    // the result is a matrix with dimensions #uPorts, #sPorts, #clusters.
    // The beamforming vectors hold the weights applied to the elements at
    // either end (see PhasedArrayModel::SetBeamformingVector), so neither side
    // is conjugated and the long term is the same for both link directions.
    //
    // The element walk within a port is the same for every port (sub-array
    // partition model, see PortElementOffsets), so precompute it once per
    // side. This also keeps the inner loops free of the row-hop bookkeeping.
    const std::vector<size_t> sOffsets = PortElementOffsets(sAnt);
    const std::vector<size_t> uOffsets = PortElementOffsets(uAnt);

    // Copy the beamforming weights into plain vectors, so the inner loops use
    // indexed loads instead of a ValArray accessor per element.
    // Note that the weight of a port's i-th element is indexed by the same
    // array offset as the element itself, per the sub-array partition model.
    const std::vector<std::complex<double>> uWeights(std::begin(uW.GetValues()),
                                                     std::end(uW.GetValues()));
    const std::vector<std::complex<double>> sWeights(std::begin(sW.GetValues()),
                                                     std::end(sW.GetValues()));

    // Each cluster page of the channel matrix is column-major: element
    // (uIndex, sIndex) lives at pagePtr[uIndex + numRows * sIndex].
    const size_t numRows = channelMatrix->m_channel.GetNumRows();
    const size_t sPortElems = sOffsets.size();
    const size_t uPortElems = uOffsets.size();
    for (uint16_t sPortIdx = 0; sPortIdx < sPorts; ++sPortIdx)
    {
        const size_t startS = sAnt->ArrayIndexFromPortIndex(sPortIdx, 0);
        for (uint16_t uPortIdx = 0; uPortIdx < uPorts; ++uPortIdx)
        {
            const size_t startU = uAnt->ArrayIndexFromPortIndex(uPortIdx, 0);
            for (size_t cIndex = 0; cIndex < numClusters; ++cIndex)
            {
                const auto* pagePtr = channelMatrix->m_channel.GetPagePtr(cIndex);
                std::complex<double> txSum(0, 0);
                if (uPortElems == 1)
                {
                    // One rx element per port (the typical NR UE layout):
                    // the rx-side reduction is a single multiply.
                    const std::complex<double> uWeight0 = uWeights[0];
                    for (size_t tIndex = 0; tIndex < sPortElems; ++tIndex)
                    {
                        const size_t sIndex = startS + sOffsets[tIndex];
                        txSum += sWeights[sOffsets[tIndex]] *
                                 (uWeight0 * pagePtr[startU + numRows * sIndex]);
                    }
                }
                else
                {
                    for (size_t tIndex = 0; tIndex < sPortElems; ++tIndex)
                    {
                        const size_t sIndex = startS + sOffsets[tIndex];
                        const auto* column = &pagePtr[numRows * sIndex];
                        std::complex<double> rxSum(0, 0);
                        for (size_t rIndex = 0; rIndex < uPortElems; ++rIndex)
                        {
                            rxSum += uWeights[uOffsets[rIndex]] * column[startU + uOffsets[rIndex]];
                        }
                        txSum += sWeights[sOffsets[tIndex]] * rxSum;
                    }
                }
                longTerm->Elem(uPortIdx, sPortIdx, cIndex) = txSum;
            }
        }
    }
    return longTerm;
}

Ptr<SpectrumSignalParameters>
ThreeGppSpectrumPropagationLossModel::CalcBeamformingGain(
    Ptr<const SpectrumSignalParameters> params,
    Ptr<const PhasedArrayModel> aPhasedArrayModel,
    Ptr<const PhasedArrayModel> bPhasedArrayModel,
    Ptr<const MatrixBasedChannelModel::ChannelMatrix> channelMatrix,
    Ptr<const MatrixBasedChannelModel::ChannelParams> channelParams,
    const Vector& sSpeed,
    const Vector& uSpeed,
    const uint8_t numTxPorts,
    const uint8_t numRxPorts,
    const bool isReverse,
    const PhasedArrayModel::ComplexVector& aBeamformingVector,
    const PhasedArrayModel::ComplexVector& bBeamformingVector) const

{
    SLS_PHASE_SCOPE("PRX::CalcBeamformingGain");
    NS_LOG_FUNCTION(this);
    Ptr<SpectrumSignalParameters> rxParams;
    if (m_inPlaceParams || InExclusiveParamsContext())
    {
        // Caller (MultiModelSpectrumChannel::StartRx / the wave flush) hands
        // us a per-receiver copy that nothing else references; the deep copy
        // (psd + PacketBurst + tags) below would be created only for the
        // input to die immediately after. spectrumChannelMatrix and psd
        // are overwritten below either way. The exclusive-params context is
        // exactly the set of calls where the channel made that copy, so
        // in-place is sound there without the attribute; synchronous callers
        // (beam sweeps, attachment) keep the copy.
        rxParams = ConstCast<SpectrumSignalParameters>(params);
    }
    else
    {
        SLS_PHASE_SCOPE("PRX::CalcBeamformingGain::ParamsCopy");
        rxParams = params->Copy();
    }

    // Beam-aware cache key: the cached spectrum entries embed the beams
    // they were computed with, and gNB beams change per scheduled UE many
    // times within a channel update period. Hash the canonical (s, u)
    // beam pair once per eval; mismatching beams miss and are recomputed
    // (then cached per beam pair) by the back-end.
    const auto sAntCanonical = isReverse ? bPhasedArrayModel : aPhasedArrayModel;
    const auto uAntCanonical = isReverse ? aPhasedArrayModel : bPhasedArrayModel;
    // These name the beams THIS evaluation uses, which are the ones the
    // caller passed, not whatever the arrays hold now: a transmitter's vector
    // is the snapshot its signal carries, and an array can have been
    // re-steered since. Keying a cache on the array's current hash would let
    // an entry computed for one beam be served for another. The arrays' own
    // cached hash is used when the two coincide, which is the common case and
    // avoids hashing the whole vector (~1 us/eval at 141M evals/run).
    const auto& sWBeam = isReverse ? bBeamformingVector : aBeamformingVector;
    const auto& uWBeam = isReverse ? aBeamformingVector : bBeamformingVector;
    const uint64_t sWBeamHash = (sWBeam.GetSize() == sAntCanonical->GetNumElems() &&
                                 sWBeam == sAntCanonical->GetBeamformingVectorRef())
                                    ? sAntCanonical->GetBeamformingVectorHash()
                                    : MatrixBasedChannelModel::HashBeamVector(sWBeam);
    const uint64_t uWBeamHash = (uWBeam.GetSize() == uAntCanonical->GetNumElems() &&
                                 uWBeam == uAntCanonical->GetBeamformingVectorRef())
                                    ? uAntCanonical->GetBeamformingVectorHash()
                                    : MatrixBasedChannelModel::HashBeamVector(uWBeam);
    // With no precoding matrix and a single RX port the interference
    // covariance is a scalar, so a power-only (1,1) channel matrix is
    // exact and much cheaper than the per-port phased copy.
    const bool scalarPsdOk = (params->precodingMatrix == nullptr);

    // GPU fast path: if the batch has pre-computed this link's spectrum matrix,
    // skip DopplerLoop + GenSpectrumChannelMatrix entirely. On GPU-hit calls
    // (~72% at ring-3 scale) the per-cluster doppler trig and contraction are
    // wasted work -- the pre-batched reducedPow already bakes in all of that.
    bool gpuHit = false;
    if (m_channelModel)
    {
        const uint32_t fastNumRb = rxParams->psd->GetValuesN();
        static const std::vector<std::complex<double>> kEmptyDelayT{};
        static const std::vector<double> kEmptySqrtVit{};
        // longTerm is not needed for the GPU cache-hit path; pass nullptr so we only
        // compute it (via GetLongTerm) when we actually fall through to DopplerLoop.
        static const Ptr<const MatrixBasedChannelModel::Complex3DVector> kNullLongTerm{};
        if (auto gpuSpct = m_channelModel->TryGenSpectrumChannelMatrix(channelMatrix,
                                                                       channelParams,
                                                                       kNullLongTerm,
                                                                       rxParams->psd,
                                                                       kEmptyDelayT,
                                                                       kEmptySqrtVit,
                                                                       fastNumRb,
                                                                       numRxPorts,
                                                                       numTxPorts,
                                                                       isReverse,
                                                                       sWBeamHash,
                                                                       uWBeamHash,
                                                                       scalarPsdOk))
        {
            rxParams->spectrumChannelMatrix = std::move(gpuSpct);
            gpuHit = true;
        }
    }

    if (!gpuHit)
    {
        const size_t numCluster = channelMatrix->m_channel.GetNumPages();
        // compute the doppler term
        // NOTE the update of Doppler is simplified by only taking the center angle of
        // each cluster in to consideration.
        const double slotTime = Simulator::Now().GetSeconds();
        const double factor = 2 * M_PI * slotTime * GetFrequency() / 3e8;
        // Reused across deliveries, one per cluster count; the loop below
        // writes every element.
        static thread_local std::vector<PhasedArrayModel::ComplexVector> dopplerBySize;
        if (dopplerBySize.size() <= numCluster)
        {
            dopplerBySize.resize(numCluster + 1);
        }
        auto& doppler = dopplerBySize[numCluster];
        if (doppler.GetSize() != numCluster)
        {
            doppler = PhasedArrayModel::ComplexVector(numCluster);
        }

        // Make sure that all the structures that are passed to this function
        // are of the correct dimensions before using the operator [].
        // Per-vector NS_ASSERT_MSG so when one fires we know which dim
        // is short rather than guessing from a bare assert line.
        NS_ASSERT_MSG(numCluster <= channelParams->m_alpha.size(),
                      "PRX::CBG: m_alpha.size()=" << channelParams->m_alpha.size()
                                                  << " < numCluster=" << numCluster);
        NS_ASSERT_MSG(numCluster <= channelParams->m_D.size(),
                      "PRX::CBG: m_D.size()=" << channelParams->m_D.size()
                                              << " < numCluster=" << numCluster);
        NS_ASSERT_MSG(numCluster <=
                          channelParams->m_angle[MatrixBasedChannelModel::ZOA_INDEX].size(),
                      "PRX::CBG: m_angle[ZOA].size()="
                          << channelParams->m_angle[MatrixBasedChannelModel::ZOA_INDEX].size()
                          << " < numCluster=" << numCluster);
        NS_ASSERT_MSG(numCluster <=
                          channelParams->m_angle[MatrixBasedChannelModel::ZOD_INDEX].size(),
                      "PRX::CBG: m_angle[ZOD].size()="
                          << channelParams->m_angle[MatrixBasedChannelModel::ZOD_INDEX].size()
                          << " < numCluster=" << numCluster);
        NS_ASSERT_MSG(numCluster <=
                          channelParams->m_angle[MatrixBasedChannelModel::AOA_INDEX].size(),
                      "PRX::CBG: m_angle[AOA].size()="
                          << channelParams->m_angle[MatrixBasedChannelModel::AOA_INDEX].size()
                          << " < numCluster=" << numCluster);
        NS_ASSERT_MSG(numCluster <=
                          channelParams->m_angle[MatrixBasedChannelModel::AOD_INDEX].size(),
                      "PRX::CBG: m_angle[AOD].size()="
                          << channelParams->m_angle[MatrixBasedChannelModel::AOD_INDEX].size()
                          << " < numCluster=" << numCluster);

        // check if channelParams structure is generated in direction s-to-u or u-to-s
        const bool isSameDir = channelParams->m_nodeIds == channelMatrix->m_nodeIds;

        // if channel params is generated in the same direction in which we
        // generate the channel matrix, angles and zenith of departure and arrival are ok,
        // just set them to corresponding variable that will be used for the generation
        // of channel matrix, otherwise we need to flip angles and zeniths of departure and arrival
        using DPV = std::vector<std::pair<double, double>>;
        const auto& cachedAngleSincos = channelParams->m_cachedAngleSincos;
        NS_ASSERT_MSG(cachedAngleSincos.size() > MatrixBasedChannelModel::ZOD_INDEX,
                      "Cached angle sin/cos not initialized");
        const DPV& zoa = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::ZOA_INDEX
                                                     : MatrixBasedChannelModel::ZOD_INDEX];
        const DPV& zod = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::ZOD_INDEX
                                                     : MatrixBasedChannelModel::ZOA_INDEX];
        const DPV& aoa = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::AOA_INDEX
                                                     : MatrixBasedChannelModel::AOD_INDEX];
        const DPV& aod = cachedAngleSincos[isSameDir ? MatrixBasedChannelModel::AOD_INDEX
                                                     : MatrixBasedChannelModel::AOA_INDEX];
        NS_ASSERT_MSG(numCluster <= zoa.size(),
                      "PRX::CBG: m_cachedAngleSincos[ZOA].size()="
                          << zoa.size() << " < numCluster=" << numCluster
                          << " (isSameDir=" << isSameDir << ")");
        NS_ASSERT_MSG(numCluster <= zod.size(),
                      "PRX::CBG: m_cachedAngleSincos[ZOD].size()="
                          << zod.size() << " < numCluster=" << numCluster
                          << " (isSameDir=" << isSameDir << ")");
        NS_ASSERT_MSG(numCluster <= aoa.size(),
                      "PRX::CBG: m_cachedAngleSincos[AOA].size()="
                          << aoa.size() << " < numCluster=" << numCluster
                          << " (isSameDir=" << isSameDir << ")");
        NS_ASSERT_MSG(numCluster <= aod.size(),
                      "PRX::CBG: m_cachedAngleSincos[AOD].size()="
                          << aod.size() << " < numCluster=" << numCluster
                          << " (isSameDir=" << isSameDir << ")");

        static thread_local std::vector<double> dopplerPhase;
        {
            SLS_PHASE_SCOPE("PRX::CBG::DopplerLoop");
            dopplerPhase.resize(numCluster);
            for (size_t cIndex = 0; cIndex < numCluster; cIndex++)
            {
                // Compute alpha and D as described in 3GPP TR 37.885 v15.3.0, Sec. 6.2.3
                // These terms account for an additional Doppler contribution due to the
                // presence of moving objects in the surrounding environment, such as in
                // vehicular scenarios.
                // This contribution is applied only to the delayed (reflected) paths and
                // must be properly configured by setting the value of
                // m_vScatt, which is defined as "maximum speed of the vehicle in the
                // layout".
                // By default, m_vScatt is set to 0, so there is no additional Doppler
                // contribution.

                const double alpha = channelParams->m_alpha[cIndex];
                const double D = channelParams->m_D[cIndex];

                // cluster angle angle[direction][n], where direction = 0(aoa), 1(zoa).
                const double tempDoppler =
                    factor * (zoa[cIndex].first * aoa[cIndex].second * uSpeed.x +
                              zoa[cIndex].first * aoa[cIndex].first * uSpeed.y +
                              zoa[cIndex].second * uSpeed.z +
                              (zod[cIndex].first * aod[cIndex].second * sSpeed.x +
                               zod[cIndex].first * aod[cIndex].first * sSpeed.y +
                               zod[cIndex].second * sSpeed.z) +
                              2 * alpha * D);
                // std::polar folds cos+sin into one sincos on modern libstdc++.
                doppler[cIndex] = std::polar(1.0, tempDoppler);
                dopplerPhase[cIndex] = tempDoppler; // raw phase (= rate * now), for
                                                    // the Doppler-binned cache fill
            }
        } // PRX::CBG::DopplerLoop

        NS_ASSERT(numCluster <= doppler.GetSize());

        // GPU-LT-on-miss fast path (before GetLongTerm, so a successful defer
        // skips CalcLongTerm, the reverse transpose AND the longTermT flatten):
        // directory hit -> defer with just the element count; directory miss ->
        // stage GPU LT generation against the resident element channel and
        // defer against the freshly allocated slot. Any decline falls through
        // to the unchanged full path below.
        Ptr<MatrixBasedChannelModel::Complex3DVector> fastPending;
        {
            static const bool s_fpHookEnv2 = []() {
                const char* e = std::getenv("MEZ_PSD_KERNEL");
                return e && e[0] == '1';
            }();
            static const bool s_fpAudit2 = []() {
                const char* e = std::getenv("MEZ_PSD_AUDIT");
                return e && e[0] != '\0';
            }();
            static const bool s_fpDiagH = []() {
                const char* e = std::getenv("MEZ_DIAG_H");
                return e && e[0] != '\0';
            }();
            if (s_fpHookEnv2 && !s_fpAudit2 && !s_fpDiagH && m_channelModel && numRxPorts != 0 &&
                ThreeGppSpectrumPropagationLossModel::InChannelDeliveryContext())
            {
                const uint64_t fpPairKey =
                    MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                    channelMatrix->m_antennaPair.second);
                // A request that carries no precoding matrix may be served the
                // port-collapsed form, which keeps the received power but not
                // the per-transmit-port channel. That form must never be handed
                // to a request that does carry one, so the two occupy different
                // cache slots.
                const uint64_t fpBeamsKey = ((sWBeamHash * 1099511628211ull) ^ uWBeamHash) ^
                                            (isReverse ? 0x9E3779B97F4A7C15ull : 0ull) ^
                                            (scalarPsdOk ? 0xD6E8FEB86659FD93ull : 0ull);
                const size_t fpClus = std::min(numCluster, channelParams->m_delay.size());
                const uint32_t fpRxtx = uint32_t(numRxPorts) * numTxPorts;
                static thread_local std::vector<double> fpVit;
                static thread_local std::vector<std::complex<double>> fpDop;
                const uint32_t fpNumRb = rxParams->psd->GetValuesN();
                fpVit.assign(fpNumRb, 0.0);
                {
                    auto vit = rxParams->psd->ValuesBegin();
                    for (uint32_t rb = 0; rb < fpNumRb; ++rb, ++vit)
                    {
                        if (*vit > 0.0)
                        {
                            fpVit[rb] = std::sqrt(*vit);
                        }
                    }
                }
                fpDop.resize(fpClus);
                for (size_t c = 0; c < fpClus; ++c)
                {
                    fpDop[c] = doppler[c];
                }
                static uint64_t s_fpTries = 0;
                static uint64_t s_fpHits = 0;
                ++s_fpTries;
                if (((s_fpTries) % 200000) == 1)
                {
                    std::fprintf(stderr,
                                 "[LTGEN] fp tries=%llu probeHits=%llu\n",
                                 (unsigned long long)s_fpTries,
                                 (unsigned long long)s_fpHits);
                }
                const auto* poTgpp =
                    dynamic_cast<const ThreeGppChannelModel::ThreeGppChannelParams*>(
                        PeekPointer(channelParams));
                // Only a request that carries no precoding matrix may be
                // deferred in the port-collapsed form: it keeps the received
                // power but not the per-transmit-port channel, and a receiver
                // holding a precoder multiplies the channel by it.
#ifdef NS3_3GPP_GPU
                // The collapsed slot is built from the host matrix, which a link
                // served by the ray kernel does not keep; that kernel serves the
                // full port shape instead.
                const auto mezRay = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(m_channelModel);
                const bool rayServed = mezRay && mezRay->LtRayEnabled();
#else
                const bool rayServed = false;
#endif
                const bool poClass = scalarPsdOk && !rayServed &&
                                     fpClus * size_t(numRxPorts) * numTxPorts > 1536 && poTgpp &&
                                     poTgpp->m_txSpeed.GetLength() < 1e-9 &&
                                     poTgpp->m_rxSpeed.GetLength() < 1e-9;
                if (poClass)
                {
                    // Oversized static class (gNB-gNB): probe the SALTED psd-only
                    // directory. A hit defers against the cached tx-collapsed u2
                    // (Doppler-folded; time-invariant BECAUSE both endpoints are
                    // static -- the guard above) with nTx=1 and ones-Doppler,
                    // skipping GetLongTerm/CalcLongTerm for the class entirely.
                    // Bit 63 is the class-B marker; GetKey puts bit 31 of the
                    // smaller antenna id there. Antenna ids are small object
                    // counters, so this is 0 in practice -- assert it so an id
                    // >= 2^31 fails loudly instead of routing a real link into
                    // the psd-only slot region with a salted key.
                    NS_ASSERT_MSG((fpPairKey & (1ull << 63)) == 0,
                                  "antenna id overflow collides with psd-only class-B marker");
                    const uint64_t poPair = fpPairKey | (1ull << 63);
                    const uint64_t poBeams = fpBeamsKey ^ 0x5D0F00D5A17ED000ull;
                    if (m_channelModel->DeferLtProbe(poPair,
                                                     poBeams,
                                                     channelMatrix->m_generatedTime))
                    {
                        static const std::vector<std::complex<double>> kEmptyLt3;
                        static thread_local std::vector<std::complex<double>> poOnesFp;
                        poOnesFp.assign(fpClus, std::complex<double>(1.0, 0.0));
                        fastPending = m_channelModel->TryDeferSpectrumChannelMatrix(
                            kEmptyLt3,
                            channelParams->m_delay,
                            poOnesFp,
                            fpVit,
                            fpNumRb,
                            numRxPorts,
                            1,
                            rxParams->psd,
                            poPair,
                            poBeams,
                            channelMatrix->m_generatedTime,
                            uint32_t(fpClus) * numRxPorts);
                    }
                    // miss: fall through to the full path, which stages the class
                }
                if (!fastPending &&
                    m_channelModel->DeferLtProbe(fpPairKey,
                                                 fpBeamsKey,
                                                 channelMatrix->m_generatedTime) &&
                    (++s_fpHits, true))
                {
                    static const std::vector<std::complex<double>> kEmptyLt2;
                    fastPending = m_channelModel->TryDeferSpectrumChannelMatrix(
                        kEmptyLt2,
                        channelParams->m_delay,
                        fpDop,
                        fpVit,
                        fpNumRb,
                        numRxPorts,
                        numTxPorts,
                        rxParams->psd,
                        fpPairKey,
                        fpBeamsKey,
                        channelMatrix->m_generatedTime,
                        uint32_t(fpClus) * fpRxtx);
                }
#ifdef NS3_3GPP_GPU
                else if (auto mez = fastPending ? nullptr
                                                : DynamicCast<ThreeGppChannelModelWgpuMezzanine>(
                                                      m_channelModel))
                {
                    fastPending =
                        mez->TryDeferSpectrumChannelMatrixLtRay(channelMatrix,
                                                                sAntCanonical,
                                                                uAntCanonical,
                                                                isReverse,
                                                                sWBeam,
                                                                uWBeam,
                                                                channelParams->m_delay,
                                                                fpDop,
                                                                fpVit,
                                                                fpNumRb,
                                                                numRxPorts,
                                                                numTxPorts,
                                                                rxParams->psd,
                                                                fpPairKey,
                                                                fpBeamsKey,
                                                                channelMatrix->m_generatedTime);
                    if (!fastPending)
                    {
                        fastPending =
                            mez->TryDeferSpectrumChannelMatrixLtGen(channelMatrix,
                                                                    sAntCanonical,
                                                                    uAntCanonical,
                                                                    isReverse,
                                                                    sWBeam,
                                                                    uWBeam,
                                                                    channelParams->m_delay,
                                                                    fpDop,
                                                                    fpVit,
                                                                    fpNumRb,
                                                                    numRxPorts,
                                                                    numTxPorts,
                                                                    rxParams->psd,
                                                                    fpPairKey,
                                                                    fpBeamsKey,
                                                                    channelMatrix->m_generatedTime);
                    }
                }
#endif // NS3_3GPP_GPU
            }
        }
        if (fastPending)
        {
            rxParams->spectrumChannelMatrix = fastPending;
        }
        else
        {
#ifdef NS3_3GPP_GPU
            if (auto mezHost = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(m_channelModel))
            {
                if (!mezHost->HostMatrixMaterialised(channelMatrix))
                {
                    mezHost->MaterializeHostMatrices(
                        {MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                         channelMatrix->m_antennaPair.second)});
                }
                NS_ABORT_MSG_IF(
                    !mezHost->HostMatrixMaterialised(channelMatrix),
                    "host evaluation of a link whose element matrix lives only on "
                    "the device (t="
                        << Simulator::Now().GetSeconds() << " s, ports " << unsigned(numRxPorts)
                        << "x" << unsigned(numTxPorts) << ", "
                        << mezHost->RayDeclineReason(channelMatrix, sAntCanonical, uAntCanonical)
                        << ")");
            }
#endif
            // Lazy: only compute longTerm on the paths that consume it.
            const auto longTerm = GetLongTerm(channelMatrix,
                                              aPhasedArrayModel,
                                              bPhasedArrayModel,
                                              aBeamformingVector,
                                              bBeamformingVector);
            // set the channel matrix
            rxParams->spectrumChannelMatrix = GenSpectrumChannelMatrix(rxParams->psd,
                                                                       longTerm,
                                                                       channelMatrix,
                                                                       channelParams,
                                                                       doppler,
                                                                       numTxPorts,
                                                                       numRxPorts,
                                                                       isReverse,
                                                                       GetFrequency(),
                                                                       m_channelModel,
                                                                       sWBeamHash,
                                                                       uWBeamHash,
                                                                       scalarPsdOk,
                                                                       &dopplerPhase);
        } // !fastPending
    } // !gpuHit

    NS_ASSERT_MSG(rxParams->psd->GetValuesN() == rxParams->spectrumChannelMatrix->GetNumPages(),
                  "RX PSD and the spectrum channel matrix should have the same number of RBs ");

    NS_ASSERT_MSG(!params->precodingMatrix || (params->precodingMatrix &&
                                               params->precodingMatrix->GetNumPages() ==
                                                   rxParams->spectrumChannelMatrix->GetNumPages()),
                  "Unexpected mismatch in the number of RBs and channel matrix and precoding "
                  "matrix. MultiModelSpectrumChannel conversion is not yet supported.");

    // Calculate RX PSD from the spectrum channel matrix H and the
    // precoding matrix P as: PSD[rb] = sum_rx |sum_tx (P[tx,0,rb] *
    //                                                    H[rx,tx,rb])|^2
    // Fast path: when no explicit precoding is provided we use the
    // default isotropic 1/sqrt(N) column. That collapses the H*P
    // matmul into a per-(rx,rb) sum, and the trace-of-(HP)^H*(HP)
    // reduces to sum_{rx,rb} |that sum|^2 / N. Skipping the
    // intermediate `hP` allocation + matmul + |z|^2 pass saves
    // ~25KB of allocation and the per-rb x per-(rx,tx) double walk
    // through the H matrix.
    auto specMat = rxParams->spectrumChannelMatrix;
    // Deferred matrix: the PSD was already produced by the tx-collapsed fast
    // path inside GenSpectrumChannelMatrix; running the reduction here would
    // overwrite it from the still-zero H (and poison the memo).
    if (m_channelModel && m_channelModel->IsDeferredSpecPending(PeekPointer(specMat)))
    {
        if (static const bool s_cbgTrace = std::getenv("MEZ_CBG_TRACE") != nullptr; s_cbgTrace)
        {
            std::fprintf(stderr,
                         "[CBG] path=gpuhit inDelivery=%d rev=%d dims=%zux%zux%zu tx=%u rx=%u "
                         "sWsz=%zu uWsz=%zu sHashEq=%d uHashEq=%d psd=%.6e\n",
                         int(InChannelDeliveryContext()),
                         int(isReverse),
                         size_t(channelMatrix->m_channel.GetNumRows()),
                         size_t(channelMatrix->m_channel.GetNumCols()),
                         size_t(channelMatrix->m_channel.GetNumPages()),
                         unsigned(numTxPorts),
                         unsigned(numRxPorts),
                         size_t(sWBeam.GetSize()),
                         size_t(uWBeam.GetSize()),
                         int(sWBeamHash == sAntCanonical->GetBeamformingVectorHash()),
                         int(uWBeamHash == uAntCanonical->GetBeamformingVectorHash()),
                         Sum(*rxParams->psd));
        }
        return rxParams;
    }
    const size_t hRxPorts = specMat->GetNumRows();
    const size_t hTxPorts = specMat->GetNumCols();
    const uint32_t psdN = rxParams->psd->GetValuesN();
    SLS_PHASE_SCOPE("PRX::CBG::PsdReduction");
    if (!rxParams->precodingMatrix)
    {
        // Memoized reduction. Repeat evaluations of a link return the SAME
        // channel-matrix Ptr from the GPU identity cache (the mezzanine's
        // HitOutCache), so the reduction result is identical too. Re-running
        // the full numRx x numTx x numRb scan touches up to ~0.5 MB of
        // since-evicted (cold) matrix memory per eval; recognizing the
        // repeat costs three cache-line reads (pointer + 3-point content
        // fingerprint) and a numRb-double copy. The fingerprint guards
        // against the ring-buffered matrix storage being rebuilt in place
        // at the same address with different content.
        struct PsdRedMemo
        {
            double f0;               // fingerprint: first page, first value
            double fm;               // fingerprint: middle page, second value
            double fl;               // fingerprint: last page, first value
            uint32_t n;              // numRb of the memoized result
            std::vector<double> psd; // the memoized reduction output
        };

        // Only the GPU identity cache hands back the same matrix object for a
        // repeated evaluation; the CPU path allocates a fresh one per call, so
        // there the memo can never legitimately hit and the pointer key only
        // aliases a since-freed matrix that the allocator handed back at the
        // same address. The three-point fingerprint does not separate those:
        // a matrix whose sampled cells are zero -- which is every link on a
        // subband the transmitter is silent on -- matches any other such
        // matrix. Consulting it off the GPU path replayed one link's PSD onto
        // another.
        static thread_local std::unordered_map<const void*, PsdRedMemo> redMemo;
        const auto* fpP0 = reinterpret_cast<const double*>(specMat->GetPagePtr(0));
        const auto* fpPm = reinterpret_cast<const double*>(specMat->GetPagePtr(psdN / 2));
        const auto* fpPl = reinterpret_cast<const double*>(specMat->GetPagePtr(psdN - 1));
        const void* key = PeekPointer(specMat);
        auto mit = gpuHit ? redMemo.find(key) : redMemo.end();
        if (mit != redMemo.end() && mit->second.n == psdN && mit->second.f0 == fpP0[0] &&
            mit->second.fm == fpPm[1] && mit->second.fl == fpPl[0])
        {
            // Same matrix object with unchanged content: replay the result.
            std::copy(mit->second.psd.begin(), mit->second.psd.end(), &(*rxParams->psd)[0]);
            if (static const bool s_cbgTrace = std::getenv("MEZ_CBG_TRACE") != nullptr; s_cbgTrace)
            {
                std::fprintf(stderr,
                             "[CBG] path=memo inDelivery=%d rev=%d dims=%zux%zux%zu tx=%u rx=%u "
                             "sWsz=%zu uWsz=%zu sHashEq=%d uHashEq=%d psd=%.6e\n",
                             int(InChannelDeliveryContext()),
                             int(isReverse),
                             size_t(channelMatrix->m_channel.GetNumRows()),
                             size_t(channelMatrix->m_channel.GetNumCols()),
                             size_t(channelMatrix->m_channel.GetNumPages()),
                             unsigned(numTxPorts),
                             unsigned(numRxPorts),
                             size_t(sWBeam.GetSize()),
                             size_t(uWBeam.GetSize()),
                             int(sWBeamHash == sAntCanonical->GetBeamformingVectorHash()),
                             int(uWBeamHash == uAntCanonical->GetBeamformingVectorHash()),
                             Sum(*rxParams->psd));
            }
            return rxParams;
        }

        // Without a precoding matrix, the transmit power is split evenly across
        // the transmit ports without a common phase, so that the PSD is the mean
        // over the transmit ports of the power each port delivers:
        //   PSD[rb] = (1/numTx) * sum_rx sum_tx |H[rx, tx, rb]|^2
        // A co-phased sum of the ports would instead form a fixed beam, whose
        // nulls depend on the port layout of the array.
        const size_t pageSize = hRxPorts * hTxPorts;
        const double invN = 1.0 / static_cast<double>(hTxPorts);
        for (uint32_t rb = 0; rb < psdN; ++rb)
        {
            const std::complex<double>* page = specMat->GetPagePtr(rb);
            double acc = 0.0;
            for (size_t i = 0; i < pageSize; ++i)
            {
                acc += std::norm(page[i]);
            }
            (*rxParams->psd)[rb] = acc * invN;
        }
        // Store the fresh result for replay. Stale keys (freed matrices)
        // are either overwritten when the allocator reuses the address or
        // swept by the size cap below; both are safe because lookups always
        // re-verify the content fingerprint.
        // Cap sized for large multi-cell scenarios. The per-update working set
        // is the number of distinct active (link,beam) spectrum matrices, each
        // reduced on every slot within an UpdatePeriod. At ring-3 (~1e5 links)
        // an 8192 cap clear()ed the whole memo on nearly every slot, defeating
        // the memo and recomputing the full numRx x numTx x numRb reduction
        // ~68M times. A generous cap keeps the working set resident; clear()
        // (now rare) only resets and never alters a replayed result, and every
        // lookup re-verifies the 3-point content fingerprint, so determinism
        // and correctness are unchanged. Memory scales with the working set, so
        // small simulations still hold only a handful of entries.
        if (gpuHit)
        {
            if (redMemo.size() > (1u << 18))
            {
                redMemo.clear();
            }
            PsdRedMemo& slot = redMemo[key];
            slot.f0 = fpP0[0];
            slot.fm = fpPm[1];
            slot.fl = fpPl[0];
            slot.n = psdN;
            slot.psd.assign(&(*rxParams->psd)[0], &(*rxParams->psd)[0] + psdN);
        }
        // The spectrumChannelMatrix on rxParams stays as the per-cluster
        // matrix the doppler+delay pipeline produced; callers that ask
        // for hP directly will trip on `rxParams->precodingMatrix
        // == nullptr` and reconstruct.
    }
    else
    {
        // General path: explicit precoding matrix provided.
        Ptr<const ComplexMatrixArray> p = rxParams->precodingMatrix;
        MatrixBasedChannelModel::Complex3DVector hP = *specMat * *p;
        for (uint32_t rb = 0; rb < psdN; ++rb)
        {
            double acc = 0.0;
            for (size_t rx = 0; rx < hP.GetNumRows(); ++rx)
            {
                for (size_t tx = 0; tx < hP.GetNumCols(); ++tx)
                {
                    // std::norm(z) == |z|^2 (real-only result, avoids
                    // the conj*z complex multiply).
                    acc += std::norm(hP(rx, tx, rb));
                }
            }
            (*rxParams->psd)[rb] = acc;
        }
    }
    if (static const bool s_cbgTrace = std::getenv("MEZ_CBG_TRACE") != nullptr; s_cbgTrace)
    {
        std::fprintf(stderr,
                     "[CBG] path=cpu inDelivery=%d rev=%d dims=%zux%zux%zu tx=%u rx=%u sWsz=%zu "
                     "uWsz=%zu sHashEq=%d uHashEq=%d psd=%.6e\n",
                     int(InChannelDeliveryContext()),
                     int(isReverse),
                     size_t(channelMatrix->m_channel.GetNumRows()),
                     size_t(channelMatrix->m_channel.GetNumCols()),
                     size_t(channelMatrix->m_channel.GetNumPages()),
                     unsigned(numTxPorts),
                     unsigned(numRxPorts),
                     size_t(sWBeam.GetSize()),
                     size_t(uWBeam.GetSize()),
                     int(sWBeamHash == sAntCanonical->GetBeamformingVectorHash()),
                     int(uWBeamHash == uAntCanonical->GetBeamformingVectorHash()),
                     Sum(*rxParams->psd));
    }
    return rxParams;
}

Ptr<MatrixBasedChannelModel::Complex3DVector>
ThreeGppSpectrumPropagationLossModel::GenSpectrumChannelMatrix(
    Ptr<SpectrumValue> inPsd,
    Ptr<const MatrixBasedChannelModel::Complex3DVector> longTerm,
    Ptr<const MatrixBasedChannelModel::ChannelMatrix> channelMatrix,
    Ptr<const MatrixBasedChannelModel::ChannelParams> channelParams,
    PhasedArrayModel::ComplexVector doppler,
    uint8_t numTxPorts,
    uint8_t numRxPorts,
    const bool isReverse,
    double carrierFrequency,
    Ptr<MatrixBasedChannelModel> channelModel,
    uint64_t sWBeamHash,
    uint64_t uWBeamHash,
    bool scalarPsdOk,
    const std::vector<double>* dopplerPhase)
{
    SLS_PHASE_SCOPE("PRX::GenSpectrumChannelMatrix");
    const size_t numCluster = channelMatrix->m_channel.GetNumPages();
    const auto numRb = inPsd->GetValuesN();

    // Opt D+E: sqrtVit (273 sqrt, ~2 us) then GPU spec-cache quick-check
    // BEFORE any other expensive work. The two costliest operations that
    // follow -- m_cachedDelaySincos recompute (273 * numCluster trig ops,
    // ~196 us on numCluster change) and reversedLongTerm transpose
    // (393 KB alloc+copy when isReverse=true) -- are entirely skipped on
    // GPU cache hits, which is the steady-state path.
    std::vector<double> sqrtVit(numRb, 0.0);
    {
        auto vit = inPsd->ValuesBegin();
        for (size_t rb = 0; rb < numRb; ++rb, ++vit)
        {
            const double v = *vit;
            if (v > 0.0)
            {
                sqrtVit[rb] = std::sqrt(v);
            }
        }
    }
    // specAB audit budget (MEZ_DIAG_H=1): while > 0, GPU hits do NOT return
    // early; the CPU contraction below also runs on the SAME inputs (same
    // longTerm, same doppler argument, same PSD) and the two spectrum
    // matrices are compared end-to-end. This is the stage between the
    // (element-exact) channel matrix / longTerm and the PSD reduction, so a
    // constant power ratio here pins a scale bug to the spec assembly.
    static int specAuditBudget = []() {
        const char* e = std::getenv("MEZ_DIAG_H");
        return (e && e[0] == '1') ? 24 : 0;
    }();
    if (channelModel)
    {
        static const std::vector<std::complex<double>> kEmptyDelayT{};
        if (auto quickHit = channelModel->TryGenSpectrumChannelMatrix(channelMatrix,
                                                                      channelParams,
                                                                      longTerm,
                                                                      inPsd,
                                                                      kEmptyDelayT,
                                                                      sqrtVit,
                                                                      numRb,
                                                                      numRxPorts,
                                                                      numTxPorts,
                                                                      isReverse,
                                                                      sWBeamHash,
                                                                      uWBeamHash,
                                                                      scalarPsdOk))
        {
            if (specAuditBudget <= 0)
            {
                return quickHit;
            }
        }
    }

    // Cache miss (or no channel model) -- pay the full cost below.
    NS_ASSERT_MSG(numCluster <= channelParams->m_delay.size(),
                  "Channel params delays size is smaller than number of clusters");

    // Avoid the full-copy of `*longTerm` on the (common) non-reverse
    // path. `directionalLongTerm` is read-only below; in the reverse
    // case we still need the materialised Transpose, but otherwise
    // we keep a pointer-aliased view of the cached matrix.
    // Lazy-LT fast path: when the resident LT directory already holds this
    // (pair, beams, generation) and the kernel PSD is active, the defer
    // needs NEITHER the reverse transpose NOR the flattened long-term
    // matrix -- both were pure front-matter (~20% self time at the ctrl
    // fan-out scale). A probe race declines inside TryDefer and falls
    // through to the full path below.
    {
        static const bool s_fpHookEnv = []() {
            const char* e = std::getenv("MEZ_PSD_KERNEL");
            return e && e[0] == '1';
        }();
        static const bool s_fpAudit = []() {
            const char* e = std::getenv("MEZ_PSD_AUDIT");
            return e && e[0] != '\0';
        }();
        if (s_fpHookEnv && !s_fpAudit && InChannelDeliveryContext() && channelModel &&
            specAuditBudget <= 0 && numRxPorts != 0)
        {
            const uint64_t fpPairKey =
                MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                channelMatrix->m_antennaPair.second);
            const uint64_t fpBeamsKey = ((sWBeamHash * 1099511628211ull) ^ uWBeamHash) ^
                                        (isReverse ? 0x9E3779B97F4A7C15ull : 0ull) ^
                                        (scalarPsdOk ? 0xD6E8FEB86659FD93ull : 0ull);
            if (channelModel->DeferLtProbe(fpPairKey, fpBeamsKey, channelMatrix->m_generatedTime))
            {
                static const std::vector<std::complex<double>> kEmptyLt;
                static thread_local std::vector<std::complex<double>> fpDop;
                fpDop.resize(numCluster);
                for (size_t c = 0; c < numCluster; ++c)
                {
                    fpDop[c] = doppler[c];
                }
                const uint32_t fpLtLen = uint32_t(numCluster) * numRxPorts * numTxPorts;
                if (auto pending =
                        channelModel->TryDeferSpectrumChannelMatrix(kEmptyLt,
                                                                    channelParams->m_delay,
                                                                    fpDop,
                                                                    sqrtVit,
                                                                    numRb,
                                                                    numRxPorts,
                                                                    numTxPorts,
                                                                    inPsd,
                                                                    fpPairKey,
                                                                    fpBeamsKey,
                                                                    channelMatrix->m_generatedTime,
                                                                    fpLtLen))
                {
                    return pending;
                }
            }
        }
    }

    MatrixBasedChannelModel::Complex3DVector reversedLongTerm;
    if (isReverse)
    {
        reversedLongTerm = longTerm->Transpose();
    }
    const MatrixBasedChannelModel::Complex3DVector& directionalLongTerm =
        isReverse ? reversedLongTerm : *longTerm;

    // Delay-phasor cache, filled LAZILY: deferred evals never touch it (the
    // kernel builds phases in-flight), so paying the content check plus a
    // numRb x numCluster sincos fill per realization on every eval was pure
    // front-matter waste (~7% of the data-phase wall as __sincos_fma).
    // Callers that actually read m_cachedDelaySincos invoke this first and
    // re-bind their reference AFTER it (the fill reassigns the matrix).
    auto ensureDelaySincos = [&]() {
        double delaySum = 0.0;
        for (std::size_t cIndex = 0; cIndex < numCluster; cIndex++)
        {
            delaySum += channelParams->m_delay[cIndex];
        }
        if (const double rbWidth = inPsd->ConstBandsBegin()->fh - inPsd->ConstBandsBegin()->fl;
            channelParams->m_cachedDelaySincos.GetNumRows() != numRb ||
            channelParams->m_cachedDelaySincos.GetNumCols() != numCluster ||
            channelParams->m_cachedRbWidth != rbWidth ||
            channelParams->m_cachedDelaySum != delaySum)
        {
            channelParams->m_cachedRbWidth = rbWidth;
            channelParams->m_cachedDelaySum = delaySum;
            channelParams->m_cachedDelaySincos = ComplexMatrixArray(numRb, numCluster);
            auto sbit = inPsd->ConstBandsBegin(); // band iterator
            for (unsigned i = 0; i < numRb; i++)
            {
                // offset of the sub-band center from the carrier
                const double fsb = sbit->fc - carrierFrequency;
                for (std::size_t cIndex = 0; cIndex < numCluster; cIndex++)
                {
                    const double delay = -2 * M_PI * fsb * channelParams->m_delay[cIndex];
                    channelParams->m_cachedDelaySincos(i, cIndex) =
                        std::complex(cos(delay), sin(delay));
                }
                ++sbit;
            }
        }
    };

    // Optimization: pack inputs into c-contiguous flat arrays so the
    // hottest dimension of the tensor contraction is unit-stride. The
    // original layout walked the cluster index through Complex3DVector
    // (rx-fast, tx-mid, page-slow) and Complex2DArray (rb-fast,
    // cluster-slow). On a realistic 32x32x17x273 contraction the
    // cluster-stride was 16 KB on longTerm and 4.4 KB on delaySincos
    // -- each c step trashed L1.
    //
    //   longTermT[c, rxtx] = longTerm[rx, tx, c]   (c-fast, rxtx-slow)
    //   delayT[c, rb]      = delaySincos[rb, c] * doppler[c]  (c-fast, rb-slow)
    //
    // After the pack, the kernel becomes a rank-17 outer-product
    // accumulation: for each cluster c, scale longTermT[c, :] by
    // delayT[c, rb] and add to chanSpct[:, :, rb]. The inner step is a
    // contiguous read of longTermT (rxtx) AND a contiguous
    // write of chanSpct (rxtx) -- best possible cache behaviour, with
    // dpoint-product / FMAs SIMD-friendly.

    // Cache miss (or no channel model): pack longTermT and compute delayT.
    const size_t rxtx = static_cast<size_t>(numRxPorts) * numTxPorts;
    // Reused across evals: per-eval allocation of these was a measured
    // ~14% allocator share (deferred path packs longTermT into the
    // channel model's arena, so no ownership transfer is needed).
    static thread_local std::vector<std::complex<double>> longTermT;
    longTermT.resize(numCluster * rxtx);
    {
        // directionalLongTerm has shape (numRxPorts, numTxPorts, numCluster)
        // and the underlying flat index is rx + numRxPorts*tx + rxtx*c.
        // We want longTermT[c, rxtx] = directionalLongTerm flat index above
        // but in the form longTermT[c * rxtx + (rx + numRxPorts*tx)].
        const auto& src = directionalLongTerm.GetValues();
        for (size_t c = 0; c < numCluster; ++c)
        {
            // Source slice: src[c * rxtx ... c * rxtx + rxtx)
            // Dest slice:   longTermT[c * rxtx ... +rxtx)
            const size_t srcBase = c * rxtx;
            const size_t dstBase = c * rxtx;
            std::memcpy(&longTermT[dstBase], &src[srcBase], rxtx * sizeof(std::complex<double>));
        }
    }
    // Deferred batching (MEZ_DEFER_H=1), M2: hand over the SMALL inputs
    // (cluster delays + eval-time Doppler phasors, ~240 B) and let the kernel
    // build the delay phasors from the shared RB frequencies -- delayT is
    // never materialized on this path. The PSD (synchronous by architecture)
    // uses the tx-collapsed form directly on the CACHED delay sincos:
    //   u2[c, rx] = (sum_tx longTermT[c, rx + nRx*tx]) * doppler[c]
    //   psd[rb]   = (vit[rb] / nTx) * sum_rx |sum_c u2[c, rx] * ds[c, rb]|^2
    // which is exactly the no-precoding reduction of the sqrtVit-scaled H.
    // (audit mode is excluded via specAuditBudget; specAuditHeld is declared
    // later in the flow and is only ever set when the budget is positive)
    // Deferring is only sound where something completes the matrix, and that is
    // the channel's own delivery path. A caller that reads the values straight
    // away -- a beam sweep, attachment, a test driving the model directly --
    // would otherwise be handed an empty matrix and a psd still holding the
    // power that was transmitted, which is a signal with no channel applied.
    if (channelModel && specAuditBudget <= 0 && numRxPorts != 0 && InChannelDeliveryContext())
    {
        // Channel-hook mode: deliveries are event-split from compute, so the
        // PSD comes from the kernel at flush time -- skip the synchronous
        // reduction entirely (it was ~14% of the exact-config steady state).
        static const bool s_hookPsdEnv = []() {
            const char* e = std::getenv("MEZ_PSD_KERNEL");
            return e && e[0] == '1';
        }();
        // Out-of-context callers (beam sweeps, initial association) consume
        // the PSD synchronously after this call returns; the kernel write-back
        // lands too late for them. Only skip inside the channel's own
        // compute, whose consumers run in later events.
        const bool s_hookPsd = s_hookPsdEnv && InChannelDeliveryContext();
        static thread_local std::vector<std::complex<double>> u2;
        static thread_local std::vector<std::complex<double>> dopVec;
        dopVec.resize(numCluster);
        for (size_t c = 0; c < numCluster; ++c)
        {
            dopVec[c] = doppler[c];
        }
        static thread_local std::vector<double> psdOut;
        static thread_local std::vector<std::complex<double>> hAcc;
        psdOut.assign(numRb, 0.0);
        static const bool s_psdAudit2 = []() {
            const char* e = std::getenv("MEZ_PSD_AUDIT");
            return e && e[0] == '2';
        }();
        if (!s_hookPsd || s_psdAudit2)
        {
            // u2 feeds only this CPU reduction; hooked evals skip both.
            ensureDelaySincos();
            const auto& srcDel = channelParams->m_cachedDelaySincos.GetValues();
            u2.resize(numCluster * numRxPorts);
            for (size_t c = 0; c < numCluster; ++c)
            {
                const std::complex<double>* row = longTermT.data() + c * rxtx;
                for (size_t rx = 0; rx < numRxPorts; ++rx)
                {
                    std::complex<double> acc{0.0, 0.0};
                    for (size_t tx = 0; tx < numTxPorts; ++tx)
                    {
                        acc += row[rx + static_cast<size_t>(numRxPorts) * tx];
                    }
                    u2[c * numRxPorts + rx] = acc * dopVec[c];
                }
            }
            hAcc.assign(size_t(numRb) * numRxPorts, std::complex<double>(0.0, 0.0));
            const double invN = 1.0 / static_cast<double>(numTxPorts);
            // c-outer: srcDel[c * numRb + rb] is unit-stride in rb, and the
            // accumulator tile stays hot; the rb-outer form strode srcDel by
            // numRb per inner step (measured cache-hostile).
            for (size_t c = 0; c < numCluster; ++c)
            {
                const std::complex<double>* dsRow = &srcDel[0] + c * numRb;
                const std::complex<double>* u2Row = u2.data() + c * numRxPorts;
                for (size_t rx = 0; rx < numRxPorts; ++rx)
                {
                    const std::complex<double> u = u2Row[rx];
                    std::complex<double>* accRow = hAcc.data() + size_t(rx) * numRb;
                    for (size_t rb = 0; rb < numRb; ++rb)
                    {
                        accRow[rb] += u * dsRow[rb];
                    }
                }
            }
            for (size_t rb = 0; rb < numRb; ++rb)
            {
                double acc = 0.0;
                for (size_t rx = 0; rx < numRxPorts; ++rx)
                {
                    acc += std::norm(hAcc[size_t(rx) * numRb + rb]);
                }
                psdOut[rb] = acc * invN * sqrtVit[rb] * sqrtVit[rb];
            }
        } // !s_hookPsd
        static const bool s_psdAudit3 = []() {
            const char* e = std::getenv("MEZ_PSD_AUDIT");
            return e && e[0] == '3';
        }();
        if (s_psdAudit3)
        {
            // Compare the cached phasors against a fresh recompute from the
            // CURRENT m_delay and CURRENT inPsd band centres, element-wise.
            double worst = 0.0;
            size_t wc = 0;
            size_t wrb = 0;
            ensureDelaySincos();
            const auto& srcDel = channelParams->m_cachedDelaySincos.GetValues();
            auto sbit = inPsd->ConstBandsBegin();
            for (size_t rb = 0; rb < numRb; ++rb, ++sbit)
            {
                const double fsb = sbit->fc - carrierFrequency;
                for (size_t c = 0; c < numCluster; ++c)
                {
                    const double ph = -2.0 * M_PI * fsb * channelParams->m_delay[c];
                    const std::complex<double> fresh{std::cos(ph), std::sin(ph)};
                    const double err = std::abs(srcDel[c * numRb + rb] - fresh);
                    if (err > worst)
                    {
                        worst = err;
                        wc = c;
                        wrb = rb;
                    }
                }
            }
            static uint64_t s_n3 = 0;
            static uint64_t s_b3 = 0;
            if (worst > 1e-3)
            {
                ++s_b3;
                if (s_b3 <= 12)
                {
                    std::fprintf(stderr,
                                 "[PSD_AUDIT3] STALE worst=%.3g c=%zu rb=%zu nClus=%zu "
                                 "params=%p gen=%.6f now=%.6f f0=%.0f\n",
                                 worst,
                                 wc,
                                 wrb,
                                 numCluster,
                                 (void*)PeekPointer(channelParams),
                                 channelParams->m_generatedTime.GetSeconds(),
                                 Simulator::Now().GetSeconds(),
                                 inPsd->ConstBandsBegin()->fc);
                }
            }
            if (((++s_n3) % 20000) == 1)
            {
                std::fprintf(stderr,
                             "[PSD_AUDIT3] n=%llu stale(>1e-3)=%llu\n",
                             (unsigned long long)s_n3,
                             (unsigned long long)s_b3);
            }
        }
        // PSD-ONLY defer for oversized port products (measured: the gNB-gNB
        // class, 16 clusters x 256 rxtx). Their H matrices are never
        // consumed (a transmitting gNB runs no MIMO SINR on DL-ctrl
        // arrivals), yet the full CPU contraction for them was ~20% of the
        // data-phase wall, and deferring them WITH H regressed wall via
        // wave H-buffer traffic. Route them as an (nRx, 1) request whose
        // "long term" is the tx-collapsed u2 (Doppler folded, scaled by
        // sqrt(1/nTx) so the kernel's no-precoding reduction reproduces the
        // exact CPU psd), ones-Doppler, salted beam key. The kernel then
        // produces ONLY the collapsed psd; the (nRx, 1, numRb) fill target
        // stays zero and unread.
        const auto* poTgpp2 = dynamic_cast<const ThreeGppChannelModel::ThreeGppChannelParams*>(
            PeekPointer(channelParams));
        // Only when the signal carries no precoding matrix: the collapsed form
        // keeps the power but not the per-port channel, and a receiver that
        // holds a precoder multiplies the channel by it, which needs the real
        // transmit-port dimension (a MIMO interferer does exactly that).
        if (scalarPsdOk && s_hookPsd && numCluster * rxtx > 1536 && poTgpp2 &&
            poTgpp2->m_txSpeed.GetLength() < 1e-9 && poTgpp2->m_rxSpeed.GetLength() < 1e-9)
        {
            static thread_local std::vector<std::complex<double>> poU2;
            static thread_local std::vector<std::complex<double>> poOnes;
            poU2.resize(numCluster * numRxPorts);
            poOnes.assign(numCluster, std::complex<double>(1.0, 0.0));
            const double poScale = 1.0 / std::sqrt(double(numTxPorts));
            for (size_t c = 0; c < numCluster; ++c)
            {
                const std::complex<double>* row = longTermT.data() + c * rxtx;
                for (size_t rx = 0; rx < numRxPorts; ++rx)
                {
                    std::complex<double> acc{0.0, 0.0};
                    for (size_t tx = 0; tx < numTxPorts; ++tx)
                    {
                        acc += row[rx + static_cast<size_t>(numRxPorts) * tx];
                    }
                    poU2[c * numRxPorts + rx] = acc * dopVec[c] * poScale;
                }
            }
            const uint64_t poBasePair =
                MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                channelMatrix->m_antennaPair.second);
            NS_ASSERT_MSG((poBasePair & (1ull << 63)) == 0,
                          "antenna id overflow collides with psd-only class-B marker");
            if (auto pending = channelModel->TryDeferSpectrumChannelMatrix(
                    poU2,
                    channelParams->m_delay,
                    poOnes,
                    sqrtVit,
                    numRb,
                    numRxPorts,
                    1,
                    inPsd,
                    poBasePair | (1ull << 63),
                    ((sWBeamHash * 1099511628211ull) ^ uWBeamHash) ^
                        (isReverse ? 0x9E3779B97F4A7C15ull : 0ull) ^ 0x5D0F00D5A17ED000ull,
                    channelMatrix->m_generatedTime))
            {
                return pending;
            }
        }
        if (auto pending = channelModel->TryDeferSpectrumChannelMatrix(
                longTermT,
                channelParams->m_delay,
                dopVec,
                sqrtVit,
                numRb,
                numRxPorts,
                numTxPorts,
                inPsd,
                MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                channelMatrix->m_antennaPair.second),
                ((sWBeamHash * 1099511628211ull) ^ uWBeamHash) ^
                    (isReverse ? 0x9E3779B97F4A7C15ull : 0ull),
                channelMatrix->m_generatedTime))
        {
            if (!s_hookPsd || s_psdAudit2)
            {
                std::copy(psdOut.begin(), psdOut.end(), &(*inPsd)[0]);
            }
            return pending;
        }
        // Declined: fall through to the synchronous contraction below.
    }

    std::vector<std::complex<double>> delayT(numCluster * numRb);
    {
        // Source: cachedDelaySincos has shape (numRb, numCluster), flat
        // index = rb + numRb*c. We want delayT[c * numRb + rb].
        ensureDelaySincos();
        const auto& srcDel = channelParams->m_cachedDelaySincos.GetValues();
        for (size_t c = 0; c < numCluster; ++c)
        {
            const std::complex<double> dopplerC = doppler[c];
            const size_t srcBase = c * numRb;
            const size_t dstBase = c * numRb;
            for (size_t rb = 0; rb < numRb; ++rb)
            {
                delayT[dstBase + rb] = srcDel[srcBase + rb] * dopplerC;
            }
        }
    }

    // Give the channel model a chance to run the per-cluster
    // outer-product on the GPU. The mezzanine WebGPU back-end
    // overrides this and dispatches gen_spec_chan_kernel against
    // the longTerm matrix that's already resident on its GPU buffer.
    // On nullptr we fall through to the CPU contraction below.
    Ptr<MatrixBasedChannelModel::Complex3DVector> specAuditHeld;
    if (channelModel)
    {
        if (auto gpuChanSpct = channelModel->TryGenSpectrumChannelMatrix(channelMatrix,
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
            if (specAuditBudget <= 0)
            {
                return gpuChanSpct;
            }
            // Audit mode: hold the GPU result, let the CPU contraction run
            // on the same inputs, compare at the end of the function.
            specAuditHeld = gpuChanSpct;
        }
    }

    Ptr<MatrixBasedChannelModel::Complex3DVector> chanSpct =
        Create<MatrixBasedChannelModel::Complex3DVector>(numRxPorts,
                                                         numTxPorts,
                                                         static_cast<uint16_t>(numRb));

    // Precompute the delay phasors until numRb, numCluster, the RB width or the
    // delays themselves change. The dimensions alone are not a valid key: a channel
    // model that reuses the ChannelParams object across realizations and rewrites
    // m_delay in place with an unchanged cluster count (e.g. the spatial
    // consistency update) would otherwise keep serving the previous realization's
    // phasors. The sum of the delays is kept as a content key.
    double delaySum = 0.0;
    for (std::size_t cIndex = 0; cIndex < numCluster; cIndex++)
    {
        delaySum += channelParams->m_delay[cIndex];
    }
    if (const double rbWidth = inPsd->ConstBandsBegin()->fh - inPsd->ConstBandsBegin()->fl;
        channelParams->m_cachedDelaySincos.GetNumRows() != numRb ||
        channelParams->m_cachedDelaySincos.GetNumCols() != numCluster ||
        channelParams->m_cachedRbWidth != rbWidth || channelParams->m_cachedDelaySum != delaySum)
    {
        channelParams->m_cachedRbWidth = rbWidth;
        channelParams->m_cachedDelaySum = delaySum;
        channelParams->m_cachedDelaySincos = ComplexMatrixArray(numRb, numCluster);
        auto sbit = inPsd->ConstBandsBegin(); // band iterator
        for (unsigned i = 0; i < numRb; i++)
        {
            // offset of the sub-band center from the carrier
            const double fsb = sbit->fc - carrierFrequency;
            for (std::size_t cIndex = 0; cIndex < numCluster; cIndex++)
            {
                const double delay = -2 * M_PI * fsb * channelParams->m_delay[cIndex];
                channelParams->m_cachedDelaySincos(i, cIndex) =
                    std::complex(cos(delay), sin(delay));
            }
            ++sbit;
        }
    }

    // The remaining work is the contraction
    //
    // Drops std::complex<double> in the hot inner loop because in
    // Debug mode the compiler keeps `operator*` / `operator+=` as
    // separate calls (no inlining at -O0). At 4.75M iterations per
    // call that was billions of stack frames per benchmark run.
    // Treating each complex<double> as a pair of raw doubles lets the
    // hot loop be plain scalar adds + muls that even the Debug
    // compiler keeps inline -- and a release build will autovectorise
    // the same shape over AVX2 FMA registers.
    auto* longTermTd = reinterpret_cast<const double*>(longTermT.data());
    auto* delayTd = reinterpret_cast<const double*>(delayT.data());
    for (size_t c = 0; c < numCluster; ++c)
    {
        const double* aRow = longTermTd + c * rxtx * 2; // [re, im] pairs
        const double* bRow = delayTd + c * numRb * 2;
        for (size_t rb = 0; rb < numRb; ++rb)
        {
            const double bRe = bRow[rb * 2];
            const double bIm = bRow[rb * 2 + 1];
            auto* outRow = reinterpret_cast<double*>(chanSpct->GetPagePtr(rb));
            for (size_t i = 0; i < rxtx; ++i)
            {
                const double aRe = aRow[i * 2];
                const double aIm = aRow[i * 2 + 1];
                // (aRe + j aIm) * (bRe + j bIm) =
                //   (aRe*bRe - aIm*bIm) + j (aRe*bIm + aIm*bRe)
                outRow[i * 2] += aRe * bRe - aIm * bIm;
                outRow[i * 2 + 1] += aRe * bIm + aIm * bRe;
            }
        }
    }
    // Scale each RB slab by sqrt(*vit[rb]). The contraction above writes
    // every RB, so an RB carrying no power has to be zeroed here rather
    // than skipped: leaving the unscaled contraction in place gives a
    // finite coefficient on a subband the transmitter is silent on, which
    // shows up as interference that does not exist.
    for (size_t rb = 0; rb < numRb; ++rb)
    {
        const double s = sqrtVit[rb];
        auto* outRow = reinterpret_cast<double*>(chanSpct->GetPagePtr(rb));
        for (size_t i = 0; i < rxtx * 2; ++i)
        {
            outRow[i] *= s;
        }
    }
    if (specAuditHeld)
    {
        // specAB comparison: GPU spec entry vs the CPU contraction just
        // computed from identical inputs. Total power ratio (dB) exposes
        // any scale divergence; per-element relative Frobenius error
        // exposes phase/structure divergence.
        --specAuditBudget;
        double powG = 0.0;
        double powC = 0.0;
        double diff2 = 0.0;
        const auto& gv = specAuditHeld->GetValues();
        const auto& cv = chanSpct->GetValues();
        const size_t nTot = std::min(gv.size(), cv.size());
        for (size_t i = 0; i < nTot; ++i)
        {
            powG += std::norm(gv[i]);
            powC += std::norm(cv[i]);
            diff2 += std::norm(gv[i] - cv[i]);
        }
        std::fprintf(stderr,
                     "[MEZ_DIAG_H] specAB rxtx=%zux%u powRatioDb=%.2f relFrob=%.4g "
                     "dims g(%zux%zux%zu) c(%zux%zux%zu)\n",
                     size_t(numRxPorts),
                     numTxPorts,
                     (powG > 0 && powC > 0) ? 10.0 * std::log10(powG / powC) : -99.0,
                     (powC > 0) ? std::sqrt(diff2 / powC) : -1.0,
                     size_t(specAuditHeld->GetNumRows()),
                     size_t(specAuditHeld->GetNumCols()),
                     size_t(specAuditHeld->GetNumPages()),
                     size_t(chanSpct->GetNumRows()),
                     size_t(chanSpct->GetNumCols()),
                     size_t(chanSpct->GetNumPages()));
        return specAuditHeld;
    }
    return chanSpct;
}

namespace
{

/**
 * Cheap content fingerprint of a channel matrix: a handful of cells spread over
 * the pages, hashed bitwise. A regenerated realization changes every cell, so
 * sampling is enough to tell one realization from another.
 *
 * @param h the channel matrix
 * @return the fingerprint
 */
uint64_t
ChannelFingerprint(const MatrixBasedChannelModel::Complex3DVector& h)
{
    const auto& v = h.GetValues();
    const size_t n = v.size();
    if (n == 0)
    {
        return 0;
    }
    uint64_t f = 1469598103934665603ull;
    auto mix = [&f](double d) {
        uint64_t bits;
        std::memcpy(&bits, &d, sizeof(bits));
        f ^= bits;
        f *= 1099511628211ull;
    };
    const size_t perPage = h.GetNumRows() * h.GetNumCols();
    const size_t step = std::max<size_t>(1, perPage / 3);
    for (size_t i = 0; i < n; i += step)
    {
        mix(v[i].real());
        mix(v[i].imag());
    }
    mix(v[n - 1].real());
    mix(v[n - 1].imag());
    return f;
}

} // namespace

Ptr<const MatrixBasedChannelModel::Complex3DVector>
ThreeGppSpectrumPropagationLossModel::GetLongTerm(
    Ptr<const MatrixBasedChannelModel::ChannelMatrix> channelMatrix,
    Ptr<const PhasedArrayModel> aPhasedArrayModel,
    Ptr<const PhasedArrayModel> bPhasedArrayModel,
    const PhasedArrayModel::ComplexVector& aBeamformingVector,
    const PhasedArrayModel::ComplexVector& bBeamformingVector) const
{
    SLS_PHASE_SCOPE("PRX::GetLongTerm");
    Ptr<const MatrixBasedChannelModel::Complex3DVector>
        longTerm; // vector containing the long term component for each cluster

    // check if the channel matrix was generated considering a as the s-node and
    // b as the u-node or vice-versa
    const auto isReverse =
        channelMatrix->IsReverse(aPhasedArrayModel->GetId(), bPhasedArrayModel->GetId());
    const auto sAntenna = isReverse ? bPhasedArrayModel : aPhasedArrayModel;
    const auto uAntenna = isReverse ? aPhasedArrayModel : bPhasedArrayModel;

    // The beams are the ones the caller captured: the transmitter's as of the
    // start of the transmission, the receiver's as of now.
    const PhasedArrayModel::ComplexVector& sW = isReverse ? bBeamformingVector : aBeamformingVector;
    const PhasedArrayModel::ComplexVector& uW = isReverse ? aBeamformingVector : bBeamformingVector;

    bool update = false;   // indicates whether the long term has to be updated
    bool notFound = false; // indicates if the long term has not been computed yet

    // Compute the long term key. The pair key alone gives ONE cache slot per
    // link, so a scheduler cycling N beams per link recomputes CalcLongTerm on
    // every beam switch (measured 18.5% of the accurate-config steady state).
    // Folding the antennas' cached beam hashes into the key gives each
    // (pair, beam pair) its own slot: recomputes then happen only once per
    // channel-matrix update per beam pair. The m_sW/m_uW comparison below stays
    // as the collision guard.
    const uint64_t pairKey =
        MatrixBasedChannelModel::GetKey(aPhasedArrayModel->GetId(), bPhasedArrayModel->GetId());
    constexpr uint64_t kPrime = 1099511628211ull;
    uint64_t longTermId = pairKey;
    longTermId = (longTermId ^ aPhasedArrayModel->GetBeamformingVectorHash()) * kPrime;
    longTermId = (longTermId ^ bPhasedArrayModel->GetBeamformingVectorHash()) * kPrime;

    // look for the long term in the map and check if it is valid
    if (m_longTermMap.contains(longTermId))
    {
        NS_LOG_DEBUG("found the long term component in the map");
        longTerm = m_longTermMap[longTermId]->m_longTerm;

        // check if the channel matrix has been updated
        // or the s beam has been changed
        // or the u beam has been changed
        // We compare the captured snapshot to the current m_generatedTime
        // because the mezzanine reuses ChannelMatrix Ptrs across periodic
        // refreshes -- the Ptr identity stays constant but the field
        // advances in place. Reading via cached.m_channel-> would always
        // return the current value (same object) and never detect the
        // refresh.
        update =
            m_longTermMap[longTermId]->m_capturedGeneratedTime != channelMatrix->m_generatedTime ||
            m_longTermMap[longTermId]->m_channelFingerprint !=
                ChannelFingerprint(channelMatrix->m_channel) ||
            m_longTermMap[longTermId]->m_sW != sW || m_longTermMap[longTermId]->m_uW != uW;
    }
    else
    {
        NS_LOG_DEBUG("long term component NOT found");
        notFound = true;
    }

    if (update || notFound)
    {
        NS_LOG_DEBUG("compute the long term");
        // Give the channel model a chance to provide a pre-computed
        // longTerm (e.g. ThreeGppChannelModelWgpuMezzanine running
        // gen_long_term_kernel during UpdateChannel). On a match we
        // skip the CPU CalcLongTerm entirely; on a miss the back-end
        // returns nullptr and we fall through.
        Ptr<const MatrixBasedChannelModel::Complex3DVector> gpuLongTerm;
        if (m_channelModel)
        {
            gpuLongTerm =
                m_channelModel->GetCachedLongTerm(channelMatrix, sAntenna, uAntenna, sW, uW);
        }
        if (gpuLongTerm)
        {
            longTerm = gpuLongTerm;
        }
        else
        {
#ifdef NS3_3GPP_GPU
            // A resident channel keeps its element values on the device; the
            // host contraction reads them back first.
            if (auto mezHost = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(m_channelModel);
                mezHost && !mezHost->HostMatrixMaterialised(channelMatrix))
            {
                mezHost->MaterializeHostMatrices(
                    {MatrixBasedChannelModel::GetKey(channelMatrix->m_antennaPair.first,
                                                     channelMatrix->m_antennaPair.second)});
                NS_ABORT_MSG_IF(!mezHost->HostMatrixMaterialised(channelMatrix),
                                "host long term of a link whose element matrix the device no "
                                "longer holds (t="
                                    << Simulator::Now().GetSeconds() << " s)");
            }
#endif
            // compute the long term component
            longTerm = CalcLongTerm(channelMatrix, sAntenna, uAntenna, sW, uW);
        }
        Ptr<LongTerm> longTermItem = Create<LongTerm>();
        longTermItem->m_longTerm = longTerm;
        longTermItem->m_channel = channelMatrix;
        longTermItem->m_capturedGeneratedTime = channelMatrix->m_generatedTime;
        longTermItem->m_channelFingerprint = ChannelFingerprint(channelMatrix->m_channel);
        longTermItem->m_sW = std::move(sW);
        longTermItem->m_uW = std::move(uW);
        // store the long term to reduce computation load
        // only the small scale fading needs to be updated if the large scale parameters and antenna
        // weights remain unchanged.
        // Beam-keyed entries multiply the population (pairs x beam pairs), so
        // bound the map: a blunt clear on overflow is safe (entries are pure
        // caches) and rare (stale beams stop being looked up within one
        // update period).
        if (m_longTermMap.size() >= 262144)
        {
            m_longTermMap.clear();
        }
        m_longTermMap[longTermId] = longTermItem;
    }

    return longTerm;
}

void
ThreeGppSpectrumPropagationLossModel::ResolveEvalContext(
    Ptr<const MobilityModel> a,
    Ptr<const MobilityModel> b,
    Ptr<const PhasedArrayModel> aPhasedArrayModel,
    Ptr<const PhasedArrayModel> bPhasedArrayModel,
    Ptr<const MatrixBasedChannelModel::ChannelMatrix>& channelMatrix,
    Ptr<const MatrixBasedChannelModel::ChannelParams>& channelParams,
    bool& isReverse) const
{
    // Per-antenna-pair eval-context fast path. GetChannel + GetParams
    // re-derive (node ids via GetObject<Node> aggregation walks, two key
    // computations, three-plus hash-map operations) the SAME
    // (channelMatrix, channelParams, isReverse) triple on every one of the
    // tens of millions of evaluations per run, although the triple only
    // changes when the link refreshes. Cache it keyed by the antenna-id
    // pair, with two freshness guards:
    //  - generatedTime equality: the mezzanine refreshes matrices/params IN
    //    PLACE (stable Ptrs) and stamps a new m_generatedTime, so a refresh
    //    forces exactly one slow re-fetch per pair;
    //  - age bound (UpdatePeriod attribute, read once): the base-class
    //    per-link path REPLACES objects on regeneration, leaving the cached
    //    (old) object's stamp frozen -- the age check expires those entries
    //    at exactly the moment GetChannel would have regenerated.
    if (m_evalCtxMaxAge == Seconds(-2.0))
    {
        TimeValue t;
        m_evalCtxMaxAge = m_channelModel->GetAttributeFailSafe("UpdatePeriod", t)
                              ? t.Get()
                              : Seconds(-1.0); // attribute absent: fast path disabled
    }
    const uint64_t ctxKey =
        (uint64_t(aPhasedArrayModel->GetId()) << 32) | bPhasedArrayModel->GetId();

    isReverse = false;
    auto fit = m_evalCtxCache.find(ctxKey);
    if (m_evalCtxMaxAge >= Time(0) && fit != m_evalCtxCache.end() &&
        fit->second.mat->m_generatedTime == fit->second.gen &&
        (m_evalCtxMaxAge.IsZero() || Simulator::Now() - fit->second.gen <= m_evalCtxMaxAge) &&
        // Dimension guard: the NR stack RECONFIGURES antenna arrays in
        // place at attachment time (panel size / element counts change
        // while the array object keeps its id), so an id-pair match does
        // not guarantee the cached matrix still fits the antennas. A
        // mismatch must fall to the slow path, where GetChannel
        // regenerates for the new geometry.
        fit->second.mat->m_channel.GetNumCols() ==
            (fit->second.isReverse ? bPhasedArrayModel : aPhasedArrayModel)->GetNumElems() &&
        fit->second.mat->m_channel.GetNumRows() ==
            (fit->second.isReverse ? aPhasedArrayModel : bPhasedArrayModel)->GetNumElems())
    {
        channelMatrix = fit->second.mat;
        channelParams = fit->second.par;
        isReverse = fit->second.isReverse;
    }
    else
    {
        channelMatrix = m_channelModel->GetChannel(a, b, aPhasedArrayModel, bPhasedArrayModel);
        {
            SLS_PHASE_SCOPE("PRX::GetParams");
            channelParams = m_channelModel->GetParams(a, b);
        }
        NS_ASSERT_MSG(channelMatrix != nullptr, "Channel matrix is null");
        NS_ASSERT_MSG(channelParams != nullptr, "Channel params are null");
        isReverse =
            channelMatrix->IsReverse(aPhasedArrayModel->GetId(), bPhasedArrayModel->GetId());
        if (m_evalCtxMaxAge >= Time(0))
        {
            m_evalCtxCache[ctxKey] = FastEvalCtx{channelMatrix,
                                                 channelParams,
                                                 channelMatrix->m_generatedTime,
                                                 isReverse};
        }
    }
}

bool
ThreeGppSpectrumPropagationLossModel::ShouldEvaluate(Ptr<const MobilityModel> /*a*/,
                                                     Ptr<const MobilityModel> /*b*/) const
{
    return true;
}

bool
ThreeGppSpectrumPropagationLossModel::BatchesLikePerCall() const
{
    // The dynamic type, not the TypeId: a subclass need not register its own.
    return typeid(*this) == typeid(ThreeGppSpectrumPropagationLossModel);
}

void
ThreeGppSpectrumPropagationLossModel::CalcRxPowerSpectralDensityBatch(
    std::vector<ChannelEvalRequest>& wave) const
{
    if (g_bfCaptureMode != BfCaptureMode::Off || m_channelModel == nullptr || !BatchesLikePerCall())
    {
        PhasedArraySpectrumPropagationLossModel::CalcRxPowerSpectralDensityBatch(wave);
        return;
    }
    // Stage 0: one batch refresh per wave (it dedups per instant anyway).
    m_channelModel->EnsureBatchFresh();
    // Stage 1: hand the distinct links of the wave to the channel model (a
    // batching back-end prepares them in one pass), then resolve every link in
    // wave order. A first encounter generates or updates the link exactly
    // where the per-call path would have, so the realizations (and the RNG
    // order) are unchanged; the eval-context cache then serves stage 2.
    {
        std::vector<MatrixBasedChannelModel::LinkSpec> specs;
        specs.reserve(wave.size());
        std::unordered_set<uint64_t> seen;
        for (const auto& req : wave)
        {
            if (!req.txAntenna || !req.rxAntenna || !ShouldEvaluate(req.txMobility, req.rxMobility))
            {
                continue;
            }
            const uint64_t key = (uint64_t(req.txAntenna->GetId()) << 32) | req.rxAntenna->GetId();
            if (seen.insert(key).second)
            {
                specs.push_back({req.txMobility, req.rxMobility, req.txAntenna, req.rxAntenna});
            }
        }
        m_channelModel->PrepareLinks(specs);
    }

    struct Resolved
    {
        Ptr<const MatrixBasedChannelModel::ChannelMatrix> mat;
        Ptr<const MatrixBasedChannelModel::ChannelParams> par;
        bool isReverse{false};
        bool culled{true};
    };

    std::vector<Resolved> ctx(wave.size());
    for (size_t i = 0; i < wave.size(); ++i)
    {
        const auto& req = wave[i];
        if (!req.txAntenna || !req.rxAntenna || !ShouldEvaluate(req.txMobility, req.rxMobility))
        {
            continue;
        }
        ResolveEvalContext(req.txMobility,
                           req.rxMobility,
                           req.txAntenna,
                           req.rxAntenna,
                           ctx[i].mat,
                           ctx[i].par,
                           ctx[i].isReverse);
        ctx[i].culled = false;
    }
    // Stage 2: evaluate each request from its resolved context (the per-call
    // entry would re-run the cull and the lookup). A culled request gets the
    // zero PSD the culling subclass returns; a chained model, if any, is
    // applied as the per-call entry does.
    static const bool s_psdDiagWave = []() {
        const char* e = std::getenv("MEZ_PSD_DIAG");
        return e && e[0] == '1';
    }();
    for (size_t i = 0; i < wave.size(); ++i)
    {
        auto& req = wave[i];
        if (ctx[i].culled || s_psdDiagWave || GetNext())
        {
            req.params = CalcRxPowerSpectralDensity(req.params,
                                                    req.txMobility,
                                                    req.rxMobility,
                                                    req.txAntenna,
                                                    req.rxAntenna,
                                                    *req.txBeamformingVector,
                                                    *req.rxBeamformingVector);
            continue;
        }
        req.params = CalcBeamformingGain(req.params,
                                         req.txAntenna,
                                         req.rxAntenna,
                                         ctx[i].mat,
                                         ctx[i].par,
                                         req.txMobility->GetVelocity(),
                                         req.rxMobility->GetVelocity(),
                                         req.txAntenna->GetNumPorts(),
                                         req.rxAntenna->GetNumPorts(),
                                         ctx[i].isReverse,
                                         *req.txBeamformingVector,
                                         *req.rxBeamformingVector);
    }
}

Ptr<SpectrumSignalParameters>
ThreeGppSpectrumPropagationLossModel::DoCalcRxPowerSpectralDensity(
    Ptr<const SpectrumSignalParameters> spectrumSignalParams,
    Ptr<const MobilityModel> a,
    Ptr<const MobilityModel> b,
    Ptr<const PhasedArrayModel> aPhasedArrayModel,
    Ptr<const PhasedArrayModel> bPhasedArrayModel,
    const PhasedArrayModel::ComplexVector& aBeamformingVector,
    const PhasedArrayModel::ComplexVector& bBeamformingVector) const
{
    SLS_PHASE_SCOPE("PRX::DoCalcRxPowerSpectralDensity");
    NS_LOG_FUNCTION(this << spectrumSignalParams << a << b << aPhasedArrayModel
                         << bPhasedArrayModel);
    NS_ASSERT_MSG(m_channelModel != nullptr, "Channel model is not set");
    NS_ASSERT_MSG(aPhasedArrayModel, "Antenna not found for node a");
    NS_ASSERT_MSG(bPhasedArrayModel, "Antenna not found for node b");

    // Beamforming capture (see BfCaptureMode): a beamforming driver runs the
    // algorithm twice. Record: capture this call's (link, beam pair) and return
    // the input PSD untouched -- the pass-1 argmax result is discarded, so the
    // value is irrelevant. Replay: return a PSD whose Sum equals the power the
    // GPU computed for the same call (same deterministic call order), so the
    // algorithm's own argmax / tie-break / panel selection runs unchanged.
    // Beamforming algorithms call with a = tx/gNB (s) and b = rx/UE (u); the rx
    // antenna is whichever UE panel is being evaluated, so multi-panel UEs
    // capture one request per (panel, beam pair) and replay compares panels on
    // a common power scale (the omitted 1/numTx and txPsd factors are the same
    // for every panel of a UE).
    if (g_bfCaptureMode != BfCaptureMode::Off && g_bfCaptureSink != nullptr)
    {
        BfCaptureSink& sink = *g_bfCaptureSink;
        // Reuse one return object per epoch (allocated on the first call from
        // the input so the PSD has the right RB grid). The algorithms read
        // Sum(psd) immediately and never retain the object.
        if (!sink.scratch ||
            sink.scratch->psd->GetValuesN() != spectrumSignalParams->psd->GetValuesN())
        {
            sink.scratch = spectrumSignalParams->Copy();
        }
        Ptr<SpectrumSignalParameters> rx = sink.scratch;
        if (sink.perTask.size() <= sink.curTask)
        {
            sink.perTask.resize(sink.curTask + 1);
        }
        auto& reqs = sink.perTask[sink.curTask];
        if (g_bfCaptureMode == BfCaptureMode::Record)
        {
            BfCaptureReq r;
            r.sAnt = aPhasedArrayModel;
            r.uAnt = bPhasedArrayModel;
            r.sMob = a;
            r.uMob = b;
            r.sWHash = aPhasedArrayModel->GetBeamformingVectorHash();
            r.uWHash = bPhasedArrayModel->GetBeamformingVectorHash();
            auto beamIndex = [&sink](uint64_t hash, const PhasedArrayModel* ant) {
                auto it = sink.beamIdx.find(hash);
                if (it != sink.beamIdx.end())
                {
                    return it->second;
                }
                sink.beams.push_back(ant->GetBeamformingVectorRef());
                sink.beamIdx.emplace(hash, sink.beams.size() - 1);
                return sink.beams.size() - 1;
            };
            r.sBeam = beamIndex(r.sWHash, PeekPointer(aPhasedArrayModel));
            r.uBeam = beamIndex(r.uWHash, PeekPointer(bPhasedArrayModel));
            reqs.push_back(std::move(r));
            return rx;
        }
        // Replay
        NS_ABORT_MSG_IF(sink.cursor >= reqs.size(),
                        "BfCapture replay: more CalcRxPowerSpectralDensity calls than recorded "
                        "(task "
                            << sink.curTask << ", call " << sink.cursor
                            << ") -- algorithm not deterministic across passes");
        const BfCaptureReq& r = reqs[sink.cursor++];
        NS_ABORT_MSG_IF(r.sAnt != aPhasedArrayModel || r.uAnt != bPhasedArrayModel ||
                            r.sWHash != aPhasedArrayModel->GetBeamformingVectorHash() ||
                            r.uWHash != bPhasedArrayModel->GetBeamformingVectorHash(),
                        "BfCapture replay: call " << (sink.cursor - 1) << " of task "
                                                  << sink.curTask
                                                  << " does not match the recorded link/beams");
        for (auto it = rx->psd->ValuesBegin(); it != rx->psd->ValuesEnd(); ++it)
        {
            *it = 0.0;
        }
        if (rx->psd->GetValuesN() > 0)
        {
            (*rx->psd)[0] = r.power; // Sum(psd) == GPU power
        }
        return rx;
    }

    // If the channel model supports it (currently only ThreeGppChannelModel
    // with `UseGpu=true`), refresh every dirty link in one batch before
    // the per-link `GetChannel` calls start. Default base-class impl is a
    // no-op, so existing back-ends (Friis, two-ray, ...) keep working
    // unchanged. Must run even on eval-context cache hits below: it drives
    // the channel model's refresh scheduling.
    {
        SLS_PHASE_SCOPE("PRX::EnsureBatchFresh");
        m_channelModel->EnsureBatchFresh();
    }

    Ptr<const MatrixBasedChannelModel::ChannelMatrix> channelMatrix;
    Ptr<const MatrixBasedChannelModel::ChannelParams> channelParams;
    bool isReverse = false;
    ResolveEvalContext(a,
                       b,
                       aPhasedArrayModel,
                       bPhasedArrayModel,
                       channelMatrix,
                       channelParams,
                       isReverse);

    // apply the beamforming gain (the long term is computed lazily inside and
    // skipped when the device already holds it)
    return CalcBeamformingGain(spectrumSignalParams,
                               aPhasedArrayModel,
                               bPhasedArrayModel,
                               channelMatrix,
                               channelParams,
                               a->GetVelocity(),
                               b->GetVelocity(),
                               aPhasedArrayModel->GetNumPorts(),
                               bPhasedArrayModel->GetNumPorts(),
                               isReverse,
                               aBeamformingVector,
                               bBeamformingVector);
}

int64_t
ThreeGppSpectrumPropagationLossModel::DoAssignStreams(int64_t stream)
{
    return 0;
}

} // namespace ns3
