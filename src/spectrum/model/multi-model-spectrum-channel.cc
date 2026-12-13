/*
 * Copyright (c) 2009 CTTC
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Author: Nicola Baldo <nbaldo@cttc.es>
 */

#include "multi-model-spectrum-channel.h"

#include "spectrum-converter.h"
#include "spectrum-phy.h"
#include "spectrum-propagation-loss-model.h"
#include "spectrum-transmit-filter.h"
#include "three-gpp-spectrum-propagation-loss-model.h"
#include "wraparound-model.h"

#include "ns3/angles.h"
#include "ns3/antenna-model.h"
#include "ns3/double.h"
#include "ns3/enum.h"
#include "ns3/log.h"
#include "ns3/mobility-model.h"
#include "ns3/net-device.h"
#include "ns3/node.h"
#include "ns3/object.h"
#include "ns3/packet-burst.h"
#include "ns3/packet.h"
#include "ns3/phased-array-model.h"
#include "ns3/propagation-delay-model.h"
#include "ns3/propagation-loss-model.h"
#include "ns3/simulator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <tuple>
#include <utility>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("MultiModelSpectrumChannel");

NS_OBJECT_ENSURE_REGISTERED(MultiModelSpectrumChannel);

/**
 * @brief Output stream operator
 * @param lhs output stream
 * @param rhs the TxSpectrumModelInfoMap to print
 * @return an output stream
 */
std::ostream&
operator<<(std::ostream& lhs, TxSpectrumModelInfoMap_t& rhs)
{
    for (auto it = rhs.begin(); it != rhs.end(); ++it)
    {
        for (auto jt = it->second.m_spectrumConverterMap.begin();
             jt != it->second.m_spectrumConverterMap.end();
             ++jt)
        {
            lhs << "(" << it->first << "," << jt->first << ") ";
        }
    }
    return lhs;
}

TxSpectrumModelInfo::TxSpectrumModelInfo(Ptr<const SpectrumModel> txSpectrumModel)
    : m_txSpectrumModel(txSpectrumModel)
{
}

RxSpectrumModelInfo::RxSpectrumModelInfo(Ptr<const SpectrumModel> rxSpectrumModel)
    : m_rxSpectrumModel(rxSpectrumModel)
{
}

MultiModelSpectrumChannel::MultiModelSpectrumChannel()
    : m_numDevices{0}
{
    NS_LOG_FUNCTION(this);
}

void
MultiModelSpectrumChannel::DoDispose()
{
    NS_LOG_FUNCTION(this);
    m_txSpectrumModelInfoMap.clear();
    m_rxSpectrumModelInfoMap.clear();
    SpectrumChannel::DoDispose();
}

TypeId
MultiModelSpectrumChannel::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::MultiModelSpectrumChannel")
            .SetParent<SpectrumChannel>()
            .SetGroupName("Spectrum")
            .AddConstructor<MultiModelSpectrumChannel>()
            .AddAttribute("ChannelEvaluation",
                          "When the channel of a reception is evaluated: at its delivery, "
                          "as the reference does, or for every receiver when the "
                          "transmission starts, which lets a channel model compute them "
                          "together. The deliveries keep their delays and their order "
                          "either way. FromEnvironment follows MEZ_CHANNEL_HOOK.",
                          EnumValue(ChannelEvaluation::FROM_ENVIRONMENT),
                          MakeEnumAccessor<ChannelEvaluation>(
                              &MultiModelSpectrumChannel::m_channelEvaluation),
                          MakeEnumChecker(ChannelEvaluation::FROM_ENVIRONMENT,
                                          "FromEnvironment",
                                          ChannelEvaluation::AT_DELIVERY,
                                          "AtDelivery",
                                          ChannelEvaluation::AT_TRANSMISSION,
                                          "AtTransmission"));
    return tid;
}

void
MultiModelSpectrumChannel::RemoveRx(Ptr<SpectrumPhy> phy)
{
    NS_LOG_FUNCTION(this << phy);

    // remove a previous entry of this phy if it exists
    // we need to scan for all rxSpectrumModel values since we don't
    // know which spectrum model the phy had when it was previously added
    // (it's probably different than the current one)
    for (auto rxInfoIterator = m_rxSpectrumModelInfoMap.begin();
         rxInfoIterator != m_rxSpectrumModelInfoMap.end();
         ++rxInfoIterator)
    {
        auto phyIt = std::find(rxInfoIterator->second.m_rxPhys.begin(),
                               rxInfoIterator->second.m_rxPhys.end(),
                               phy);
        if (phyIt != rxInfoIterator->second.m_rxPhys.end())
        {
            rxInfoIterator->second.m_rxPhys.erase(phyIt);
            --m_numDevices;
            break; // there should be at most one entry
        }
    }
}

void
MultiModelSpectrumChannel::AddRx(Ptr<SpectrumPhy> phy)
{
    NS_LOG_FUNCTION(this << phy);

    Ptr<const SpectrumModel> rxSpectrumModel = phy->GetRxSpectrumModel();

    NS_ASSERT_MSG(rxSpectrumModel,
                  "phy->GetRxSpectrumModel () returned 0. Please check that the RxSpectrumModel is "
                  "already set for the phy before calling MultiModelSpectrumChannel::AddRx (phy)");

    const auto rxSpectrumModelUid = rxSpectrumModel->GetUid();

    RemoveRx(phy);

    ++m_numDevices;

    auto [rxInfoIterator, inserted] =
        m_rxSpectrumModelInfoMap.emplace(rxSpectrumModelUid, RxSpectrumModelInfo(rxSpectrumModel));

    // rxInfoIterator points either to the newly inserted element or to the element that
    // prevented insertion. In both cases, add the phy to the element pointed to by rxInfoIterator
    rxInfoIterator->second.m_rxPhys.push_back(phy);

    if (inserted)
    {
        // create the necessary converters for all the TX spectrum models that we know of
        for (auto txInfoIterator = m_txSpectrumModelInfoMap.begin();
             txInfoIterator != m_txSpectrumModelInfoMap.end();
             ++txInfoIterator)
        {
            auto txSpectrumModel = txInfoIterator->second.m_txSpectrumModel;
            const auto txSpectrumModelUid = txSpectrumModel->GetUid();

            if (rxSpectrumModelUid != txSpectrumModelUid &&
                !txSpectrumModel->IsOrthogonal(*rxSpectrumModel))
            {
                NS_LOG_LOGIC("Creating converter between SpectrumModelUid "
                             << txSpectrumModel->GetUid() << " and " << rxSpectrumModelUid);
                SpectrumConverter converter(txSpectrumModel, rxSpectrumModel);
                auto ret2 = txInfoIterator->second.m_spectrumConverterMap.insert(
                    std::make_pair(rxSpectrumModelUid, converter));
                NS_ASSERT(ret2.second);
            }
        }
    }
}

TxSpectrumModelInfoMap_t::const_iterator
MultiModelSpectrumChannel::FindAndEventuallyAddTxSpectrumModel(
    Ptr<const SpectrumModel> txSpectrumModel)
{
    NS_LOG_FUNCTION(this << txSpectrumModel);
    const auto txSpectrumModelUid = txSpectrumModel->GetUid();
    auto txInfoIterator = m_txSpectrumModelInfoMap.find(txSpectrumModelUid);

    if (txInfoIterator == m_txSpectrumModelInfoMap.end())
    {
        // first time we see this TX SpectrumModel
        // we add it to the list
        auto ret = m_txSpectrumModelInfoMap.insert(
            std::make_pair(txSpectrumModelUid, TxSpectrumModelInfo(txSpectrumModel)));
        NS_ASSERT(ret.second);
        txInfoIterator = ret.first;

        // and we create the converters for all the RX SpectrumModels that we know of
        for (auto rxInfoIterator = m_rxSpectrumModelInfoMap.begin();
             rxInfoIterator != m_rxSpectrumModelInfoMap.end();
             ++rxInfoIterator)
        {
            auto rxSpectrumModel = rxInfoIterator->second.m_rxSpectrumModel;
            const auto rxSpectrumModelUid = rxSpectrumModel->GetUid();

            if (rxSpectrumModelUid != txSpectrumModelUid &&
                !txSpectrumModel->IsOrthogonal(*rxSpectrumModel))
            {
                NS_LOG_LOGIC("Creating converter between SpectrumModelUid "
                             << txSpectrumModelUid << " and " << rxSpectrumModelUid);

                SpectrumConverter converter(txSpectrumModel, rxSpectrumModel);
                auto ret2 = txInfoIterator->second.m_spectrumConverterMap.insert(
                    std::make_pair(rxSpectrumModelUid, converter));
                NS_ASSERT(ret2.second);
            }
        }
    }
    else
    {
        NS_LOG_LOGIC("SpectrumModelUid " << txSpectrumModelUid << " already present");
    }
    return txInfoIterator;
}

void
MultiModelSpectrumChannel::StartTx(Ptr<SpectrumSignalParameters> txParams)
{
    NS_LOG_FUNCTION(this << txParams);

    NS_ASSERT(txParams->txPhy);
    NS_ASSERT(txParams->psd);
    auto txParamsTrace = txParams->Copy(); // copy it since traced value cannot be const (because of
                                           // potential underlying DynamicCasts)
    m_txSigParamsTrace(txParamsTrace);

    auto wraparound = GetObject<WraparoundModel>();
    // The model cannot find this for itself, and it is aggregated onto the
    // channel after the loss model is added, so hand it over here.
    if (m_phasedArraySpectrumPropagationLoss)
    {
        m_phasedArraySpectrumPropagationLoss->SetWraparoundModel(wraparound);
    }
    auto refTxMobility = txParams->txPhy->GetMobility();
    auto txMobility = refTxMobility;
    const auto txSpectrumModelUid = txParams->psd->GetSpectrumModelUid();
    NS_LOG_LOGIC("txSpectrumModelUid " << txSpectrumModelUid);

    const auto txInfoIterator =
        FindAndEventuallyAddTxSpectrumModel(txParams->psd->GetSpectrumModel());
    NS_ASSERT(txInfoIterator != m_txSpectrumModelInfoMap.cend());

    NS_LOG_LOGIC("converter map for TX SpectrumModel with Uid " << txInfoIterator->first);
    NS_LOG_LOGIC("converter map size: " << txInfoIterator->second.m_spectrumConverterMap.size());
    NS_LOG_LOGIC("converter map first element: "
                 << txInfoIterator->second.m_spectrumConverterMap.begin()->first);

    // Shared by every per-receiver delivery event: passing the map by value
    // copied its whole tree once per receiver (the top allocation site of a
    // CPU run: one tree copy per delivery event).
    auto convertedPsdsShared = std::make_shared<std::map<SpectrumModelUid_t, Ptr<SpectrumValue>>>();
    auto& convertedPsds = *convertedPsdsShared;
    SharedBeamVector txBeamShared;
    for (auto rxInfoIterator = m_rxSpectrumModelInfoMap.begin();
         rxInfoIterator != m_rxSpectrumModelInfoMap.end();
         ++rxInfoIterator)
    {
        if (rxInfoIterator->second.m_rxPhys.empty())
        {
            continue;
        }
        const auto rxSpectrumModelUid = rxInfoIterator->second.m_rxSpectrumModel->GetUid();
        NS_LOG_LOGIC("rxSpectrumModelUids " << rxSpectrumModelUid);

        Ptr<SpectrumValue> convertedTxPowerSpectrum;
        if (txSpectrumModelUid == rxSpectrumModelUid)
        {
            NS_LOG_LOGIC("no spectrum conversion needed");
            convertedTxPowerSpectrum = txParams->psd;
        }
        else
        {
            NS_LOG_LOGIC("converting txPowerSpectrum SpectrumModelUids "
                         << txSpectrumModelUid << " --> " << rxSpectrumModelUid);
            if (auto rxConverterIterator =
                    txInfoIterator->second.m_spectrumConverterMap.find(rxSpectrumModelUid);
                rxConverterIterator == txInfoIterator->second.m_spectrumConverterMap.end())
            {
                // No converter means TX SpectrumModel is orthogonal to RX SpectrumModel
                continue;
            }
            else
            {
                convertedTxPowerSpectrum = rxConverterIterator->second.Convert(txParams->psd);
            }
        }
        convertedPsds.emplace(rxSpectrumModelUid, convertedTxPowerSpectrum);
    }

    for (auto rxInfoIterator = m_rxSpectrumModelInfoMap.begin();
         rxInfoIterator != m_rxSpectrumModelInfoMap.end();
         ++rxInfoIterator)
    {
        if (rxInfoIterator->second.m_rxPhys.empty())
        {
            continue;
        }

        const auto rxSpectrumModelUid = rxInfoIterator->second.m_rxSpectrumModel->GetUid();

        if (const auto IsOrthogonal = rxInfoIterator->second.m_rxSpectrumModel->IsOrthogonal(
                *txInfoIterator->second.m_txSpectrumModel);
            (txSpectrumModelUid != rxSpectrumModelUid) &&
            !txInfoIterator->second.m_spectrumConverterMap.contains(rxSpectrumModelUid) &&
            IsOrthogonal)
        {
            // TX SpectrumModel is orthogonal to RX SpectrumModel
            continue;
        }

        for (auto rxPhyIterator = rxInfoIterator->second.m_rxPhys.begin();
             rxPhyIterator != rxInfoIterator->second.m_rxPhys.end();
             ++rxPhyIterator)
        {
            NS_ASSERT_MSG((*rxPhyIterator)->GetRxSpectrumModel()->GetUid() == rxSpectrumModelUid,
                          "SpectrumModel change was not notified to MultiModelSpectrumChannel "
                          "(i.e., AddRx should be called again after model is changed)");

            auto txAntennaGain{0.0};
            if ((*rxPhyIterator) != txParams->txPhy)
            {
                auto rxNetDevice = (*rxPhyIterator)->GetDevice();
                auto txNetDevice = txParams->txPhy->GetDevice();

                if (rxNetDevice && txNetDevice)
                {
                    // we assume that devices are attached to a node
                    if (rxNetDevice->GetNode()->GetId() == txNetDevice->GetNode()->GetId())
                    {
                        NS_LOG_DEBUG(
                            "Skipping the pathloss calculation among different antennas of the "
                            "same node, not supported yet by any pathloss model in ns-3.");
                        continue;
                    }
                }

                if (m_filter && m_filter->Filter(txParams, *rxPhyIterator))
                {
                    continue;
                }

                NS_LOG_LOGIC("copying signal parameters " << txParams);
                auto rxParams = txParams->Copy();
                // The copy ctor above already deep-copied txParams->psd. When
                // tx and rx share the spectrum model (no conversion), that
                // copy IS the right per-receiver psd -- re-copying the
                // converted psd here would allocate and clone a second
                // O(numRb) buffer per receiver only to discard the first.
                const auto& convertedPsd = convertedPsds.at(rxSpectrumModelUid);
                if (convertedPsd != txParams->psd)
                {
                    rxParams->psd = Copy<SpectrumValue>(convertedPsd);
                }
                Time delay{0};

                if (rxParams->precodingMatrix &&
                    (rxParams->precodingMatrix->GetNumPages() != rxParams->psd->GetValuesN()))
                {
                    NS_LOG_WARN("Precoding matrix conversion not supported yet.");
                    rxParams->precodingMatrix = nullptr;
                }

                auto receiverMobility = (*rxPhyIterator)->GetMobility();

                if (txMobility && receiverMobility)
                {
                    if (wraparound)
                    {
                        // Use virtual mobility model instead
                        txMobility =
                            wraparound->GetVirtualMobilityModel(refTxMobility, receiverMobility);
                    }
                    rxParams->txMobility = txMobility;

                    if (rxParams->txAntenna)
                    {
                        Angles txAngles(receiverMobility->GetPosition(), txMobility->GetPosition());
                        txAntennaGain = rxParams->txAntenna->GetGainDb(txAngles);
                        NS_LOG_LOGIC("txAntennaGain = " << txAntennaGain << " dB");
                    }
                    if (m_propagationDelay)
                    {
                        delay = m_propagationDelay->GetDelay(txMobility, receiverMobility);
                    }
                }

                // A phased array can be re-steered while the signal propagates, so the
                // signal carries the beamforming vector it was transmitted with. One
                // copy serves every receiver of the transmission.
                if (!txBeamShared && m_phasedArraySpectrumPropagationLoss)
                {
                    if (auto txPhasedArrayModel =
                            DynamicCast<PhasedArrayModel>(txParams->txPhy->GetAntenna()))
                    {
                        txBeamShared = std::make_shared<const PhasedArrayModel::ComplexVector>(
                            txPhasedArrayModel->GetBeamformingVector());
                    }
                }
                RxInfo rxInfo{.txPsd = txParams->psd,
                              .txAntennaGain = txAntennaGain,
                              .params = rxParams,
                              .receiver = *rxPhyIterator,
                              .availableConvertedPsds = convertedPsdsShared,
                              .txBeamformingVector = txBeamShared};
                if (EvaluatesAtTransmission())
                {
                    // Hooked: compute NOW, so that every receiver of this
                    // transmission batches into one wave; the delivery keeps
                    // its exact delay.
                    ComputeAndDeliver(rxInfo, delay);
                }
                else if (rxNetDevice)
                {
                    // the receiver has a NetDevice, so we expect that it is attached to a Node
                    auto dstNode = rxNetDevice->GetNode()->GetId();
                    Simulator::ScheduleWithContext(dstNode,
                                                   delay,
                                                   &MultiModelSpectrumChannel::StartRx,
                                                   this,
                                                   rxInfo);
                }
                else
                {
                    // the receiver is not attached to a NetDevice, so we cannot assume that it is
                    // attached to a node
                    Simulator::Schedule(delay, &MultiModelSpectrumChannel::StartRx, this, rxInfo);
                }
            }
        }
    }
}

std::pair<Ptr<MobilityModel>, Ptr<MobilityModel>>
MultiModelSpectrumChannel::PropagationEndpoints(Ptr<MobilityModel> txMobility,
                                                Ptr<MobilityModel> rxMobility) const
{
    auto wraparound = GetObject<WraparoundModel>();
    if (!wraparound)
    {
        return {txMobility, rxMobility};
    }
    auto txNode = txMobility->GetObject<Node>();
    auto rxNode = rxMobility->GetObject<Node>();
    Ptr<MobilityModel> txReal = txNode ? txNode->GetObject<MobilityModel>() : nullptr;
    if (!rxNode || !txReal)
    {
        return {txMobility, rxMobility};
    }
    const double dz = txReal->GetPosition().z - rxMobility->GetPosition().z;
    const bool txIsSite = dz > 1e-3 || (std::abs(dz) <= 1e-3 && txNode->GetId() > rxNode->GetId());
    if (txIsSite)
    {
        return {txMobility, rxMobility};
    }
    return {txReal, wraparound->GetVirtualMobilityModel(rxMobility, txReal)};
}

void
MultiModelSpectrumChannel::StartRx(const RxInfo& rxInfo)

{
    NS_LOG_FUNCTION(this);

    auto rxParams{rxInfo.params};
    const auto rxSpectrumModelUid = rxParams->psd->GetSpectrumModelUid();
    const auto phySpectrumModelUid = rxInfo.receiver->GetRxSpectrumModel()->GetUid();
    NS_LOG_LOGIC("rxSpectrumModelUid " << rxSpectrumModelUid << " phySpectrumModelUid "
                                       << phySpectrumModelUid);

    if (rxSpectrumModelUid != phySpectrumModelUid)
    {
        NS_LOG_LOGIC("SpectrumModelUid changed since TX started");

        const auto itConvertedPsd = rxInfo.availableConvertedPsds->find(phySpectrumModelUid);
        if (itConvertedPsd != rxInfo.availableConvertedPsds->cend())

        {
            NS_LOG_LOGIC("converted PSD already exists for " << phySpectrumModelUid);
            rxParams->psd = itConvertedPsd->second;
        }
        else
        {
            const auto txInfoIterator =
                FindAndEventuallyAddTxSpectrumModel(rxInfo.txPsd->GetSpectrumModel());
            NS_ASSERT(txInfoIterator != m_txSpectrumModelInfoMap.cend());

            const auto txSpectrumModelUid = rxInfo.txPsd->GetSpectrumModelUid();
            NS_LOG_LOGIC("converting txPowerSpectrum SpectrumModelUids "
                         << txSpectrumModelUid << " --> " << phySpectrumModelUid);
            if (const auto rxConverterIterator =
                    txInfoIterator->second.m_spectrumConverterMap.find(phySpectrumModelUid);
                rxConverterIterator == txInfoIterator->second.m_spectrumConverterMap.end())
            {
                // No converter means TX SpectrumModel is orthogonal to current PHY SpectrumModel
                return;
            }
            else
            {
                rxParams->psd = rxConverterIterator->second.Convert(rxInfo.txPsd);
            }
        }
    }

    auto txMobility = rxParams->txMobility;
    auto rxMobility = rxInfo.receiver->GetMobility();
    if (txMobility && rxMobility)
    {
        std::tie(txMobility, rxMobility) = PropagationEndpoints(txMobility, rxMobility);
        auto pathLossDb{-rxInfo.txAntennaGain};
        auto rxAntennaGain{0.0};
        auto propagationGainDb{0.0};

        if (auto rxAntenna = DynamicCast<AntennaModel>(rxInfo.receiver->GetAntenna()))
        {
            Angles rxAngles(txMobility->GetPosition(), rxMobility->GetPosition());
            rxAntennaGain = rxAntenna->GetGainDb(rxAngles);
            NS_LOG_LOGIC("rxAntennaGain = " << rxAntennaGain << " dB");
            pathLossDb -= rxAntennaGain;
        }

        if (m_propagationLoss && (txMobility->GetPosition() != rxMobility->GetPosition()))
        {
            propagationGainDb = m_propagationLoss->CalcRxPower(0, txMobility, rxMobility);
            NS_LOG_LOGIC("propagationGainDb = " << propagationGainDb << " dB");
            pathLossDb -= propagationGainDb;
        }

        NS_LOG_LOGIC("total pathLoss = " << pathLossDb << " dB");

        // Gain trace
        m_gainTrace(txMobility,
                    rxMobility,
                    rxInfo.txAntennaGain,
                    rxAntennaGain,
                    propagationGainDb,
                    pathLossDb);

        // Pathloss trace
        m_pathLossTrace(rxParams->txPhy, rxInfo.receiver, pathLossDb);

        if (pathLossDb > m_maxLossDb)
        {
            // beyond range
            return;
        }

        const auto pathLossLinear = std::pow(10.0, (-pathLossDb) / 10.0);
        *(rxParams->psd) *= pathLossLinear;

        if (m_spectrumPropagationLoss)
        {
            rxParams->psd = m_spectrumPropagationLoss->CalcRxPowerSpectralDensity(rxParams,
                                                                                  txMobility,
                                                                                  rxMobility);
        }
        else if (m_phasedArraySpectrumPropagationLoss)
        {
            auto txPhasedArrayModel = DynamicCast<PhasedArrayModel>(rxParams->txPhy->GetAntenna());
            auto rxPhasedArrayModel = DynamicCast<PhasedArrayModel>(rxInfo.receiver->GetAntenna());

            NS_ASSERT_MSG(txPhasedArrayModel && rxPhasedArrayModel,
                          "PhasedArrayModel instances should be installed at both TX and RX "
                          "SpectrumPhy in order to use PhasedArraySpectrumPropagationLoss.");

            ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(true);
            // The transmitter's vector is the one in use when the transmission started; the
            // receiver combines the arriving signal with the vector it holds now.
            rxParams = m_phasedArraySpectrumPropagationLoss->CalcRxPowerSpectralDensity(
                rxParams,
                txMobility,
                rxMobility,
                txPhasedArrayModel,
                rxPhasedArrayModel,
                *rxInfo.txBeamformingVector,
                rxPhasedArrayModel->GetBeamformingVector());
            ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(false);
        }
    }

    rxInfo.receiver->StartRx(rxParams);
}

bool
MultiModelSpectrumChannel::HookEnabled()
{
    // Channel hook (MEZ_CHANNEL_HOOK=1): the per-receiver channel COMPUTE runs
    // at StartTx time (one GPU wave per transmission wave); deliveries keep
    // their exact per-receiver delays and event semantics -- the phy sees an
    // event stream identical to the unhooked baseline. (A same-timestamp
    // delivery-split variant was tried first and FALSIFIED: reordering
    // deliveries behind the flush broke the CQI/link-adaptation chain --
    // MCS pinned at 0, early crash; see WORK-TRACKER 2026-09-01.)
    static const bool on = []() {
        const char* e = std::getenv("MEZ_CHANNEL_HOOK");
        return e && e[0] == '1';
    }();
    return on;
}

void
MultiModelSpectrumChannel::ComputeAndDeliver(const RxInfo& rxInfo, Time delay)
{
    // The COMPUTE half of StartRx, executed at StartTx time under the hook.
    // Mirrors StartRx's math exactly (PSD conversion already resolved by the
    // caller); the finished parameters are delivered at the original delay.
    auto params = rxInfo.params;
    auto receiver = rxInfo.receiver;
    DeliveryCheck check;
    auto txMobility = params->txMobility;
    auto rxMobility = receiver->GetMobility();
    if (txMobility && rxMobility)
    {
        std::tie(txMobility, rxMobility) = PropagationEndpoints(txMobility, rxMobility);
        auto pathLossDb{-rxInfo.txAntennaGain};
        auto rxAntennaGain{0.0};
        auto propagationGainDb{0.0};

        if (auto rxAntenna = DynamicCast<AntennaModel>(receiver->GetAntenna()))
        {
            Angles rxAngles(txMobility->GetPosition(), rxMobility->GetPosition());
            rxAntennaGain = rxAntenna->GetGainDb(rxAngles);
            pathLossDb -= rxAntennaGain;
        }
        if (m_propagationLoss && (txMobility->GetPosition() != rxMobility->GetPosition()))
        {
            propagationGainDb = m_propagationLoss->CalcRxPower(0, txMobility, rxMobility);
            pathLossDb -= propagationGainDb;
        }
        m_gainTrace(txMobility,
                    rxMobility,
                    rxInfo.txAntennaGain,
                    rxAntennaGain,
                    propagationGainDb,
                    pathLossDb);
        m_pathLossTrace(params->txPhy, receiver, pathLossDb);
        if (pathLossDb > m_maxLossDb)
        {
            return; // beyond range
        }
        const auto pathLossLinear = std::pow(10.0, (-pathLossDb) / 10.0);
        // The unscaled PSD in the receiver's model, kept for a re-evaluation at
        // delivery time; the transmission's shared copy serves, since the
        // receiver's own copy below is the one scaled.
        Ptr<const SpectrumValue> convertedPsd;
        if (auto it = rxInfo.availableConvertedPsds->find(receiver->GetRxSpectrumModel()->GetUid());
            it != rxInfo.availableConvertedPsds->cend())
        {
            convertedPsd = it->second;
        }
        else
        {
            convertedPsd = params->psd->Copy();
        }
        *(params->psd) *= pathLossLinear;

        if (m_spectrumPropagationLoss)
        {
            params->psd = m_spectrumPropagationLoss->CalcRxPowerSpectralDensity(params,
                                                                                txMobility,
                                                                                rxMobility);
        }
        else if (m_phasedArraySpectrumPropagationLoss)
        {
            auto txPhasedArrayModel = DynamicCast<PhasedArrayModel>(params->txPhy->GetAntenna());
            auto rxPhasedArrayModel = DynamicCast<PhasedArrayModel>(receiver->GetAntenna());
            NS_ASSERT_MSG(txPhasedArrayModel && rxPhasedArrayModel,
                          "PhasedArrayModel instances required for the phased path");
            // Both beamforming vectors are read here, when the transmission
            // starts, because that is when the wave is evaluated. The
            // per-receiver path instead reads the receiver's vector when the
            // signal arrives, so the two agree unless the receiver is
            // re-steered inside one propagation delay. The delivery below
            // carries what it needs to notice that and redo the evaluation.
            // Every transmission of the instant reaches this receiver with the same
            // beam, so the wave shares one copy per receive antenna and beam.
            SharedBeamVector rxBeamShared;
            if (WaveEnabled())
            {
                const uint64_t rxHash = rxPhasedArrayModel->GetBeamformingVectorHash();
                auto& slot = m_waveRxBeams[rxPhasedArrayModel->GetId()];
                if (!slot.second || slot.first != rxHash)
                {
                    slot = {rxHash,
                            std::make_shared<const PhasedArrayModel::ComplexVector>(
                                rxPhasedArrayModel->GetBeamformingVectorRef())};
                }
                rxBeamShared = slot.second;
            }
            check.convertedPsd = convertedPsd;
            check.pathLossLinear = pathLossLinear;
            check.txMobility = txMobility;
            check.rxMobility = rxMobility;
            check.txAntenna = txPhasedArrayModel;
            check.rxAntenna = rxPhasedArrayModel;
            check.txBeam = rxInfo.txBeamformingVector;
            check.rxBeamHash = rxPhasedArrayModel->GetBeamformingVectorHash();
            if (WaveEnabled())
            {
                // Wave: collect the request; FlushWave (one event per instant,
                // armed by the first request) evaluates the whole wave in one
                // batch call and schedules this delivery at the same delay.
                m_wave.push_back({params,
                                  txMobility,
                                  rxMobility,
                                  txPhasedArrayModel,
                                  rxPhasedArrayModel,
                                  rxInfo.txBeamformingVector,
                                  rxBeamShared,
                                  receiver,
                                  delay,
                                  check.rxBeamHash,
                                  check.convertedPsd,
                                  check.pathLossLinear});
                if (!m_waveFlushScheduled)
                {
                    m_waveFlushScheduled = true;
                    Simulator::ScheduleNow(&MultiModelSpectrumChannel::FlushWave, this);
                }
                return;
            }
            ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(true);
            ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(true);
            params = m_phasedArraySpectrumPropagationLoss->CalcRxPowerSpectralDensity(
                params,
                txMobility,
                rxMobility,
                txPhasedArrayModel,
                rxPhasedArrayModel,
                *rxInfo.txBeamformingVector,
                rxPhasedArrayModel->GetBeamformingVector());
            ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(false);
            ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(false);
        }
    }
    // Deliver at the original delay with the finished parameters (the wave
    // flush event, scheduled by the first deferred eval above, runs before
    // any of these deliveries).
    ScheduleDelivery(delay, params, receiver, check);
}

void
MultiModelSpectrumChannel::ScheduleDelivery(Time delay,
                                            Ptr<SpectrumSignalParameters> params,
                                            Ptr<SpectrumPhy> receiver,
                                            const DeliveryCheck& check)
{
    if (auto device = receiver->GetDevice())
    {
        Simulator::ScheduleWithContext(device->GetNode()->GetId(),
                                       delay,
                                       &MultiModelSpectrumChannel::DeliverChecked,
                                       this,
                                       params,
                                       receiver,
                                       check);
        return;
    }
    Simulator::Schedule(delay,
                        &MultiModelSpectrumChannel::DeliverChecked,
                        this,
                        params,
                        receiver,
                        check);
}

void
MultiModelSpectrumChannel::DeliverChecked(Ptr<SpectrumSignalParameters> params,
                                          Ptr<SpectrumPhy> receiver,
                                          DeliveryCheck check)
{
    // The evaluation used the receiver's beamforming vector as it was when the
    // transmission started. If the receiver has been re-steered since, that
    // evaluation is for the wrong beam, and the per-receiver path would have
    // used the new one, so redo this single receiver with the beam it holds
    // now. Nothing else about the signal changes.
    if (check.rxAntenna && m_phasedArraySpectrumPropagationLoss &&
        check.rxAntenna->GetBeamformingVectorHash() != check.rxBeamHash)
    {
        auto redone = params->Copy();
        redone->psd = check.convertedPsd->Copy();
        *(redone->psd) *= check.pathLossLinear;
        ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(true);
        ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(true);
        redone = m_phasedArraySpectrumPropagationLoss->CalcRxPowerSpectralDensity(
            redone,
            check.txMobility,
            check.rxMobility,
            check.txAntenna,
            check.rxAntenna,
            *check.txBeam,
            check.rxAntenna->GetBeamformingVector());
        ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(false);
        ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(false);
        m_inFlightBeamChanges++;
        receiver->StartRx(redone);
        return;
    }
    receiver->StartRx(params);
}

bool
MultiModelSpectrumChannel::EvaluatesAtTransmission() const
{
    switch (m_channelEvaluation)
    {
    case ChannelEvaluation::AT_DELIVERY:
        return false;
    case ChannelEvaluation::AT_TRANSMISSION:
        return true;
    default:
        return HookEnabled();
    }
}

bool
MultiModelSpectrumChannel::WaveEnabled()
{
    static const bool on = []() {
        const char* e = std::getenv("MEZ_WAVE");
        return e && e[0] == '1' && HookEnabled();
    }();
    return on;
}

void
MultiModelSpectrumChannel::FlushWave()
{
    m_waveFlushScheduled = false;
    // The wave's storage is retired to a spare and taken back at the next
    // push, so the per-instant vector keeps its capacity.
    std::vector<ChannelEvalRequest> wave;
    wave.swap(m_wave);
    m_wave.swap(m_waveSpare);
    m_wave.clear();
    m_waveRxBeams.clear();
    if (wave.empty())
    {
        return;
    }
    ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(true);
    ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(true);
    m_phasedArraySpectrumPropagationLoss->CalcRxPowerSpectralDensityBatch(wave);
    ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(false);
    ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(false);
    // Deliveries in request order at their original delays: the same event
    // stream the per-receiver path produces (FIFO among equal timestamps).
    for (auto& req : wave)
    {
        DeliveryCheck check{req.convertedPsd,
                            req.pathLossLinear,
                            req.txMobility,
                            req.rxMobility,
                            req.txAntenna,
                            req.rxAntenna,
                            req.txBeamformingVector,
                            req.rxBeamHash};
        ScheduleDelivery(req.delay, req.params, req.receiver, check);
    }
    wave.clear();
    m_waveSpare.swap(wave);
}

std::size_t
MultiModelSpectrumChannel::GetNDevices() const
{
    return m_numDevices;
}

Ptr<NetDevice>
MultiModelSpectrumChannel::GetDevice(std::size_t i) const
{
    NS_ASSERT(i < m_numDevices);
    // this method implementation is computationally intensive. This
    // method would be faster if we actually used a std::vector for
    // storing devices, which we don't due to the need to have fast
    // SpectrumModel conversions and to allow PHY devices to change a
    // SpectrumModel at run time. Note that having this method slow is
    // acceptable as it is not used much at run time (often not at all).
    // On the other hand, having slow SpectrumModel conversion would be
    // less acceptable.
    std::size_t j = 0;
    for (auto rxInfoIterator = m_rxSpectrumModelInfoMap.begin();
         rxInfoIterator != m_rxSpectrumModelInfoMap.end();
         ++rxInfoIterator)
    {
        for (const auto& phyIt : rxInfoIterator->second.m_rxPhys)
        {
            if (j == i)
            {
                return (*phyIt).GetDevice();
            }
            j++;
        }
    }
    NS_FATAL_ERROR("m_numDevices > actual number of devices");
    return nullptr;
}

} // namespace ns3
