/*
 * Copyright (c) 2009 CTTC
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Author: Nicola Baldo <nbaldo@cttc.es>
 */

#ifndef MULTI_MODEL_SPECTRUM_CHANNEL_H
#define MULTI_MODEL_SPECTRUM_CHANNEL_H

#include "spectrum-channel.h"
#include "spectrum-converter.h"
#include "spectrum-propagation-loss-model.h"
#include "spectrum-value.h"

#include "ns3/phased-array-model.h"
#include "ns3/phased-array-spectrum-propagation-loss-model.h"
#include "ns3/propagation-delay-model.h"

#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

namespace ns3
{

/**
 * @ingroup spectrum
 * Container: SpectrumModelUid_t, SpectrumConverter
 */
typedef std::map<SpectrumModelUid_t, SpectrumConverter> SpectrumConverterMap_t;

/**
 * @ingroup spectrum
 * The Tx spectrum model information. This class is used to convert
 * one spectrum model into another one.
 */
class TxSpectrumModelInfo
{
  public:
    /**
     * Constructor.
     * @param txSpectrumModel the Tx Spectrum model.
     */
    TxSpectrumModelInfo(Ptr<const SpectrumModel> txSpectrumModel);

    Ptr<const SpectrumModel> m_txSpectrumModel;    //!< Tx Spectrum model.
    SpectrumConverterMap_t m_spectrumConverterMap; //!< Spectrum converter.
};

/**
 * @ingroup spectrum
 * Container: SpectrumModelUid_t, TxSpectrumModelInfo
 */
typedef std::map<SpectrumModelUid_t, TxSpectrumModelInfo> TxSpectrumModelInfoMap_t;

/**
 * @ingroup spectrum
 * The Rx spectrum model information. This class is used to convert
 * one spectrum model into another one.
 */
class RxSpectrumModelInfo
{
  public:
    /**
     * Constructor.
     * @param rxSpectrumModel the Rx Spectrum model.
     */
    RxSpectrumModelInfo(Ptr<const SpectrumModel> rxSpectrumModel);

    Ptr<const SpectrumModel> m_rxSpectrumModel; //!< Rx Spectrum model.
    std::vector<Ptr<SpectrumPhy>> m_rxPhys;     //!< Container of the Rx Spectrum phy objects.
};

/**
 * @ingroup spectrum
 * Container: SpectrumModelUid_t, RxSpectrumModelInfo
 */
typedef std::map<SpectrumModelUid_t, RxSpectrumModelInfo> RxSpectrumModelInfoMap_t;

/**
 * @ingroup spectrum
 *
 * This SpectrumChannel implementation can handle the presence of
 * SpectrumPhy instances which can use
 * different spectrum models, i.e.,  different SpectrumModel.
 *
 * @note It is allowed for a receiving SpectrumPhy to switch to a
 * different SpectrumModel during the simulation. The requirement
 * for this to work is that, after the SpectrumPhy switched its
 * SpectrumModel,  MultiModelSpectrumChannel::AddRx () is
 * called again passing the pointer to that SpectrumPhy.
 */
class MultiModelSpectrumChannel : public SpectrumChannel
{
  public:
    MultiModelSpectrumChannel();

    /**
     * @brief Get the type ID.
     * @return the object TypeId
     */
    static TypeId GetTypeId();

    // inherited from SpectrumChannel
    void RemoveRx(Ptr<SpectrumPhy> phy) override;
    void AddRx(Ptr<SpectrumPhy> phy) override;
    void StartTx(Ptr<SpectrumSignalParameters> params) override;

    /**
     * Whether the StartTx-side compute hook is enabled (env MEZ_CHANNEL_HOOK=1).
     * @return true when per-transmission channel compute runs at StartTx time
     */
    static bool HookEnabled();

    /// When the channel of a reception is evaluated.
    enum class ChannelEvaluation
    {
        FROM_ENVIRONMENT, //!< at transmission if MEZ_CHANNEL_HOOK=1, else at delivery
        AT_DELIVERY,      //!< at the delivery of each reception, as the reference does
        AT_TRANSMISSION,  //!< for every receiver when the transmission starts
    };

    /**
     * Whether this channel evaluates the receptions of a transmission when it
     * starts, rather than at their delivery.
     * @return true when StartTx computes the channel of every receiver
     */
    bool EvaluatesAtTransmission() const;

    /**
     * Whether wave batching is enabled (env MEZ_WAVE=1, requires the hook):
     * every receiver evaluation of one instant is handed to the phased-array
     * loss model in ONE CalcRxPowerSpectralDensityBatch call from a flush
     * event scheduled at that instant, before any delivery.
     * @return true when the per-instant wave is batched
     */
    static bool WaveEnabled();

    /**
     * Structure that stores the parameters needed to handle the reception of a signal by a given
     * receiver
     */
    struct RxInfo
    {
        Ptr<SpectrumValue> txPsd;             //!< transmitted PSD
        double txAntennaGain{};               //!< antenna gain at the transmitter
        Ptr<SpectrumSignalParameters> params; //!< signal parameters
        Ptr<SpectrumPhy> receiver;            //!< pointer to the receiver SpectrumPhy
        std::shared_ptr<const std::map<SpectrumModelUid_t, Ptr<SpectrumValue>>>
            availableConvertedPsds; //!< available converted PSDs from the TX PSD, shared by
                                    //!< every receiver of the transmission
        SharedBeamVector
            txBeamformingVector; //!< beamforming vector of the transmitter's phased array when
                                 //!< the transmission started (empty if it has no phased array)
    };

  protected:
    /**
     * What a delivery needs to notice that the receiver was re-steered while
     * the signal was in flight, and to redo its evaluation if it was.
     *
     * The batched path resolves a receiver's beamforming vector when the
     * transmission starts, because that is when the whole wave is evaluated,
     * whereas the per-receiver path resolves it when the signal arrives. The
     * two differ only if the vector changes inside one propagation delay,
     * which these fields let the delivery detect and repair.
     */
    struct DeliveryCheck
    {
        Ptr<const SpectrumValue> convertedPsd; ///< transmitted PSD in the receiver's model
        double pathLossLinear{1.0};            ///< path loss already applied to it
        Ptr<const MobilityModel> txMobility;   ///< transmitter mobility
        Ptr<const MobilityModel> rxMobility;   ///< receiver mobility
        Ptr<const PhasedArrayModel> txAntenna; ///< transmitter phased array
        Ptr<const PhasedArrayModel> rxAntenna; ///< receiver phased array
        SharedBeamVector txBeam;               ///< transmitter beam the signal carries
        uint64_t rxBeamHash{0};                ///< receiver beam the evaluation used
    };

    /**
     * Schedule the delivery of one evaluated signal in the receiver's node
     * context, as the unhooked path schedules StartRx: the evaluation runs in
     * the transmitter's context, which the receiver must not inherit.
     *
     * @param delay propagation delay of the signal
     * @param params the evaluated per-receiver signal parameters
     * @param receiver destination phy
     * @param check what the evaluation assumed about the receiver
     */
    void ScheduleDelivery(Time delay,
                          Ptr<SpectrumSignalParameters> params,
                          Ptr<SpectrumPhy> receiver,
                          const DeliveryCheck& check);

    /**
     * Deliver one evaluated signal, re-evaluating it first if the receiver's
     * beamforming vector changed after the evaluation.
     *
     * @param params the evaluated per-receiver signal parameters
     * @param receiver destination phy
     * @param check what the evaluation assumed about the receiver
     */
    void DeliverChecked(Ptr<SpectrumSignalParameters> params,
                        Ptr<SpectrumPhy> receiver,
                        DeliveryCheck check);

    /**
     * Wave flush: evaluate every request collected at this instant in one
     * batch call and schedule each delivery at its original delay, in order.
     */
    void FlushWave();

    /**
     * Hooked path: run the receiver's channel compute immediately (so a GPU
     * back-end can batch every receiver of this transmission into one wave)
     * and schedule the plain phy delivery at the original propagation delay.
     *
     * @param rxInfo per-receiver reception parameters (psd already converted)
     * @param delay propagation delay for the delivery event
     */
    void ComputeAndDeliver(const RxInfo& rxInfo, Time delay);

  public:
    // inherited from Channel
    std::size_t GetNDevices() const override;
    Ptr<NetDevice> GetDevice(std::size_t i) const override;

  protected:
    void DoDispose() override;

  private:
    /**
     * This method checks if m_rxSpectrumModelInfoMap contains an entry
     * for the given TX SpectrumModel. If such entry exists, it returns
     * an iterator pointing to it. If not, it creates a new entry in
     * m_txSpectrumModelInfoMap, and returns an iterator to it.
     *
     * @param txSpectrumModel The TX SpectrumModel  being considered
     *
     * @return An iterator pointing to the corresponding entry in m_txSpectrumModelInfoMap
     */
    TxSpectrumModelInfoMap_t::const_iterator FindAndEventuallyAddTxSpectrumModel(
        Ptr<const SpectrumModel> txSpectrumModel);

    /**
     * Used internally to reschedule transmission after the propagation delay.
     *
     * @param rxInfo The information needed to handle the reception.
     */
    virtual void StartRx(const RxInfo& rxInfo);

    /**
     * The endpoints the propagation models see for a link.
     *
     * Under wraparound one end of a link stands at an image of its node, and
     * which end that is must be a property of the pair, not of the direction
     * of the transmission: the site (the higher end; of two ends at one
     * height, the one with the higher node id) stands at its image closest to
     * the other end, which stays where its node is. A link that carries
     * signals both ways then keeps one geometry, and what a model samples at
     * an endpoint's position (the spatially consistent fields, the endpoint
     * displacement of the consistency procedure) is sampled at one place.
     *
     * @param txMobility transmitter mobility, at its image closest to the receiver
     * @param rxMobility receiver mobility
     * @return the transmitter and receiver mobility for the propagation models
     */
    std::pair<Ptr<MobilityModel>, Ptr<MobilityModel>> PropagationEndpoints(
        Ptr<MobilityModel> txMobility,
        Ptr<MobilityModel> rxMobility) const;

    /**
     * Data structure holding, for each TX SpectrumModel,  all the
     * converters to any RX SpectrumModel, and all the corresponding
     * SpectrumPhy instances.
     *
     */
    TxSpectrumModelInfoMap_t m_txSpectrumModelInfoMap;

    /**
     * Data structure holding, for each RX spectrum model, all the
     * corresponding SpectrumPhy instances.
     */
    RxSpectrumModelInfoMap_t m_rxSpectrumModelInfoMap;
    /// Deliveries whose receiver was re-steered after the evaluation and were
    /// therefore evaluated a second time, with the beam it ended up holding.
    uint64_t m_inFlightBeamChanges{0};
    std::vector<ChannelEvalRequest> m_wave;      //!< Requests collected at the current instant
    std::vector<ChannelEvalRequest> m_waveSpare; //!< Retired storage, reused by the next wave
    /// Receive beams of the current wave, one shared copy per antenna: (hash, beam)
    std::unordered_map<uint32_t, std::pair<uint64_t, SharedBeamVector>> m_waveRxBeams;
    bool m_waveFlushScheduled{false}; //!< A FlushWave event is pending at this instant
    ChannelEvaluation m_channelEvaluation{
        ChannelEvaluation::FROM_ENVIRONMENT}; //!< when the channel of a reception is evaluated

    /**
     * Number of devices connected to the channel.
     */
    std::size_t m_numDevices;
};

} // namespace ns3

#endif /* MULTI_MODEL_SPECTRUM_CHANNEL_H */
