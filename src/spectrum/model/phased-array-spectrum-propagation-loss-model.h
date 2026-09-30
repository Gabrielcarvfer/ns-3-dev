/*
 * Copyright (c) 2021 CTTC
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 */

#ifndef PHASED_ARRAY_SPECTRUM_PROPAGATION_LOSS_MODEL_H
#define PHASED_ARRAY_SPECTRUM_PROPAGATION_LOSS_MODEL_H

#include "spectrum-value.h"

#include "ns3/mobility-model.h"
#include "ns3/nstime.h"
#include "ns3/object.h"
#include "ns3/phased-array-model.h"

#include <memory>
#include <vector>

namespace ns3
{

class WraparoundModel;

struct SpectrumSignalParameters;
class SpectrumPhy;

/// A beam vector shared by every request of one transmission.
using SharedBeamVector = std::shared_ptr<const PhasedArrayModel::ComplexVector>;

/**
 * @ingroup spectrum
 *
 * One receiver's channel evaluation inside a wave: every transmission that
 * starts at one simulator instant fans out to its receivers, and the channel
 * hands the whole set to the loss model in one call
 * (PhasedArraySpectrumPropagationLossModel::CalcRxPowerSpectralDensityBatch)
 * instead of one call per receiver. The path-loss scaling, the spectrum
 * conversion and the delivery delay are already resolved by the channel; the
 * loss model only replaces @c params with the received parameters.
 */
struct ChannelEvalRequest
{
    Ptr<SpectrumSignalParameters> params;  ///< In: tx parameters (psd scaled by path loss); out: rx
    Ptr<const MobilityModel> txMobility;   ///< Transmitter mobility (virtual under wraparound)
    Ptr<const MobilityModel> rxMobility;   ///< Receiver mobility
    Ptr<const PhasedArrayModel> txAntenna; ///< Transmitter phased array
    Ptr<const PhasedArrayModel> rxAntenna; ///< Receiver phased array
    SharedBeamVector txBeamformingVector; ///< Transmitter beam, as of the start of the transmission
    SharedBeamVector rxBeamformingVector; ///< Receiver beam, as of the start of the transmission
    Ptr<SpectrumPhy> receiver;            ///< Destination phy
    Time delay;                           ///< Propagation delay of the delivery
    /// Hash of the receiver beam the evaluation used, so that the delivery can
    /// tell whether the receiver was re-steered while the signal was in flight.
    uint64_t rxBeamHash{0};
    /// Transmitted PSD in the receiver's spectrum model, already scaled by the
    /// path loss, kept so that such a delivery can redo its own evaluation.
    Ptr<const SpectrumValue> convertedPsd;
    double pathLossLinear{1.0}; ///< path loss applied to convertedPsd
};

/**
 * @ingroup spectrum
 *
 * @brief spectrum-aware propagation loss model that is
 * compatible with PhasedArrayModel type of ns-3 antenna
 *
 * Interface for propagation loss models to be adopted when
 * transmissions are modeled with a power spectral density by means of
 * the SpectrumValue class, and when PhasedArrayModel type of atenna
 * is being used for TX and RX.
 *
 */
class PhasedArraySpectrumPropagationLossModel : public Object
{
  public:
    PhasedArraySpectrumPropagationLossModel();
    ~PhasedArraySpectrumPropagationLossModel() override;

    /**
     * Pass the channel's wraparound model on to whatever computes the channel.
     * The default does nothing; a model backed by its own topology needs it to
     * wrap a link's geometry itself. Called by the channel.
     *
     * @param wraparound the channel's wraparound model, or nullptr for none
     */
    virtual void SetWraparoundModel([[maybe_unused]] Ptr<WraparoundModel> wraparound)
    {
    }

    /**
     * @brief Get the type ID.
     * @return the object TypeId
     */
    static TypeId GetTypeId();

    /**
     * Used to chain various instances of PhasedArraySpectrumPropagationLossModel
     *
     * @param next
     */
    void SetNext(Ptr<PhasedArraySpectrumPropagationLossModel> next);

    /**
     * Return the pointer to the next PhasedArraySpectrumPropagationLossModel, if any.
     *
     * @return Pointer to the next model, if any
     */
    Ptr<PhasedArraySpectrumPropagationLossModel> GetNext() const;

    /**
     * Calculate the received PSD using the given beamforming vectors, which need not be
     * the ones currently set on the phased antenna arrays. The arrays provide the
     * geometry, the element patterns and the port layout only.
     *
     * The sender's vector should be the one in effect when the signal was transmitted and
     * the receiver's the one in effect when it is received. If the transmission and the
     * reception are handled in separate events, the caller must capture the sender's
     * vector at transmission time and pass it here rather than read the array when the
     * signal arrives, since the array may have been re-steered in between.
     *
     * @param txPsd the spectrum signal parameters.
     * @param a sender mobility
     * @param b receiver mobility
     * @param aPhasedArrayModel the instance of the phased antenna array of the sender
     * @param bPhasedArrayModel the instance of the phased antenna array of the receiver
     * @param aBeamformingVector the beamforming vector applied to the sender's array
     * @param bBeamformingVector the beamforming vector applied to the receiver's array
     *
     * @return SpectrumSignalParameters in which is updated the PSD to contain
     * a set of values Vs frequency representing the received
     * power in the same units used for the txPower parameter,
     * and additional chanSpectrumMatrix is computed to support MIMO systems.
     */
    Ptr<SpectrumSignalParameters> CalcRxPowerSpectralDensity(
        Ptr<const SpectrumSignalParameters> txPsd,
        Ptr<const MobilityModel> a,
        Ptr<const MobilityModel> b,
        Ptr<const PhasedArrayModel> aPhasedArrayModel,
        Ptr<const PhasedArrayModel> bPhasedArrayModel,
        const PhasedArrayModel::ComplexVector& aBeamformingVector,
        const PhasedArrayModel::ComplexVector& bBeamformingVector) const;

    /**
     * Evaluate a whole wave of receiver requests at once.
     *
     * The default loops over the wave and calls CalcRxPowerSpectralDensity
     * for each request, so every existing model behaves as before. A model
     * may override it to prepare all links first and evaluate them in one
     * pass (thread-parallel on the CPU, one dispatch on a GPU). Each
     * request's @c params is replaced by the received parameters.
     *
     * @param wave The requests of one instant, in delivery order.
     */
    virtual void CalcRxPowerSpectralDensityBatch(std::vector<ChannelEvalRequest>& wave) const;

    /**
     * If this loss model uses objects of type RandomVariableStream,
     * set the stream numbers to the integers starting with the offset
     * 'stream'. Return the number of streams (possibly zero) that
     * have been assigned.  If there are PhasedArraySpectrumPropagationLossModels
     * chained together, this method will also assign streams to the
     * downstream models.
     *
     * @param stream the stream index offset start
     * @return the number of stream indices assigned by this model
     */
    int64_t AssignStreams(int64_t stream);

  protected:
    void DoDispose() override;
    /**
     * Assign a fixed random variable stream number to the random variables used by this model.
     *
     * Subclasses must implement this; those not using random variables can return zero.
     *
     * @param stream first stream index to use
     * @return the number of stream indices assigned by this model
     */
    virtual int64_t DoAssignStreams(int64_t stream) = 0;

  private:
    /**
     *
     * @param params the spectrum signal parameters.
     * @param a sender mobility
     * @param b receiver mobility
     * @param aPhasedArrayModel the instance of the phased antenna array of the sender
     * @param bPhasedArrayModel the instance of the phased antenna array of the receiver
     * @param aBeamformingVector the beamforming vector applied to the sender's array
     * @param bBeamformingVector the beamforming vector applied to the receiver's array
     *
     * @return SpectrumSignalParameters in which is updated the PSD to contain
     * a set of values Vs frequency representing the received
     * power in the same units used for the txPower parameter,
     * and additional chanSpectrumMatrix is set.
     */
    virtual Ptr<SpectrumSignalParameters> DoCalcRxPowerSpectralDensity(
        Ptr<const SpectrumSignalParameters> params,
        Ptr<const MobilityModel> a,
        Ptr<const MobilityModel> b,
        Ptr<const PhasedArrayModel> aPhasedArrayModel,
        Ptr<const PhasedArrayModel> bPhasedArrayModel,
        const PhasedArrayModel::ComplexVector& aBeamformingVector,
        const PhasedArrayModel::ComplexVector& bBeamformingVector) const = 0;

    Ptr<PhasedArraySpectrumPropagationLossModel>
        m_next; //!< PhasedArraySpectrumPropagationLossModel chained to this one.
};

} // namespace ns3

#endif /* PHASED_ARRAY_SPECTRUM_PROPAGATION_LOSS_MODEL_H */
