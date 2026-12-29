/*
 * Copyright (c) 2019 SIGNET Lab, Department of Information Engineering,
 * Copyright (c) 2026, Centre Tecnologic de Telecomunicacions de Catalunya (CTTC)
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "ns3/abort.h"
#include "ns3/adhoc-aloha-noack-ideal-phy-helper.h"
#include "ns3/aloha-noack-net-device.h"
#include "ns3/angles.h"
#include "ns3/boolean.h"
#include "ns3/channel-condition-model.h"
#include "ns3/config.h"
#include "ns3/constant-position-mobility-model.h"
#include "ns3/constant-velocity-mobility-model.h"
#include "ns3/double.h"
#include "ns3/half-duplex-ideal-phy.h"
#include "ns3/hexagonal-wraparound-model.h"
#include "ns3/ism-spectrum-value-helper.h"
#include "ns3/isotropic-antenna-model.h"
#include "ns3/log.h"
#include "ns3/node-container.h"
#include "ns3/nstime.h"
#ifdef NS3_3GPP_GPU
#include "ns3/sls-chan-data-plane.h"
#include "ns3/three-gpp-channel-model-wgpu-mezzanine.h"
#endif
#ifdef NS3_CU3GPPCHAN
#include "../model/sls-chan-cuda.h"
#endif
#include "ns3/multi-model-spectrum-channel.h"
#include "ns3/pointer.h"
#include "ns3/propagation-delay-model.h"
#include "ns3/random-variable-stream.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simple-net-device.h"
#include "ns3/simulator.h"
#include "ns3/spectrum-helper.h"
#include "ns3/spectrum-phy.h"
#include "ns3/spectrum-signal-parameters.h"
#include "ns3/string.h"
#include "ns3/test.h"
#include "ns3/three-gpp-antenna-model.h"
#include "ns3/three-gpp-channel-model.h"
#include "ns3/three-gpp-propagation-loss-model.h"
#include "ns3/three-gpp-spectrum-propagation-loss-model.h"
#include "ns3/uinteger.h"
#include "ns3/uniform-planar-array.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <valarray>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("ThreeGppChannelTestSuite");

/**
 * @ingroup spectrum-tests
 *
 * Test case for the ThreeGppChannelModel class.
 * 1) check if the channel matrix has the correct dimensions
 * 2) check if the channel matrix is correctly normalized
 */
class ThreeGppChannelMatrixComputationTest : public TestCase
{
  public:
    /**
     *Constructor
     * @param txAntennaElements the number of rows and columns of the antenna array of the
     * transmitter
     * @param rxAntennaElements the number of rows and columns of the antenna array of
     * @param txPorts the number of vertical and horizontal ports of the antenna array
     * of the transmitter
     * @param rxPorts the number of vertical and horizontal ports of the antenna
     * array of the receiver
     * @param largeBandwidth enable the large bandwidth modeling of TR 38.901 Sec. 7.6.2.2,
     * checking that each ray becomes an individually delayed tap and that the channel
     * normalization is preserved
     */
    ThreeGppChannelMatrixComputationTest(uint32_t txAntennaElements = 2,
                                         uint32_t rxAntennaElements = 2,
                                         uint32_t txPorts = 1,
                                         uint32_t rxPorts = 1,
                                         bool largeBandwidth = false);

    /**
     * Destructor
     */
    ~ThreeGppChannelMatrixComputationTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * Compute the Frobenius norm of the channel matrix and stores it in m_normVector
     * @param channelModel the ThreeGppChannelModel object used to generate the channel matrix
     * @param txMob the mobility model of the first node
     * @param rxMob the mobility model of the second node
     * @param txAntenna the antenna object associated to the first node
     * @param rxAntenna the antenna object associated to the second node
     */
    void DoComputeNorm(Ptr<ThreeGppChannelModel> channelModel,
                       Ptr<MobilityModel> txMob,
                       Ptr<MobilityModel> rxMob,
                       Ptr<PhasedArrayModel> txAntenna,
                       Ptr<PhasedArrayModel> rxAntenna);

    std::vector<double> m_normVector; //!< each element is the norm of a channel realization
    uint32_t m_txAntennaElements{4};  //!< number of rows and columns of tx antenna array
    uint32_t m_rxAntennaElements{4};  //!< number of rows and columns of rx antenna array
    uint32_t m_txPorts{1};        //!< number of horizontal and vertical ports of tx antenna array
    uint32_t m_rxPorts{1};        //!< number of horizontal and vertical ports of rx antenna array
    bool m_largeBandwidth{false}; //!< enable the TR 38.901 Sec. 7.6.2.2 modeling
};

ThreeGppChannelMatrixComputationTest::ThreeGppChannelMatrixComputationTest(
    uint32_t txAntennaElements,
    uint32_t rxAntennaElements,
    uint32_t txPorts,
    uint32_t rxPorts,
    bool largeBandwidth)
    : TestCase("Check the dimensions and the norm of the channel matrix")
{
    m_txAntennaElements = txAntennaElements;
    m_rxAntennaElements = rxAntennaElements;
    m_txPorts = txPorts;
    m_rxPorts = rxPorts;
    m_largeBandwidth = largeBandwidth;
}

ThreeGppChannelMatrixComputationTest::~ThreeGppChannelMatrixComputationTest()
{
}

void
ThreeGppChannelMatrixComputationTest::DoComputeNorm(Ptr<ThreeGppChannelModel> channelModel,
                                                    Ptr<MobilityModel> txMob,
                                                    Ptr<MobilityModel> rxMob,
                                                    Ptr<PhasedArrayModel> txAntenna,
                                                    Ptr<PhasedArrayModel> rxAntenna)
{
    uint64_t txAntennaElements = txAntenna->GetNumElems();
    uint64_t rxAntennaElements = rxAntenna->GetNumElems();

    Ptr<const ThreeGppChannelModel::ChannelMatrix> channelMatrix =
        channelModel->GetChannel(txMob, rxMob, txAntenna, rxAntenna);

    double channelNorm = 0;
    uint16_t numTotalClusters = channelMatrix->m_channel.GetNumPages();
    for (uint16_t cIndex = 0; cIndex < numTotalClusters; cIndex++)
    {
        double clusterNorm = 0;
        for (uint64_t sIndex = 0; sIndex < txAntennaElements; sIndex++)
        {
            for (uint64_t uIndex = 0; uIndex < rxAntennaElements; uIndex++)
            {
                clusterNorm +=
                    std::pow(std::abs(channelMatrix->m_channel(uIndex, sIndex, cIndex)), 2);
            }
        }
        channelNorm += clusterNorm;
    }
    m_normVector.push_back(channelNorm);
}

void
ThreeGppChannelMatrixComputationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    // Build the scenario for the test
    uint32_t updatePeriodMs = 100; // update period in ms

    // create the channel condition model
    Ptr<ChannelConditionModel> channelConditionModel =
        CreateObject<AlwaysLosChannelConditionModel>();

    // create the ThreeGppChannelModel object used to generate the channel matrix
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(60.0e9));
    channelModel->SetAttribute("Scenario", StringValue("RMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    channelModel->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(updatePeriodMs)));
    if (m_largeBandwidth)
    {
        channelModel->SetAttribute("LargeBandwidthArrayModeling", BooleanValue(true));
        channelModel->SetAttribute("ChannelBandwidth", DoubleValue(400e6));
    }
    channelModel->AssignStreams(1);

    // create the tx and rx nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    Ptr<ConstantVelocityMobilityModel> rxMob = CreateObject<ConstantVelocityMobilityModel>();
    rxMob->SetPosition(Vector(30.0, 0.0, 10.0));
    rxMob->SetVelocity(Vector(50, 0, 0));

    // associate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(txMob);
    nodes.Get(1)->AggregateObject(rxMob);

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_txAntennaElements),
        "NumRows",
        UintegerValue(m_txAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_txPorts),
        "NumHorizontalPorts",
        UintegerValue(m_txPorts));

    Ptr<PhasedArrayModel> rxAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_rxAntennaElements),
        "NumRows",
        UintegerValue(m_rxAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_rxPorts),
        "NumHorizontalPorts",
        UintegerValue(m_rxPorts));
    // generate the channel matrix
    Ptr<const ThreeGppChannelModel::ChannelMatrix> channelMatrix =
        channelModel->GetChannel(txMob, rxMob, txAntenna, rxAntenna);

    // check the channel matrix dimensions, expected H[cluster][rx][tx]
    NS_TEST_ASSERT_MSG_EQ(
        channelMatrix->m_channel.GetNumCols(),
        m_txAntennaElements * m_txAntennaElements,
        "The third dimension of H should be equal to the number of tx antenna elements");
    NS_TEST_ASSERT_MSG_EQ(
        channelMatrix->m_channel.GetNumRows(),
        m_rxAntennaElements * m_rxAntennaElements,
        "The second dimension of H should be equal to the number of rx antenna elements");

    if (m_largeBandwidth)
    {
        // Under TR 38.901 Sec. 7.6.2.2 each of the at-least-20 rays of every cluster is
        // expanded into its own individually delayed tap, so the number of taps is far
        // larger than the standard per-cluster (plus sub-cluster) count.
        NS_TEST_ASSERT_MSG_GT_OR_EQ(channelMatrix->m_channel.GetNumPages(),
                                    40,
                                    "With the large bandwidth modeling every cluster should be "
                                    "expanded into at least 20 single-ray taps");
    }

    // test if the channel matrix is correctly generated
    uint16_t numIt = 2000;
    for (uint16_t i = 0; i < numIt; i++)
    {
        Simulator::Schedule(MilliSeconds(updatePeriodMs * i + i),
                            &ThreeGppChannelMatrixComputationTest::DoComputeNorm,
                            this,
                            channelModel,
                            txMob,
                            rxMob,
                            txAntenna,
                            rxAntenna);
    }

    Simulator::Run();

    // compute the sample mean
    double sampleMean = 0;
    for (auto i : m_normVector)
    {
        sampleMean += i;
    }
    sampleMean /= numIt;

    // compute the sample standard deviation
    double sampleStd = 0;
    for (auto i : m_normVector)
    {
        const double diff = i - sampleMean;
        sampleStd += diff * diff;
    }
    sampleStd = std::sqrt(sampleStd / (numIt - 1));

    NS_TEST_ASSERT_MSG_NE(sampleStd,
                          0,
                          "The STD should be different from zero. Channel matrix not updated");

    if (sampleStd != 0)
    {
        // perform the one sample t-test with a significance level of 0.05 to test
        // the hypothesis "E [|H|^2] = M*N, where |H| indicates the Frobenius norm of
        // H, M is the number of transmit antenna elements, and N is the number of
        // the receive antenna elements"
        double t = (sampleMean - m_txAntennaElements * m_txAntennaElements * m_rxAntennaElements *
                                     m_rxAntennaElements) /
                   (sampleStd / std::sqrt(numIt));

        // The suite runs this test for several arrays and update periods, so
        // each uses a significance level of 0.01 to keep the family-wise false
        // alarm rate low: we reject the null hypothesis if |t| is greater than
        // the two-sided critical value of a t-distribution with df = numIt-1.

        NS_TEST_ASSERT_MSG_EQ_TOL(
            std::abs(t),
            0,
            2.58,
            "We reject the hypothesis E[|H|^2] = M*N with a significance level of 0.01");
    }

    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the ThreeGppChannelModel class.
 * It checks if the channel realizations are correctly updated during the
 * simulation.
 */
class ThreeGppChannelMatrixUpdateTest : public TestCase
{
  public:
    /**
     *Constructor
     * @param txAntennaElements the number of rows and columns of the antenna array of the
     * transmitter
     * @param rxAntennaElements the number of rows and columns of the antenna array of
     * @param txPorts the number of vertical and horizontal ports of the antenna array
     * of the transmitter
     * @param rxPorts the number of vertical and horizontal ports of the antenna
     * array of the receiver
     */
    ThreeGppChannelMatrixUpdateTest(uint32_t txAntennaElements = 2,
                                    uint32_t rxAntennaElements = 4,
                                    uint32_t txPorts = 1,
                                    uint32_t rxPorts = 1);

    /**
     * Destructor
     */
    ~ThreeGppChannelMatrixUpdateTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * This method first slightly moves the user and then calculates the channel matrix.
     * This function is used for channel matrix computation at different time instants
     * and to check if whether the channel matrix is updated following the updatePeriod
     * configuration.
     * @param channelModel the ThreeGppChannelModel object used to generate the channel matrix
     * @param txMob the mobility model of the first node
     * @param rxMob the mobility model of the second node
     * @param txAntenna the antenna object associated to the first node
     * @param rxAntenna the antenna object associated to the second node
     * @param update whether if the channel matrix should be updated or not
     */
    void MoveRxAndComputerSnr(Ptr<ThreeGppChannelModel> channelModel,
                              Ptr<MobilityModel> txMob,
                              Ptr<MobilityModel> rxMob,
                              Ptr<PhasedArrayModel> txAntenna,
                              Ptr<PhasedArrayModel> rxAntenna,
                              bool update);

    Ptr<const ThreeGppChannelModel::ChannelMatrix>
        m_currentChannel;      //!< used by DoGetChannel to store the current channel matrix
    bool m_initialized{false}; //!< tracks whether previous matrix snapshot is set
    ComplexMatrixArray m_previousChannelMatrix; //!< snapshot of previous channel matrix
    uint32_t m_txAntennaElements{4};            //!< number of rows and columns of tx antenna array
    uint32_t m_rxAntennaElements{4};            //!< number of rows and columns of rx antenna array
    uint32_t m_txPorts{1}; //!< number of horizontal and vertical ports of tx antenna array
    uint32_t m_rxPorts{1}; //!< number of horizontal and vertical ports of rx antenna array
};

ThreeGppChannelMatrixUpdateTest::ThreeGppChannelMatrixUpdateTest(uint32_t txAntennaElements,
                                                                 uint32_t rxAntennaElements,
                                                                 uint32_t txPorts,
                                                                 uint32_t rxPorts)
    : TestCase("Check if the channel realizations are correctly updated during the simulation")
{
    m_txAntennaElements = txAntennaElements;
    m_rxAntennaElements = rxAntennaElements;
    m_txPorts = txPorts;
    m_rxPorts = rxPorts;
}

ThreeGppChannelMatrixUpdateTest::~ThreeGppChannelMatrixUpdateTest()
{
}

void
ThreeGppChannelMatrixUpdateTest::MoveRxAndComputerSnr(Ptr<ThreeGppChannelModel> channelModel,
                                                      Ptr<MobilityModel> txMob,
                                                      Ptr<MobilityModel> rxMob,
                                                      Ptr<PhasedArrayModel> txAntenna,
                                                      Ptr<PhasedArrayModel> rxAntenna,
                                                      bool update)
{
    // 3GPP channel update is activated only if the UE displacement is at least 1e-6, hence we
    // add this minor movement to allow triggering of the channel update per the configured channel
    // update period
    rxMob->SetPosition(Vector(rxMob->GetPosition().x + 0.01,
                              rxMob->GetPosition().y + 0.01,
                              rxMob->GetPosition().z));

    // retrieve the channel matrix
    Ptr<const ThreeGppChannelModel::ChannelMatrix> newChannelMatrix =
        channelModel->GetChannel(txMob, rxMob, txAntenna, rxAntenna);

    // For in-place updates, the ChannelMatrix pointer may remain the same.
    // Deep-compare the matrix values with a small tolerance.
    if (!m_initialized)
    {
        m_previousChannelMatrix = newChannelMatrix->m_channel; // deep copy
        m_currentChannel = newChannelMatrix;
        m_initialized = true;
        return;
    }

    // Use absolute tolerance on complex values (magnitude comparison)
    std::complex<double> tol(1e-12, 0.0);
    bool equal = m_previousChannelMatrix.IsAlmostEqual(newChannelMatrix->m_channel, tol);
    bool changed = !equal;

    NS_TEST_ASSERT_MSG_EQ(
        changed,
        update,
        Simulator::Now().GetMilliSeconds()
            << " The channel matrix is not updated respecting the updatePeriod configuration");

    // Update the previous snapshot if an update was expected and occurred
    if (changed)
    {
        m_previousChannelMatrix = newChannelMatrix->m_channel;
        m_currentChannel = newChannelMatrix;
    }
}

void
ThreeGppChannelMatrixUpdateTest::DoRun()
{
    m_initialized = false;
    m_previousChannelMatrix = ComplexMatrixArray();
    m_currentChannel = nullptr;

    // Build the scenario for the test
    uint32_t updatePeriodMs = 100; // update period in ms

    // create the channel condition model
    Ptr<ChannelConditionModel> channelConditionModel =
        CreateObject<AlwaysLosChannelConditionModel>();

    // create the ThreeGppChannelModel object used to generate the channel matrix
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(60.0e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    channelModel->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(updatePeriodMs)));

    // create the tx and rx nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    Ptr<MobilityModel> rxMob = CreateObject<ConstantPositionMobilityModel>();
    rxMob->SetPosition(Vector(100.0, 0.0, 1.6));

    // associate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(txMob);
    nodes.Get(1)->AggregateObject(rxMob);

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_txAntennaElements),
        "NumRows",
        UintegerValue(m_txAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_txPorts),
        "NumHorizontalPorts",
        UintegerValue(m_txPorts));

    Ptr<PhasedArrayModel> rxAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_rxAntennaElements),
        "NumRows",
        UintegerValue(m_rxAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_rxPorts),
        "NumHorizontalPorts",
        UintegerValue(m_rxPorts));

    // check if the channel matrix is correctly updated

    // compute the channel matrix for the first time
    uint32_t firstTimeMs =
        1; // time instant at which the channel matrix is generated for the first time
    Simulator::Schedule(MilliSeconds(firstTimeMs),
                        &ThreeGppChannelMatrixUpdateTest::MoveRxAndComputerSnr,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        true);

    // call GetChannel before the update period is exceeded, the channel matrix
    // should not be updated
    Simulator::Schedule(MilliSeconds(firstTimeMs + updatePeriodMs / 2),
                        &ThreeGppChannelMatrixUpdateTest::MoveRxAndComputerSnr,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        false);

    // call GetChannel when the update period is exceeded, the channel matrix
    // should be recomputed
    Simulator::Schedule(MilliSeconds(firstTimeMs + updatePeriodMs + 1),
                        &ThreeGppChannelMatrixUpdateTest::MoveRxAndComputerSnr,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        true);

    Simulator::Run();
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for channel consistency Procedure A (according to 3GPP 38.901 Section 7.6.3.)
 *
 * This test verifies that the consistent channel updates produce smoother changes in the channel
 * matrix than generating a completely new channel. The test checks both channel condition LOS and
 * NLOS. This is very important because, according to the Procedure A, the per-cluster variables
 * updates are performed differently for LOS and NLOS. For example, there are different formulas for
 * different channel conditions for cluster delay update (eq. 7.6-9) and cluster departure/arrival
 * angles (eq. 7.6-10b and 7.6-10c). The test allows configuring different speeds and frequencies.
 * Based on these parameters is calculated the channel coherence time and the channel update period
 * is set based on this value.
 *
 * The test verifies that the evolution of the general metric like the Frobenius channel norm, and
 * per-cluster variables such as cluster delay, cluster power, and cluster angles (AOA and ZOA) is
 * smoother with channel updates than with the new channel realizations. For the cluster metrics is
 * selected the third cluster as defined in Table 7.8.5 for the calibration of the channel
 * consistency.
 *
 * The test checks that the channel consistent updates according 3GPP 38.901 Procedure A result in a
 * channel that evolves more smoothly than generating a completely new channel. Variations are at
 * least 5 times lower than these of new channel realizations.
 *
 * To be able to get the results not only for the updated channel but also for the new channel
 * realizations, we create new nodes that are tracking the update positions of the original node for
 * which the channel updates are being generated. New nodes are forcing new channel realizations.
 */
class ThreeGppChannelConsistencyTest : public TestCase
{
  public:
    /**
     *Constructor
     */
    ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue losCondition,
                                   double speedKmh,
                                   double freqHz);

    /**
     * Destructor
     */
    ~ThreeGppChannelConsistencyTest() override;

    /**
     * ChannelConsistencyMetrics structure contains the metrics that are needed to test the channel
     * consistency.
     */
    struct ChannelConsistencyMetrics
    {
        //! the channel norm value
        double channelNorm;
        //! the third cluster power in dB
        double thirdClusterPower_dB;
        //! the third cluster delay
        double thirdClusterDelay;
        //! the third cluster AOA
        double thirdClusterAoa;
        //! the third cluster ZOA
        double thirdClusterZoa;

        /**
         * Operator + for easier calculations of the other metrics (e.g., mean values).
         * @param other the other object of ChannelConsistencyMetrics
         * @return the sum of the metrics
         */
        ChannelConsistencyMetrics operator+(const ChannelConsistencyMetrics& other) const
        {
            return ChannelConsistencyMetrics{channelNorm + other.channelNorm,
                                             thirdClusterPower_dB + other.thirdClusterPower_dB,
                                             thirdClusterDelay + other.thirdClusterDelay,
                                             thirdClusterAoa + other.thirdClusterAoa,
                                             thirdClusterZoa + other.thirdClusterZoa};
        }

        /**
         * Operator += for easier calculations of the other metrics (e.g., mean)
         * @param other the other object of the  channel consistency metrics
         * @return the sum of the metrics
         */
        ChannelConsistencyMetrics operator+=(const ChannelConsistencyMetrics& other)
        {
            this->channelNorm = this->channelNorm + other.channelNorm;
            this->thirdClusterPower_dB = this->thirdClusterPower_dB + other.thirdClusterPower_dB;
            this->thirdClusterDelay = this->thirdClusterDelay + other.thirdClusterDelay;
            this->thirdClusterAoa = this->thirdClusterAoa + other.thirdClusterAoa;
            this->thirdClusterZoa = this->thirdClusterZoa + other.thirdClusterZoa;
            return *this;
        }

        /**
         * Operator / used for easier calculations of the statistics, and test conditions.
         * @param iterations The value with which will be divided each metric.
         * @return the new object with the metrics that are divided by the given value.
         */
        ChannelConsistencyMetrics operator/(double iterations) const
        {
            ChannelConsistencyMetrics result;
            result.channelNorm = this->channelNorm / iterations;
            result.thirdClusterPower_dB = this->thirdClusterPower_dB / iterations;
            result.thirdClusterDelay = this->thirdClusterDelay / iterations;
            result.thirdClusterAoa = this->thirdClusterAoa / iterations;
            result.thirdClusterZoa = this->thirdClusterZoa / iterations;
            return result;
        }

        /**
         * Operator /= used for easier calculations of the statistics, and test conditions.
         * @param iterations The value with which will be divided each metric.
         * @return the new object with the metrics that are divided by the given value.s
         */
        ChannelConsistencyMetrics operator/=(double iterations)
        {
            *this = *this / iterations;
            return *this;
        }

        /**
         *Used for easier calculations of the statistics, and test conditions.
         *@return the new object with the absolute values of all the metrics
         */
        ChannelConsistencyMetrics abs() const
        {
            return ChannelConsistencyMetrics{std::abs(channelNorm),
                                             std::abs(thirdClusterPower_dB),
                                             std::abs(thirdClusterDelay),
                                             std::abs(thirdClusterAoa),
                                             std::abs(thirdClusterZoa)};
        }

        /**
         * Used for checking the channel consistency test condition.
         * @param other the values of the object containing the set of consistency metric
         * @return true if the metrics of this object have lower values than these of the other
         * object
         */
        bool operator<(const ChannelConsistencyMetrics& other) const
        {
            return (this->channelNorm < other.channelNorm) &&
                   (this->thirdClusterPower_dB < other.thirdClusterPower_dB) &&
                   (this->thirdClusterDelay < other.thirdClusterDelay) &&
                   (this->thirdClusterAoa < other.thirdClusterAoa) &&
                   (this->thirdClusterZoa < other.thirdClusterZoa);
        }
    };

    /**
     * Used for the calculation of the delta of all the metrics between 2 channel consistency metric
     * objects. Returns a new object containing these delta values for each of the metrics.
     * @param metrics1 The first channel consistency metrics object.
     * @param metrics2 The second channel consistency metrics object.
     * @return The channel consistency object containing the deltas of each of the metrics between
     * the first and the second object.
     */
    ChannelConsistencyMetrics ComputeDeltas(ChannelConsistencyMetrics metrics1,
                                            ChannelConsistencyMetrics metrics2)
    {
        ChannelConsistencyMetrics deltas;
        deltas.channelNorm = metrics1.channelNorm - metrics2.channelNorm;
        deltas.thirdClusterPower_dB = metrics1.thirdClusterPower_dB - metrics2.thirdClusterPower_dB;
        deltas.thirdClusterDelay = metrics1.thirdClusterDelay - metrics2.thirdClusterDelay;
        deltas.thirdClusterAoa = metrics1.thirdClusterAoa - metrics2.thirdClusterAoa;
        deltas.thirdClusterZoa = metrics1.thirdClusterZoa - metrics2.thirdClusterZoa;
        return deltas;
    }

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * Compute the channel consistency metrics to evaluate the varying rate of general channel
     * metrics like:
     *    - Frobenius norm of the channel matrix and stores it in m_normVector, and per-cluster
     * metrics like:
     *    - Cluster power (of the third cluster as per Table 7.8.5 from 38.901 for the calibration
     * of the channel consistency)
     *    - Cluster delay (of the third cluster as per Table 7.8.5 from 38.901 for the calibration
     * of the channel consistency)
     *    - Cluster AOA and ZOA (of the third cluster as per Table 7.8.5 from 38.901 for the
     * calibration of the channel consistency)
     *
     * @param channelModel the ThreeGppChannelModel object used to generate the channel matrix
     * @param txMob the mobility model of the first node
     * @param rxMob the mobility model of the second node
     * @param txAntenna the antenna object associated to the first node
     * @param rxAntenna the antenna object associated to the second node
     * @param metricsVectorToBeUsed the metrics vector to be used as the output of the function
     * @param distancesVectorToBeUsed the metrics distances vector to be used as the output of the
     * function
     */
    void DoComputeConsistencyMetrics(
        Ptr<ThreeGppChannelModel> channelModel,
        Ptr<MobilityModel> txMob,
        Ptr<MobilityModel> rxMob,
        Ptr<PhasedArrayModel> txAntenna,
        Ptr<PhasedArrayModel> rxAntenna,
        std::vector<ChannelConsistencyMetrics>* metricsVectorToBeUsed,
        std::vector<ChannelConsistencyMetrics>* distancesVectorToBeUsed);

    //! consistency metrics for the channel updates
    std::vector<ChannelConsistencyMetrics> m_consistencyMetricsChannelUpdates;
    //! consistency metrics for the new channel realizations
    std::vector<ChannelConsistencyMetrics> m_consistencyMetricsNewChannelRealizations;
    //! consistency metric deltas for the channel updates
    std::vector<ChannelConsistencyMetrics> m_consistencyMetricsDeltasChannelUpdates;
    //! consistency metric deltas for the new channel realizations
    std::vector<ChannelConsistencyMetrics> m_consistencyMetricsDeltasNewChannelRealizations;

    uint32_t m_txAntennaElements{4}; //!< number of rows and columns of tx antenna array
    uint32_t m_rxAntennaElements{4}; //!< number of rows and columns of rx antenna array
    //! The type of channel condition to be set; can be LOS or NLOS
    ChannelCondition::LosConditionValue m_losCondition{ChannelCondition::LOS};
    //! The speed of the user to be used in the test case
    double m_speedKmh{30.0};
    //! The carrier frequency to be used in the test case
    double m_freqHz{4.0e9};
};

/**
 * ThreeGppChannelConsistency constructor
 * @param losCondition the LOS condition to be used in the test setup
 * @param speedKmh the speed of the user to be used in the test setup
 * @param freqHz the central carrier frequency to be used in the test setup
 */
ThreeGppChannelConsistencyTest::ThreeGppChannelConsistencyTest(
    ChannelCondition::LosConditionValue losCondition,
    double speedKmh,
    double freqHz)
    : TestCase(std::string("Check the channel consistency feature for losCondition ") +
               ((losCondition == ChannelCondition::LOS) ? "LOS" : "NLOS") +
               ", speed=" + std::to_string(speedKmh) +
               " kmph, and freq=" + std::to_string(freqHz / 1e9) + " GHz.")
{
    m_losCondition = losCondition;
    m_speedKmh = speedKmh;
    m_freqHz = freqHz;
}

ThreeGppChannelConsistencyTest::~ThreeGppChannelConsistencyTest()
{
}

void
ThreeGppChannelConsistencyTest::DoComputeConsistencyMetrics(
    Ptr<ThreeGppChannelModel> channelModel,
    Ptr<MobilityModel> txMob,
    Ptr<MobilityModel> rxMob,
    Ptr<PhasedArrayModel> txAntenna,
    Ptr<PhasedArrayModel> rxAntenna,
    std::vector<ChannelConsistencyMetrics>* metricsVectorToBeUsed,
    std::vector<ChannelConsistencyMetrics>* distancesVectorToBeUsed)
{
    uint64_t txAntennaElements = txAntenna->GetNumElems();
    uint64_t rxAntennaElements = rxAntenna->GetNumElems();

    Ptr<const ThreeGppChannelModel::ChannelMatrix> channelMatrix =
        channelModel->GetChannel(txMob, rxMob, txAntenna, rxAntenna);

    double channelNorm = 0;
    uint16_t numTotalClusters = channelMatrix->m_channel.GetNumPages();
    for (uint16_t cIndex = 0; cIndex < numTotalClusters; cIndex++)
    {
        double clusterNorm = 0;
        for (uint64_t sIndex = 0; sIndex < txAntennaElements; sIndex++)
        {
            for (uint64_t uIndex = 0; uIndex < rxAntennaElements; uIndex++)
            {
                clusterNorm +=
                    std::pow(std::abs(channelMatrix->m_channel(uIndex, sIndex, cIndex)), 2);
            }
        }
        channelNorm += clusterNorm;
    }

    Ptr<const MatrixBasedChannelModel::ChannelParams> baseParams =
        channelModel->GetParams(txMob, rxMob);
    Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> channelParams =
        DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(baseParams);

    double thirdClusterPower_dB = std::numeric_limits<double>::quiet_NaN();
    // delay of the third cluster
    double thirdClusterDelay = std::numeric_limits<double>::quiet_NaN();
    // AOA of the third cluster
    double thirdClusterAoa = std::numeric_limits<double>::quiet_NaN();
    // ZOA of the third cluster
    double thirdClusterZoa = std::numeric_limits<double>::quiet_NaN();

    if (channelParams->m_clusterPower.size() > 2)
    {
        uint8_t thirdClusterIndex = 2; // the index of the third cluster
        thirdClusterPower_dB = 10 * log10(channelParams->m_clusterPower.at(thirdClusterIndex));
        // delay of the third cluster
        thirdClusterDelay = channelParams->m_delay.at(thirdClusterIndex);
        // AOA of the third cluster
        thirdClusterAoa = channelParams->m_angle.at(0).at(thirdClusterIndex);
        // ZOA of the third cluster
        thirdClusterZoa = channelParams->m_angle.at(1).at(thirdClusterIndex);
    }

    metricsVectorToBeUsed->push_back(
        {channelNorm, thirdClusterPower_dB, thirdClusterDelay, thirdClusterAoa, thirdClusterZoa});

    if (metricsVectorToBeUsed->size() > 1)
    {
        ChannelConsistencyMetrics deltas =
            ComputeDeltas(metricsVectorToBeUsed->at(metricsVectorToBeUsed->size() - 2),
                          metricsVectorToBeUsed->at(metricsVectorToBeUsed->size() - 1));
        // we calculate the absolute value of the difference between the last two norms
        distancesVectorToBeUsed->push_back(deltas);
    }
}

void
ThreeGppChannelConsistencyTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    double speedMps = m_speedKmh * 1000 / 3600;
    // calculate doppler spread
    double fDoppler = (speedMps * m_freqHz) / 3e8;
    // calculate channel coherence time
    Time cTime = Seconds(1 / fDoppler);
    // set update period
    const Time& updatePeriod = cTime;

    uint16_t iterations = 100;
    m_consistencyMetricsChannelUpdates.reserve(iterations);
    m_consistencyMetricsNewChannelRealizations.reserve(iterations);
    m_consistencyMetricsDeltasChannelUpdates.reserve(iterations - 1);
    m_consistencyMetricsDeltasNewChannelRealizations.reserve(iterations - 1);

    // create the channel condition model
    Ptr<ChannelConditionModel> channelConditionModel;

    if (m_losCondition == ChannelCondition::LOS)
    {
        channelConditionModel = CreateObject<AlwaysLosChannelConditionModel>();
    }
    else
    {
        channelConditionModel = CreateObject<NeverLosChannelConditionModel>();
    }

    // create the ThreeGppChannelModel object used to generate the channel matrix
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(m_freqHz));
    channelModel->SetAttribute("Scenario", StringValue("RMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    channelModel->SetAttribute("UpdatePeriod", TimeValue(updatePeriod));
    channelModel->AssignStreams(1);

    // create the tx and rx nodes
    NodeContainer nodeTx;
    NodeContainer nodeRx;
    NodeContainer nodesRxOther;
    // we compare the channel update between the TX1 and RX1, and the independent channel
    // generations between the same TX and 100 different RX that are at the time instant of the
    // channel generation at the same position as the RX1
    nodeTx.Create(1);
    nodeRx.Create(1);
    nodesRxOther.Create(100);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    Ptr<ConstantVelocityMobilityModel> rxMob = CreateObject<ConstantVelocityMobilityModel>();
    rxMob->SetPosition(Vector(30.0, 0.0, 1.0));
    rxMob->SetVelocity(Vector(speedMps, 0, 0));

    // associate the nodes and the mobility models
    nodeTx.Get(0)->AggregateObject(txMob);
    nodeRx.Get(0)->AggregateObject(rxMob);

    std::vector<Ptr<ConstantVelocityMobilityModel>> rxMobCopies{100};
    rxMobCopies.reserve(100);

    for (uint32_t i = 0; i < 100; i++)
    {
        Ptr<ConstantVelocityMobilityModel> rxMobCopy =
            CreateObject<ConstantVelocityMobilityModel>();
        rxMobCopy->SetPosition(Vector(30.0, 0.0, 1.0));
        rxMobCopy->SetVelocity(Vector(speedMps, 0, 0));
        nodesRxOther.Get(i)->AggregateObject(rxMobCopy);
        rxMobCopies[i] = rxMobCopy;
    }

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_txAntennaElements),
        "NumRows",
        UintegerValue(m_txAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "BearingAngle",
        DoubleValue(0));

    Ptr<PhasedArrayModel> rxAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_rxAntennaElements),
        "NumRows",
        UintegerValue(m_rxAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "BearingAngle",
        DoubleValue(M_PI));

    // test if the channel matrix is correctly updated
    for (uint16_t i = 0; i < iterations; i++)
    {
        Simulator::Schedule(updatePeriod * i + NanoSeconds(1),
                            &ThreeGppChannelConsistencyTest::DoComputeConsistencyMetrics,
                            this,
                            channelModel,
                            txMob,
                            rxMob,
                            txAntenna,
                            rxAntenna,
                            &m_consistencyMetricsChannelUpdates,
                            &m_consistencyMetricsDeltasChannelUpdates);

        Simulator::Schedule(updatePeriod * i + NanoSeconds(1),
                            &ThreeGppChannelConsistencyTest::DoComputeConsistencyMetrics,
                            this,
                            channelModel,
                            txMob,
                            rxMobCopies[i],
                            txAntenna,
                            rxAntenna,
                            &m_consistencyMetricsNewChannelRealizations,
                            &m_consistencyMetricsDeltasNewChannelRealizations);
    }

    Simulator::Run();

    // compute the sample mean of the channel updates
    ChannelConsistencyMetrics metricMeanChannelUpdates =
        m_consistencyMetricsDeltasChannelUpdates.at(0).abs();
    ChannelConsistencyMetrics metricMeanNewChannelRealizations =
        m_consistencyMetricsDeltasNewChannelRealizations.at(0).abs();

    for (auto i : m_consistencyMetricsDeltasChannelUpdates)
    {
        metricMeanChannelUpdates += i.abs();
    }
    metricMeanChannelUpdates /= m_consistencyMetricsDeltasChannelUpdates.size();

    for (auto i : m_consistencyMetricsDeltasNewChannelRealizations)
    {
        metricMeanNewChannelRealizations += i.abs();
    }
    metricMeanNewChannelRealizations /= m_consistencyMetricsDeltasNewChannelRealizations.size();

    NS_TEST_ASSERT_MSG_EQ(metricMeanChannelUpdates < metricMeanNewChannelRealizations / 5,
                          true,
                          "Check that the average distances between the consistency metrics of "
                          "the consecutive channel updates "
                          " are lower than of the consecutive new channel generations.");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the ThreeGppChannelModel class.
 * It checks if the channel realizations are correctly
 * updated after a change in the number of antenna elements.
 */
class ThreeGppAntennaSetupChangedTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppAntennaSetupChangedTest();

    /**
     * Destructor
     */
    ~ThreeGppAntennaSetupChangedTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * This method is used to schedule the channel matrix computation at different
     * time instants and to check if it correctly updated
     * @param channelModel the ThreeGppChannelModel object used to generate the channel matrix
     * @param txMob the mobility model of the first node
     * @param rxMob the mobility model of the second node
     * @param txAntenna the antenna object associated to the first node
     * @param rxAntenna the antenna object associated to the second node
     * @param update whether if the channel matrix should be updated or not
     */
    void DoGetChannel(Ptr<ThreeGppChannelModel> channelModel,
                      Ptr<MobilityModel> txMob,
                      Ptr<MobilityModel> rxMob,
                      Ptr<PhasedArrayModel> txAntenna,
                      Ptr<PhasedArrayModel> rxAntenna,
                      bool update);

    Ptr<const ThreeGppChannelModel::ChannelMatrix>
        m_currentChannel;            //!< used by DoGetChannel to store the current channel matrix
    uint32_t m_txAntennaElements{4}; //!< number of rows and columns of tx antenna array
    uint32_t m_rxAntennaElements{4}; //!< number of rows and columns of rx antenna array
    uint32_t m_txPorts{1}; //!< number of horizontal and vertical ports of tx antenna array
    uint32_t m_rxPorts{1}; //!< number of horizontal and vertical ports of rx antenna array
};

ThreeGppAntennaSetupChangedTest::ThreeGppAntennaSetupChangedTest()
    : TestCase("Check if the channel realizations are correctly updated after antenna port changes "
               "during the simulation")
{
}

ThreeGppAntennaSetupChangedTest::~ThreeGppAntennaSetupChangedTest()
{
}

void
ThreeGppAntennaSetupChangedTest::DoGetChannel(Ptr<ThreeGppChannelModel> channelModel,
                                              Ptr<MobilityModel> txMob,
                                              Ptr<MobilityModel> rxMob,
                                              Ptr<PhasedArrayModel> txAntenna,
                                              Ptr<PhasedArrayModel> rxAntenna,
                                              bool update)
{
    // retrieve the channel matrix
    Ptr<const ThreeGppChannelModel::ChannelMatrix> channelMatrix =
        channelModel->GetChannel(txMob, rxMob, txAntenna, rxAntenna);

    if (m_currentChannel)
    {
        // compare the old and the new channel matrices
        NS_TEST_ASSERT_MSG_EQ((m_currentChannel->m_channel != channelMatrix->m_channel),
                              update,
                              Simulator::Now().GetMilliSeconds()
                                  << " The channel matrix is not correctly updated");
    }
    m_currentChannel = channelMatrix;
}

void
ThreeGppAntennaSetupChangedTest::DoRun()
{
    // Build the scenario for the test
    uint32_t updatePeriodMs = 100; // update period in ms

    // create the channel condition model
    Ptr<ChannelConditionModel> channelConditionModel =
        CreateObject<AlwaysLosChannelConditionModel>();

    // create the ThreeGppChannelModel object used to generate the channel matrix
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(60.0e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    channelModel->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(updatePeriodMs)));

    // create the tx and rx nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    Ptr<MobilityModel> rxMob = CreateObject<ConstantPositionMobilityModel>();
    rxMob->SetPosition(Vector(100.0, 0.0, 1.6));

    // associate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(txMob);
    nodes.Get(1)->AggregateObject(rxMob);

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_txAntennaElements),
        "NumRows",
        UintegerValue(m_txAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_txPorts),
        "NumHorizontalPorts",
        UintegerValue(m_txPorts));

    Ptr<PhasedArrayModel> rxAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_rxAntennaElements),
        "NumRows",
        UintegerValue(m_rxAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_rxPorts),
        "NumHorizontalPorts",
        UintegerValue(m_rxPorts));

    // check if the channel matrix is correctly updated

    // compute the channel matrix for the first time
    Simulator::Schedule(MilliSeconds(1),
                        &ThreeGppAntennaSetupChangedTest::DoGetChannel,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        true);

    // call GetChannel before the update period is exceeded, the channel matrix
    // should not be updated
    Simulator::Schedule(MilliSeconds(2),
                        &ThreeGppAntennaSetupChangedTest::DoGetChannel,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        false);

    // after changing the number of antenna ports, the channel matrix
    // should be recomputed
    Simulator::Schedule(MilliSeconds(3),
                        [&txAntenna]() { txAntenna->SetNumRows(txAntenna->GetNumRows() + 1); });
    Simulator::Schedule(MilliSeconds(4),
                        &ThreeGppAntennaSetupChangedTest::DoGetChannel,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        true);

    // after recomputing it once, the channel matrix should be cached
    Simulator::Schedule(MilliSeconds(5),
                        &ThreeGppAntennaSetupChangedTest::DoGetChannel,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        false);

    // after recomputing it once, the channel matrix should be cached
    Simulator::Schedule(MilliSeconds(6),
                        [&rxAntenna]() { rxAntenna->SetNumRows(rxAntenna->GetNumRows() + 1); });
    Simulator::Schedule(MilliSeconds(7),
                        &ThreeGppAntennaSetupChangedTest::DoGetChannel,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        true);

    // after recomputing it once, the channel matrix should be cached
    Simulator::Schedule(MilliSeconds(8),
                        &ThreeGppAntennaSetupChangedTest::DoGetChannel,
                        this,
                        channelModel,
                        txMob,
                        rxMob,
                        txAntenna,
                        rxAntenna,
                        false);

    Simulator::Run();
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 * @brief A structure that holds the parameters for the function
 * CheckLongTermUpdate. In this way the problem with the limited
 * number of parameters of method Schedule is avoided.
 */
struct CheckLongTermUpdateParams
{
    Ptr<ThreeGppSpectrumPropagationLossModel>
        lossModel; //!< the ThreeGppSpectrumPropagationLossModel object used to compute the rx PSD
    Ptr<SpectrumSignalParameters> txParams; //!< the params of the tx signal
    Ptr<MobilityModel> txMob;               //!< the mobility model of the tx device
    Ptr<MobilityModel> rxMob;               //!< the mobility model of the rx device
    Ptr<SpectrumValue> rxPsdOld;            //!< the previously received PSD
    Ptr<const ComplexMatrixArray>
        rxSpectrumChannelMatrix;     //!< the spectrum channel matrix of the received signal
    Ptr<PhasedArrayModel> txAntenna; //!< the antenna array of the tx device
    Ptr<PhasedArrayModel> rxAntenna; //!< the antenna array of the rx device
};

/**
 * @ingroup spectrum-tests
 *
 * Test case for the large bandwidth and large antenna array modeling of
 * TR 38.901 Sec. 7.6.2.2. The same link is generated with and without the
 * modeling from identical RNG streams, so the cluster-level steps (delays,
 * powers, mean angles) coincide, and the expanded per-ray taps are checked
 * against them:
 * 1) the number of rays per cluster follows Equation (7.6-8), including the
 *    lower bound of 20 and the MaxRaysPerCluster cap;
 * 2) every cluster is expanded into one single-ray tap per ray, with no
 *    sub-cluster mapping;
 * 3) the ray delays are within [0, 2 cDS] of the cluster delay and the
 *    earliest ray sits at the cluster delay;
 * 4) the ray angle offsets are within +-2 intra-cluster spreads of the
 *    cluster mean angles, Equation (7.6-5);
 * 5) the ray powers follow Equation (7.6-6) and sum to the cluster power.
 */
class ThreeGppLargeBandwidthModelingTest : public TestCase
{
  public:
    /// Configuration of one test case.
    struct Config
    {
        std::string scenario{"RMa"};    //!< 3GPP scenario
        uint32_t columns{1};            //!< columns of the multi-element array
        uint32_t rows{1};               //!< rows of the multi-element array
        double downtiltDeg{0.0};        //!< downtilt of the multi-element array in degrees
        uint32_t expectedRaysBw{20};    //!< ray count of the bandwidth term of (7.6-8) to yield
        uint8_t maxRaysPerCluster{255}; //!< the MaxRaysPerCluster attribute
        /**
         * Place the multi-element array at the rx end (the higher node id) instead
         * of the tx end; the ray count must not change, since (7.6-8) uses the
         * maximum aperture over both ends.
         */
        bool largeArrayAtRx{false};
    };

    /**
     * Constructor
     * @param config the test case configuration
     */
    ThreeGppLargeBandwidthModelingTest(const Config& config);

  private:
    void DoRun() override;

    /**
     * Difference between two angles in degrees, wrapped to [-180, 180).
     * @param a the first angle
     * @param b the second angle
     * @return a - b wrapped
     */
    static double AngleDiff(double a, double b);

    Config m_config; //!< test case configuration
};

ThreeGppLargeBandwidthModelingTest::ThreeGppLargeBandwidthModelingTest(const Config& config)
    : TestCase("Check the large bandwidth modeling of TR 38.901 Sec. 7.6.2.2, " + config.scenario +
               ", array " + std::to_string(config.columns) + "x" + std::to_string(config.rows) +
               ", downtilt " + std::to_string(static_cast<int>(config.downtiltDeg)) +
               " deg, expectedRaysBw=" + std::to_string(config.expectedRaysBw) +
               ", maxRaysPerCluster=" + std::to_string(config.maxRaysPerCluster) +
               (config.largeArrayAtRx ? ", array at rx" : "")),
      m_config(config)
{
}

double
ThreeGppLargeBandwidthModelingTest::AngleDiff(double a, double b)
{
    return std::fmod(a - b + 540.0, 360.0) - 180.0;
}

void
ThreeGppLargeBandwidthModelingTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    // NLOS keeps the cluster delays unscaled and the LOS ray out of the first tap.
    NodeContainer nodes;
    nodes.Create(2);
    Ptr<MobilityModel> aMob = CreateObject<ConstantPositionMobilityModel>();
    aMob->SetPosition(Vector(0.0, 0.0, m_config.scenario == "RMa" ? 35.0 : 25.0));
    nodes.Get(0)->AggregateObject(aMob);
    Ptr<MobilityModel> bMob = CreateObject<ConstantPositionMobilityModel>();
    bMob->SetPosition(Vector(80.0, 30.0, 1.5));
    nodes.Get(1)->AggregateObject(bMob);

    auto makeAntenna = [this](bool multiElement) {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(multiElement ? m_config.columns : 1),
            "NumRows",
            UintegerValue(multiElement ? m_config.rows : 1),
            "DowntiltAngle",
            DoubleValue(multiElement ? DegreesToRadians(m_config.downtiltDeg) : 0.0),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };
    // PhasedArrayModel tracks per-pair channel state, so each channel model
    // gets its own antenna pair of the same geometry.
    Ptr<PhasedArrayModel> aAntennaPlain = makeAntenna(!m_config.largeArrayAtRx);
    Ptr<PhasedArrayModel> bAntennaPlain = makeAntenna(m_config.largeArrayAtRx);
    Ptr<PhasedArrayModel> aAntenna = makeAntenna(!m_config.largeArrayAtRx);
    Ptr<PhasedArrayModel> bAntenna = makeAntenna(m_config.largeArrayAtRx);

    Ptr<ChannelConditionModel> condModel = CreateObject<NeverLosChannelConditionModel>();
    auto makeModel = [&](bool largeBandwidth, double bandwidth) {
        Ptr<ThreeGppChannelModel> model = CreateObject<ThreeGppChannelModel>();
        model->SetAttribute("Frequency", DoubleValue(3.5e9));
        model->SetAttribute("Scenario", StringValue(m_config.scenario));
        model->SetAttribute("ChannelConditionModel", PointerValue(condModel));
        model->SetAttribute("LargeBandwidthArrayModeling", BooleanValue(largeBandwidth));
        model->SetAttribute("ChannelBandwidth", DoubleValue(bandwidth));
        model->SetAttribute("MaxRaysPerCluster", UintegerValue(m_config.maxRaysPerCluster));
        model->AssignStreams(100);
        return model;
    };

    // The cluster-level steps 5-7 draw from the same streams before the two
    // models diverge, so the plain model provides the cluster delays, powers
    // and mean angles the expanded taps must be checked against.
    Ptr<ThreeGppChannelModel> plainModel = makeModel(false, 0.0);
    plainModel->GetChannel(aMob, bMob, aAntennaPlain, bAntennaPlain);
    const auto plain = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        plainModel->GetParams(aMob, bMob));
    NS_TEST_ASSERT_MSG_NE(plain, nullptr, "Channel params not found for the plain link");
    const auto table =
        plainModel->GetThreeGppTable(aMob, bMob, condModel->GetChannelCondition(aMob, bMob));
    const double cDS = table->m_cDS;
    const double cASA = table->m_cASA;
    const double cASD = table->m_cASD;
    const double cZSA = table->m_cZSA;
    const double cZSD = 0.375 * std::pow(10.0, table->m_uLgZSD); // (7.6-7)
    const uint16_t nClusters = plain->m_reducedClusterNumber;

    // Bandwidth chosen so the delay-resolution term of (7.6-8), ceil(2 cDS B),
    // equals expectedRaysBw (2 cDS B is set just below the integer to avoid
    // rounding to the next one).
    const double bandwidth = (m_config.expectedRaysBw - 0.2) / (2.0 * cDS);
    const double mT = std::ceil(2.0 * cDS * bandwidth);
    NS_TEST_ASSERT_MSG_EQ(mT, m_config.expectedRaysBw, "Bandwidth term of (7.6-8)");
    // Angle-resolution terms of (7.6-8) for half-wavelength spaced elements: the
    // apertures are the panel extents, (columns - 1) / 2 and (rows - 1) / 2
    // wavelengths, whatever the downtilt of the panel.
    const double dHOverLambda = 0.5 * (m_config.columns - 1);
    const double dVOverLambda = 0.5 * (m_config.rows - 1);
    const double mAod = std::max(std::ceil(2.0 * cASD * M_PI * dHOverLambda / 180.0), 1.0);
    const double mZod = std::max(std::ceil(2.0 * cZSD * M_PI * dVOverLambda / 180.0), 1.0);
    const uint32_t expectedRays =
        std::min<uint32_t>(std::max<uint32_t>(mT * mAod * mZod, 20), m_config.maxRaysPerCluster);

    Ptr<ThreeGppChannelModel> lbModel = makeModel(true, bandwidth);
    const auto channelMatrix = lbModel->GetChannel(aMob, bMob, aAntenna, bAntenna);
    const auto lb = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        lbModel->GetParams(aMob, bMob));
    NS_TEST_ASSERT_MSG_NE(lb, nullptr, "Channel params not found for the large bandwidth link");

    // 1) and 2): one single-ray tap per (cluster, ray), no sub-clusters.
    const uint32_t numTaps = expectedRays * nClusters;
    NS_TEST_ASSERT_MSG_EQ(+lb->m_numRaysPerCluster, 1, "Each tap should hold a single ray");
    NS_TEST_ASSERT_MSG_EQ(+lb->m_reducedClusterNumber, numTaps, "Number of taps, (7.6-8)");
    NS_TEST_ASSERT_MSG_EQ(lb->m_delay.size(), numTaps, "Number of tap delays");
    NS_TEST_ASSERT_MSG_EQ(lb->m_clusterPower.size(), numTaps, "Number of tap powers");
    NS_TEST_ASSERT_MSG_EQ(lb->m_rayAoaRadian.size(), numTaps, "Number of tap ray angles");
    NS_TEST_ASSERT_MSG_EQ(channelMatrix->m_channel.GetNumPages(),
                          numTaps,
                          "The channel matrix should have one page per tap, no sub-clusters");
    if (lb->m_delay.size() != numTaps || lb->m_clusterPower.size() != numTaps ||
        lb->m_rayAoaRadian.size() != numTaps || lb->m_angle[0].size() != numTaps)
    {
        // The per-tap checks below index the taps by the expected count.
        return;
    }

    for (uint16_t n = 0; n < nClusters; n++)
    {
        const double clusterDelay = plain->m_delay[n];
        const double clusterPower = plain->m_clusterPower[n];
        double minRayDelay = std::numeric_limits<double>::max();
        double maxRayDelay = 0.0;
        double powerSum = 0.0;
        // Ray powers of (7.6-6) relative to the first ray of the cluster.
        double refPower = 0.0;
        double refLaw = 0.0;
        for (uint32_t m = 0; m < expectedRays; m++)
        {
            const uint32_t tap = n * expectedRays + m;
            const double rayDelay = lb->m_delay[tap] - clusterDelay;
            minRayDelay = std::min(minRayDelay, rayDelay);
            maxRayDelay = std::max(maxRayDelay, rayDelay);
            powerSum += lb->m_clusterPower[tap];

            // 4): offsets of (7.6-5) recovered from the tap angles, in units of
            // the intra-cluster spreads, must lie in [-2, 2].
            // A ray that crosses the zenith or the nadir continues on the opposite azimuth;
            // the azimuth offsets alone are far below 90 degrees.
            auto offsets = [&](auto azimuth, auto zenith) {
                double az = lb->m_angle[azimuth][tap];
                double zen = lb->m_angle[zenith][tap];
                if (std::abs(AngleDiff(az, plain->m_angle[azimuth][n])) > 90.0)
                {
                    az += 180.0;
                    zen = plain->m_angle[zenith][n] < 90.0 ? -zen : 360.0 - zen;
                }
                return std::make_pair(AngleDiff(az, plain->m_angle[azimuth][n]),
                                      AngleDiff(zen, plain->m_angle[zenith][n]));
            };
            const auto [diffAoa, diffZoa] =
                offsets(ThreeGppChannelModel::AOA_INDEX, ThreeGppChannelModel::ZOA_INDEX);
            const auto [diffAod, diffZod] =
                offsets(ThreeGppChannelModel::AOD_INDEX, ThreeGppChannelModel::ZOD_INDEX);
            const double alphaAoa = diffAoa / cASA;
            const double alphaAod = diffAod / cASD;
            const double alphaZoa = diffZoa / cZSA;
            const double alphaZod = diffZod / cZSD;
            for (double alpha : {alphaAoa, alphaAod, alphaZoa, alphaZod})
            {
                NS_TEST_ASSERT_MSG_LT_OR_EQ(std::abs(alpha),
                                            2.0 + 1e-9,
                                            "Ray angle offset of (7.6-5) out of range, cluster "
                                                << +n << " ray " << m);
            }
            NS_TEST_ASSERT_MSG_EQ_TOL(
                lb->m_rayAoaRadian[tap][0],
                DegreesToRadians(lb->m_angle[ThreeGppChannelModel::AOA_INDEX][tap]),
                1e-9,
                "Tap ray AOA should match the tap angle");

            // 5): Equation (7.6-6).
            const double law = std::exp(-rayDelay / cDS) *
                               std::exp(-M_SQRT2 * std::abs(alphaAoa) / cASA) *
                               std::exp(-M_SQRT2 * std::abs(alphaAod) / cASD) *
                               std::exp(-M_SQRT2 * std::abs(alphaZoa) / cZSA) *
                               std::exp(-M_SQRT2 * std::abs(alphaZod) / cZSD);
            if (m == 0)
            {
                refPower = lb->m_clusterPower[tap];
                refLaw = law;
                continue;
            }
            NS_TEST_ASSERT_MSG_EQ_TOL(lb->m_clusterPower[tap] / refPower,
                                      law / refLaw,
                                      1e-6 * law / refLaw,
                                      "Ray power ratio of (7.6-6), cluster " << +n << " ray " << m);
        }
        // 3): ray delays relative to the cluster delay.
        NS_TEST_ASSERT_MSG_EQ_TOL(minRayDelay,
                                  0.0,
                                  1e-15,
                                  "The earliest ray of cluster "
                                      << +n << " should sit at the cluster delay");
        NS_TEST_ASSERT_MSG_LT_OR_EQ(maxRayDelay,
                                    2.0 * cDS,
                                    "Ray delays of cluster " << +n << " exceed 2 cDS");
        NS_TEST_ASSERT_MSG_GT(maxRayDelay, 0.0, "Rays of cluster " << +n << " are not spread");
        // 5): the ray powers sum to the cluster power.
        NS_TEST_ASSERT_MSG_EQ_TOL(powerSum,
                                  clusterPower,
                                  1e-9 * clusterPower,
                                  "Ray powers of cluster " << +n << " should sum to its power");
    }
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the cross-polarization power ratios of TR 38.901 Step 9: the
 * ratios of the generated rays, in dB, must follow the normal distribution
 * with the mean and standard deviation of Table 7.5-6, which are given in dB.
 */
class ThreeGppXprDistributionTest : public TestCase
{
  public:
    ThreeGppXprDistributionTest();

  private:
    void DoRun() override;
};

ThreeGppXprDistributionTest::ThreeGppXprDistributionTest()
    : TestCase("Check the dB distribution of the 3GPP cross-polarization power ratios")
{
}

void
ThreeGppXprDistributionTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    Ptr<ChannelConditionModel> condModel = CreateObject<NeverLosChannelConditionModel>();
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(condModel));

    NodeContainer nodes;
    nodes.Create(2);
    Ptr<MobilityModel> aMob = CreateObject<ConstantPositionMobilityModel>();
    aMob->SetPosition(Vector(0.0, 0.0, 25.0));
    nodes.Get(0)->AggregateObject(aMob);
    Ptr<MobilityModel> bMob = CreateObject<ConstantPositionMobilityModel>();
    bMob->SetPosition(Vector(70.0, 20.0, 1.5));
    nodes.Get(1)->AggregateObject(bMob);

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };
    Ptr<PhasedArrayModel> aAntenna = makeAntenna();
    Ptr<PhasedArrayModel> bAntenna = makeAntenna();

    channelModel->GetChannel(aMob, bMob, aAntenna, bAntenna);
    const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channelModel->GetParams(aMob, bMob));
    NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");
    const auto table =
        channelModel->GetThreeGppTable(aMob, bMob, condModel->GetChannelCondition(aMob, bMob));

    // Sample moments of the ratios in dB over all rays of all clusters.
    double sum = 0.0;
    double sum2 = 0.0;
    uint32_t count = 0;
    for (const auto& clusterXpr : params->m_crossPolarizationPowerRatios)
    {
        for (double xpr : clusterXpr)
        {
            const double xprDb = 10.0 * std::log10(xpr);
            sum += xprDb;
            sum2 += xprDb * xprDb;
            count++;
        }
    }
    NS_TEST_ASSERT_MSG_GT_OR_EQ(count, 200, "Too few rays to estimate the XPR distribution");
    const double mean = sum / count;
    const double std = std::sqrt(sum2 / count - mean * mean);
    // The standard errors of the mean and standard deviation estimates are
    // sigma / sqrt(n) and sigma / sqrt(2 n); the tolerances are about four
    // standard errors for the smallest Table 7.5-6 sigma.
    NS_TEST_ASSERT_MSG_EQ_TOL(mean,
                              table->m_uXpr,
                              4.0 * table->m_sigXpr / std::sqrt(count),
                              "XPR mean in dB should match the Table 7.5-6 mean");
    NS_TEST_ASSERT_MSG_EQ_TOL(std,
                              table->m_sigXpr,
                              4.0 * table->m_sigXpr / std::sqrt(2.0 * count),
                              "XPR standard deviation in dB should match Table 7.5-6");
}

/**
 * Check that the angles of a cluster take their signs independently (TR 38.901 Step 7).
 *
 * @param links the parameters of links whose terminals see the site under one zenith
 * @param siteAzimuthDeg the azimuth of the terminal of each link, seen from the site, in degrees
 * @return the largest absolute correlation between the signs of the offsets of two of the four
 *         angles of a cluster
 */
static double
GetMaxClusterAngleSignCorrelation(
    const std::vector<Ptr<const ThreeGppChannelModel::ThreeGppChannelParams>>& links,
    const std::vector<double>& siteAzimuthDeg)
{
    // One row per cluster. The zenith offsets are taken from the median, which removes the
    // direct direction and the ZOD offset, common to all the links.
    std::array<std::vector<double>, 4> offsets;
    for (size_t l = 0; l < links.size(); ++l)
    {
        for (size_t c = 0; c < links[l]->m_reducedClusterNumber; ++c)
        {
            for (auto dir : {MatrixBasedChannelModel::AOA_INDEX,
                             MatrixBasedChannelModel::ZOA_INDEX,
                             MatrixBasedChannelModel::AOD_INDEX,
                             MatrixBasedChannelModel::ZOD_INDEX})
            {
                double offset = links[l]->m_angle[dir][c];
                if (dir == MatrixBasedChannelModel::AOA_INDEX)
                {
                    offset -= siteAzimuthDeg[l] + 180.0;
                }
                else if (dir == MatrixBasedChannelModel::AOD_INDEX)
                {
                    offset -= siteAzimuthDeg[l];
                }
                offsets[dir].push_back(offset - 360.0 * std::round(offset / 360.0));
            }
        }
    }
    std::array<double, 4> median;
    for (size_t dir = 0; dir < 4; ++dir)
    {
        auto sorted = offsets[dir];
        std::ranges::nth_element(sorted, sorted.begin() + sorted.size() / 2);
        median[dir] = sorted[sorted.size() / 2];
    }
    double largest = 0.0;
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t j = i + 1; j < 4; ++j)
        {
            double sum = 0.0;
            for (size_t c = 0; c < offsets[i].size(); ++c)
            {
                sum += (offsets[i][c] > median[i]) == (offsets[j][c] > median[j]) ? 1.0 : -1.0;
            }
            largest = std::max(largest, std::abs(sum / offsets[i].size()));
        }
    }
    return largest;
}

/**
 * @ingroup spectrum-tests
 *
 * TR 38.901 Step 7 gives each angle of a cluster a random sign of its own. With one sign for
 * the four angles, the clusters on one side of the direct direction are also the ones above
 * it, and the channel of an NLOS terminal depends on the side of the array it is on.
 */
class ThreeGppClusterAngleSignTest : public TestCase
{
  public:
    /**
     * Constructor
     *
     * @param spatialConsistency whether the signs come from the fields of TR 38.901 Sec. 7.6.3.1
     */
    ThreeGppClusterAngleSignTest(bool spatialConsistency);

  private:
    void DoRun() override;

    bool m_spatialConsistency; ///< whether the signs come from the spatial fields
};

ThreeGppClusterAngleSignTest::ThreeGppClusterAngleSignTest(bool spatialConsistency)
    : TestCase(std::string("The four angles of a cluster take independent signs, ") +
               (spatialConsistency ? "drawn from the spatial fields" : "drawn per link")),
      m_spatialConsistency(spatialConsistency)
{
}

void
ThreeGppClusterAngleSignTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    auto channelModel = CreateObjectWithAttributes<ThreeGppChannelModel>(
        "Frequency",
        DoubleValue(4e9),
        "Scenario",
        StringValue("UMa"),
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<NeverLosChannelConditionModel>(
            "InterUeSpatialConsistency",
            BooleanValue(m_spatialConsistency))));
    auto antenna = CreateObjectWithAttributes<UniformPlanarArray>("NumColumns",
                                                                  UintegerValue(1),
                                                                  "NumRows",
                                                                  UintegerValue(1));
    auto site = CreateObject<ConstantPositionMobilityModel>();
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    CreateObject<Node>()->AggregateObject(site);

    // The terminals are on a ring, further apart than the correlation distance of the fields
    const size_t numTerminals = 120;
    std::vector<Ptr<const ThreeGppChannelModel::ThreeGppChannelParams>> links;
    std::vector<double> azimuthDeg;
    std::vector<Ptr<Node>> nodes;
    for (size_t t = 0; t < numTerminals; ++t)
    {
        const double azimuth = 2.0 * M_PI * t / numTerminals;
        auto terminal = CreateObject<ConstantPositionMobilityModel>();
        terminal->SetPosition(Vector(1000.0 * cos(azimuth), 1000.0 * sin(azimuth), 1.5));
        nodes.push_back(CreateObject<Node>());
        nodes.back()->AggregateObject(terminal);
        channelModel->GetChannel(site, terminal, antenna, antenna);
        links.push_back(DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channelModel->GetParams(site, terminal)));
        azimuthDeg.push_back(RadiansToDegrees(azimuth));
    }
    // About 2300 clusters: the standard error of the correlation is 0.02
    NS_TEST_EXPECT_MSG_LT(GetMaxClusterAngleSignCorrelation(links, azimuthDeg),
                          0.1,
                          "two angles of a cluster share their sign");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * The NLOS channel of an array steered to a terminal has the same mean gain on both sides of
 * the boresight. The imbalance is the largest behind the array, where the clusters that reach
 * the front of it carry the power.
 */
class ThreeGppNlosBeamSymmetryTest : public TestCase
{
  public:
    ThreeGppNlosBeamSymmetryTest();

  private:
    void DoRun() override;
};

ThreeGppNlosBeamSymmetryTest::ThreeGppNlosBeamSymmetryTest()
    : TestCase("The NLOS gain of a steered array is the same left and right of the boresight")
{
}

void
ThreeGppNlosBeamSymmetryTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    auto channelModel = CreateObjectWithAttributes<ThreeGppChannelModel>(
        "Frequency",
        DoubleValue(4e9),
        "Scenario",
        StringValue("UMa"),
        "ChannelConditionModel",
        PointerValue(CreateObject<NeverLosChannelConditionModel>()));
    auto array = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(8),
        "NumRows",
        UintegerValue(8),
        "AntennaElement",
        PointerValue(CreateObject<ThreeGppAntennaModel>()));
    auto terminalAntenna = CreateObjectWithAttributes<UniformPlanarArray>("NumColumns",
                                                                          UintegerValue(1),
                                                                          "NumRows",
                                                                          UintegerValue(1));
    auto site = CreateObject<ConstantPositionMobilityModel>();
    site->SetPosition(Vector(0.0, 0.0, 1.5));
    CreateObject<Node>()->AggregateObject(site);

    const size_t numDraws = 500;
    std::vector<Ptr<Node>> nodes;
    // Mean gain, in dB, of the array steered to a terminal at the given azimuth
    auto meanGain = [&](double azimuth) {
        const Vector direction(cos(azimuth), sin(azimuth), 0.0);
        double sum = 0.0;
        for (size_t draw = 0; draw < numDraws; ++draw)
        {
            auto terminal = CreateObject<ConstantPositionMobilityModel>();
            terminal->SetPosition(Vector(30.0 * direction.x, 30.0 * direction.y, 1.5));
            nodes.push_back(CreateObject<Node>());
            nodes.back()->AggregateObject(terminal);
            const auto matrix =
                channelModel->GetChannel(site, terminal, array, terminalAntenna)->m_channel;
            double power = 0.0;
            for (size_t cluster = 0; cluster < matrix.GetNumPages(); ++cluster)
            {
                std::complex<double> sumElements;
                for (size_t e = 0; e < array->GetNumElems(); ++e)
                {
                    const Vector loc = array->GetElementLocation(e);
                    const double phase = -2.0 * M_PI * (direction.x * loc.x + direction.y * loc.y);
                    sumElements += matrix(0, e, cluster) * std::polar(1.0, phase);
                }
                power += std::norm(sumElements);
            }
            sum += 10.0 * std::log10(power);
        }
        return sum / numDraws;
    };
    const double azimuth = DegreesToRadians(105.0);
    // The standard error of the difference is about 0.3 dB; one sign for the four angles of a
    // cluster makes it several dB.
    NS_TEST_EXPECT_MSG_EQ_TOL(meanGain(azimuth),
                              meanGain(-azimuth),
                              1.5,
                              "the gain depends on the side of the array");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the ThreeGppSpectrumPropagationLossModelTest class.
 * 1) checks if the long term components for the direct and the reverse link
 *    are the same
 * 2) checks if the long term component is updated when changing the beamforming
 *    vectors
 * 3) checks if the long term is updated when changing the channel matrix
 */
class ThreeGppSpectrumPropagationLossModelTest : public TestCase
{
  public:
    /**
     * Constructor
     * @param txAntennaElements the number of rows and columns of the antenna array of the
     * transmitter
     * @param rxAntennaElements the number of rows and columns of the antenna array of
     * the receiver
     * @param txPorts the number of vertical and horizontal ports of the antenna array
     * of the transmitter
     * @param rxPorts the number of vertical and horizontal ports of the antenna
     * array of the receiver
     */
    ThreeGppSpectrumPropagationLossModelTest(uint32_t txAntennaElements = 4,
                                             uint32_t rxAntennaElements = 4,
                                             uint32_t txPorts = 1,
                                             uint32_t rxPorts = 1);
    /**
     * Destructor
     */
    ~ThreeGppSpectrumPropagationLossModelTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * Perform beamforming from this node towards the other node
     * @param thisMob the mobility model of this device
     * @param thisAntenna the antenna object associated to thisDevice
     * @param otherMob the mobility model of the other device
     * @param otherAntenna the antenna array object of to otherDevice
     */
    void DoBeamforming(Ptr<MobilityModel> thisMob,
                       Ptr<PhasedArrayModel> thisAntenna,
                       Ptr<MobilityModel> otherMob,
                       Ptr<PhasedArrayModel> otherAntenna);

    /**
     *  Test of the long-term component is correctly updated when the positions and beamforming
     * change
     * @param params a structure that contains the set of parameters needed by
     * CheckUpdateAfterChangingPositionsAndBeamforming in order to perform calculations
     */
    void CheckUpdateAfterChangingPositionsAndBeamforming(const CheckLongTermUpdateParams& params);

    /**
     * Test of the long-term component is correctly updated when the update period expires.
     * This function slightly moves the position of the tx node to allow the update to be performed.
     * @param params a structure that contains the set of parameters needed by CheckLongTermUpdate
     * in order to perform calculations
     */
    void CheckLongTermUpdate(CheckLongTermUpdateParams& params);

    uint32_t m_txAntennaElements{4}; //!< number of rows and columns of tx antenna array
    uint32_t m_rxAntennaElements{4}; //!< number of rows and columns of rx antenna array
    uint32_t m_txPorts{1}; //!< number of horizontal and vertical ports of tx antenna array
    uint32_t m_rxPorts{1}; //!< number of horizontal and vertical ports of rx antenna array
    //! used as the input for the long-term update check after the update period expires
    Ptr<SpectrumSignalParameters> m_rxParamsOld;
};

ThreeGppSpectrumPropagationLossModelTest::ThreeGppSpectrumPropagationLossModelTest(
    uint32_t txAntennaElements,
    uint32_t rxAntennaElements,
    uint32_t txPorts,
    uint32_t rxPorts)
    : TestCase("Test case for the ThreeGppSpectrumPropagationLossModel class")
{
    m_txAntennaElements = txAntennaElements;
    m_rxAntennaElements = rxAntennaElements;
    m_txPorts = txPorts;
    m_rxPorts = rxPorts;
}

ThreeGppSpectrumPropagationLossModelTest::~ThreeGppSpectrumPropagationLossModelTest()
{
}

void
ThreeGppSpectrumPropagationLossModelTest::DoBeamforming(Ptr<MobilityModel> thisMob,
                                                        Ptr<PhasedArrayModel> thisAntenna,
                                                        Ptr<MobilityModel> otherMob,
                                                        Ptr<PhasedArrayModel> otherAntenna)
{
    Vector aPos = thisMob->GetPosition();
    Vector bPos = otherMob->GetPosition();

    // compute the azimuth and the elevation angles
    Angles completeAngle(bPos, aPos);

    PhasedArrayModel::ComplexVector antennaWeights =
        thisAntenna->GetBeamformingVector(completeAngle);
    thisAntenna->SetBeamformingVector(antennaWeights);
}

void
ThreeGppSpectrumPropagationLossModelTest::CheckUpdateAfterChangingPositionsAndBeamforming(
    const CheckLongTermUpdateParams& params)
{
    // Reciprocity check: evaluate reverse direction after changing positions/beamforming.
    auto rxPsdNewParams =
        params.lossModel->DoCalcRxPowerSpectralDensity(params.txParams,
                                                       params.rxMob,
                                                       params.txMob,
                                                       params.rxAntenna,
                                                       params.txAntenna,
                                                       params.rxAntenna->GetBeamformingVector(),
                                                       params.txAntenna->GetBeamformingVector());

    NS_TEST_ASSERT_MSG_EQ((*params.rxPsdOld == *rxPsdNewParams->psd),
                          false,
                          "Changing the positions and BF vectors the rx PSD does not change");

    NS_TEST_ASSERT_MSG_EQ(
        (*params.rxSpectrumChannelMatrix == *rxPsdNewParams->spectrumChannelMatrix),
        false,
        "Changing the BF should change de frequency domain channel matrix");

    m_rxParamsOld = rxPsdNewParams;
}

void
ThreeGppSpectrumPropagationLossModelTest::CheckLongTermUpdate(CheckLongTermUpdateParams& params)
{
    // we need to slightly move the node to allow the channel to be updated upon the update period,
    // but less than 1 meter, which would trigger new channel generation
    params.txMob->SetPosition(Vector(params.txMob->GetPosition().x + 0.1,
                                     params.txMob->GetPosition().y,
                                     params.txMob->GetPosition().z));

    auto rxPsdNewParams =
        params.lossModel->DoCalcRxPowerSpectralDensity(params.txParams,
                                                       params.txMob,
                                                       params.rxMob,
                                                       params.txAntenna,
                                                       params.rxAntenna,
                                                       params.txAntenna->GetBeamformingVector(),
                                                       params.rxAntenna->GetBeamformingVector());
    NS_TEST_ASSERT_MSG_EQ((*m_rxParamsOld->psd == *rxPsdNewParams->psd),
                          false,
                          "The long term is not updated when the channel matrix is recomputed");
}

void
ThreeGppSpectrumPropagationLossModelTest::DoRun()
{
    // Build the scenario for the test
    Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod", TimeValue(MilliSeconds(100)));

    // create the ChannelConditionModel object to be used to retrieve the
    // channel condition
    Ptr<ChannelConditionModel> condModel = CreateObject<AlwaysLosChannelConditionModel>();

    // create the ThreeGppSpectrumPropagationLossModel object, set frequency,
    // scenario and channel condition model to be used
    Ptr<ThreeGppSpectrumPropagationLossModel> lossModel =
        CreateObject<ThreeGppSpectrumPropagationLossModel>();
    lossModel->SetChannelModelAttribute("Frequency", DoubleValue(2.4e9));
    lossModel->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    lossModel->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(condModel)); // create the ThreeGppChannelModel object used to generate the
                                  // channel matrix

    // create the tx and rx nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    Ptr<MobilityModel> rxMob = CreateObject<ConstantPositionMobilityModel>();
    rxMob->SetPosition(
        Vector(15.0, 0.0, 10.0)); // in this position the channel condition is always LOS

    // associate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(txMob);
    nodes.Get(1)->AggregateObject(rxMob);

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_txAntennaElements),
        "NumRows",
        UintegerValue(m_txAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_txPorts),
        "NumHorizontalPorts",
        UintegerValue(m_txPorts));

    Ptr<PhasedArrayModel> rxAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(m_rxAntennaElements),
        "NumRows",
        UintegerValue(m_rxAntennaElements),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(m_rxPorts),
        "NumHorizontalPorts",
        UintegerValue(m_rxPorts));

    // set the beamforming vectors
    DoBeamforming(txMob, txAntenna, rxMob, rxAntenna);
    DoBeamforming(rxMob, rxAntenna, txMob, txAntenna);

    // create the tx psd
    SpectrumValue5MhzFactory sf;
    double txPower = 0.1; // Watts
    uint32_t channelNumber = 1;
    Ptr<SpectrumValue> txPsd = sf.CreateTxPowerSpectralDensity(txPower, channelNumber);
    Ptr<SpectrumSignalParameters> txParams = Create<SpectrumSignalParameters>();
    txParams->psd = txPsd->Copy();

    // compute the rx psd
    auto rxParamsOld = lossModel->DoCalcRxPowerSpectralDensity(txParams,
                                                               txMob,
                                                               rxMob,
                                                               txAntenna,
                                                               rxAntenna,
                                                               txAntenna->GetBeamformingVector(),
                                                               rxAntenna->GetBeamformingVector());

    // 1) check reciprocity: rx PSD is equal for both the direct and the reverse channel
    auto rxParamsNew = lossModel->DoCalcRxPowerSpectralDensity(txParams,
                                                               rxMob,
                                                               txMob,
                                                               rxAntenna,
                                                               txAntenna,
                                                               rxAntenna->GetBeamformingVector(),
                                                               txAntenna->GetBeamformingVector());
    if ((rxParamsOld->spectrumChannelMatrix->GetNumCols() ==
         rxParamsNew->spectrumChannelMatrix->GetNumCols()) &&
        (rxParamsOld->spectrumChannelMatrix->GetNumRows() ==
         rxParamsNew->spectrumChannelMatrix->GetNumRows()) &&
        (rxParamsOld->spectrumChannelMatrix->GetNumCols() == 1) &&
        (rxParamsOld->spectrumChannelMatrix->GetNumRows() == 1))
    {
        // this is only really true in case of SISO (1x1 non-polarized port array)
        const auto& oldValues = rxParamsOld->psd->GetValues();
        const auto& newValues = rxParamsNew->psd->GetValues();

        NS_TEST_ASSERT_MSG_EQ(oldValues.size(),
                              newValues.size(),
                              "The long term for the direct and the reverse channel are different");
        for (size_t i = 0; i < oldValues.size(); i++)
        {
            NS_TEST_ASSERT_MSG_EQ_TOL(
                oldValues.at(i),
                newValues.at(i),
                1e-9,
                "The long term for the direct and the reverse channel are different");
        }
    }

    // 2) check if the long term is updated when changing the BF vector
    // change the position of the rx device and recompute the beamforming vectors
    rxMob->SetPosition(Vector(10.0, 5.0, 10.0));
    PhasedArrayModel::ComplexVector txBfVector = txAntenna->GetBeamformingVector();
    txBfVector[0] = std::complex<double>(0.0, 0.0);
    txAntenna->SetBeamformingVector(txBfVector);
    CheckLongTermUpdateParams paramsPositionUpdate{lossModel,
                                                   txParams,
                                                   rxMob,
                                                   txMob,
                                                   rxParamsOld->psd,
                                                   rxParamsOld->spectrumChannelMatrix,
                                                   rxAntenna,
                                                   txAntenna};
    Simulator::Schedule(
        MilliSeconds(50),
        &ThreeGppSpectrumPropagationLossModelTest::CheckUpdateAfterChangingPositionsAndBeamforming,
        this,
        paramsPositionUpdate);

    // 3) check if the long term is updated when the channel matrix is recomputed
    CheckLongTermUpdateParams params{lossModel,
                                     txParams,
                                     txMob,
                                     rxMob,
                                     rxParamsOld->psd,
                                     rxParamsOld->spectrumChannelMatrix,
                                     txAntenna,
                                     rxAntenna};
    Simulator::Schedule(MilliSeconds(151),
                        &ThreeGppSpectrumPropagationLossModelTest::CheckLongTermUpdate,
                        this,
                        params);

    Simulator::Run();
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case that test the correct use of the multi-port antennas in spectrum.
 * The test does the following:
 * 1) Generates a time domain channel matrix of a fixed size
 * (num gNB elements = 32 (4x8), num UE elements = 16 (4x4), num Clusters).
 * This matrix is called channelMatrixM0.
 * 2) Divides gNB antenna and UE antenna into ports using a fixed element to port
 * mapping (gNB: 1 vertical port, 4 horizontal ports, UE: 1 vertical port,
 * 2 horizontal ports). Using the channelMatrixM0, it generates port to port
 * long term channel matrix using the both gNB and UE having beams directed towards the other.
 * The resulting long term matrix dimensions are gNBports = 4, UE ports = 2, num Clusters.
 * This channel matrix is called matrixA.
 * 3) Constructs a single port to single port long term channel matrix
 * using the initial time domain channel matrix (channelMatrixM0) and beams
 * from gNB and UE towards each other. Single port mapping means gNB: 1 vertical port,
 * 1 horizontal port, UE: 1 vertical port, 1 horizontal port.
 * Matrix dimensions are: gNBports = 1, UE ports = 1, num Clusters. This long
 * term channel matrix is called matrixB.
 * 4) Creates a single port to single port long term channel matrix between
 * two virtual gNB and UE antenna by using matrixA and beam facing each other.
 * Matrix dimension of the resulting matrix are gNBports = 1, UE ports = 1, num Clusters.
 * This long term channel matrix is called matrixC.
 * 5) Checks that matrixB and matrixC are identical.
 */
class ThreeGppCalcLongTermMultiPortTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppCalcLongTermMultiPortTest();

    /**
     * Destructor
     */
    ~ThreeGppCalcLongTermMultiPortTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;
};

ThreeGppCalcLongTermMultiPortTest::ThreeGppCalcLongTermMultiPortTest()
    : TestCase("Check long term channel matrix generation when multiple ports at TX and RX are "
               "being used.")
{
}

ThreeGppCalcLongTermMultiPortTest::~ThreeGppCalcLongTermMultiPortTest()
{
}

void
ThreeGppCalcLongTermMultiPortTest::DoRun()
{
    // create the channel condition model
    Ptr<ChannelConditionModel> channelConditionModel =
        CreateObject<AlwaysLosChannelConditionModel>();

    // create the ThreeGppChannelModel object used to generate the channel matrix
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(2.0e9));
    channelModel->SetAttribute("Scenario", StringValue("RMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));

    // create the tx and rx nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    Ptr<MobilityModel> rxMob = CreateObject<ConstantPositionMobilityModel>();
    rxMob->SetPosition(Vector(10.0, 0.0, 10.0));

    // associate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(txMob);
    nodes.Get(1)->AggregateObject(rxMob);

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna1 = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(8),
        "NumRows",
        UintegerValue(4),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(4));

    Ptr<PhasedArrayModel> rxAntenna1 = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(4),
        "NumRows",
        UintegerValue(4),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(2));

    // compute the azimuth and the elevation angles
    Angles completeAngleTxRx(rxMob->GetPosition(), txMob->GetPosition());
    Angles completeAngleRxTx(txMob->GetPosition(), rxMob->GetPosition());

    txAntenna1->SetBeamformingVector(txAntenna1->GetBeamformingVector(completeAngleTxRx));
    rxAntenna1->SetBeamformingVector(rxAntenna1->GetBeamformingVector(completeAngleRxTx));

    // generate the channel matrix
    Ptr<const ThreeGppChannelModel::ChannelMatrix> channelMatrixM0 =
        channelModel->GetChannel(txMob, rxMob, txAntenna1, rxAntenna1);

    // create ThreeGppSpectrumPropagationLossModel instance so that we
    // can call CalcLongTerm
    Ptr<const ThreeGppSpectrumPropagationLossModel> threeGppSplm =
        CreateObject<ThreeGppSpectrumPropagationLossModel>();

    Ptr<const MatrixBasedChannelModel::Complex3DVector> matrixA =
        threeGppSplm->CalcLongTerm(channelMatrixM0,
                                   txAntenna1,
                                   rxAntenna1,
                                   txAntenna1->GetBeamformingVector(),
                                   rxAntenna1->GetBeamformingVector());

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna2 = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(8),
        "NumRows",
        UintegerValue(4),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(1));

    Ptr<PhasedArrayModel> rxAntenna2 = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(4),
        "NumRows",
        UintegerValue(4),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(1));

    txAntenna2->SetBeamformingVector(txAntenna2->GetBeamformingVector(completeAngleTxRx));
    rxAntenna2->SetBeamformingVector(rxAntenna2->GetBeamformingVector(completeAngleRxTx));

    Ptr<const MatrixBasedChannelModel::Complex3DVector> matrixB =
        threeGppSplm->CalcLongTerm(channelMatrixM0,
                                   txAntenna2,
                                   rxAntenna2,
                                   txAntenna2->GetBeamformingVector(),
                                   rxAntenna2->GetBeamformingVector());

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna3 = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(4),
        "NumRows",
        UintegerValue(1),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(1),
        "AntennaHorizontalSpacing",
        DoubleValue(1));

    Ptr<PhasedArrayModel> rxAntenna3 = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumColumns",
        UintegerValue(2),
        "NumRows",
        UintegerValue(1),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(1),
        "AntennaHorizontalSpacing",
        DoubleValue(1));

    Ptr<ThreeGppChannelModel::ChannelMatrix> channelMatrixMA =
        Create<ThreeGppChannelModel::ChannelMatrix>();
    channelMatrixMA->m_channel = *matrixA;

    txAntenna3->SetBeamformingVector(txAntenna3->GetBeamformingVector(completeAngleTxRx));
    rxAntenna3->SetBeamformingVector(rxAntenna3->GetBeamformingVector(completeAngleRxTx));

    Ptr<const MatrixBasedChannelModel::Complex3DVector> matrixC =
        threeGppSplm->CalcLongTerm(channelMatrixMA,
                                   txAntenna3,
                                   rxAntenna3,
                                   txAntenna3->GetBeamformingVector(),
                                   rxAntenna3->GetBeamformingVector());

    NS_TEST_ASSERT_MSG_EQ(matrixB->IsAlmostEqual(*matrixC, 1e-6),
                          true,
                          "Matrix B and Matrix C should be equal.");

    Simulator::Run();
    Simulator::Destroy();
}

/**
 * Structure that contains some of the main configuration parameters of the antenna
 * array that are used in the ThreeGppMimoPolarizationTest
 */
struct MimoPolarizationAntennaParams
{
    uint32_t m_rows = 1;        //!< the number of rows of antenna array
    uint32_t m_cols = 2;        //!< the number of columns of antenna array
    uint32_t m_vPorts = 1;      //!< the number of vertical ports of antenna array
    uint32_t m_hPorts = 2;      //!< the number of horizontal ports of antenna array
    bool m_isotropic = false;   //!< defines whether the antenna elements are isotropic
    double m_polSlantAngle = 0; //!< polarization angle of the antenna array
    double m_bearingAngle = 0;  //!< bearing angle of the antenna array

    /**
     * Constructor
     * Currently only configurable through constructor are polSlantAngle and bearingAngle.
     * @param isotropic whether the antenna elements are isotropic, or 3GPP
     * @param polSlantAngle the polarization slant angle
     * @param bearingAngle the bearing angle
     */
    MimoPolarizationAntennaParams(bool isotropic, double polSlantAngle = 0, double bearingAngle = 0)
        : m_isotropic(isotropic),
          m_polSlantAngle(polSlantAngle),
          m_bearingAngle(bearingAngle)
    {
    }
};

/**
 * @ingroup spectrum-tests
 * This test tests that the channel matrix is correctly generated when dual-polarized
 * antennas are being used at TX and RX. In the conditions in which the channel between
 * the TX and Rx device is LOS channel, and the beams of the transmitter and the
 * receiver are pointing one towards the other, then in the presence of multiple ports
 * at the TX and RX, and the antenna array at the TX and RX are dual polarized,
 * the channel matrix should exhibit the strong symmetry between the two polarizations.
 * E.g. if we have 1x2 antenna elements and two polarizations at both TX and RX,
 * and the 1x2 ports at the TX and RX, then the channel matrix will have the
 * structure as:
 *
 *                ch00 ch01 |ch02 ch03
 *   Hvv  Hvh     ch10 ch11 |ch12 ch13
 *             =  --------------------
 *   Hhv  Hhh     ch20 ch21 |ch22 ch23
 *                ch30 ch31 |ch32 ch33
 *
 * We test different cases of the polarization slant angles of the TX and RX,
 * e.g., 0, 30, 45, 90.
 * In each of these setups we check if the channel matrix in its strongest
 * cluster experiences strong symmetry, and if the values appear in pairs.
 * We also test additional cases in which we change the bearing angle and
 * the height of the TX. In these cases we also observe strong symmetry, with
 * the difference that in these cases we can observe different values in the
 * pairs. We can still observe strong impact of the dual polarization on the
 * channel matrix.
 */
class ThreeGppMimoPolarizationTest : public TestCase
{
  public:
    /**
     * Constructor that receives MIMO polarization parameters of TX and RX
     * devices
     * @param testCaseName the test case name
     * @param txLoc the position of the transmitter
     * @param txAntennaParams the antenna parameters of the transmitter
     * @param rxLoc the position of the receiver
     * @param rxAntennaParams the antenna parameters of the receiver
     * @param testChannel the test matrix that represent the strongest cluster
     * @param tolerance the tolerance to be used when testing
     */
    ThreeGppMimoPolarizationTest(std::string testCaseName,
                                 Vector txLoc,
                                 const MimoPolarizationAntennaParams& txAntennaParams,
                                 Vector rxLoc,
                                 const MimoPolarizationAntennaParams& rxAntennaParams,
                                 std::valarray<std::complex<double>> testChannel,
                                 double tolerance);

    /**
     * Destructor
     */
    ~ThreeGppMimoPolarizationTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * @brief Function that can be used to configure the antenna using the set of
     * parameters.
     *
     * @param params The parameters to be set to the antenna
     * @return A pointer to the antenna that is created and configured by using input params
     */
    Ptr<PhasedArrayModel> CreateAndConfigureAntenna(const MimoPolarizationAntennaParams& params);

    Vector m_txLoc;                           //!< Position of the TX device
    MimoPolarizationAntennaParams m_txParams; //!< Parameters used to configure the TX antenna array
    Vector m_rxLoc;                           //!< Position of the RX device
    MimoPolarizationAntennaParams m_rxParams; //!< Parameters used to configure the RX antenna array
    std::valarray<std::complex<double>>
        m_testChannel;  //!< The test value for the matrix representing the strongest cluster
    double m_tolerance; //!< The tolerance to be used when comparing the channel matrix with the
                        //!< test matrix
};

ThreeGppMimoPolarizationTest::ThreeGppMimoPolarizationTest(
    std::string testCaseName,
    Vector txLoc,
    const MimoPolarizationAntennaParams& txParams,
    Vector rxLoc,
    const MimoPolarizationAntennaParams& rxParams,
    std::valarray<std::complex<double>> testChannel,
    double tolerance)
    : TestCase("Test MIMO using dual polarization." + testCaseName),
      m_txLoc(txLoc),
      m_txParams(txParams),
      m_rxLoc(rxLoc),
      m_rxParams(rxParams),
      m_testChannel(testChannel),
      m_tolerance(tolerance)
{
}

ThreeGppMimoPolarizationTest::~ThreeGppMimoPolarizationTest()
{
}

Ptr<PhasedArrayModel>
ThreeGppMimoPolarizationTest::CreateAndConfigureAntenna(const MimoPolarizationAntennaParams& params)
{
    NS_LOG_FUNCTION(this);
    Ptr<AntennaModel> antenna;
    if (params.m_isotropic)
    {
        antenna = CreateObject<IsotropicAntennaModel>();
    }
    else
    {
        antenna = CreateObject<ThreeGppAntennaModel>();
    }
    // create the tx and rx antennas and set their dimensions
    return CreateObjectWithAttributes<UniformPlanarArray>("NumColumns",
                                                          UintegerValue(params.m_cols),
                                                          "NumRows",
                                                          UintegerValue(params.m_rows),
                                                          "AntennaElement",
                                                          PointerValue(antenna),
                                                          "NumVerticalPorts",
                                                          UintegerValue(params.m_vPorts),
                                                          "NumHorizontalPorts",
                                                          UintegerValue(params.m_hPorts),
                                                          "BearingAngle",
                                                          DoubleValue(params.m_bearingAngle),
                                                          "PolSlantAngle",
                                                          DoubleValue(params.m_polSlantAngle),
                                                          "IsDualPolarized",
                                                          BooleanValue(true));
}

void
ThreeGppMimoPolarizationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    // A realization whose LOS cluster is close to its expected value; its scattered part is random
    RngSeedManager::SetRun(28);
    // create the ThreeGppChannelModel object used to generate the channel matrix
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(60e9));
    channelModel->SetAttribute("Scenario", StringValue("RMa"));
    channelModel->SetAttribute("ChannelConditionModel",
                               PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));

    int64_t randomStream = 1;
    randomStream += channelModel->AssignStreams(randomStream);

    // create the tx and rx nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the tx and rx mobility models and set their positions
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(m_txLoc);
    Ptr<MobilityModel> rxMob = CreateObject<ConstantPositionMobilityModel>();
    rxMob->SetPosition(m_rxLoc);

    // associate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(txMob);
    nodes.Get(1)->AggregateObject(rxMob);

    // create the tx and rx antennas and set their dimensions
    Ptr<PhasedArrayModel> txAntenna = CreateAndConfigureAntenna(m_txParams);
    Ptr<PhasedArrayModel> rxAntenna = CreateAndConfigureAntenna(m_rxParams);

    // configure direct beamforming vectors to point to each other
    txAntenna->SetBeamformingVector(
        txAntenna->GetBeamformingVector(Angles(rxMob->GetPosition(), txMob->GetPosition())));
    rxAntenna->SetBeamformingVector(
        rxAntenna->GetBeamformingVector(Angles(txMob->GetPosition(), rxMob->GetPosition())));

    // generate the time domain channel matrix
    Ptr<const ThreeGppChannelModel::ChannelMatrix> channelMatrix =
        channelModel->GetChannel(txMob, rxMob, txAntenna, rxAntenna);

    // test whether the channel matrix for the first cluster experiences strong
    // symmetry that is caused by existence of dual polarized ports at the
    // transmitter and the receiver
    const std::complex<double>* strongestClusterPtr = channelMatrix->m_channel.GetPagePtr(0);
    size_t matrixSize =
        channelMatrix->m_channel.GetNumRows() * channelMatrix->m_channel.GetNumCols();

    MatrixBasedChannelModel::Complex2DVector strongestCluster(
        channelMatrix->m_channel.GetNumRows(),
        channelMatrix->m_channel.GetNumCols(),
        std::valarray<std::complex<double>>(strongestClusterPtr, matrixSize));

    MatrixBasedChannelModel::Complex2DVector testChannel(channelMatrix->m_channel.GetNumRows(),
                                                         channelMatrix->m_channel.GetNumCols(),
                                                         m_testChannel);

    NS_LOG_INFO("Channel matrix:" << strongestCluster);
    NS_LOG_INFO("Test channel matrix: " << testChannel);

    NS_TEST_ASSERT_MSG_EQ(
        strongestCluster.IsAlmostEqual(testChannel, m_tolerance),
        true,
        "The strongest cluster and the test channel matrix should be almost equal");

    Simulator::Run();
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the inter-UE (drop-based) spatially consistent LSP generation
 * of ThreeGppChannelModel (3GPP TR 38.901, Sec. 7.6.3.1), enabled through the
 * InterUeSpatialConsistency attribute of the channel condition model. The site
 * is created after the UEs, so it is only identified by its net device type,
 * see the SiteNetDeviceTypes attribute of ChannelConditionModel.
 *
 * One site serves pairs of UEs placed 1 m apart, with different pairs placed
 * hundreds of meters apart (far beyond the Table 7.5-6 correlation
 * distances). With the attribute enabled, the two UEs of a pair sample almost
 * the same point of the spatially-correlated LSP fields and must obtain
 * nearly identical delay spreads, while distant UEs must keep decorrelated
 * draws. With the attribute disabled, nearby UEs draw i.i.d. LSPs and their
 * delay-spread difference is statistically as large as that of distant UEs.
 */
class ThreeGppInterUeSpatialConsistencyTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppInterUeSpatialConsistencyTest();

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * Generate the channel from a single site to pairs of closely spaced UEs
     * scattered over the deployment and measure the delay-spread differences.
     *
     * @param interUeSpatialConsistency Value for the InterUeSpatialConsistency attribute.
     * @param meanNearDelta Output mean |delta log10(DS)| over the 1 m-spaced UE pairs.
     * @param meanFarDelta Output mean |delta log10(DS)| across distant UEs.
     */
    void ComputeLgDsDeltas(bool interUeSpatialConsistency,
                           double* meanNearDelta,
                           double* meanFarDelta);
};

ThreeGppInterUeSpatialConsistencyTest::ThreeGppInterUeSpatialConsistencyTest()
    : TestCase("Check inter-UE spatially consistent LSP generation")
{
}

void
ThreeGppInterUeSpatialConsistencyTest::ComputeLgDsDeltas(bool interUeSpatialConsistency,
                                                         double* meanNearDelta,
                                                         double* meanFarDelta)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    Ptr<ChannelConditionModel> channelConditionModel =
        CreateObject<AlwaysLosChannelConditionModel>();
    channelConditionModel->SetAttribute("InterUeSpatialConsistency",
                                        BooleanValue(interUeSpatialConsistency));
    channelConditionModel->SetAttribute("SiteNetDeviceTypes", StringValue("ns3::SimpleNetDevice"));

    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    channelModel->AssignStreams(1);

    // The UEs take node ids 0 to 2 * nPairs - 1 and the site the last one.
    constexpr uint32_t nPairs = 16;
    NodeContainer nodes;
    nodes.Create(1 + 2 * nPairs);
    Ptr<Node> siteNode = nodes.Get(2 * nPairs);
    Ptr<SimpleNetDevice> siteDev = CreateObject<SimpleNetDevice>();
    siteNode->AddDevice(siteDev);
    siteDev->SetNode(siteNode);

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };

    Ptr<MobilityModel> siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    siteNode->AggregateObject(siteMob);
    Ptr<PhasedArrayModel> siteAntenna = makeAntenna();

    std::vector<double> lgDsA(nPairs);
    std::vector<double> lgDsB(nPairs);
    for (uint32_t p = 0; p < nPairs; p++)
    {
        // Pair centers on a 4x4 grid with 500 m spacing; the two UEs of a
        // pair are 1 m apart along x.
        const Vector center(200.0 + 500.0 * (p % 4), 200.0 + 500.0 * (p / 4), 1.5);
        for (uint32_t m = 0; m < 2; m++)
        {
            Ptr<MobilityModel> ueMob = CreateObject<ConstantPositionMobilityModel>();
            ueMob->SetPosition(Vector(center.x + m, center.y, center.z));
            nodes.Get(2 * p + m)->AggregateObject(ueMob);
            channelModel->GetChannel(siteMob, ueMob, siteAntenna, makeAntenna());
            const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channelModel->GetParams(siteMob, ueMob));
            NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");
            (m == 0 ? lgDsA : lgDsB)[p] = std::log10(params->m_DS);
        }
    }

    *meanNearDelta = 0;
    *meanFarDelta = 0;
    for (uint32_t p = 0; p < nPairs; p++)
    {
        *meanNearDelta += std::abs(lgDsA[p] - lgDsB[p]);
        *meanFarDelta += std::abs(lgDsA[p] - lgDsA[(p + 1) % nPairs]);
    }
    *meanNearDelta /= nPairs;
    *meanFarDelta /= nPairs;

    Simulator::Destroy();
}

void
ThreeGppInterUeSpatialConsistencyTest::DoRun()
{
    double meanNearDeltaOn;
    double meanFarDeltaOn;
    ComputeLgDsDeltas(true, &meanNearDeltaOn, &meanFarDeltaOn);

    double meanNearDeltaOff;
    double meanFarDeltaOff;
    ComputeLgDsDeltas(false, &meanNearDeltaOff, &meanFarDeltaOff);

    // UMa-LOS DS correlation distance is 30 m: at 1 m spacing the field
    // correlation is close to 1, at 500 m it is negligible.
    NS_TEST_ASSERT_MSG_LT(meanNearDeltaOn,
                          0.2 * meanFarDeltaOn,
                          "With InterUeSpatialConsistency, nearby UEs should obtain nearly "
                          "identical delay spreads while distant UEs decorrelate");
    NS_TEST_ASSERT_MSG_GT(meanFarDeltaOn,
                          0.0,
                          "Distant UEs should not obtain identical delay spreads");
    NS_TEST_ASSERT_MSG_GT(meanNearDeltaOff,
                          0.3 * meanFarDeltaOff,
                          "Without InterUeSpatialConsistency, nearby UEs should draw "
                          "independent delay spreads");
}

/**
 * @ingroup spectrum-tests
 *
 * Test that, with the InterUeSpatialConsistency attribute of the channel
 * condition model enabled, the large scale parameters and the shadow fading of
 * indoor UTs are correlated on the same floor and independent across floors, as
 * required by Step 4 of TR 38.901 Sec. 7.5 and Table 7.6.3.4-2.
 *
 * One UMa site serves groups of three indoor UTs, with the groups far beyond the
 * Table 7.5-6 correlation distances: a reference UT on the first floor, a UT
 * 1 m away on the same floor, and a UT at the same horizontal position on the
 * second floor. The correlation of lg(DS) and of the shadow fading over the
 * groups must be high for the first pair and close to 0 for the second pair.
 */
class ThreeGppFloorSpatialConsistencyTest : public TestCase
{
  public:
    ThreeGppFloorSpatialConsistencyTest()
        : TestCase("Check the spatial consistency of indoor UTs on the same and different floors")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppFloorSpatialConsistencyTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    auto conditionModel = CreateObject<ThreeGppUmaChannelConditionModel>();
    conditionModel->SetAttribute("O2iThreshold", DoubleValue(1.0)); // all UTs indoor
    conditionModel->SetAttribute("InterUeSpatialConsistency", BooleanValue(true));
    conditionModel->SetAttribute("SiteNetDeviceTypes", StringValue("ns3::SimpleNetDevice"));

    auto channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(conditionModel));
    channelModel->AssignStreams(1);

    // The shadow fading is the difference of the received powers with and
    // without it
    auto makeLossModel = [&](bool shadowing) {
        auto lossModel = CreateObject<ThreeGppUmaPropagationLossModel>();
        lossModel->SetAttribute("Frequency", DoubleValue(3.5e9));
        lossModel->SetAttribute("ShadowingEnabled", BooleanValue(shadowing));
        lossModel->SetAttribute("BuildingPenetrationLossesEnabled", BooleanValue(false));
        lossModel->SetAttribute("ChannelConditionModel", PointerValue(conditionModel));
        return lossModel;
    };
    auto lossModel = makeLossModel(true);
    auto lossModelNoShadowing = makeLossModel(false);

    constexpr uint32_t numGroups = 200;
    NodeContainer nodes(1 + 3 * numGroups);
    Ptr<Node> siteNode = nodes.Get(0);
    auto siteDev = CreateObject<SimpleNetDevice>();
    siteNode->AddDevice(siteDev);
    siteDev->SetNode(siteNode);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0, 0, 25));
    siteNode->AggregateObject(siteMob);

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };
    Ptr<PhasedArrayModel> siteAntenna = makeAntenna();

    // lg(DS) and shadow fading of the reference, same floor and upper floor UTs
    std::array<std::vector<double>, 3> lgDs;
    std::array<std::vector<double>, 3> sf;
    for (uint32_t g = 0; g < numGroups; g++)
    {
        // Groups on a grid with 200 m spacing, beyond the UMa O2I correlation
        // distances (at most 25 m)
        const Vector ref(100.0 + 200.0 * (g % 20), 100.0 + 200.0 * (g / 20), 4.5);
        const std::array<Vector, 3> positions{ref,
                                              Vector(ref.x + 1, ref.y, ref.z),
                                              Vector(ref.x, ref.y, ref.z + 3)};
        for (uint32_t k = 0; k < 3; k++)
        {
            auto ueMob = CreateObject<ConstantPositionMobilityModel>();
            ueMob->SetPosition(positions[k]);
            nodes.Get(1 + 3 * g + k)->AggregateObject(ueMob);
            channelModel->GetChannel(siteMob, ueMob, siteAntenna, makeAntenna());
            const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channelModel->GetParams(siteMob, ueMob));
            NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");
            lgDs[k].push_back(std::log10(params->m_DS));
            sf[k].push_back(lossModel->CalcRxPower(0, siteMob, ueMob) -
                            lossModelNoShadowing->CalcRxPower(0, siteMob, ueMob));
        }
    }

    auto correlation = [](const std::vector<double>& x, const std::vector<double>& y) {
        const double mx = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
        const double my = std::accumulate(y.begin(), y.end(), 0.0) / y.size();
        double sxy = 0;
        double sxx = 0;
        double syy = 0;
        for (size_t i = 0; i < x.size(); i++)
        {
            sxy += (x[i] - mx) * (y[i] - my);
            sxx += (x[i] - mx) * (x[i] - mx);
            syy += (y[i] - my) * (y[i] - my);
        }
        return sxy / std::sqrt(sxx * syy);
    };
    const double dsSameFloor = correlation(lgDs[0], lgDs[1]);
    const double dsOtherFloor = correlation(lgDs[0], lgDs[2]);
    const double sfSameFloor = correlation(sf[0], sf[1]);
    const double sfOtherFloor = correlation(sf[0], sf[2]);
    NS_LOG_INFO("lg(DS) correlation: same floor " << dsSameFloor << ", other floor "
                                                  << dsOtherFloor);
    NS_LOG_INFO("SF correlation: same floor " << sfSameFloor << ", other floor " << sfOtherFloor);

    // With the UMa O2I correlation distances of Table 7.5-6 (10 m for DS and
    // 7 m for SF), UTs 1 m apart are strongly correlated; the exact value
    // follows the autocorrelation of SpatialGaussianField, which is smooth at the
    // origin. With 200 groups, the standard error of a sample correlation is at
    // most about 0.07.
    NS_TEST_EXPECT_MSG_GT(dsSameFloor, 0.8, "lg(DS) of UTs 1 m apart on the same floor");
    NS_TEST_EXPECT_MSG_GT(sfSameFloor, 0.8, "SF of UTs 1 m apart on the same floor");
    NS_TEST_EXPECT_MSG_EQ_TOL(dsOtherFloor, 0, 0.25, "lg(DS) of UTs on different floors");
    NS_TEST_EXPECT_MSG_EQ_TOL(sfOtherFloor, 0, 0.25, "SF of UTs on different floors");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test that, with the InterUeSpatialConsistency attribute of the channel
 * condition model enabled, the delay spread drawn by ThreeGppChannelModel is
 * correlated with the shadow fading applied by ThreeGppPropagationLossModel as
 * in TR 38.901 Table 7.5-6, where the shadow fading is a received power gain.
 *
 * One UMi site serves UEs on a grid whose spacing is far beyond the Table 7.5-6
 * correlation distances, so the links are independent samples, and the Pearson
 * correlation of the shadow fading gain (in dB) and lg(DS) over the NLOS links
 * must match the DS vs SF entry of Table 7.5-6.
 */
class ThreeGppShadowFadingLspCorrelationTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppShadowFadingLspCorrelationTest();

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;
};

ThreeGppShadowFadingLspCorrelationTest::ThreeGppShadowFadingLspCorrelationTest()
    : TestCase("Check the correlation of the shadow fading and the delay spread")
{
}

void
ThreeGppShadowFadingLspCorrelationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    auto conditionModel = CreateObject<NeverLosChannelConditionModel>();
    conditionModel->SetAttribute("InterUeSpatialConsistency", BooleanValue(true));
    conditionModel->SetAttribute("SiteNetDeviceTypes", StringValue("ns3::SimpleNetDevice"));

    auto channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channelModel->SetAttribute("Scenario", StringValue("UMi-StreetCanyon"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(conditionModel));
    channelModel->AssignStreams(1);

    // The shadow fading is the difference of the received powers with and
    // without it
    auto makeLossModel = [&](bool shadowing) {
        auto lossModel = CreateObject<ThreeGppUmiStreetCanyonPropagationLossModel>();
        lossModel->SetAttribute("Frequency", DoubleValue(3.5e9));
        lossModel->SetAttribute("ShadowingEnabled", BooleanValue(shadowing));
        lossModel->SetAttribute("ChannelConditionModel", PointerValue(conditionModel));
        return lossModel;
    };
    auto lossModel = makeLossModel(true);
    auto lossModelNoShadowing = makeLossModel(false);

    constexpr uint32_t gridSide = 30;
    NodeContainer nodes(1 + gridSide * gridSide);
    Ptr<Node> siteNode = nodes.Get(0);
    auto siteDev = CreateObject<SimpleNetDevice>();
    siteNode->AddDevice(siteDev);
    siteDev->SetNode(siteNode);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0, 0, 10));
    siteNode->AggregateObject(siteMob);

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };
    Ptr<PhasedArrayModel> siteAntenna = makeAntenna();

    // Grid with 100 m spacing, while the UMi NLOS correlation distances are
    // at most 13 m
    std::vector<double> sfGainDb;
    std::vector<double> lgDs;
    for (uint32_t i = 0; i < gridSide * gridSide; i++)
    {
        auto ueMob = CreateObject<ConstantPositionMobilityModel>();
        ueMob->SetPosition(
            Vector(50.0 + 100.0 * (i % gridSide), 50.0 + 100.0 * (i / gridSide), 1.5));
        nodes.Get(1 + i)->AggregateObject(ueMob);

        sfGainDb.push_back(lossModel->CalcRxPower(0, siteMob, ueMob) -
                           lossModelNoShadowing->CalcRxPower(0, siteMob, ueMob));
        channelModel->GetChannel(siteMob, ueMob, siteAntenna, makeAntenna());
        const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channelModel->GetParams(siteMob, ueMob));
        NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");
        lgDs.push_back(std::log10(params->m_DS));
    }

    auto mean = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };
    const double sfMean = mean(sfGainDb);
    const double dsMean = mean(lgDs);
    double cov = 0;
    double sfVar = 0;
    double dsVar = 0;
    for (size_t i = 0; i < lgDs.size(); i++)
    {
        cov += (sfGainDb[i] - sfMean) * (lgDs[i] - dsMean);
        sfVar += std::pow(sfGainDb[i] - sfMean, 2);
        dsVar += std::pow(lgDs[i] - dsMean, 2);
    }
    // With 900 links, the standard error of the sample correlation is about
    // (1 - 0.7^2) / 30 = 0.017
    NS_TEST_EXPECT_MSG_EQ_TOL(cov / std::sqrt(sfVar * dsVar),
                              -0.7,
                              0.1,
                              "The DS vs SF correlation of UMi NLOS links differs from TR 38.901 "
                              "Table 7.5-6");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case that the total channel power is independent of the order in which
 * the two endpoints are passed to ThreeGppChannelModel::GetChannel, when a
 * DIRECTIONAL antenna element is used (channel reciprocity of the Frobenius
 * norm).
 *
 * Channel parameters are generated once per node pair, in canonical node-id
 * order. GetNewChannel then builds a per-query matrix and, when the query order
 * differs from the generation order (a "reversed-direction" link), it must swap
 * the stored departure/arrival ray angles. This is a regression guard for a bug
 * where the element field pattern (TR 38.901 7.5-22 F_tx/F_rx) was evaluated
 * with the raw, un-swapped angles while the array phase geometry used the
 * swapped angles. With a directional element that mispairing applies the
 * back-null gain to the NLOS clusters and collapses the channel power by ~30 dB
 * on reversed-direction links. Isotropic elements are direction-independent and
 * therefore immune, so the other tests in this suite (all isotropic) cannot
 * detect it.
 */
class ThreeGppReversedDirectionFieldPatternTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppReversedDirectionFieldPatternTest();

    /**
     * Destructor
     */
    ~ThreeGppReversedDirectionFieldPatternTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * Compute the squared Frobenius norm (total power) of a channel matrix,
     * summed over all clusters and all tx/rx element pairs.
     * @param m the channel matrix
     * @return the squared Frobenius norm
     */
    static double FrobeniusNormSq(Ptr<const ThreeGppChannelModel::ChannelMatrix> m);
};

ThreeGppReversedDirectionFieldPatternTest::ThreeGppReversedDirectionFieldPatternTest()
    : TestCase("Directional-element channel power is reciprocal w.r.t. GetChannel endpoint order")
{
}

ThreeGppReversedDirectionFieldPatternTest::~ThreeGppReversedDirectionFieldPatternTest()
{
}

double
ThreeGppReversedDirectionFieldPatternTest::FrobeniusNormSq(
    Ptr<const ThreeGppChannelModel::ChannelMatrix> m)
{
    double normSq = 0;
    const uint16_t numClusters = m->m_channel.GetNumPages();
    const uint64_t numRows = m->m_channel.GetNumRows();
    const uint64_t numCols = m->m_channel.GetNumCols();
    for (uint16_t c = 0; c < numClusters; c++)
    {
        for (uint64_t u = 0; u < numRows; u++)
        {
            for (uint64_t s = 0; s < numCols; s++)
            {
                normSq += std::pow(std::abs(m->m_channel(u, s, c)), 2);
            }
        }
    }
    return normSq;
}

void
ThreeGppReversedDirectionFieldPatternTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    // Always-NLOS so the directional element field pattern (not a dominant LOS
    // ray) drives the result; this is where the reversed-direction bug shows.
    Ptr<ChannelConditionModel> channelConditionModel =
        CreateObject<NeverLosChannelConditionModel>();

    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(28.0e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    channelModel->AssignStreams(1);

    // Node 0 is the gNB (lower id => canonical "first" endpoint), node 1 the UE.
    NodeContainer nodes;
    nodes.Create(2);
    Ptr<MobilityModel> gnbMob = CreateObject<ConstantPositionMobilityModel>();
    gnbMob->SetPosition(Vector(0.0, 0.0, 25.0));
    Ptr<MobilityModel> ueMob = CreateObject<ConstantPositionMobilityModel>();
    ueMob->SetPosition(Vector(60.0, 0.0, 1.5));
    nodes.Get(0)->AggregateObject(gnbMob);
    nodes.Get(1)->AggregateObject(ueMob);

    // gNB: 8x8 array with a DIRECTIONAL 3GPP element (front-to-back ~30 dB).
    // UE: 2x4 isotropic. Two independent antenna objects per side are created so
    // that the forward and reversed queries use distinct channel-matrix cache
    // keys (the key GetKey(antA,antB) is reciprocal) and therefore both invoke
    // GetNewChannel, one with isSameDirection == true and one with == false.
    auto makeGnbAntenna = [&]() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumRows",
            UintegerValue(8),
            "NumColumns",
            UintegerValue(8),
            "AntennaElement",
            PointerValue(CreateObject<ThreeGppAntennaModel>()));
    };
    auto makeUeAntenna = [&]() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumRows",
            UintegerValue(2),
            "NumColumns",
            UintegerValue(4),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };

    Ptr<PhasedArrayModel> gnbAntFwd = makeGnbAntenna();
    Ptr<PhasedArrayModel> ueAntFwd = makeUeAntenna();
    Ptr<PhasedArrayModel> gnbAntRev = makeGnbAntenna();
    Ptr<PhasedArrayModel> ueAntRev = makeUeAntenna();

    // Forward query: endpoints in canonical (gNB=0, UE=1) order
    // => isSameDirection == true.
    Ptr<const ThreeGppChannelModel::ChannelMatrix> chanFwd =
        channelModel->GetChannel(gnbMob, ueMob, gnbAntFwd, ueAntFwd);
    // Reversed query: endpoints in (UE=1, gNB=0) order, reusing the same cached
    // channel parameters but a different antenna pair => isSameDirection == false.
    Ptr<const ThreeGppChannelModel::ChannelMatrix> chanRev =
        channelModel->GetChannel(ueMob, gnbMob, ueAntRev, gnbAntRev);

    const double normFwd = FrobeniusNormSq(chanFwd);
    const double normRev = FrobeniusNormSq(chanRev);

    NS_TEST_ASSERT_MSG_GT(normFwd, 0.0, "Forward channel power must be non-zero");
    NS_TEST_ASSERT_MSG_GT(normRev, 0.0, "Reversed channel power must be non-zero");

    // The two queries describe the same physical channel, so by reciprocity the
    // total power is identical regardless of endpoint order. The pre-fix bug
    // collapses the reversed direction by ~30 dB; require the two to agree to
    // within 1 dB.
    const double ratioDb = 10.0 * std::log10(normFwd / normRev);
    NS_TEST_ASSERT_MSG_EQ_TOL(
        ratioDb,
        0.0,
        1.0,
        "Channel power must be independent of GetChannel endpoint order with "
        "a directional element (reversed-direction field-pattern regression)");

    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test that the beamforming vectors returned by
 * PhasedArrayModel::GetBeamformingVector(Angles) point the beams of both link
 * ends at each other, as combined by ThreeGppSpectrumPropagationLossModel.
 *
 * With only the LOS ray, the channel between two single-polarized arrays is
 * rank one, and matched beams collect its whole power, i.e., the beamforming
 * gain equals the squared Frobenius norm of the channel matrix. A beam
 * pointed at the mirror image of the other end through the array plane only
 * does so at broadside, so the tested geometries have the other end off the
 * broadside of each array, and the gain is checked for both link directions.
 */
class ThreeGppBeamformingDirectionTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppBeamformingDirectionTest();

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;
};

ThreeGppBeamformingDirectionTest::ThreeGppBeamformingDirectionTest()
    : TestCase("Check that the beamforming vectors point the beams of both link ends")
{
}

void
ThreeGppBeamformingDirectionTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    auto lossModel = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    lossModel->SetChannelModelAttribute("Frequency", DoubleValue(28e9));
    lossModel->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    lossModel->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    lossModel->SetChannelModelAttribute("LosRayOnly", BooleanValue(true));

    SpectrumValue5MhzFactory sf;
    auto txParams = Create<SpectrumSignalParameters>();
    txParams->psd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    const double txPsd = (*txParams->psd)[0];

    /// Position and array bearing of the UE; the site is at (0, 0, 25) with bearing 0
    struct Geometry
    {
        Vector uePos;        ///< UE position
        double ueBearingDeg; ///< UE array bearing in degrees
    };

    for (const auto& [uePos, ueBearingDeg] :
         std::vector<Geometry>{{{100, 60, 1.5}, 160}, {{60, -80, 20}, 110}, {{30, 90, 1.5}, -60}})
    {
        NodeContainer nodes(2);
        auto siteMob = CreateObject<ConstantPositionMobilityModel>();
        siteMob->SetPosition(Vector(0, 0, 25));
        auto ueMob = CreateObject<ConstantPositionMobilityModel>();
        ueMob->SetPosition(uePos);
        nodes.Get(0)->AggregateObject(siteMob);
        nodes.Get(1)->AggregateObject(ueMob);

        auto makeAntenna = [](double bearingDeg) {
            return CreateObjectWithAttributes<UniformPlanarArray>(
                "NumColumns",
                UintegerValue(4),
                "NumRows",
                UintegerValue(4),
                "BearingAngle",
                DoubleValue(bearingDeg * M_PI / 180),
                "AntennaElement",
                PointerValue(CreateObject<IsotropicAntennaModel>()));
        };
        Ptr<PhasedArrayModel> siteAnt = makeAntenna(0);
        Ptr<PhasedArrayModel> ueAnt = makeAntenna(ueBearingDeg);
        siteAnt->SetBeamformingVector(
            siteAnt->GetBeamformingVector(Angles(ueMob->GetPosition(), siteMob->GetPosition())));
        ueAnt->SetBeamformingVector(
            ueAnt->GetBeamformingVector(Angles(siteMob->GetPosition(), ueMob->GetPosition())));

        auto channel = lossModel->GetChannelModel()->GetChannel(siteMob, ueMob, siteAnt, ueAnt);
        double frobeniusSq = 0;
        for (const auto& h : channel->m_channel.GetValues())
        {
            frobeniusSq += std::norm(h);
        }

        auto gainDb = [&](Ptr<MobilityModel> txMob,
                          Ptr<MobilityModel> rxMob,
                          Ptr<PhasedArrayModel> txAnt,
                          Ptr<PhasedArrayModel> rxAnt) {
            auto rxParams = lossModel->DoCalcRxPowerSpectralDensity(txParams,
                                                                    txMob,
                                                                    rxMob,
                                                                    txAnt,
                                                                    rxAnt,
                                                                    txAnt->GetBeamformingVector(),
                                                                    rxAnt->GetBeamformingVector());
            return 10 * std::log10((*rxParams->psd)[0] / txPsd / frobeniusSq);
        };
        NS_TEST_EXPECT_MSG_EQ_TOL(gainDb(siteMob, ueMob, siteAnt, ueAnt),
                                  0,
                                  0.01,
                                  "Downlink beams are not pointed at each other, UE at " << uePos);
        NS_TEST_EXPECT_MSG_EQ_TOL(gainDb(ueMob, siteMob, ueAnt, siteAnt),
                                  0,
                                  0.01,
                                  "Uplink beams are not pointed at each other, UE at " << uePos);
    }
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the received PSD of a signal without precoding matrix from a transmitter
 * with several antenna ports. The transmit power is split evenly across the ports without a
 * common phase, so the received PSD must be the mean over the transmit ports of the PSD
 * received when all the power is sent from that port alone. A co-phased sum of the ports
 * would instead form a fixed beam, with nulls that depend on the port layout of the array.
 */
class ThreeGppUnprecodedMultiPortPsdTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppUnprecodedMultiPortPsdTest();

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;
};

ThreeGppUnprecodedMultiPortPsdTest::ThreeGppUnprecodedMultiPortPsdTest()
    : TestCase("Check that the PSD without precoding splits the power evenly across the ports")
{
}

void
ThreeGppUnprecodedMultiPortPsdTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    auto lossModel = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    lossModel->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    lossModel->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    lossModel->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObject<NeverLosChannelConditionModel>()));

    SpectrumValue5MhzFactory sf;
    auto txParams = Create<SpectrumSignalParameters>();
    txParams->psd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    const uint32_t numRb = txParams->psd->GetValuesN();

    NodeContainer nodes(2);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0, 0, 25));
    auto ueMob = CreateObject<ConstantPositionMobilityModel>();
    nodes.Get(0)->AggregateObject(siteMob);
    nodes.Get(1)->AggregateObject(ueMob);
    auto makeAntenna = [](uint32_t columns, uint32_t horizontalPorts) {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(columns),
            "NumRows",
            UintegerValue(2),
            "NumHorizontalPorts",
            UintegerValue(horizontalPorts),
            "IsDualPolarized",
            BooleanValue(true),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };
    // 4 horizontal ports of 2x2 elements, dual-polarized: 8 transmit ports
    Ptr<PhasedArrayModel> siteAnt = makeAntenna(8, 4);
    Ptr<PhasedArrayModel> ueAnt = makeAntenna(1, 1);
    const size_t numTxPorts = siteAnt->GetNumPorts();
    NS_TEST_ASSERT_MSG_EQ(numTxPorts, 8, "Unexpected number of transmit ports");

    for (const auto& uePos : std::vector<Vector>{{100, 60, 1.5}, {60, -80, 1.5}, {-30, 90, 1.5}})
    {
        ueMob->SetPosition(uePos);
        siteAnt->SetBeamformingVector(
            siteAnt->GetBeamformingVector(Angles(ueMob->GetPosition(), siteMob->GetPosition())));
        ueAnt->SetBeamformingVector(
            ueAnt->GetBeamformingVector(Angles(siteMob->GetPosition(), ueMob->GetPosition())));
        auto psdWith = [&](Ptr<const ComplexMatrixArray> precoding) {
            auto params = txParams->Copy();
            params->precodingMatrix = precoding;
            return lossModel
                ->DoCalcRxPowerSpectralDensity(params,
                                               siteMob,
                                               ueMob,
                                               siteAnt,
                                               ueAnt,
                                               siteAnt->GetBeamformingVector(),
                                               ueAnt->GetBeamformingVector())
                ->psd;
        };

        auto unprecoded = psdWith(nullptr);
        std::vector<double> meanOverPorts(numRb, 0.0);
        for (size_t port = 0; port < numTxPorts; ++port)
        {
            auto onePort = Create<ComplexMatrixArray>(numTxPorts, 1, numRb);
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                onePort->Elem(port, 0, rb) = 1.0;
            }
            auto psd = psdWith(onePort);
            for (uint32_t rb = 0; rb < numRb; ++rb)
            {
                meanOverPorts[rb] += (*psd)[rb] / numTxPorts;
            }
        }
        for (uint32_t rb = 0; rb < numRb; ++rb)
        {
            NS_TEST_EXPECT_MSG_EQ_TOL((*unprecoded)[rb],
                                      meanOverPorts[rb],
                                      1e-9 * meanOverPorts[rb],
                                      "Unprecoded PSD differs from the mean over the ports, UE at "
                                          << uePos << ", RB " << rb);
        }
    }
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * A host channel model that declines every deferred spectrum matrix and
 * records whether the delay phasors of the link were already built when it was
 * asked.
 */
class DecliningChannelModel : public ThreeGppChannelModel
{
  public:
    Ptr<Complex3DVector> TryDeferSpectrumChannelMatrix(
        const std::vector<std::complex<double>>& longTermT,
        const std::vector<double>& clusterDelays,
        const std::vector<std::complex<double>>& doppler,
        const std::vector<double>& sqrtVit,
        uint32_t numRb,
        uint8_t numRxPorts,
        uint8_t numTxPorts,
        Ptr<SpectrumValue> psd,
        uint64_t ltPairKey,
        uint64_t ltBeamsKey,
        Time ltGeneratedTime,
        uint32_t ltLenOverride) const override
    {
        m_asked++;
        if (GetParams(m_aMob, m_bMob)->m_cachedDelaySincos.GetNumRows() != 0)
        {
            m_phasorsBuiltBeforeAsked++;
        }
        return nullptr;
    }

    Ptr<const MobilityModel> m_aMob;               //!< one end of the link
    Ptr<const MobilityModel> m_bMob;               //!< the other end of the link
    mutable uint32_t m_asked{0};                   //!< deferrals asked for
    mutable uint32_t m_phasorsBuiltBeforeAsked{0}; //!< of which with the phasors built
};

/**
 * @ingroup spectrum-tests
 *
 * The Doppler phase of a link is accumulated by the evaluations of both of its
 * directions, so the rate of a cluster must not depend on the direction: a
 * downlink reception has the same power whether or not an uplink one preceded
 * it.
 */
class ThreeGppReverseDopplerTest : public TestCase
{
  public:
    ThreeGppReverseDopplerTest();

  private:
    void DoRun() override;

    /**
     * Evaluate a link downlink at the start and after 10 ms.
     *
     * @param uplinkBetween whether to evaluate the uplink in between
     * @return the PSD of the last downlink reception
     */
    Ptr<const SpectrumValue> Evaluate(bool uplinkBetween) const;
};

ThreeGppReverseDopplerTest::ThreeGppReverseDopplerTest()
    : TestCase("Check that uplink evaluations keep the Doppler phase of the downlink")
{
}

Ptr<const SpectrumValue>
ThreeGppReverseDopplerTest::Evaluate(bool uplinkBetween) const
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModel>();
    channel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channel->SetAttribute("Scenario", StringValue("UMa"));
    channel->SetAttribute("ChannelConditionModel",
                          PointerValue(CreateObject<NeverLosChannelConditionModel>()));
    channel->AssignStreams(1);
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);

    auto makeEnd = [](const Vector& pos, const Vector& speed) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantVelocityMobilityModel>();
        mob->SetPosition(pos);
        mob->SetVelocity(speed);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(1),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
        ant->SetBeamformingVector(
            PhasedArrayModel::ComplexVector(std::vector<std::complex<double>>{1.0, 0.0}));
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    const auto site = makeEnd(Vector(0.0, 0.0, 25.0), Vector());
    const auto terminal = makeEnd(Vector(120.0, 60.0, 1.5), Vector(-10.0, 25.0, 0.0));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto evaluate = [&](const auto& tx, const auto& rx) {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = txPsd->Copy();
        return spectrumLoss
            ->CalcRxPowerSpectralDensity(params,
                                         tx.first,
                                         rx.first,
                                         tx.second,
                                         rx.second,
                                         tx.second->GetBeamformingVector(),
                                         rx.second->GetBeamformingVector())
            ->psd;
    };
    Ptr<const SpectrumValue> last;
    evaluate(site, terminal);
    if (uplinkBetween)
    {
        Simulator::Schedule(MilliSeconds(5), [&]() { evaluate(terminal, site); });
    }
    Simulator::Schedule(MilliSeconds(10), [&]() { last = evaluate(site, terminal); });
    Simulator::Run();
    Simulator::Destroy();
    return last;
}

void
ThreeGppReverseDopplerTest::DoRun()
{
    const auto downlinkOnly = Evaluate(false);
    const auto bothDirections = Evaluate(true);
    for (uint32_t rb = 0; rb < downlinkOnly->GetValuesN(); ++rb)
    {
        NS_TEST_EXPECT_MSG_EQ_TOL((*bothDirections)[rb],
                                  (*downlinkOnly)[rb],
                                  1e-6 * (*downlinkOnly)[rb],
                                  "an uplink evaluation changed the downlink at RB " << rb);
    }
}

/**
 * @ingroup spectrum-tests
 *
 * Inside the channel's own delivery, a model that cannot defer the spectrum
 * matrix must get the same PSD as outside it, without the host first reducing
 * the PSD that only a deferred evaluation uses.
 *
 * The reduction straight to the PSD serves a back-end that fills the matrix
 * later. A host model declines, and the full contraction that follows writes
 * the PSD, so a reduction done before asking is thrown away; on a host-only
 * run it was a third of the contraction time.
 */
class ThreeGppDeclinedDeferralTest : public TestCase
{
  public:
    ThreeGppDeclinedDeferralTest();

  private:
    void DoRun() override;
};

ThreeGppDeclinedDeferralTest::ThreeGppDeclinedDeferralTest()
    : TestCase("A declined deferral gets the host PSD without a discarded reduction")
{
}

void
ThreeGppDeclinedDeferralTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channelModel = CreateObject<DecliningChannelModel>();
    auto lossModel = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    lossModel->SetChannelModel(channelModel);
    lossModel->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    lossModel->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    lossModel->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObject<NeverLosChannelConditionModel>()));

    NodeContainer nodes(2);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0, 0, 25));
    auto ueMob = CreateObject<ConstantPositionMobilityModel>();
    ueMob->SetPosition(Vector(100, 60, 1.5));
    nodes.Get(0)->AggregateObject(siteMob);
    nodes.Get(1)->AggregateObject(ueMob);
    channelModel->m_aMob = siteMob;
    channelModel->m_bMob = ueMob;
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumColumns",
                                                                  UintegerValue(4),
                                                                  "NumRows",
                                                                  UintegerValue(2));
    auto ueAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumColumns",
                                                                UintegerValue(1),
                                                                "NumRows",
                                                                UintegerValue(1));
    siteAnt->SetBeamformingVector(
        siteAnt->GetBeamformingVector(Angles(ueMob->GetPosition(), siteMob->GetPosition())));
    ueAnt->SetBeamformingVector(
        ueAnt->GetBeamformingVector(Angles(siteMob->GetPosition(), ueMob->GetPosition())));

    SpectrumValue5MhzFactory sf;
    auto txParams = Create<SpectrumSignalParameters>();
    txParams->psd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto rxPsd = [&]() {
        return lossModel
            ->DoCalcRxPowerSpectralDensity(txParams->Copy(),
                                           siteMob,
                                           ueMob,
                                           siteAnt,
                                           ueAnt,
                                           siteAnt->GetBeamformingVector(),
                                           ueAnt->GetBeamformingVector())
            ->psd;
    };

    // As MultiModelSpectrumChannel sets them around its own deliveries.
    ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(true);
    ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(true);
    auto delivered = rxPsd();
    ThreeGppSpectrumPropagationLossModel::SetExclusiveParamsContext(false);
    ThreeGppSpectrumPropagationLossModel::SetChannelDeliveryContext(false);
    auto host = rxPsd();

    NS_TEST_ASSERT_MSG_EQ(channelModel->m_asked, 1, "the delivery did not ask to defer");
    NS_TEST_EXPECT_MSG_EQ(channelModel->m_phasorsBuiltBeforeAsked,
                          0,
                          "the PSD was reduced before a deferral the model declined");
    for (uint32_t rb = 0; rb < host->GetValuesN(); ++rb)
    {
        NS_TEST_EXPECT_MSG_EQ((*delivered)[rb],
                              (*host)[rb],
                              "the delivered PSD differs from the host one at RB " << rb);
    }
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the continuity of the per-cluster Doppler phase across channel
 * updates: the phase of a cluster accumulates its rate over the time elapsed
 * since the previous evaluation of the link, so that a change of the cluster
 * angles (Procedure A) changes the rate from then on without a phase jump.
 *
 * With the phase held between channel updates (DopplerAtChannelUpdate), the
 * phase stays constant between updates and, at each update, equals the phase
 * that the evaluation at every slot reaches at that instant: the cluster
 * advances over the elapsed period at the rate of the previous realization.
 */
class ThreeGppDopplerContinuityTest : public TestCase
{
  public:
    /**
     * Constructor
     * @param held hold the Doppler phase between channel updates
     */
    ThreeGppDopplerContinuityTest(bool held);

  private:
    void DoRun() override;

    /**
     * Set the center angles of the single cluster of the parameters.
     *
     * @param params the channel parameters
     * @param zoaRad zenith of arrival, in radians
     * @param aoaRad azimuth of arrival, in radians
     */
    static void SetAngles(Ptr<ThreeGppChannelModel::ThreeGppChannelParams> params,
                          double zoaRad,
                          double aoaRad);

    /**
     * Evaluate the Doppler phasor of the cluster at the current time and check its phase.
     *
     * @param expectedRad the expected phase, in radians
     * @param what description of the check
     */
    void Check(double expectedRad, const std::string& what);

    Ptr<ThreeGppSpectrumPropagationLossModel> m_model;         ///< the spectrum model
    Ptr<MatrixBasedChannelModel::ChannelMatrix> m_matrix;      ///< one-cluster channel matrix
    Ptr<ThreeGppChannelModel::ThreeGppChannelParams> m_params; ///< its parameters
    bool m_held;                                               ///< hold the phase between updates
};

ThreeGppDopplerContinuityTest::ThreeGppDopplerContinuityTest(bool held)
    : TestCase(held ? "A held Doppler phase advances at the rate of the previous realization"
                    : "The Doppler phase of a cluster is continuous across a change of its angles"),
      m_held(held)
{
}

void
ThreeGppDopplerContinuityTest::SetAngles(Ptr<ThreeGppChannelModel::ThreeGppChannelParams> params,
                                         double zoaRad,
                                         double aoaRad)
{
    // (sin, cos) of every cluster angle, in the order AOA, ZOA, AOD, ZOD; the
    // angles themselves only have to exist for the dimension checks
    params->m_angle.assign(4, {0.0});
    params->m_cachedAngleSincos.assign(4, {{0.0, 1.0}});
    params->m_cachedAngleSincos[MatrixBasedChannelModel::AOA_INDEX] = {
        {std::sin(aoaRad), std::cos(aoaRad)}};
    params->m_cachedAngleSincos[MatrixBasedChannelModel::ZOA_INDEX] = {
        {std::sin(zoaRad), std::cos(zoaRad)}};
}

void
ThreeGppDopplerContinuityTest::Check(double expectedRad, const std::string& what)
{
    // Only the receiver moves, along x, so the cluster rate is 2 pi f v sin(zoa) cos(aoa) / c
    const auto doppler =
        m_model->ComputeClusterDoppler(m_matrix, m_params, Vector(0, 0, 0), Vector(10, 0, 0));
    NS_TEST_ASSERT_MSG_EQ(doppler.GetSize(), 1, "one cluster expected");
    NS_TEST_ASSERT_MSG_EQ_TOL(std::arg(doppler[0]), expectedRad, 1e-6, what);
}

void
ThreeGppDopplerContinuityTest::DoRun()
{
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(4e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    m_model = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    m_model->SetChannelModel(channelModel);
    m_model->SetAttribute("DopplerAtChannelUpdate", BooleanValue(m_held));

    m_matrix = Create<MatrixBasedChannelModel::ChannelMatrix>();
    m_matrix->m_channel = MatrixBasedChannelModel::Complex3DVector(1, 1, 1);
    m_matrix->m_nodeIds = {1, 2};
    m_matrix->m_generatedTime = Seconds(0);
    m_params = Create<ThreeGppChannelModel::ThreeGppChannelParams>();
    m_params->m_nodeIds = {1, 2};
    m_params->m_alpha = {0.0};
    m_params->m_D = {0.0};

    // Rate of a cluster arriving along +x (zoa 90 deg, aoa 0), then along 60 deg of azimuth
    const double rate1 = 2 * M_PI * 4e9 * 10.0 / 3e8;
    const double rate2 = rate1 * std::cos(M_PI / 3);
    SetAngles(m_params, M_PI / 2, 0.0);

    if (m_held)
    {
        // Channel updates at 1 and 2 ms; the angles change at the first one
        Simulator::Schedule(Seconds(0), [this]() { Check(0.0, "first evaluation at phase zero"); });
        Simulator::Schedule(MicroSeconds(500), [this]() { Check(0.0, "held before the update"); });
        Simulator::Schedule(MilliSeconds(1), [this]() {
            m_matrix->m_generatedTime = MilliSeconds(1);
            SetAngles(m_params, M_PI / 2, M_PI / 3);
        });
        // With the rate of the new angles over the whole period this would be rate2 * 1 ms
        Simulator::Schedule(MilliSeconds(1), [this, rate1]() {
            Check(rate1 * 1e-3, "the first period advances at the rate of the first realization");
        });
        Simulator::Schedule(MicroSeconds(1500),
                            [this, rate1]() { Check(rate1 * 1e-3, "held after the update"); });
        Simulator::Schedule(MilliSeconds(2),
                            [this]() { m_matrix->m_generatedTime = MilliSeconds(2); });
        Simulator::Schedule(MilliSeconds(2), [this, rate1, rate2]() {
            Check(rate1 * 1e-3 + rate2 * 1e-3,
                  "the second period advances at the rate of the second realization");
        });
        Simulator::Run();
        Simulator::Destroy();
        return;
    }

    Simulator::Schedule(Seconds(0),
                        &ThreeGppDopplerContinuityTest::Check,
                        this,
                        0.0,
                        "first evaluation starts at phase zero");
    Simulator::Schedule(MilliSeconds(1),
                        &ThreeGppDopplerContinuityTest::Check,
                        this,
                        rate1 * 1e-3,
                        "phase after 1 ms at the first rate");
    // Repeated evaluation at the same time does not advance the phase
    Simulator::Schedule(MilliSeconds(1),
                        &ThreeGppDopplerContinuityTest::Check,
                        this,
                        rate1 * 1e-3,
                        "same time, same phase");
    Simulator::Schedule(MilliSeconds(1),
                        &ThreeGppDopplerContinuityTest::SetAngles,
                        m_params,
                        M_PI / 2,
                        M_PI / 3);
    // With the old absolute-time phase this would be rate2 * 2 ms, a jump at the update
    Simulator::Schedule(MilliSeconds(2),
                        &ThreeGppDopplerContinuityTest::Check,
                        this,
                        rate1 * 1e-3 + rate2 * 1e-3,
                        "phase continues at the new rate");
    Simulator::Run();
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for the channel reciprocity of the ThreeGppChannelModel class, as assumed for
 * instance by TDD systems. Checks that:
 * 1) querying the channel in the reverse direction reuses the same stored realization
 *    (transposed by the consumers through ChannelMatrix::IsReverse) instead of generating a
 *    direction-dependent one, and that IsReverse reports the direction correctly;
 * 2) an identically seeded model instance queried only in the reverse direction generates the
 *    transposed channel matrix, with the same number of taps. With the large bandwidth
 *    modeling of TR 38.901 Sec. 7.6.2.2 and antenna arrays of different apertures at the two
 *    ends, this verifies in particular that the number of rays per cluster of Equation
 *    (7.6-8) derives from the maximum aperture over the two arrays and not from the query
 *    direction, which would otherwise break reciprocity.
 *
 * With single-polarized arrays the reverse matrix is checked element by element against the
 * transpose of the forward one. With dual-polarized arrays the coefficients are not element
 * wise reciprocal, since TR 38.901 draws the two cross-polar initial phases of Step 10
 * independently; the realization is still shared between the directions, and the test checks
 * that the total transferred power (the Frobenius norm of the matrix) of the reverse
 * generation matches the forward one exactly, per realization.
 */
class ThreeGppChannelReciprocityTest : public TestCase
{
  public:
    /**
     * Constructor
     * @param largeBandwidth enable the large bandwidth modeling of TR 38.901 Sec. 7.6.2.2
     * @param dualPolarized use dual-polarized arrays at both ends
     */
    ThreeGppChannelReciprocityTest(bool largeBandwidth, bool dualPolarized = false);

  private:
    void DoRun() override;

    /**
     * Create a ThreeGppChannelModel with the test configuration.
     * @param channelConditionModel the channel condition model
     * @return the channel model
     */
    Ptr<ThreeGppChannelModel> CreateChannelModel(
        Ptr<ChannelConditionModel> channelConditionModel) const;

    bool m_largeBandwidth; //!< enable the TR 38.901 Sec. 7.6.2.2 modeling
    bool m_dualPolarized;  //!< use dual-polarized arrays
};

ThreeGppChannelReciprocityTest::ThreeGppChannelReciprocityTest(bool largeBandwidth,
                                                               bool dualPolarized)
    : TestCase("Check the channel matrix reciprocity between the two link directions"),
      m_largeBandwidth(largeBandwidth),
      m_dualPolarized(dualPolarized)
{
}

Ptr<ThreeGppChannelModel>
ThreeGppChannelReciprocityTest::CreateChannelModel(
    Ptr<ChannelConditionModel> channelConditionModel) const
{
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(30.0e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(channelConditionModel));
    if (m_largeBandwidth)
    {
        channelModel->SetAttribute("LargeBandwidthArrayModeling", BooleanValue(true));
        channelModel->SetAttribute("ChannelBandwidth", DoubleValue(400e6));
    }
    channelModel->AssignStreams(1);
    return channelModel;
}

void
ThreeGppChannelReciprocityTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    NodeContainer nodes;
    nodes.Create(2);

    Ptr<MobilityModel> aMob = CreateObject<ConstantPositionMobilityModel>();
    aMob->SetPosition(Vector(0.0, 0.0, 25.0));
    Ptr<MobilityModel> bMob = CreateObject<ConstantPositionMobilityModel>();
    bMob->SetPosition(Vector(50.0, 0.0, 1.5));
    nodes.Get(0)->AggregateObject(aMob);
    nodes.Get(1)->AggregateObject(bMob);

    // Arrays with different apertures at the two ends, so a direction-dependent
    // aperture term in Equation (7.6-8) would yield different tap counts. Each
    // channel model gets its own pair, since a PhasedArrayModel pair tracks
    // whether its channel matrix is up to date and a channel model expects a
    // not-yet-generated pair on the first query.
    auto createAntennas = [this]() {
        Ptr<PhasedArrayModel> aAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(4),
            "NumRows",
            UintegerValue(4),
            "IsDualPolarized",
            BooleanValue(m_dualPolarized),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
        Ptr<PhasedArrayModel> bAntenna = CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(2),
            "NumRows",
            UintegerValue(2),
            "IsDualPolarized",
            BooleanValue(m_dualPolarized),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
        return std::make_pair(aAntenna, bAntenna);
    };
    auto [aAntenna, bAntenna] = createAntennas();

    Ptr<ChannelConditionModel> conditionModel = CreateObject<AlwaysLosChannelConditionModel>();

    // 1) One model queried in both directions: the reverse query must reuse the same
    // stored realization, flagged as reversed.
    Ptr<ThreeGppChannelModel> channelModel = CreateChannelModel(conditionModel);
    Ptr<const ThreeGppChannelModel::ChannelMatrix> hAb =
        channelModel->GetChannel(aMob, bMob, aAntenna, bAntenna);
    Ptr<const ThreeGppChannelModel::ChannelMatrix> hBa =
        channelModel->GetChannel(bMob, aMob, bAntenna, aAntenna);
    NS_TEST_ASSERT_MSG_EQ(hAb,
                          hBa,
                          "The reverse-direction query should reuse the same channel realization");
    NS_TEST_ASSERT_MSG_EQ(hAb->IsReverse(aAntenna->GetId(), bAntenna->GetId()),
                          false,
                          "The realization was generated in the a-to-b direction");
    NS_TEST_ASSERT_MSG_EQ(hAb->IsReverse(bAntenna->GetId(), aAntenna->GetId()),
                          true,
                          "The b-to-a query must be flagged as reversed");

    // 2) An identically seeded model queried only in the reverse direction must generate
    // the transposed matrix with the same tap structure.
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    Ptr<ChannelConditionModel> conditionModelRev = CreateObject<AlwaysLosChannelConditionModel>();
    Ptr<ThreeGppChannelModel> channelModelRev = CreateChannelModel(conditionModelRev);
    auto [aAntennaRev, bAntennaRev] = createAntennas();
    Ptr<const ThreeGppChannelModel::ChannelMatrix> hRev =
        channelModelRev->GetChannel(bMob, aMob, bAntennaRev, aAntennaRev);

    NS_TEST_ASSERT_MSG_EQ(hRev->m_channel.GetNumPages(),
                          hAb->m_channel.GetNumPages(),
                          "The number of taps should not depend on the link direction");
    NS_TEST_ASSERT_MSG_EQ(hRev->m_channel.GetNumRows(),
                          hAb->m_channel.GetNumCols(),
                          "The reverse matrix rows should equal the forward matrix columns");
    NS_TEST_ASSERT_MSG_EQ(hRev->m_channel.GetNumCols(),
                          hAb->m_channel.GetNumRows(),
                          "The reverse matrix columns should equal the forward matrix rows");

    double forwardNorm = 0;
    double reverseNorm = 0;
    double maxElementDiff = 0;
    for (size_t page = 0; page < hAb->m_channel.GetNumPages(); page++)
    {
        for (size_t row = 0; row < hAb->m_channel.GetNumRows(); row++)
        {
            for (size_t col = 0; col < hAb->m_channel.GetNumCols(); col++)
            {
                const std::complex<double> fwd = hAb->m_channel(row, col, page);
                const std::complex<double> rev = hRev->m_channel(col, row, page);
                forwardNorm += std::norm(fwd);
                reverseNorm += std::norm(rev);
                maxElementDiff = std::max(maxElementDiff, std::abs(fwd - rev));
            }
        }
    }

    if (!m_dualPolarized)
    {
        NS_TEST_ASSERT_MSG_LT(maxElementDiff,
                              1e-6,
                              "The reverse-direction channel matrix should be the transpose of "
                              "the forward one");
    }
    else
    {
        // The coefficients are not element-wise reciprocal (independent cross-polar initial
        // phases), but the total transferred power of the shared realization is.
        NS_TEST_ASSERT_MSG_EQ_TOL(reverseNorm / forwardNorm,
                                  1.0,
                                  1e-9,
                                  "The total power of the reverse-direction channel matrix "
                                  "should match the forward one");
    }

    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case that the fixed ray-to-subcluster mapping of the two strongest
 * clusters follows Table 7.5-5 of 3GPP TR 38.901: sub-cluster 2 holds rays
 * 9-12, 17, 18 and sub-cluster 3 rays 13-16 (1-based ray numbers).
 *
 * With single-element isotropic arrays at both ends, every per-ray channel
 * coefficient of (7.5-22) collapses to sqrt(Pn/M) * exp(j Phi_theta_theta),
 * with the initial phase taken from the channel parameters: each sub-cluster
 * entry of the channel matrix can be recomputed by hand from the generated
 * parameters and compared against the matrix produced by the model.
 */
class ThreeGppSubClusterMappingTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppSubClusterMappingTest();

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;
};

ThreeGppSubClusterMappingTest::ThreeGppSubClusterMappingTest()
    : TestCase("Check the Table 7.5-5 ray-to-subcluster mapping against manually computed values")
{
}

void
ThreeGppSubClusterMappingTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    // NLOS keeps the LOS ray out of the first tap, so every matrix entry is a
    // pure sum of ray phasors.
    Ptr<ChannelConditionModel> condModel = CreateObject<NeverLosChannelConditionModel>();
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(condModel));

    NodeContainer nodes;
    nodes.Create(2);
    Ptr<MobilityModel> aMob = CreateObject<ConstantPositionMobilityModel>();
    aMob->SetPosition(Vector(0.0, 0.0, 25.0));
    nodes.Get(0)->AggregateObject(aMob);
    Ptr<MobilityModel> bMob = CreateObject<ConstantPositionMobilityModel>();
    bMob->SetPosition(Vector(70.0, 20.0, 1.5));
    nodes.Get(1)->AggregateObject(bMob);

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };
    Ptr<PhasedArrayModel> aAntenna = makeAntenna();
    Ptr<PhasedArrayModel> bAntenna = makeAntenna();
    // The manual computation below drops the element steering phases, which
    // requires the single element of both arrays to sit at the origin.
    NS_TEST_ASSERT_MSG_EQ(aAntenna->GetElementLocation(0).GetLength(),
                          0.0,
                          "The single array element is expected at the origin");

    auto channelMatrix = channelModel->GetChannel(aMob, bMob, aAntenna, bAntenna);
    const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channelModel->GetParams(aMob, bMob));
    NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");

    const uint16_t nClusters = params->m_reducedClusterNumber;
    const uint8_t nRays = 20; // UMa, Table 7.5-6
    // 1-based Table 7.5-5 ray numbers of the three sub-clusters, as 0-based
    // ray indices.
    const std::vector<std::vector<uint8_t>> subClusterRays = {
        {0, 1, 2, 3, 4, 5, 6, 7, 18, 19},
        {8, 9, 10, 11, 16, 17},
        {12, 13, 14, 15},
    };

    // The sub-cluster pages are appended in cluster-index order.
    std::vector<uint16_t> strongestClusters;
    for (uint16_t n = 0; n < nClusters; n++)
    {
        if (n == params->m_cluster1st || n == params->m_cluster2nd)
        {
            strongestClusters.push_back(n);
        }
    }
    NS_TEST_ASSERT_MSG_GT(strongestClusters.size(), 0, "No strongest cluster found");

    uint16_t subClusterPage = nClusters;
    for (const auto n : strongestClusters)
    {
        const double scale = std::sqrt(params->m_clusterPower[n] / nRays);
        for (uint8_t sc = 0; sc < 3; sc++)
        {
            std::complex<double> expected(0.0, 0.0);
            for (const auto m : subClusterRays[sc])
            {
                expected += std::polar(1.0, params->m_clusterPhase[n][m][0]);
            }
            expected *= scale;
            // Sub-cluster 1 replaces the cluster page; 2 and 3 are appended.
            const uint16_t page = (sc == 0) ? n : subClusterPage + sc - 1;
            const std::complex<double> actual = channelMatrix->m_channel(0, 0, page);
            NS_TEST_ASSERT_MSG_EQ_TOL(actual.real(),
                                      expected.real(),
                                      1e-9 + 1e-6 * std::abs(expected),
                                      "Sub-cluster " << +sc + 1 << " of cluster " << +n
                                                     << " does not match the Table 7.5-5 mapping");
            NS_TEST_ASSERT_MSG_EQ_TOL(actual.imag(),
                                      expected.imag(),
                                      1e-9 + 1e-6 * std::abs(expected),
                                      "Sub-cluster " << +sc + 1 << " of cluster " << +n
                                                     << " does not match the Table 7.5-5 mapping");
        }
        subClusterPage += 2;
    }

    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case that the blockage attenuation of the LOS ray scales the amplitude
 * by 10^(-A/20) for an attenuation of A dB.
 *
 * With LosRayOnly enabled and single-element isotropic arrays, the only
 * channel matrix entry is the LOS ray of (7.5-29), whose magnitude is exactly
 * the blockage amplitude attenuation: it can be compared against the value
 * manually computed from the per-cluster attenuation stored in the channel
 * parameters.
 */
class ThreeGppLosBlockageAttenuationTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppLosBlockageAttenuationTest();

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;
};

ThreeGppLosBlockageAttenuationTest::ThreeGppLosBlockageAttenuationTest()
    : TestCase("Check the LOS ray blockage attenuation against manually computed values")
{
}

void
ThreeGppLosBlockageAttenuationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    Ptr<ChannelConditionModel> condModel = CreateObject<AlwaysLosChannelConditionModel>();
    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(30e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(condModel));
    channelModel->SetAttribute("LosRayOnly", BooleanValue(true));
    channelModel->SetAttribute("Blockage", BooleanValue(true));

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };

    constexpr uint32_t numUes = 20;
    NodeContainer nodes;
    nodes.Create(1 + numUes);
    Ptr<MobilityModel> siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    nodes.Get(0)->AggregateObject(siteMob);
    Ptr<PhasedArrayModel> siteAntenna = makeAntenna();

    uint32_t numAttenuatedLinks = 0;
    for (uint32_t u = 0; u < numUes; u++)
    {
        Ptr<MobilityModel> ueMob = CreateObject<ConstantPositionMobilityModel>();
        ueMob->SetPosition(Vector(20.0 + 10.0 * (u % 5), 15.0 + 25.0 * (u / 5), 1.5));
        nodes.Get(1 + u)->AggregateObject(ueMob);

        auto channelMatrix = channelModel->GetChannel(siteMob, ueMob, siteAntenna, makeAntenna());
        const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channelModel->GetParams(siteMob, ueMob));
        NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");

        const double attenuationDb = params->m_attenuation_dB[0];
        numAttenuatedLinks += attenuationDb > 0.5;
        const double expected = std::pow(10.0, -attenuationDb / 20.0);
        NS_TEST_ASSERT_MSG_EQ_TOL(std::abs(channelMatrix->m_channel(0, 0, 0)),
                                  expected,
                                  1e-9 + 1e-6 * expected,
                                  "The LOS ray amplitude should be attenuated by 10^(-A/20) for "
                                  "a blockage attenuation of A dB");
    }
    // The check above is trivially satisfied by unblocked links: require that
    // the deployment actually produced blocked ones.
    NS_TEST_ASSERT_MSG_GT(numAttenuatedLinks,
                          0,
                          "No link was attenuated by the blockage model; the test needs at least "
                          "one to exercise the LOS attenuation scaling");

    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Test case for ThreeGppChannelModel::WrapAngles: an inclination outside
 * [0, pi] must be mirrored through the pole (2 pi - theta, phi + pi), so a
 * ray just past the nadir stays near the nadir and a negative inclination
 * stays near the zenith.
 */
class ThreeGppChannelWrapAnglesTest : public TestCase
{
  public:
    ThreeGppChannelWrapAnglesTest();

  private:
    void DoRun() override;
};

ThreeGppChannelWrapAnglesTest::ThreeGppChannelWrapAnglesTest()
    : TestCase("Check the wrapping of azimuth and inclination angles")
{
}

void
ThreeGppChannelWrapAnglesTest::DoRun()
{
    const double tol = 1e-9;
    // In range: unchanged.
    auto [az, incl] = ThreeGppChannelModel::WrapAngles(0.3, 1.0);
    NS_TEST_ASSERT_MSG_EQ_TOL(az, 0.3, tol, "azimuth changed inside the range");
    NS_TEST_ASSERT_MSG_EQ_TOL(incl, 1.0, tol, "inclination changed inside the range");
    // Just past the nadir: stays just above the nadir, on the opposite azimuth.
    std::tie(az, incl) = ThreeGppChannelModel::WrapAngles(0.3, M_PI + 0.2);
    NS_TEST_ASSERT_MSG_EQ_TOL(incl, M_PI - 0.2, tol, "inclination past the nadir");
    NS_TEST_ASSERT_MSG_EQ_TOL(az, 0.3 + M_PI, tol, "azimuth past the nadir");
    // Just above the zenith (negative inclination): stays near the zenith.
    std::tie(az, incl) = ThreeGppChannelModel::WrapAngles(0.3, -0.2);
    NS_TEST_ASSERT_MSG_EQ_TOL(incl, 0.2, tol, "negative inclination");
    NS_TEST_ASSERT_MSG_EQ_TOL(az, 0.3 + M_PI, tol, "azimuth of a negative inclination");
    // Azimuth wraps into [0, 2 pi).
    std::tie(az, incl) = ThreeGppChannelModel::WrapAngles(-0.3, 1.0);
    NS_TEST_ASSERT_MSG_EQ_TOL(az, 2 * M_PI - 0.3, tol, "negative azimuth");
}

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * Unit test for the GPU mezzanine's element field-pattern tables. Verifies that
 * ThreeGppChannelModelWgpuMezzanine::BuildElementPatternTables reproduces
 * ThreeGppAntennaModel::GetGainDb (TR 38.901 Table 7.3-1) for BOTH the OUTDOOR
 * (65deg/65deg, SLA_V 30, A_max 30, 8 dBi) and INDOOR (90deg/90deg, 25, 25,
 * 5 dBi) radiation patterns. Guards against the GPU hardcoding the OUTDOOR
 * element (the historical defect) and against any future divergence between the
 * GPU per-element pattern and the CPU antenna model.
 */
class ThreeGppGpuElementPatternTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppGpuElementPatternTest();

    /**
     * Destructor
     */
    ~ThreeGppGpuElementPatternTest() override;

  private:
    /**
     * Build the test scenario
     */
    void DoRun() override;

    /**
     * Check that the GPU tables reproduce GetGainDb for one radiation pattern.
     * @param patternName the RadiationPattern attribute value ("Outdoor" or "Indoor")
     */
    void CheckPattern(const std::string& patternName);
};

ThreeGppGpuElementPatternTest::ThreeGppGpuElementPatternTest()
    : TestCase("GPU mezzanine element pattern matches ThreeGppAntennaModel::GetGainDb")
{
}

ThreeGppGpuElementPatternTest::~ThreeGppGpuElementPatternTest()
{
}

void
ThreeGppGpuElementPatternTest::CheckPattern(const std::string& patternName)
{
    Ptr<ThreeGppAntennaModel> elem = CreateObject<ThreeGppAntennaModel>();
    elem->SetAttribute("RadiationPattern", StringValue(patternName));

    std::vector<float> thetaDb;
    std::vector<float> phiDb;
    float geMaxDb = 0;
    float aMaxDb = 0;
    ThreeGppChannelModelWgpuMezzanine::BuildElementPatternTables(*elem,
                                                                 thetaDb,
                                                                 phiDb,
                                                                 geMaxDb,
                                                                 aMaxDb);

    NS_TEST_ASSERT_MSG_EQ(thetaDb.size(), 181, "Vertical cut table must have 181 entries");
    NS_TEST_ASSERT_MSG_EQ(phiDb.size(), 360, "Horizontal cut table must have 360 entries");

    // The boresight (theta=90, phi=0) gain must equal the element gain.
    NS_TEST_ASSERT_MSG_EQ_TOL(static_cast<double>(geMaxDb),
                              elem->GetAntennaElementGain(),
                              1e-3,
                              "Boresight element gain mismatch (" << patternName << ")");

    // Sweep the (theta, phi) plane (avoiding the +-180 deg boundary where the
    // GetGainDb angle assertion could trip on float rounding) and confirm the
    // kernel reconstruction A_db = geMax - min(aMax, -(A_v + A_h)) equals
    // GetGainDb everywhere.
    for (int thetaDeg : {0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 179})
    {
        for (int phiDeg : {-179, -135, -90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90, 135, 179})
        {
            const int t = thetaDeg;                             // table theta index 0..180
            const int f = (phiDeg < 0) ? phiDeg + 360 : phiDeg; // signed-phi index 0..359
            const double aTable =
                static_cast<double>(geMaxDb) -
                std::min(static_cast<double>(aMaxDb),
                         -(static_cast<double>(thetaDb[t]) + static_cast<double>(phiDb[f])));
            const double aRef =
                elem->GetGainDb(Angles(DegreesToRadians(static_cast<double>(phiDeg)),
                                       DegreesToRadians(static_cast<double>(thetaDeg))));
            NS_TEST_ASSERT_MSG_EQ_TOL(aTable,
                                      aRef,
                                      0.05,
                                      "GPU element pattern (" << patternName
                                                              << ") must match GetGainDb at theta="
                                                              << thetaDeg << " phi=" << phiDeg);
        }
    }
}

void
ThreeGppGpuElementPatternTest::DoRun()
{
    CheckPattern("Outdoor");
    CheckPattern("Indoor");
}

/**
 * @ingroup spectrum-tests
 *
 * A terminal panel must keep its own element when it has the element count of
 * a site panel.
 *
 * Panels of one batch share a device config when the kernels cannot tell
 * them apart. Matching on the element count and the bearing alone gave every
 * single-element isotropic terminal after the first the config of a
 * single-element directional site, so the terminals took the site's pattern.
 * A site facing +x then serves the terminals in front of it about as weakly as
 * those behind it, the two patterns cancelling, where the isotropic terminals
 * must see the site's front-to-back ratio.
 */
class ThreeGppGpuMixedElementTest : public TestCase
{
  public:
    ThreeGppGpuMixedElementTest()
        : TestCase("Isotropic terminals keep their element next to a directional site")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppGpuMixedElementTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto mez = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    mez->SetAttribute("Frequency", DoubleValue(4e9));
    mez->SetAttribute("Scenario", StringValue("UMa"));
    mez->SetAttribute("ChannelConditionModel",
                      PointerValue(CreateObject<ThreeGppUmaChannelConditionModel>()));
    PhasedArrayModel::ComplexVector one(1);
    one[0] = 1.0;
    auto site = CreateObject<Node>();
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0, 0, 25));
    site->AggregateObject(siteMob);
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumRows",
        UintegerValue(1),
        "NumColumns",
        UintegerValue(1),
        "AntennaElement",
        PointerValue(CreateObject<ThreeGppAntennaModel>()));
    siteAnt->SetBeamformingVector(one);

    const int perSide = 40;
    std::vector<ThreeGppChannelModelWgpuMezzanine::UncachedBatchLink> links;
    for (int side : {1, -1})
    {
        for (int k = 0; k < perSide; ++k)
        {
            auto ue = CreateObject<Node>();
            auto ueMob = CreateObject<ConstantPositionMobilityModel>();
            ueMob->SetPosition(Vector(side * 200.0, -195.0 + 10.0 * k, 1.5));
            ue->AggregateObject(ueMob);
            auto ueAnt = CreateObjectWithAttributes<UniformPlanarArray>(
                "NumRows",
                UintegerValue(1),
                "NumColumns",
                UintegerValue(1),
                "AntennaElement",
                PointerValue(CreateObject<IsotropicAntennaModel>()));
            ueAnt->SetBeamformingVector(one);
            links.push_back({siteMob, ueMob, siteAnt, ueAnt});
        }
    }
    SpectrumValue5MhzFactory sf;
    uint32_t numRb = 0;
    const auto perRb =
        mez->ComputeUncachedBatchPerRb(links, sf.CreateTxPowerSpectralDensity(0.1, 1), numRb);
    if (perRb.empty())
    {
        Simulator::Destroy();
        return; // no GPU back-end
    }
    double front = 0;
    double back = 0;
    for (size_t l = 0; l < links.size(); ++l)
    {
        for (uint32_t rb = 0; rb < numRb; ++rb)
        {
            (l < static_cast<size_t>(perSide) ? front : back) += perRb[l * numRb + rb];
        }
    }
    // The channel gain is normalized: an isotropic terminal in front of the
    // site sees the site element's gain, and a terminal taking the site's
    // pattern loses it again to its own back lobe.
    NS_TEST_EXPECT_MSG_GT(10 * std::log10(front / (perSide * numRb)),
                          0.0,
                          "the terminals in front of the site lost the site's element gain");
    NS_TEST_EXPECT_MSG_GT(10 * std::log10(front / back),
                          10.0,
                          "the terminals in front of the site are not served better than those "
                          "behind it");
    Simulator::Destroy();
}

#endif // NS3_3GPP_GPU

/**
 * @ingroup spectrum-tests
 *
 * A channel model that hands back one fixed, already generated realization.
 *
 * It lets the CPU loss model evaluate the very channel another back-end
 * produced, so that everything after generation, the contraction of elements
 * onto ports and beams and the psd written from it, is compared between the
 * two on the same realization.
 */
class FixedChannelModel : public ThreeGppChannelModel
{
  public:
    Ptr<const ChannelMatrix> GetChannel(Ptr<const MobilityModel> aMob,
                                        Ptr<const MobilityModel> bMob,
                                        Ptr<const PhasedArrayModel> aAntenna,
                                        Ptr<const PhasedArrayModel> bAntenna) override
    {
        return m_matrix;
    }

    Ptr<const ChannelParams> GetParams(Ptr<const MobilityModel> aMob,
                                       Ptr<const MobilityModel> bMob) const override
    {
        return m_params;
    }

    Ptr<const ChannelMatrix> m_matrix; //!< the realization to hand back
    Ptr<const ChannelParams> m_params; //!< its parameters
};

/**
 * @ingroup spectrum-tests
 *
 * A channel matrix refilled in place must not be served with the long term of
 * its previous contents.
 *
 * The loss model caches the long term per link and beam pair and validates the
 * entry against the matrix's generation stamp. A back-end that keeps the
 * matrix object and refills it in place is expected to advance the stamp; if a
 * refill does not, the stamp and the beams still match and the cache hands
 * back the previous realization's long term for a whole update period, which
 * is how the device's beam selection came to disagree with the delivered
 * channel. The entry therefore also carries a fingerprint of the contents.
 */
class ThreeGppLongTermCacheRefillTest : public TestCase
{
  public:
    ThreeGppLongTermCacheRefillTest();

  private:
    void DoRun() override;
};

ThreeGppLongTermCacheRefillTest::ThreeGppLongTermCacheRefillTest()
    : TestCase("A channel matrix refilled in place is not served with its previous long term")
{
}

void
ThreeGppLongTermCacheRefillTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
    auto termAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(1),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(40.0, 20.0, 1.5));
    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);
    siteAnt->SetBeamformingVector(
        siteAnt->GetBeamformingVector(Angles(termMob->GetPosition(), siteMob->GetPosition())));
    termAnt->SetBeamformingVector(
        termAnt->GetBeamformingVector(Angles(siteMob->GetPosition(), termMob->GetPosition())));

    auto generator = CreateObject<ThreeGppChannelModel>();
    generator->SetAttribute("Frequency", DoubleValue(4e9));
    generator->SetAttribute("Scenario", StringValue("UMa"));
    generator->SetAttribute("ChannelConditionModel",
                            PointerValue(CreateObject<ThreeGppUmaChannelConditionModel>()));
    auto drawn = generator->GetChannel(siteMob, termMob, siteAnt, termAnt);

    // A model that keeps handing out the same matrix object.
    auto fixed = CreateObject<FixedChannelModel>();
    auto matrix = Create<ThreeGppChannelModel::ChannelMatrix>(*drawn);
    fixed->m_matrix = matrix;
    fixed->m_params = generator->GetParams(siteMob, termMob);
    fixed->SetAttribute("Frequency", DoubleValue(4e9));
    fixed->SetAttribute("Scenario", StringValue("UMa"));
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(fixed);

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto evaluate = [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        auto rx = splm->CalcRxPowerSpectralDensity(p,
                                                   siteMob,
                                                   termMob,
                                                   siteAnt,
                                                   termAnt,
                                                   siteAnt->GetBeamformingVector(),
                                                   termAnt->GetBeamformingVector());
        return Sum(*rx->psd);
    };
    const double before = evaluate();
    NS_TEST_ASSERT_MSG_GT(before, 0.0, "no power delivered before the refill");

    // Refill in place: twice the field, and the stamp left alone, as a refill
    // that forgot to advance it would.
    auto& values = matrix->m_channel;
    for (size_t r = 0; r < values.GetNumRows(); ++r)
    {
        for (size_t c = 0; c < values.GetNumCols(); ++c)
        {
            for (size_t pg = 0; pg < values.GetNumPages(); ++pg)
            {
                values(r, c, pg) *= 2.0;
            }
        }
    }
    const double after = evaluate();
    NS_TEST_ASSERT_MSG_EQ_TOL(after,
                              4.0 * before,
                              1e-9 * 4.0 * before,
                              "the delivered power did not follow the refilled matrix (cached "
                              "long term served): "
                                  << after << " against " << 4.0 * before);
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Exposes the long-term computation of the loss model to a test.
 */
class LongTermExposer : public ThreeGppSpectrumPropagationLossModel
{
  public:
    /// @copydoc ThreeGppSpectrumPropagationLossModel::CalcLongTerm
    using ThreeGppSpectrumPropagationLossModel::CalcLongTerm;
};

/**
 * @ingroup spectrum-tests
 *
 * The long term of a ported array applies, to a port's k-th element, the beam
 * vector's entry at that element's offset from the port's first element.
 *
 * With one row of elements per port that offset is k itself, and every ported
 * layout the suite exercised so far was of that kind, so a computation that
 * reads the first elemsPerPort entries verbatim passes them all. A port that
 * spans several rows, the site array of the dense urban calibration, then has
 * the first row's phases applied to every row: the beam decoheres and the link
 * loses tens of dB. The reference here is the contract itself, written out
 * from the array's own port-to-element mapping, on a layout where the two
 * readings differ.
 */
class ThreeGppCalcLongTermPortOffsetTest : public TestCase
{
  public:
    ThreeGppCalcLongTermPortOffsetTest();

  private:
    void DoRun() override;
};

ThreeGppCalcLongTermPortOffsetTest::ThreeGppCalcLongTermPortOffsetTest()
    : TestCase("Long term of a port spanning several rows takes the weights at the element offsets")
{
}

void
ThreeGppCalcLongTermPortOffsetTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    // Eight elements per port, stacked in a column: the offsets are multiples
    // of the column count, not consecutive.
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumRows",
        UintegerValue(8),
        "NumColumns",
        UintegerValue(8),
        "IsDualPolarized",
        BooleanValue(true),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(8),
        "AntennaElement",
        PointerValue(CreateObject<ThreeGppAntennaModel>()));
    auto termAnt = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumRows",
        UintegerValue(2),
        "NumColumns",
        UintegerValue(2),
        "IsDualPolarized",
        BooleanValue(true),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(2),
        "AntennaElement",
        PointerValue(CreateObject<IsotropicAntennaModel>()));

    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(30.0, 15.0, 1.5));
    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    // Beams pointed at each other: the terminal sits well below the site, so
    // the phase ramp down a column is not the ramp along a row.
    const auto sW =
        siteAnt->GetBeamformingVector(Angles(termMob->GetPosition(), siteMob->GetPosition()));
    const auto uW =
        termAnt->GetBeamformingVector(Angles(siteMob->GetPosition(), termMob->GetPosition()));

    auto channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(4e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel",
                               PointerValue(CreateObject<ThreeGppUmaChannelConditionModel>()));
    auto matrix = channelModel->GetChannel(siteMob, termMob, siteAnt, termAnt);
    const auto& h = matrix->m_channel;

    auto lt = CreateObject<LongTermExposer>()->CalcLongTerm(matrix, siteAnt, termAnt, sW, uW);
    NS_TEST_ASSERT_MSG_EQ(lt->GetNumRows(), termAnt->GetNumPorts(), "rows are not receive ports");
    NS_TEST_ASSERT_MSG_EQ(lt->GetNumCols(),
                          siteAnt->GetNumPorts(),
                          "columns are not transmit ports");
    NS_TEST_ASSERT_MSG_EQ(lt->GetNumPages(), h.GetNumPages(), "pages are not clusters");

    // The contract, and the verbatim reading it is told apart from.
    auto reference = [&](bool verbatim) {
        MatrixBasedChannelModel::Complex3DVector ref(lt->GetNumRows(),
                                                     lt->GetNumCols(),
                                                     lt->GetNumPages());
        for (uint16_t s = 0; s < siteAnt->GetNumPorts(); ++s)
        {
            for (uint16_t u = 0; u < termAnt->GetNumPorts(); ++u)
            {
                for (size_t c = 0; c < h.GetNumPages(); ++c)
                {
                    std::complex<double> acc{0.0, 0.0};
                    for (size_t j = 0; j < siteAnt->GetNumElemsPerPort(); ++j)
                    {
                        const auto sIdx = siteAnt->ArrayIndexFromPortIndex(s, j);
                        const auto sOff =
                            verbatim ? j : sIdx - siteAnt->ArrayIndexFromPortIndex(s, 0);
                        for (size_t k = 0; k < termAnt->GetNumElemsPerPort(); ++k)
                        {
                            const auto uIdx = termAnt->ArrayIndexFromPortIndex(u, k);
                            const auto uOff =
                                verbatim ? k : uIdx - termAnt->ArrayIndexFromPortIndex(u, 0);
                            acc += uW[uOff] * h(uIdx, sIdx, c) * sW[sOff];
                        }
                    }
                    ref(u, s, c) = acc;
                }
            }
        }
        return ref;
    };
    const auto want = reference(false);
    const auto verbatim = reference(true);

    double scale = 0.0;
    double apart = 0.0;
    for (size_t i = 0; i < want.GetSize(); ++i)
    {
        scale = std::max(scale, std::abs(want.GetValues()[i]));
        apart = std::max(apart, std::abs(want.GetValues()[i] - verbatim.GetValues()[i]));
    }
    NS_TEST_ASSERT_MSG_GT(scale, 0.0, "the long term came out empty");
    NS_TEST_ASSERT_MSG_GT(apart,
                          0.1 * scale,
                          "this layout does not tell the offset reading from the verbatim one");

    for (size_t u = 0; u < want.GetNumRows(); ++u)
    {
        for (size_t s = 0; s < want.GetNumCols(); ++s)
        {
            for (size_t c = 0; c < want.GetNumPages(); ++c)
            {
                NS_TEST_ASSERT_MSG_EQ_TOL(std::abs((*lt)(u, s, c) - want(u, s, c)),
                                          0.0,
                                          1e-9 * scale,
                                          "port (" << u << "," << s << ") cluster " << c << " is "
                                                   << (*lt)(u, s, c) << " against " << want(u, s, c)
                                                   << " from the port-to-element mapping");
            }
        }
    }
    Simulator::Destroy();
}

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * Exposes the CPU channel generation so a test can drive it from parameters
 * drawn elsewhere. ThreeGppChannelParams carries the ray angles, the initial
 * phases and the cross-polarization ratios, so the generation is a pure
 * function of the parameters and the geometry: given the parameters a device
 * drew, this reproduces the matrix the CPU would have built from them, which is
 * what makes the two comparable element by element rather than only in
 * distribution.
 */
class CpuChannelReplay : public ThreeGppChannelModel
{
  public:
    /// @copydoc ThreeGppChannelModel::GetThreeGppTable
    using ThreeGppChannelModel::GetThreeGppTable;
    /// @copydoc ThreeGppChannelModel::GetNewChannel
    using ThreeGppChannelModel::GetNewChannel;
};
#endif // NS3_3GPP_GPU

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * Reverse-link parity between the CPU channel and the GPU back-end.
 *
 * A link is evaluated in both directions with the same antennas and the same
 * beams. The spectrum channel matrix of the reverse evaluation must be the
 * transpose of the forward one: the two share a channel realization, and the
 * only difference the model is entitled to make is the orientation it hands
 * back to the caller. This holds element by element, needs no matching random
 * draw between the two back-ends, and is checked on each of them in turn.
 *
 * The uplink of a cellular scenario is almost entirely reverse evaluations,
 * whereas the downlink has almost none, so a defect here is invisible in a
 * downlink comparison and shifts every uplink SINR. Nothing else in the suite
 * compares a device-generated channel matrix against the CPU's, in either
 * orientation, which is how a 6 dB uplink offset went unnoticed.
 */
class ThreeGppGpuReverseLinkTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppGpuReverseLinkTest();

  private:
    void DoRun() override;

    /**
     * Evaluate one link both ways on one channel model and compare the two
     * spectrum channel matrices.
     *
     * @param channelModel the channel model to exercise (CPU or GPU back-end)
     * @param label name used in the failure messages
     */
    void CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel, const std::string& label);

    /**
     * Rebuild the device's channel matrix on the CPU from the very parameters
     * the device drew, and compare the two element by element.
     *
     * @param channelModel the device-backed channel model, already exercised
     * @param sMob the mobility model of the transmitting end
     * @param uMob the mobility model of the receiving end
     * @param sAnt the antenna of the transmitting end
     * @param uAnt the antenna of the receiving end
     */
    void CheckAgainstCpuReplay(Ptr<MatrixBasedChannelModel> channelModel,
                               Ptr<const MobilityModel> sMob,
                               Ptr<const MobilityModel> uMob,
                               Ptr<const PhasedArrayModel> sAnt,
                               Ptr<const PhasedArrayModel> uAnt);

    /**
     * Check that the delivered power spectral density is the one the delivered
     * channel matrix implies.
     *
     * With no precoding the model's own contract is
     * psd[rb] = (1/nTx) * sum_rx |sum_tx H[rx,tx,rb]|^2, H already carrying
     * sqrt of the transmitted psd. A receiver reads the psd, so a matrix that
     * is right while the psd was never written from it is invisible to every
     * comparison of matrices, and the signal arrives as if the channel applied
     * nothing at all.
     *
     * @param params the evaluated signal, carrying both psd and matrix
     * @param txPsd the psd handed to the evaluation
     * @param label name used in the failure messages
     */
    void CheckPsdMatchesMatrix(Ptr<const SpectrumSignalParameters> params,
                               Ptr<const SpectrumValue> txPsd,
                               const std::string& label);
};

ThreeGppGpuReverseLinkTest::ThreeGppGpuReverseLinkTest()
    : TestCase("A reverse-direction evaluation transposes the forward channel matrix")
{
}

void
ThreeGppGpuReverseLinkTest::CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel,
                                          const std::string& label)
{
    const bool replayOnCpu = label.find("GPU") != std::string::npos;
    // Asymmetric port counts on purpose: a normalization or projection applied
    // with the channel matrix's own orientation instead of the caller's cancels
    // out when both ends have the same number of ports.
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(4),
                                                                  "NumColumns",
                                                                  UintegerValue(4));
    auto termAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(1),
                                                                  "NumColumns",
                                                                  UintegerValue(2));

    // Both ends need a beam before they can be evaluated; a uniform one keeps
    // the comparison about the orientation rather than about the beam.
    auto uniformBeam = [](Ptr<UniformPlanarArray> ant) {
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        const std::complex<double> v(1.0 / std::sqrt(double(n)), 0.0);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = v;
        }
        ant->SetBeamformingVector(w);
    };
    uniformBeam(siteAnt);
    uniformBeam(termAnt);

    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(70.0, 40.0, 1.5));
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channelModel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObject<ThreeGppUmaChannelConditionModel>()));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);

    auto evaluate = [&](Ptr<const MobilityModel> aMob,
                        Ptr<const MobilityModel> bMob,
                        Ptr<const PhasedArrayModel> aAnt,
                        Ptr<const PhasedArrayModel> bAnt) {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = txPsd->Copy();
        return spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                        aMob,
                                                        bMob,
                                                        aAnt,
                                                        bAnt,
                                                        aAnt->GetBeamformingVector(),
                                                        bAnt->GetBeamformingVector());
    };

    // A batching back-end only generates on its own device for the links it was
    // handed, and it has to be told before the first evaluation: once the link
    // has a matrix it counts as prepared and the batch stays empty. Without
    // this the GPU leg silently measures the CPU base class and the test passes
    // without having exercised the device at all.
    channelModel->PrepareLinks({{siteMob, termMob, siteAnt, termAnt}});

    // The first evaluation draws the realization; both directions then share it.
    auto fwd = evaluate(siteMob, termMob, siteAnt, termAnt);
    auto rev = evaluate(termMob, siteMob, termAnt, siteAnt);

    NS_TEST_ASSERT_MSG_NE(fwd->spectrumChannelMatrix,
                          nullptr,
                          label << ": the forward evaluation produced no channel matrix");
    NS_TEST_ASSERT_MSG_NE(rev->spectrumChannelMatrix,
                          nullptr,
                          label << ": the reverse evaluation produced no channel matrix");

    const auto& f = *fwd->spectrumChannelMatrix;
    const auto& r = *rev->spectrumChannelMatrix;

    NS_TEST_ASSERT_MSG_EQ(r.GetNumRows(),
                          f.GetNumCols(),
                          label << ": the reverse matrix is not the forward one's transpose "
                                   "(rows against columns)");
    NS_TEST_ASSERT_MSG_EQ(r.GetNumCols(),
                          f.GetNumRows(),
                          label << ": the reverse matrix is not the forward one's transpose "
                                   "(columns against rows)");
    NS_TEST_ASSERT_MSG_EQ(r.GetNumPages(),
                          f.GetNumPages(),
                          label << ": the two directions disagree on the number of RBs");

    // Element-wise, on the resource block carrying the most power, so that a
    // failure reports a cell whose value is worth looking at.
    size_t page = 0;
    double best = -1.0;
    for (size_t p = 0; p < f.GetNumPages(); ++p)
    {
        double acc = 0.0;
        for (size_t i = 0; i < f.GetNumRows() * f.GetNumCols(); ++i)
        {
            acc += std::norm(f.GetPagePtr(p)[i]);
        }
        if (acc > best)
        {
            best = acc;
            page = p;
        }
    }
    NS_TEST_ASSERT_MSG_GT(best, 0.0, label << ": every resource block came back empty");

    const double scale = std::sqrt(best / double(f.GetNumRows() * f.GetNumCols()));
    for (size_t rx = 0; rx < f.GetNumRows(); ++rx)
    {
        for (size_t tx = 0; tx < f.GetNumCols(); ++tx)
        {
            const std::complex<double> a = f(rx, tx, page);
            const std::complex<double> b = r(tx, rx, page);
            NS_TEST_ASSERT_MSG_EQ_TOL(std::abs(a - b),
                                      0.0,
                                      1e-9 + 1e-6 * scale,
                                      label << ": forward (" << rx << "," << tx << ") and reverse ("
                                            << tx << "," << rx << ") differ on RB " << page << ": "
                                            << a << " against " << b);
        }
    }

    // Both directions: uplink is the one that matters here, and it is the one
    // no other check in the suite reaches.
    CheckPsdMatchesMatrix(fwd, txPsd, label + ", downlink");
    CheckPsdMatchesMatrix(rev, txPsd, label + ", uplink");

    // Only worth doing for a device: replaying the CPU's own draw through the
    // CPU would compare it with itself.
    if (replayOnCpu)
    {
        CheckAgainstCpuReplay(channelModel, siteMob, termMob, siteAnt, termAnt);
    }
}

void
ThreeGppGpuReverseLinkTest::CheckAgainstCpuReplay(Ptr<MatrixBasedChannelModel> channelModel,
                                                  Ptr<const MobilityModel> sMob,
                                                  Ptr<const MobilityModel> uMob,
                                                  Ptr<const PhasedArrayModel> sAnt,
                                                  Ptr<const PhasedArrayModel> uAnt)
{
    auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channelModel->GetParams(sMob, uMob));
    NS_TEST_ASSERT_MSG_NE(params, nullptr, "the device published no channel parameters");
    NS_TEST_ASSERT_MSG_GT(params->m_reducedClusterNumber,
                          0,
                          "the device published parameters with no clusters");

    auto device = channelModel->GetChannel(sMob, uMob, sAnt, uAnt);
    NS_TEST_ASSERT_MSG_NE(device, nullptr, "the device published no channel matrix");

    auto replay = CreateObject<CpuChannelReplay>();
    replay->SetAttribute("Frequency", DoubleValue(4e9));
    replay->SetAttribute("Scenario", StringValue("UMa"));
    auto condition =
        CreateObject<ThreeGppUmaChannelConditionModel>()->GetChannelCondition(sMob, uMob);
    auto table = replay->GetThreeGppTable(sMob, uMob, condition);
    auto expected = replay->GetNewChannel(params, table, sMob, uMob, sAnt, uAnt);
    NS_TEST_ASSERT_MSG_NE(expected, nullptr, "the CPU replay produced no channel matrix");

    const auto& d = device->m_channel;
    const auto& e = expected->m_channel;
    NS_TEST_ASSERT_MSG_EQ(d.GetNumRows(), e.GetNumRows(), "replayed matrix has other rows");
    NS_TEST_ASSERT_MSG_EQ(d.GetNumCols(), e.GetNumCols(), "replayed matrix has other columns");
    NS_TEST_ASSERT_MSG_EQ(d.GetNumPages(), e.GetNumPages(), "replayed matrix has other clusters");

    // Compare the per-cluster power, which is what a SINR depends on, before
    // the individual coefficients: a phase convention that differs harmlessly
    // would otherwise bury the one difference that matters.
    // Element by element, not only the cluster power: a phase or polarisation
    // slip keeps the power of a cluster and still changes every beamformed gain.
    double worstElem = 0.0;
    double rms = 0.0;
    for (size_t c = 0; c < d.GetNumPages(); ++c)
    {
        double pd = 0.0;
        double pe = 0.0;
        for (size_t i = 0; i < d.GetNumRows() * d.GetNumCols(); ++i)
        {
            pd += std::norm(d.GetPagePtr(c)[i]);
            pe += std::norm(e.GetPagePtr(c)[i]);
            worstElem = std::max(worstElem, std::abs(d.GetPagePtr(c)[i] - e.GetPagePtr(c)[i]));
        }
        rms += pe;
        NS_TEST_ASSERT_MSG_EQ(std::isfinite(pe),
                              true,
                              "the CPU replay of cluster " << c << " is not finite: the device "
                                                           << "published incomplete parameters");
        const double ref = std::max(pd, pe);
        NS_TEST_ASSERT_MSG_EQ_TOL(pd,
                                  pe,
                                  1e-12 + 1e-3 * ref,
                                  "cluster " << c << " carries " << pd << " on the device against "
                                             << pe << " when the CPU is given the same parameters");
    }
    rms = std::sqrt(rms / double(d.GetNumRows() * d.GetNumCols() * d.GetNumPages()));
    NS_TEST_ASSERT_MSG_LT(worstElem,
                          1e-2 * rms + 1e-12,
                          "an element of the device matrix is "
                              << worstElem << " from the CPU replay (rms " << rms << ")");
}

void
ThreeGppGpuReverseLinkTest::CheckPsdMatchesMatrix(Ptr<const SpectrumSignalParameters> params,
                                                  Ptr<const SpectrumValue> txPsd,
                                                  const std::string& label)
{
    NS_TEST_ASSERT_MSG_NE(params, nullptr, label << ": no signal came back");
    auto h = params->spectrumChannelMatrix;
    NS_TEST_ASSERT_MSG_NE(h, nullptr, label << ": no channel matrix came back");

    const size_t nRb = params->psd->GetValuesN();
    NS_TEST_ASSERT_MSG_EQ(h->GetNumPages(), nRb, label << ": matrix and psd disagree on RBs");

    const size_t nRx = h->GetNumRows();
    const size_t nTx = h->GetNumCols();
    double worstRel = 0.0;
    size_t worstRb = 0;
    double sumGot = 0.0;
    double sumWant = 0.0;
    for (size_t rb = 0; rb < nRb; ++rb)
    {
        double want = 0.0;
        for (size_t rx = 0; rx < nRx; ++rx)
        {
            std::complex<double> row{0.0, 0.0};
            for (size_t tx = 0; tx < nTx; ++tx)
            {
                row += (*h)(rx, tx, rb);
            }
            want += std::norm(row);
        }
        want /= double(nTx);
        const double got = (*params->psd)[rb];
        sumGot += got;
        sumWant += want;
        const double ref = std::max(std::abs(got), std::abs(want));
        if (ref > 0.0)
        {
            const double rel = std::abs(got - want) / ref;
            if (rel > worstRel)
            {
                worstRel = rel;
                worstRb = rb;
            }
        }
    }

    // A psd left exactly at its input is the failure this is here to catch, so
    // say so rather than reporting an anonymous mismatch.
    const double sumIn = Sum(*txPsd);
    if (std::abs(sumGot - sumIn) <= 0.0)
    {
        NS_TEST_ASSERT_MSG_EQ(true,
                              false,
                              label << ": the delivered psd is exactly the transmitted one ("
                                    << sumGot << "), so no channel was applied; the matrix "
                                    << "implies " << sumWant);
    }
    NS_TEST_ASSERT_MSG_LT(worstRel,
                          1e-6,
                          label << ": delivered psd does not match its own channel matrix; worst "
                                << "at RB " << worstRb << ", total delivered " << sumGot
                                << " against " << sumWant << " implied");
}

void
ThreeGppGpuReverseLinkTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModel>(), "CPU channel model");
    Simulator::Destroy();

    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(), "GPU channel model");
    Simulator::Destroy();
}
#endif // NS3_3GPP_GPU

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * Records what a receiver was handed, so a test can look at the delivered
 * signal rather than at the return value of a directly called loss model.
 */
class DeliveredSignalPhy : public SpectrumPhy
{
  public:
    /// @return the type id
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::DeliveredSignalPhy")
                                .SetParent<SpectrumPhy>()
                                .AddConstructor<DeliveredSignalPhy>();
        return tid;
    }

    void SetDevice(Ptr<NetDevice> d) override
    {
        m_device = d;
    }

    Ptr<NetDevice> GetDevice() const override
    {
        return m_device;
    }

    void SetMobility(Ptr<MobilityModel> m) override
    {
        m_mobility = m;
    }

    Ptr<MobilityModel> GetMobility() const override
    {
        return m_mobility;
    }

    void SetChannel(Ptr<SpectrumChannel> c) override
    {
        m_channel = c;
    }

    Ptr<const SpectrumModel> GetRxSpectrumModel() const override
    {
        return m_model;
    }

    Ptr<Object> GetAntenna() const override
    {
        return m_antenna;
    }

    void StartRx(Ptr<SpectrumSignalParameters> params) override
    {
        m_rx = params;
        m_all.push_back(params);
    }

    Ptr<NetDevice> m_device;                          //!< unused, required by the interface
    Ptr<MobilityModel> m_mobility;                    //!< this receiver's mobility
    Ptr<SpectrumChannel> m_channel;                   //!< the channel it listens on
    Ptr<const SpectrumModel> m_model;                 //!< the spectrum it listens on
    Ptr<Object> m_antenna;                            //!< its phased array
    Ptr<SpectrumSignalParameters> m_rx;               //!< the signal as delivered
    std::vector<Ptr<SpectrumSignalParameters>> m_all; //!< every signal delivered, in order
};

/**
 * @ingroup spectrum-tests
 *
 * The power delivered through the channel must be the power the delivered
 * channel matrix implies, in both directions, on the CPU and on the device.
 *
 * The suite's other checks call the loss model directly, which is not how a
 * simulation reaches it: with the delivery hook of the device-resident pipeline
 * the evaluation happens inside the channel, on a different route with its own
 * early exits. A matrix that is right while the power was never written from it
 * passes every comparison of matrices and still delivers a signal as though the
 * channel applied nothing, so the two are checked against each other here.
 *
 * Downlink and uplink are both run because they are not symmetric in the
 * implementation: the uplink is almost entirely reverse-orientation
 * evaluations, and its receiver is the end with the large array.
 */
class ThreeGppGpuDeliveredPowerTest : public TestCase
{
  public:
    ThreeGppGpuDeliveredPowerTest();

  private:
    void DoRun() override;

    /**
     * Deliver one transmission each way and check both against their matrices.
     * @param channelModel the channel model to install
     * @param label name used in the failure messages
     */
    void CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel, const std::string& label);

    /**
     * @param params the delivered signal
     * @param label name used in the failure messages
     */
    void CheckDelivered(Ptr<const SpectrumSignalParameters> params, const std::string& label);
};

ThreeGppGpuDeliveredPowerTest::ThreeGppGpuDeliveredPowerTest()
    : TestCase("Power delivered through the channel matches its own channel matrix")
{
}

void
ThreeGppGpuDeliveredPowerTest::CheckDelivered(Ptr<const SpectrumSignalParameters> params,
                                              const std::string& label)
{
    NS_TEST_ASSERT_MSG_NE(params, nullptr, label << ": nothing was delivered");
    auto h = params->spectrumChannelMatrix;
    NS_TEST_ASSERT_MSG_NE(h, nullptr, label << ": the delivered signal carries no matrix");
    const size_t nRb = params->psd->GetValuesN();
    NS_TEST_ASSERT_MSG_EQ(h->GetNumPages(), nRb, label << ": matrix and psd disagree on RBs");

    double got = 0.0;
    double want = 0.0;
    for (size_t rb = 0; rb < nRb; ++rb)
    {
        double w = 0.0;
        for (size_t rx = 0; rx < h->GetNumRows(); ++rx)
        {
            std::complex<double> row{0.0, 0.0};
            for (size_t tx = 0; tx < h->GetNumCols(); ++tx)
            {
                row += (*h)(rx, tx, rb);
            }
            w += std::norm(row);
        }
        want += w / double(h->GetNumCols());
        got += (*params->psd)[rb];
    }
    NS_TEST_ASSERT_MSG_GT(got, 0.0, label << ": no power was delivered at all");
    // Cauchy-Schwarz: (1/nTx)|sum_tx h|^2 <= sum_tx |h|^2, so the delivered
    // power can never exceed the matrix's total, whatever the beams did.
    double bound = 0.0;
    for (size_t rb = 0; rb < nRb; ++rb)
    {
        for (size_t i = 0; i < h->GetNumRows() * h->GetNumCols(); ++i)
        {
            bound += std::norm(h->GetPagePtr(rb)[i]);
        }
    }
    if (bound > 0.0)
    {
        // Single precision on the device: with one transmit port the bound
        // is an equality, reached up to rounding.
        NS_TEST_ASSERT_MSG_LT(got,
                              bound * (1.0 + 1e-5),
                              label << ": delivered power " << got << " exceeds the matrix total "
                                    << bound << " by a relative " << (got / bound - 1.0));
    }
    // A back-end may hand out a matrix it fills later, so an empty matrix is
    // only a failure when the power disagrees with it.
    if (want > 0.0)
    {
        const double rel = std::abs(got - want) / std::max(got, want);
        NS_TEST_ASSERT_MSG_LT(rel,
                              1e-6,
                              label << ": delivered power " << got << " is not the " << want
                                    << " its own channel matrix implies");
    }
}

void
ThreeGppGpuDeliveredPowerTest::CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel,
                                             const std::string& label)
{
    auto bigAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                 UintegerValue(4),
                                                                 "NumColumns",
                                                                 UintegerValue(4));
    auto smallAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                   UintegerValue(1),
                                                                   "NumColumns",
                                                                   UintegerValue(2));
    auto uniform = [](Ptr<UniformPlanarArray> ant) {
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        const std::complex<double> v(1.0 / std::sqrt(double(n)), 0.0);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = v;
        }
        ant->SetBeamformingVector(w);
    };
    uniform(bigAnt);
    uniform(smallAnt);

    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    // The terminal moves, so that the channel is evolved and regenerated over
    // the run: the uplink of a moving terminal is where a wrong power showed up
    // in the calibration scenario, and a static link at t=0 does not exercise
    // either the Doppler terms or a refresh.
    auto termMob = CreateObject<ConstantVelocityMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(60.0, 45.0, 1.5));
    termMob->SetVelocity(Vector(8.33, 0.0, 0.0));
    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(channelModel);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    splm->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    splm->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);

    // The device only generates for links it was handed, and it has to be told
    // before the first evaluation.
    channelModel->PrepareLinks({{siteMob, termMob, bigAnt, smallAnt}});

    // No propagation loss model: the delivered power is then exactly what the
    // channel applied, which is the quantity under test.
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto sitePhy = CreateObject<DeliveredSignalPhy>();
    sitePhy->m_mobility = siteMob;
    sitePhy->m_antenna = bigAnt;
    sitePhy->m_model = txPsd->GetSpectrumModel();
    auto termPhy = CreateObject<DeliveredSignalPhy>();
    termPhy->m_mobility = termMob;
    termPhy->m_antenna = smallAnt;
    termPhy->m_model = txPsd->GetSpectrumModel();
    channel->AddRx(sitePhy);
    channel->AddRx(termPhy);

    auto send = [&](Ptr<DeliveredSignalPhy> from) {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = from;
        channel->StartTx(p);
    };

    Simulator::Schedule(MilliSeconds(10), [&]() { send(sitePhy); }); // downlink
    Simulator::Schedule(MilliSeconds(20), [&]() { send(termPhy); }); // uplink
    Simulator::Schedule(MilliSeconds(30), [&]() {
        CheckDelivered(termPhy->m_rx, label + ", downlink at 10 ms");
        CheckDelivered(sitePhy->m_rx, label + ", uplink at 20 ms");
    });
    // After six update periods of a moving terminal.
    Simulator::Schedule(MilliSeconds(610), [&]() { send(sitePhy); });
    Simulator::Schedule(MilliSeconds(620), [&]() { send(termPhy); });
    Simulator::Stop(MilliSeconds(640));
    Simulator::Run();

    CheckDelivered(termPhy->m_rx, label + ", downlink at 610 ms");
    CheckDelivered(sitePhy->m_rx, label + ", uplink at 620 ms");
    Simulator::Destroy();
}

void
ThreeGppGpuDeliveredPowerTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModel>(), "CPU channel model");
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(), "GPU channel model");
}

/**
 * @ingroup spectrum-tests
 *
 * No storage buffer binding may reach 4 GiB.
 *
 * Dawn hands binding sizes to the shader robustness checks as 32-bit values on
 * some back-ends (Metal): a binding of 4 GiB or more is clamped to its size
 * modulo 2^32, and every index past that reads the wrong element. The device
 * reports a far larger limit there (on an Apple M4 the channel matrices of a
 * 128x128 array over a partial REM chunk came to 4.9 GB and most of the chunk
 * came out wrong), so the back-end has to size its dispatches below 4 GiB
 * whatever the adapter allows.
 */
class ThreeGppGpuStorageBindingCapTest : public TestCase
{
  public:
    ThreeGppGpuStorageBindingCapTest()
        : TestCase("The device sizes its storage buffer bindings below 4 GiB")
    {
    }

  private:
    void DoRun() override
    {
        auto mez = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
        const uint64_t cap = mez->GetMaxStorageBindingSize();
        NS_TEST_ASSERT_MSG_GT(cap, 0, "the device reports no storage binding limit");
        NS_TEST_ASSERT_MSG_LT(cap,
                              uint64_t{1} << 32,
                              "a storage binding of " << cap << " bytes reaches 4 GiB");
    }
};

/**
 * @ingroup spectrum-tests
 *
 * A receiver on a narrow spectrum model must not keep full-band deliveries off
 * the device.
 *
 * The device builds the delay phasors of a wave from one table of RB
 * frequencies, taken from a delivered PSD. A terminal whose PHY is not
 * configured yet listens on a default narrow model, so the first delivery of a
 * simulation can be a few RBs wide. If that table were kept for good, every
 * full-band delivery after it would be declined and evaluated synchronously on
 * the host, which is correct but slow.
 */
/**
 * @ingroup spectrum-tests
 *
 * The device back-end, counting the deliveries it takes on and those it declines.
 */
class DeferCountingMezzanine : public ThreeGppChannelModelWgpuMezzanine
{
  public:
    Ptr<Complex3DVector> TryDeferSpectrumChannelMatrix(
        const std::vector<std::complex<double>>& longTermT,
        const std::vector<double>& clusterDelays,
        const std::vector<std::complex<double>>& doppler,
        const std::vector<double>& sqrtVit,
        uint32_t numRb,
        uint8_t numRxPorts,
        uint8_t numTxPorts,
        Ptr<SpectrumValue> psd,
        uint64_t ltPairKey,
        uint64_t ltBeamsKey,
        Time ltGeneratedTime,
        uint32_t ltLenOverride) const override
    {
        auto h = ThreeGppChannelModelWgpuMezzanine::TryDeferSpectrumChannelMatrix(longTermT,
                                                                                  clusterDelays,
                                                                                  doppler,
                                                                                  sqrtVit,
                                                                                  numRb,
                                                                                  numRxPorts,
                                                                                  numTxPorts,
                                                                                  psd,
                                                                                  ltPairKey,
                                                                                  ltBeamsKey,
                                                                                  ltGeneratedTime,
                                                                                  ltLenOverride);
        (h ? m_deferred : m_declined)[numRb]++;
        return h;
    }

    mutable std::map<uint32_t, uint32_t> m_deferred; //!< deferred requests per RB count
    mutable std::map<uint32_t, uint32_t> m_declined; //!< declined requests per RB count
};

class ThreeGppGpuRbLayoutTest : public TestCase
{
  public:
    ThreeGppGpuRbLayoutTest();

  private:
    void DoRun() override;
};

ThreeGppGpuRbLayoutTest::ThreeGppGpuRbLayoutTest()
    : TestCase("A narrow first delivery does not keep full-band deliveries off the device")
{
}

void
ThreeGppGpuRbLayoutTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto mez = CreateObject<DeferCountingMezzanine>();
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
    auto termAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(1),
                                                                  "NumColumns",
                                                                  UintegerValue(1));
    PhasedArrayModel::ComplexVector w(siteAnt->GetNumElems());
    for (size_t e = 0; e < w.GetSize(); ++e)
    {
        w[e] = 0.5;
    }
    siteAnt->SetBeamformingVector(w);
    PhasedArrayModel::ComplexVector one(1);
    one[0] = 1.0;
    termAnt->SetBeamformingVector(one);

    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(80.0, 30.0, 1.5));
    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(mez);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    splm->SetChannelModelAttribute("ChannelConditionModel",
                                   PointerValue(CreateObject<ThreeGppUmaChannelConditionModel>()));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    Bands narrowBands(txPsd->ConstBandsBegin() + 10, txPsd->ConstBandsBegin() + 15);
    auto narrowModel = Create<SpectrumModel>(narrowBands);
    mez->PrepareLinks({{siteMob, termMob, siteAnt, termAnt}});

    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto sitePhy = CreateObject<DeliveredSignalPhy>();
    sitePhy->m_mobility = siteMob;
    sitePhy->m_antenna = siteAnt;
    sitePhy->m_model = txPsd->GetSpectrumModel();
    // Both terminal receivers are the same terminal, so the link is the same
    // and only the band layout differs.
    auto narrowPhy = CreateObject<DeliveredSignalPhy>();
    narrowPhy->m_mobility = termMob;
    narrowPhy->m_antenna = termAnt;
    narrowPhy->m_model = narrowModel;
    auto fullPhy = CreateObject<DeliveredSignalPhy>();
    fullPhy->m_mobility = termMob;
    fullPhy->m_antenna = termAnt;
    fullPhy->m_model = txPsd->GetSpectrumModel();
    channel->AddRx(sitePhy);
    channel->AddRx(narrowPhy);

    auto send = [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = sitePhy;
        channel->StartTx(p);
    };
    Simulator::Schedule(MilliSeconds(5), send);
    Simulator::Schedule(MilliSeconds(6), [&]() { channel->AddRx(fullPhy); });
    Simulator::Schedule(MilliSeconds(10), send);
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();

    const uint32_t nFull = txPsd->GetValuesN();
    NS_TEST_ASSERT_MSG_NE(narrowPhy->m_rx, nullptr, "nothing reached the narrow receiver");
    NS_TEST_ASSERT_MSG_NE(fullPhy->m_rx, nullptr, "nothing reached the full-band receiver");
    NS_TEST_EXPECT_MSG_GT(mez->m_deferred[5], 0, "the narrow delivery was not left to the device");
    NS_TEST_EXPECT_MSG_EQ(mez->m_deferred[nFull],
                          1,
                          "the full-band delivery after a narrow one was not left to the device");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * With arrays partitioned into ports, the power delivered through the channel
 * must be the power the CPU derives from the same realization, in both
 * directions.
 *
 * The other delivery checks use single-port arrays, on which the element and
 * the port matrix are one and the same. A cellular scenario has a site array of
 * many elements per port and a terminal array of one element per port, and it
 * is only there that a back-end contracts elements onto ports itself, with the
 * beam weights applied per port, and only on the uplink that it does so with
 * the two ends swapped. Each back-end's realization is fetched after delivery
 * and evaluated again by the CPU loss model, so no matching random draw is
 * needed: the delivered psd and port matrix must agree with that evaluation.
 */
class ThreeGppGpuPortMappingTest : public TestCase
{
  public:
    ThreeGppGpuPortMappingTest();

  protected:
    /**
     * Constructor for a derived layout.
     * @param name the test case name
     */
    explicit ThreeGppGpuPortMappingTest(const std::string& name);

    void DoRun() override;

    /**
     * Deliver one transmission each way and check both against the CPU.
     * @param channelModel the channel model to install
     * @param label name used in the failure messages
     */
    void CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel,
                       const std::string& label,
                       bool crossLink = false,
                       bool quasiOmni = false);

    /**
     * @param delivered the signal as delivered through the channel
     * @param reference the CPU's evaluation of the same realization
     * @param label name used in the failure messages
     */
    void CheckAgainstCpu(Ptr<const SpectrumSignalParameters> delivered,
                         Ptr<const SpectrumSignalParameters> reference,
                         const std::string& label);
};

ThreeGppGpuPortMappingTest::ThreeGppGpuPortMappingTest()
    : TestCase("Power delivered through ported arrays matches the CPU on the same realization")
{
}

ThreeGppGpuPortMappingTest::ThreeGppGpuPortMappingTest(const std::string& name)
    : TestCase(name)
{
}

void
ThreeGppGpuPortMappingTest::CheckAgainstCpu(Ptr<const SpectrumSignalParameters> delivered,
                                            Ptr<const SpectrumSignalParameters> reference,
                                            const std::string& label)
{
    NS_TEST_ASSERT_MSG_NE(delivered, nullptr, label << ": nothing was delivered");
    NS_TEST_ASSERT_MSG_NE(reference, nullptr, label << ": the CPU produced no signal");
    auto d = delivered->spectrumChannelMatrix;
    auto r = reference->spectrumChannelMatrix;
    NS_TEST_ASSERT_MSG_NE(d, nullptr, label << ": the delivered signal carries no matrix");
    NS_TEST_ASSERT_MSG_NE(r, nullptr, label << ": the CPU signal carries no matrix");
    // A static, port-rich link may be delivered with the transmit ports
    // collapsed onto the transmit beam (one column): the received power and
    // the receive-side structure are kept, so only the power is compared.
    const bool collapsed = d->GetNumCols() == 1 && r->GetNumCols() > 1;
    NS_TEST_ASSERT_MSG_EQ(d->GetNumRows(), r->GetNumRows(), label << ": receive ports differ");
    if (!collapsed)
    {
        NS_TEST_ASSERT_MSG_EQ(d->GetNumCols(), r->GetNumCols(), label << ": transmit ports differ");
    }
    NS_TEST_ASSERT_MSG_EQ(d->GetNumPages(), r->GetNumPages(), label << ": RBs differ");

    const double got = Sum(*delivered->psd);
    const double want = Sum(*reference->psd);
    NS_TEST_ASSERT_MSG_GT(want, 0.0, label << ": the CPU delivered no power at all");
    // The no-precoding PSD sums the transmit ports coherently, and for a link
    // seen off its beam they nearly cancel: in single precision the residue
    // is a fraction of the ports' incoherent power, not of the (much smaller)
    // result. That incoherent power is the scale of every PSD tolerance.
    std::vector<double> incoherent(r->GetNumPages(), 0.0);
    for (size_t k = 0; k < r->GetNumPages(); ++k)
    {
        for (size_t e = 0; e < r->GetNumRows() * r->GetNumCols(); ++e)
        {
            incoherent[k] += std::norm(r->GetPagePtr(k)[e]);
        }
        incoherent[k] /= double(std::max<size_t>(1, r->GetNumCols()));
    }
    const double incoherentTotal = std::accumulate(incoherent.begin(), incoherent.end(), 0.0);
    // On a steered link the coherent sum exceeds the incoherent power, so the
    // scale is whichever is larger.
    double incoherentPeak = *std::max_element(incoherent.begin(), incoherent.end());
    for (size_t k = 0; k < reference->psd->GetValuesN(); ++k)
    {
        incoherentPeak = std::max(incoherentPeak, (*reference->psd)[k]);
    }
    // 2e-3: the ray route forms the long term itself in single precision,
    // over elements that nearly cancel for an off-beam interferer.
    NS_TEST_ASSERT_MSG_LT(std::abs(got - want),
                          2e-3 * std::max(want, incoherentTotal),
                          label << ": delivered power " << got << " against " << want
                                << " from the CPU on the same realization ("
                                << 10.0 * std::log10(got / want) << " dB)");
    if (collapsed || d->GetNumRows() != r->GetNumRows() || d->GetNumCols() != r->GetNumCols() ||
        d->GetNumPages() != r->GetNumPages())
    {
        return; // the element check below indexes one matrix by the other's shape
    }

    // Element by element, on the strongest RB.
    // Every resource block and every port, not only the strongest block: a
    // channel whose power is right but spread wrongly over delay (across the
    // sub-clusters of the strongest clusters, say) keeps the wideband sum and
    // changes the frequency shape every per-block SINR is computed from.
    double scale = 0.0;
    for (size_t k = 0; k < r->GetNumPages(); ++k)
    {
        for (size_t e = 0; e < r->GetNumRows() * r->GetNumCols(); ++e)
        {
            scale = std::max(scale, std::norm(r->GetPagePtr(k)[e]));
        }
    }
    scale = std::sqrt(scale);
    double worst = 0.0;
    size_t worstRb = 0;
    for (size_t k = 0; k < r->GetNumPages(); ++k)
    {
        for (size_t e = 0; e < r->GetNumRows() * r->GetNumCols(); ++e)
        {
            const double err = std::abs(d->GetPagePtr(k)[e] - r->GetPagePtr(k)[e]);
            if (err > worst)
            {
                worst = err;
                worstRb = k;
            }
        }
    }
    NS_TEST_ASSERT_MSG_LT(worst,
                          1e-9 + 1e-3 * scale,
                          label << ": the delivered matrix is " << worst / std::max(scale, 1e-300)
                                << " of the peak away from the CPU at RB " << worstRb);
    double worstPsd = 0.0;
    size_t worstPsdRb = 0;
    for (size_t k = 0; k < reference->psd->GetValuesN(); ++k)
    {
        const double e = std::abs((*delivered->psd)[k] - (*reference->psd)[k]);
        if (e > worstPsd)
        {
            worstPsd = e;
            worstPsdRb = k;
        }
    }
    // The PSD the delivered matrix itself implies at that block, to tell a
    // reduction error from a channel error.
    double fromMatrix = 0.0;
    if (worstPsdRb < d->GetNumPages())
    {
        for (size_t rx = 0; rx < d->GetNumRows(); ++rx)
        {
            std::complex<double> row{0.0, 0.0};
            for (size_t tx = 0; tx < d->GetNumCols(); ++tx)
            {
                row += (*d)(rx, tx, worstPsdRb);
            }
            fromMatrix += std::norm(row);
        }
        fromMatrix /= double(std::max<size_t>(1, d->GetNumCols()));
    }
    NS_TEST_ASSERT_MSG_LT(worstPsd,
                          2e-3 * incoherentPeak,
                          label << ": a resource block's power is " << worstPsd / incoherentPeak
                                << " of the ports' incoherent power away from the CPU (RB "
                                << worstPsdRb << ": delivered " << (*delivered->psd)[worstPsdRb]
                                << ", CPU " << (*reference->psd)[worstPsdRb]
                                << ", implied by the delivered matrix " << fromMatrix << ")");
}

void
ThreeGppGpuPortMappingTest::CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel,
                                          const std::string& label,
                                          bool crossLink,
                                          bool quasiOmni)
{
    // The dense urban calibration layout: 8x8 dual-polarized site array with
    // one vertical and eight horizontal ports, 1x2 dual-polarized terminal
    // array with one element per port.
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>(
        "NumRows",
        UintegerValue(8),
        "NumColumns",
        UintegerValue(8),
        "IsDualPolarized",
        BooleanValue(true),
        "NumVerticalPorts",
        UintegerValue(1),
        "NumHorizontalPorts",
        UintegerValue(8),
        "AntennaElement",
        PointerValue(CreateObject<ThreeGppAntennaModel>()));
    // A cross link's receiver is another site: the same sectored array,
    // turned to face the transmitter, at a site's height.
    auto termAnt = crossLink ? CreateObjectWithAttributes<UniformPlanarArray>(
                                   "NumRows",
                                   UintegerValue(8),
                                   "NumColumns",
                                   UintegerValue(8),
                                   "IsDualPolarized",
                                   BooleanValue(true),
                                   "NumVerticalPorts",
                                   UintegerValue(1),
                                   "NumHorizontalPorts",
                                   UintegerValue(8),
                                   "BearingAngle",
                                   DoubleValue(M_PI),
                                   "AntennaElement",
                                   PointerValue(CreateObject<ThreeGppAntennaModel>()))
                             : CreateObjectWithAttributes<UniformPlanarArray>(
                                   "NumRows",
                                   UintegerValue(1),
                                   "NumColumns",
                                   UintegerValue(2),
                                   "IsDualPolarized",
                                   BooleanValue(true),
                                   "NumVerticalPorts",
                                   UintegerValue(1),
                                   "NumHorizontalPorts",
                                   UintegerValue(2),
                                   "AntennaElement",
                                   PointerValue(CreateObject<IsotropicAntennaModel>()));

    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(crossLink ? Vector(60.0, 30.0, 25.0) : Vector(30.0, 15.0, 1.5));
    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    // Beams pointed at each other, as the ideal beamforming would; or the
    // quasi-omni transmit beam of the control channel, a quadratic phase over
    // every element of every port (the NR CreateQuasiOmniBfv), which spans the
    // ports the way no steered beam does.
    if (quasiOmni)
    {
        const uint32_t rows = siteAnt->GetNumRows();
        const uint32_t cols = siteAnt->GetNumColumns();
        const uint32_t pols = siteAnt->IsDualPol() ? 2 : 1;
        PhasedArrayModel::ComplexVector omni(rows * cols * pols);
        const double power = 1.0 / std::sqrt(double(siteAnt->GetNumElemsPerPort()));
        size_t k = 0;
        for (uint32_t pol = 0; pol < pols; ++pol)
        {
            for (uint32_t r = 0; r < rows; ++r)
            {
                const double pr = rows % 2 == 0 ? M_PI * r * r / rows : M_PI * r * (r + 1) / rows;
                for (uint32_t c = 0; c < cols; ++c)
                {
                    const double pc =
                        cols % 2 == 0 ? M_PI * c * c / cols : M_PI * c * (c + 1) / cols;
                    omni[k++] = std::polar(power, pr + pc);
                }
            }
        }
        siteAnt->SetBeamformingVector(omni);
    }
    else
    {
        siteAnt->SetBeamformingVector(
            siteAnt->GetBeamformingVector(Angles(termMob->GetPosition(), siteMob->GetPosition())));
    }
    termAnt->SetBeamformingVector(
        termAnt->GetBeamformingVector(Angles(siteMob->GetPosition(), termMob->GetPosition())));

    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(channelModel);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    splm->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);

    // Both ends of a cross link transmit, which is what makes the device
    // classify the receiver as a site.
    if (crossLink)
    {
        channelModel->PrepareLinks(
            {{siteMob, termMob, siteAnt, termAnt}, {termMob, siteMob, termAnt, siteAnt}});
    }
    else
    {
        channelModel->PrepareLinks({{siteMob, termMob, siteAnt, termAnt}});
    }

    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto sitePhy = CreateObject<DeliveredSignalPhy>();
    sitePhy->m_mobility = siteMob;
    sitePhy->m_antenna = siteAnt;
    sitePhy->m_model = txPsd->GetSpectrumModel();
    auto termPhy = CreateObject<DeliveredSignalPhy>();
    termPhy->m_mobility = termMob;
    termPhy->m_antenna = termAnt;
    termPhy->m_model = txPsd->GetSpectrumModel();
    channel->AddRx(sitePhy);
    channel->AddRx(termPhy);

    auto send = [&](Ptr<DeliveredSignalPhy> from) {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = from;
        channel->StartTx(p);
    };
    // A device-resident back-end hands the receiver a matrix it fills in a
    // batch once the reception ends; the receiver in a simulation asks for
    // that batch at the end of the slot, and so does this.
    auto settle = [&](Ptr<DeliveredSignalPhy> at) {
        auto mez = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(channelModel);
        if (mez && at->m_rx && at->m_rx->spectrumChannelMatrix)
        {
            mez->FlushDeferredSpec();
            mez->MaterializeResidentHBatch({at->m_rx->spectrumChannelMatrix});
        }
    };
    Simulator::Schedule(MilliSeconds(10), [&]() { send(sitePhy); }); // downlink
    Simulator::Schedule(MilliSeconds(11), [&]() { settle(termPhy); });
    Simulator::Schedule(MilliSeconds(20), [&]() { send(termPhy); }); // uplink
    Simulator::Schedule(MilliSeconds(21), [&]() { settle(sitePhy); });
    Simulator::Stop(MilliSeconds(30));
    Simulator::Run();

    // The realization the back-end used, evaluated again by the CPU loss
    // model with the same antennas and beams. Nothing moves, so the time of
    // the evaluation does not matter.
    auto fixed = CreateObject<FixedChannelModel>();
    // A resident channel keeps its element values on the device; read them back
    // for the CPU, which uses them below.
    if (auto mez = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(channelModel))
    {
        mez->MaterializeHostMatrices(
            {MatrixBasedChannelModel::GetKey(siteAnt->GetId(), termAnt->GetId())});
    }
    fixed->m_matrix = channelModel->GetChannel(siteMob, termMob, siteAnt, termAnt);
    fixed->m_params = channelModel->GetParams(siteMob, termMob);
    NS_TEST_ASSERT_MSG_NE(fixed->m_matrix, nullptr, label << ": no realization was published");
    NS_TEST_ASSERT_MSG_NE(fixed->m_params, nullptr, label << ": no parameters were published");
    NS_TEST_ASSERT_MSG_EQ(fixed->m_matrix->m_channel.GetNumRows(),
                          termAnt->GetNumElems(),
                          label << ": the realization is not an element matrix (rows)");
    NS_TEST_ASSERT_MSG_EQ(fixed->m_matrix->m_channel.GetNumCols(),
                          siteAnt->GetNumElems(),
                          label << ": the realization is not an element matrix (columns)");
    fixed->SetAttribute("Frequency", DoubleValue(4e9));
    fixed->SetAttribute("Scenario", StringValue("UMa"));
    auto cpu = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    cpu->SetChannelModel(fixed);
    auto reference = [&](Ptr<const MobilityModel> aMob,
                         Ptr<const MobilityModel> bMob,
                         Ptr<const PhasedArrayModel> aAnt,
                         Ptr<const PhasedArrayModel> bAnt) {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        return cpu->CalcRxPowerSpectralDensity(p,
                                               aMob,
                                               bMob,
                                               aAnt,
                                               bAnt,
                                               aAnt->GetBeamformingVector(),
                                               bAnt->GetBeamformingVector());
    };
    CheckAgainstCpu(termPhy->m_rx,
                    reference(siteMob, termMob, siteAnt, termAnt),
                    label + ", downlink");
    CheckAgainstCpu(sitePhy->m_rx,
                    reference(termMob, siteMob, termAnt, siteAnt),
                    label + ", uplink");
    Simulator::Destroy();
}

void
ThreeGppGpuPortMappingTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModel>(), "CPU channel model");
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(), "GPU channel model");

    // The device's own long-term generation packs the beam weights on the host
    // by a route of its own, separate from the refresh path just checked.
    setenv("MEZ_LT_GEN", "1", 1);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                  "GPU channel model, long terms generated on the device");
    unsetenv("MEZ_LT_GEN");

    // The ray long-term kernel never sees a matrix: it contracts the beams
    // against the resident ray parameters, in both directions.
    setenv("MEZ_LT_RAY", "1", 1);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                  "GPU channel model, long terms from the ray parameters");
    setenv("MEZ_LT_RAY", "0", 1);

    // Site to site: the receiver is a sectored array at a site's height, the
    // long term has 16 x 16 ports, and the device carries the link on its grid
    // as it does a terminal.
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModel>(), "CPU channel model, site to site", true);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                  "GPU channel model, site to site",
                  true);
    // The ray kernel needs no element matrix on the host for a port-rich link;
    // the comparison below does, so ask for it.
    setenv("MEZ_LT_RAY", "1", 1);
    setenv("MEZ_HOST_MATRIX", "1", 1);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                  "GPU channel model, site to site, long terms from the ray parameters",
                  true);
    unsetenv("MEZ_HOST_MATRIX");
    setenv("MEZ_LT_RAY", "0", 1);

    // The control channel's quasi-omni transmit beam, on each device route.
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModel>(),
                  "CPU channel model, quasi-omni",
                  false,
                  true);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                  "GPU channel model, quasi-omni",
                  false,
                  true);
    setenv("MEZ_LT_RAY", "1", 1);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                  "GPU channel model, quasi-omni, long terms from the ray parameters",
                  false,
                  true);
    setenv("MEZ_LT_RAY", "0", 1);
}

/**
 * @ingroup spectrum-tests
 *
 * A long term the device computed for one beam pair must not be handed out for
 * another. The device keeps, per link, the long term of the beams the antennas
 * held when the channel was generated; a request names its own beams (the
 * transmitter's of the transmission, which the antenna may have left since),
 * and it is those that must match, not the antennas' current ones.
 */
class ThreeGppGpuCachedLongTermBeamTest : public TestCase
{
  public:
    ThreeGppGpuCachedLongTermBeamTest();

  private:
    void DoRun() override;
};

ThreeGppGpuCachedLongTermBeamTest::ThreeGppGpuCachedLongTermBeamTest()
    : TestCase("A device long term is served only for the beams it was computed for")
{
}

void
ThreeGppGpuCachedLongTermBeamTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
    auto termAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(1),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
    auto beam = [](Ptr<UniformPlanarArray> ant, bool alternate) {
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        const double a = 1.0 / std::sqrt(double(n));
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = std::complex<double>(alternate && (e % 2) ? -a : a, 0.0);
        }
        return w;
    };
    siteAnt->SetBeamformingVector(beam(siteAnt, false));
    termAnt->SetBeamformingVector(beam(termAnt, false));

    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(70.0, 40.0, 1.5));
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    auto channelModel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    channelModel->SetAttribute("Frequency", DoubleValue(4e9));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel",
                               PointerValue(CreateObject<ThreeGppUmaChannelConditionModel>()));
    channelModel->PrepareLinks({{siteMob, termMob, siteAnt, termAnt}});
    auto matrix = channelModel->GetChannel(siteMob, termMob, siteAnt, termAnt);
    NS_TEST_ASSERT_MSG_NE(matrix, nullptr, "no channel matrix");
    const bool reverse = matrix->IsReverse(siteAnt->GetId(), termAnt->GetId());
    Ptr<const PhasedArrayModel> sAnt = reverse ? termAnt : siteAnt;
    Ptr<const PhasedArrayModel> uAnt = reverse ? siteAnt : termAnt;

    auto own = channelModel->GetCachedLongTerm(matrix,
                                               sAnt,
                                               uAnt,
                                               sAnt->GetBeamformingVector(),
                                               uAnt->GetBeamformingVector());
    NS_TEST_ASSERT_MSG_NE(own,
                          nullptr,
                          "the device kept no long term for the link's own beams, so the "
                          "test does not reach the cache it is about");

    // Another site beam, while the antenna still holds the first one.
    const auto other = beam(siteAnt, true);
    auto asked = channelModel->GetCachedLongTerm(matrix,
                                                 sAnt,
                                                 uAnt,
                                                 reverse ? sAnt->GetBeamformingVector() : other,
                                                 reverse ? other : uAnt->GetBeamformingVector());
    if (asked && own)
    {
        double diff = 0.0;
        for (size_t i = 0; i < own->GetSize() && i < asked->GetSize(); ++i)
        {
            diff += std::norm(own->GetValues()[i] - asked->GetValues()[i]);
        }
        NS_TEST_ASSERT_MSG_GT(diff,
                              0.0,
                              "the long term of the antennas' current beams was served for "
                              "another beam pair");
    }
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Under wraparound the channel must use the wrapped link distance, on the
 * device as on the CPU, in both directions.
 *
 * The wraparound model hands the channel a copy of the transmitter placed at a
 * virtual, receiver-relative position, and that copy still reports the real
 * node id, so the distance cannot be recovered by resolving the mobility from
 * the node list. A device that does resolve it that way evaluates the unwrapped
 * layout: the same link is then longer than the host thinks it is, which moves
 * every distance-dependent parameter, the zenith spread of departure most of
 * all. The wraparound model itself is the oracle here.
 */
class ThreeGppGpuWraparoundTest : public TestCase
{
  public:
    ThreeGppGpuWraparoundTest();

  private:
    void DoRun() override;

    /**
     * @param channelModel the channel model to install
     * @param label name used in the failure messages
     */
    void CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel, const std::string& label);
};

ThreeGppGpuWraparoundTest::ThreeGppGpuWraparoundTest()
    : TestCase("Under wraparound the channel uses the wrapped link distance")
{
}

void
ThreeGppGpuWraparoundTest::CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel,
                                         const std::string& label)
{
    const double isd = 200.0;
    auto bigAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                 UintegerValue(4),
                                                                 "NumColumns",
                                                                 UintegerValue(4));
    auto smallAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                   UintegerValue(1),
                                                                   "NumColumns",
                                                                   UintegerValue(2));
    auto uniform = [](Ptr<UniformPlanarArray> ant) {
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        const std::complex<double> v(1.0 / std::sqrt(double(n)), 0.0);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = v;
        }
        ant->SetBeamformingVector(w);
    };
    uniform(bigAnt);
    uniform(smallAnt);

    // A terminal placed far from its site, so that the wrapped image is the
    // near one and the wrapped distance differs from the raw one.
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    termMob->SetPosition(Vector(2.0 * isd, 0.0, 1.5));
    auto siteNode = CreateObject<Node>();
    auto termNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);
    termNode->AggregateObject(termMob);

    auto wrap = CreateObject<HexagonalWraparoundModel>(isd, 7);
    wrap->AddSitePosition(Vector3D(0.0, 0.0, 25.0));

    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(channelModel);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    splm->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    // What the wrapped geometry of this link is, taken from the model that
    // defines it rather than recomputed here.
    auto virtualSite = wrap->GetVirtualMobilityModel(siteMob, termMob);
    NS_TEST_ASSERT_MSG_NE(virtualSite, nullptr, label << ": no virtual mobility was produced");
    const Vector vs = virtualSite->GetPosition();
    const Vector t = termMob->GetPosition();
    const double wrapped2D = std::hypot(vs.x - t.x, vs.y - t.y);
    const double raw2D = std::hypot(siteMob->GetPosition().x - t.x, siteMob->GetPosition().y - t.y);
    NS_TEST_ASSERT_MSG_GT(raw2D - wrapped2D,
                          1.0,
                          label << ": the scenario does not exercise wraparound, the wrapped and "
                                   "raw distances agree");

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    channelModel->PrepareLinks({{virtualSite, termMob, bigAnt, smallAnt}});

    auto evaluate = [&](Ptr<const MobilityModel> aMob,
                        Ptr<const MobilityModel> bMob,
                        Ptr<const PhasedArrayModel> aAnt,
                        Ptr<const PhasedArrayModel> bAnt) {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        splm->CalcRxPowerSpectralDensity(p,
                                         aMob,
                                         bMob,
                                         aAnt,
                                         bAnt,
                                         aAnt->GetBeamformingVector(),
                                         bAnt->GetBeamformingVector());
    };

    // Both directions, with the transmitter always at its virtual position,
    // which is what the channel is handed under wraparound.
    evaluate(virtualSite, termMob, bigAnt, smallAnt);
    evaluate(termMob, virtualSite, smallAnt, bigAnt);

    auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channelModel->GetParams(virtualSite, termMob));
    NS_TEST_ASSERT_MSG_NE(params, nullptr, label << ": no channel parameters were published");
    NS_TEST_ASSERT_MSG_EQ_TOL(params->m_dis2D,
                              wrapped2D,
                              1e-3,
                              label << ": the channel used a link distance of " << params->m_dis2D
                                    << " m where the wrapped geometry is " << wrapped2D
                                    << " m (unwrapped would be " << raw2D << " m)");
    Simulator::Destroy();
}

void
ThreeGppGpuWraparoundTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModel>(), "CPU channel model");
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckOneModel(CreateObject<ThreeGppChannelModelWgpuMezzanine>(), "GPU channel model");
}

/**
 * @ingroup spectrum-tests
 *
 * Every host matrix a device refresh writes is registered with the parameters
 * it was built from, as the CPU model registers its own. A refresh that later
 * rewrites those parameters in place, within the same instant, finds the
 * matrices built from their previous contents through this registration and
 * drops them; unregistered, they used to survive with more clusters than the
 * parameters carry (numCluster <= m_alpha.size() in CalcBeamformingGain).
 */
class ThreeGppGpuMatrixRegistrationTest : public TestCase
{
  public:
    ThreeGppGpuMatrixRegistrationTest();

  private:
    void DoRun() override;
};

ThreeGppGpuMatrixRegistrationTest::ThreeGppGpuMatrixRegistrationTest()
    : TestCase("A device refresh registers its matrices with their parameters")
{
}

void
ThreeGppGpuMatrixRegistrationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    auto [siteMob, siteAnt] = makeEnd(Vector(0.0, 0.0, 25.0), 2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 6; ++u)
    {
        const double a = 2.0 * M_PI * u / 6;
        auto [ueMob, ueAnt] = makeEnd(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2);
        specs.push_back({siteMob, ueMob, siteAnt, ueAnt});
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluateAll = [&]() {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = Create<SpectrumValue>(spectrumModel);
            (*params->psd) = 1.0;
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
    };

    // Evaluate every 10 ms, as a simulation's slots would, so that the device
    // arms its periodic refresh and fills the links at 100 ms.
    uint32_t checked = 0;
    uint32_t unregistered = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 120; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&, ms]() {
            evaluateAll();
            channel->EnsureBatchFresh();
            evaluateAll();
            if (ms != 120)
            {
                return;
            }
            for (const auto& spec : specs)
            {
                const uint64_t matrixKey =
                    MatrixBasedChannelModel::GetKey(spec.aAntenna->GetId(), spec.bAntenna->GetId());
                const uint64_t paramsKey =
                    MatrixBasedChannelModel::GetKey(spec.a->GetObject<Node>()->GetId(),
                                                    spec.b->GetObject<Node>()->GetId());
                auto mat = channel->m_channelMatrixMap.find(matrixKey);
                auto par = channel->m_channelParamsMap.find(paramsKey);
                if (mat == channel->m_channelMatrixMap.end() ||
                    par == channel->m_channelParamsMap.end() ||
                    mat->second->m_generatedTime < MilliSeconds(100))
                {
                    continue; // not a host matrix of the device refresh
                }
                ++checked;
                auto src = channel->m_matrixSourceParams.find(matrixKey);
                unregistered +=
                    src == channel->m_matrixSourceParams.end() || src->second != par->second;
            }
        });
    }
    Simulator::Stop(MilliSeconds(130));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_GT(checked, 0, "no host matrix came from a device refresh");
    NS_TEST_EXPECT_MSG_EQ(unregistered, 0, "a device refresh left a host matrix unregistered");
}

/**
 * @ingroup spectrum-tests
 *
 * With the channel resident and the ray long-term route on, a refresh leaves
 * the element matrices on the device: no read-back, no host copy. A host
 * evaluation outside the device routes then reads back only the links it needs,
 * and gets the values the per-refresh copy used to give.
 */
class ThreeGppGpuOnDemandHostMatrixTest : public TestCase
{
  public:
    ThreeGppGpuOnDemandHostMatrixTest();

  private:
    void DoRun() override;

    /**
     * Run one device refresh and read the host matrices back.
     * @param hostCopy keep the per-refresh host copy (the reference)
     * @param materialisedAfterRefresh out: links whose host matrix held values
     *        right after the refresh
     * @param delays out: the cluster delays of every link, naming its realization
     * @return the element values of every link, after a host evaluation
     */
    std::vector<std::vector<std::complex<double>>> Run(bool hostCopy,
                                                       uint32_t& materialisedAfterRefresh,
                                                       std::vector<std::vector<double>>& delays);
};

ThreeGppGpuOnDemandHostMatrixTest::ThreeGppGpuOnDemandHostMatrixTest()
    : TestCase("A resident channel is read back to the host only on demand")
{
}

std::vector<std::vector<std::complex<double>>>
ThreeGppGpuOnDemandHostMatrixTest::Run(bool hostCopy,
                                       uint32_t& materialisedAfterRefresh,
                                       std::vector<std::vector<double>>& delays)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    // Both knobs are read per instance, at construction.
    const char* prevRay = std::getenv("MEZ_LT_RAY");
    const std::string savedRay = prevRay ? prevRay : "";
    setenv("MEZ_LT_RAY", "1", 1);
    if (hostCopy)
    {
        setenv("MEZ_HOST_MATRIX", "1", 1);
    }
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    unsetenv("MEZ_HOST_MATRIX");
    if (prevRay)
    {
        setenv("MEZ_LT_RAY", savedRay.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_LT_RAY");
    }

    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    auto [siteMob, siteAnt] = makeEnd(Vector(0.0, 0.0, 25.0), 2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 4; ++u)
    {
        const double a = 2.0 * M_PI * u / 4;
        auto [ueMob, ueAnt] = makeEnd(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2);
        specs.push_back({siteMob, ueMob, siteAnt, ueAnt});
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluate = [&](const MatrixBasedChannelModel::LinkSpec& spec) {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = Create<SpectrumValue>(spectrumModel);
        (*params->psd) = 1.0;
        spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                 spec.a,
                                                 spec.b,
                                                 spec.aAntenna,
                                                 spec.bAntenna,
                                                 spec.aAntenna->GetBeamformingVector(),
                                                 spec.bAntenna->GetBeamformingVector());
    };

    std::vector<std::vector<std::complex<double>>> values;
    materialisedAfterRefresh = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 110; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&, ms]() {
            if (ms == 110)
            {
                // After the 100 ms refresh: are the values on the host?
                for (const auto& spec : specs)
                {
                    materialisedAfterRefresh += channel->HostMatrixMaterialised(
                        channel->GetChannel(spec.a, spec.b, spec.aAntenna, spec.bAntenna));
                }
                // A host evaluation, then the values it worked on.
                for (const auto& spec : specs)
                {
                    evaluate(spec);
                    const auto& m =
                        channel->GetChannel(spec.a, spec.b, spec.aAntenna, spec.bAntenna)
                            ->m_channel;
                    values.emplace_back(std::begin(m.GetValues()), std::end(m.GetValues()));
                    delays.push_back(DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                                         channel->GetParams(spec.a, spec.b))
                                         ->m_delay);
                }
                return;
            }
            for (const auto& spec : specs)
            {
                evaluate(spec);
            }
            channel->EnsureBatchFresh();
        });
    }
    Simulator::Stop(MilliSeconds(120));
    Simulator::Run();
    Simulator::Destroy();
    return values;
}

void
ThreeGppGpuOnDemandHostMatrixTest::DoRun()
{
    uint32_t copiedFilled = 0;
    uint32_t deviceFilled = 0;
    std::vector<std::vector<double>> referenceDelays;
    std::vector<std::vector<double>> onDemandDelays;
    const auto reference = Run(true, copiedFilled, referenceDelays);
    const auto onDemand = Run(false, deviceFilled, onDemandDelays);

    NS_TEST_ASSERT_MSG_EQ(reference.size(), onDemand.size(), "the two runs saw different links");
    NS_TEST_EXPECT_MSG_EQ(copiedFilled, reference.size(), "the host copy did not fill every link");
    NS_TEST_EXPECT_MSG_EQ(deviceFilled, 0, "a resident refresh copied matrices to the host");
    // The two runs are separate models: compare the links that drew the same
    // realization in both.
    uint32_t compared = 0;
    uint32_t differ = 0;
    uint32_t zero = 0;
    for (size_t l = 0; l < reference.size(); ++l)
    {
        double norm = 0;
        for (const auto& v : onDemand[l])
        {
            norm += std::norm(v);
        }
        zero += norm == 0;
        if (referenceDelays[l] != onDemandDelays[l])
        {
            continue;
        }
        ++compared;
        differ += reference[l] != onDemand[l];
    }
    NS_TEST_EXPECT_MSG_EQ(zero, 0, "a link was evaluated on an empty host matrix");
    NS_TEST_ASSERT_MSG_GT_OR_EQ(compared,
                                reference.size() / 2,
                                "too few links drew the same realization in both runs");
    NS_TEST_EXPECT_MSG_EQ(differ, 0, "the values read on demand differ from the host copy");
}

/**
 * @ingroup spectrum-tests
 *
 * A beam pair sweep with more candidate pairs than one dispatch dimension
 * holds (65535 workgroups of 64) is evaluated in full. Per-port transmit
 * weights multiply the candidates by the number of ports, which made the
 * sweep of a dense layout exceed that limit and fail the device.
 */
class ThreeGppGpuLargeBeamSweepTest : public TestCase
{
  public:
    ThreeGppGpuLargeBeamSweepTest();

  private:
    void DoRun() override;
};

ThreeGppGpuLargeBeamSweepTest::ThreeGppGpuLargeBeamSweepTest()
    : TestCase("A beam sweep larger than one dispatch dimension is evaluated in full")
{
}

void
ThreeGppGpuLargeBeamSweepTest::DoRun()
{
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    channel->SetAttribute("Frequency", DoubleValue(4e9));

    // Single-element links with one cluster at zero delay: the swept power of
    // a pair is |h * tx * rx|^2 on every resource block.
    const uint32_t nPairs = 4;
    const uint32_t nTx = 1100;
    const uint32_t nRx = 1000;
    std::vector<MatrixBasedChannelModel::Complex3DVector> chans;
    std::vector<std::vector<double>> delays;
    for (uint32_t p = 0; p < nPairs; ++p)
    {
        MatrixBasedChannelModel::Complex3DVector h(1, 1, 1);
        h(0, 0, 0) = std::complex<double>(1.0 + p, 0.0);
        chans.push_back(h);
        delays.push_back({0.0});
    }
    std::vector<PhasedArrayModel::ComplexVector> txW(nTx, PhasedArrayModel::ComplexVector(1));
    std::vector<PhasedArrayModel::ComplexVector> rxW(nRx, PhasedArrayModel::ComplexVector(1));
    for (uint32_t i = 0; i < nTx; ++i)
    {
        txW[i][0] = std::complex<double>(1.0 + 1e-3 * i, 0.0);
    }
    for (uint32_t i = 0; i < nRx; ++i)
    {
        rxW[i][0] = std::complex<double>(1.0 + 1e-3 * i, 0.0);
    }
    Bands bands;
    for (uint32_t rb = 0; rb < 2; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto psd = Create<SpectrumValue>(Create<SpectrumModel>(bands));
    (*psd) = 1.0;

    const auto powers = channel->ComputeBeamPairSweep(chans, delays, txW, rxW, psd, 1, {});
    NS_TEST_ASSERT_MSG_EQ(powers.size(), size_t(nPairs) * nTx * nRx, "the sweep returned no grid");
    for (const uint32_t p : {0u, nPairs - 1})
    {
        for (const uint32_t t : {0u, nTx - 1})
        {
            for (const uint32_t r : {0u, nRx - 1})
            {
                const double g = (1.0 + p) * (1.0 + 1e-3 * t) * (1.0 + 1e-3 * r);
                const double want = 2.0 * g * g; // two resource blocks
                const double got = powers[(size_t(p) * nTx + t) * nRx + r];
                NS_TEST_EXPECT_MSG_EQ_TOL(got,
                                          want,
                                          1e-4 * want,
                                          "pair " << p << ", tx " << t << ", rx " << r);
            }
        }
    }
}

/**
 * @ingroup spectrum-tests
 *
 * The beam-pair sweep with the antenna ports resolved on the device equals the
 * sweep of one masked beam per port with the port powers summed.
 *
 * The device sweep takes full beams and the port of every element, and sums the
 * powers of every (rx port, tx port) pair in one pass, coherently within a port
 * and incoherently across ports. The reference expands every beam into one
 * vector per port, zero outside it, and adds the swept powers. Covered: ports
 * spanning several rows of the array, interleaved (dual-polarized) rx ports,
 * several clusters and resource blocks, and more port pairs than one pass of
 * the kernel holds.
 */
class ThreeGppGpuPortSweepTest : public TestCase
{
  public:
    ThreeGppGpuPortSweepTest()
        : TestCase("The port-resolved beam sweep equals the sum of the per-port masked sweeps")
    {
    }

  private:
    void DoRun() override;

    /**
     * Sweep one port layout both ways and compare.
     * @param sPortOf the port of every tx element
     * @param uPortOf the port of every rx element
     * @param label name used in the failure messages
     */
    void Check(const std::vector<uint32_t>& sPortOf,
               const std::vector<uint32_t>& uPortOf,
               const std::string& label);
};

void
ThreeGppGpuPortSweepTest::Check(const std::vector<uint32_t>& sPortOf,
                                const std::vector<uint32_t>& uPortOf,
                                const std::string& label)
{
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    channel->SetAttribute("Frequency", DoubleValue(4e9));
    auto rng = CreateObject<NormalRandomVariable>();
    rng->SetStream(11);
    const uint32_t sE = sPortOf.size();
    const uint32_t uE = uPortOf.size();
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
    const uint32_t nPairs = 3;
    const uint32_t nClus = 5;
    const uint32_t nTx = 7;
    const uint32_t nRx = 3;
    auto cplx = [&]() { return std::complex<double>(rng->GetValue(), rng->GetValue()); };
    std::vector<MatrixBasedChannelModel::Complex3DVector> chans;
    std::vector<std::vector<double>> delays;
    std::vector<PhasedArrayModel::ComplexVector> dops;
    for (uint32_t p = 0; p < nPairs; ++p)
    {
        MatrixBasedChannelModel::Complex3DVector h(uE, sE, nClus);
        PhasedArrayModel::ComplexVector dop(nClus);
        std::vector<double> d;
        for (uint32_t c = 0; c < nClus; ++c)
        {
            for (uint32_t u = 0; u < uE; ++u)
            {
                for (uint32_t e = 0; e < sE; ++e)
                {
                    h(u, e, c) = cplx();
                }
            }
            d.push_back(1e-7 * (c + 1) + 3e-9 * p);
            dop[c] = std::polar(1.0, 0.7 * c + 0.3 * p);
        }
        chans.push_back(h);
        delays.push_back(d);
        dops.push_back(dop);
    }
    std::vector<PhasedArrayModel::ComplexVector> txW(nTx, PhasedArrayModel::ComplexVector(sE));
    std::vector<PhasedArrayModel::ComplexVector> rxW(nRx, PhasedArrayModel::ComplexVector(uE));
    for (auto& w : txW)
    {
        for (uint32_t e = 0; e < sE; ++e)
        {
            w[e] = cplx();
        }
    }
    for (auto& w : rxW)
    {
        for (uint32_t e = 0; e < uE; ++e)
        {
            w[e] = cplx();
        }
    }
    std::vector<PhasedArrayModel::ComplexVector> txM;
    for (const auto& w : txW)
    {
        for (uint32_t sp = 0; sp < sPorts; ++sp)
        {
            PhasedArrayModel::ComplexVector m(sE);
            for (uint32_t e = 0; e < sE; ++e)
            {
                m[e] = sPortOf[e] == sp ? w[e] : std::complex<double>(0.0, 0.0);
            }
            txM.push_back(m);
        }
    }
    std::vector<PhasedArrayModel::ComplexVector> rxM;
    for (const auto& w : rxW)
    {
        for (uint32_t up = 0; up < uPorts; ++up)
        {
            PhasedArrayModel::ComplexVector m(uE);
            for (uint32_t e = 0; e < uE; ++e)
            {
                m[e] = uPortOf[e] == up ? w[e] : std::complex<double>(0.0, 0.0);
            }
            rxM.push_back(m);
        }
    }
    Bands bands;
    for (uint32_t rb = 0; rb < 6; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 360e3;
        bi.fc = bi.fl + 180e3;
        bi.fh = bi.fl + 360e3;
        bands.push_back(bi);
    }
    auto psd = Create<SpectrumValue>(Create<SpectrumModel>(bands));
    (*psd) = 1.0;

    const auto got =
        channel->ComputeBeamPairSweep(chans, delays, txW, rxW, psd, 1, dops, &sPortOf, &uPortOf);
    const auto masked = channel->ComputeBeamPairSweep(chans, delays, txM, rxM, psd, 1, dops);
    NS_TEST_ASSERT_MSG_EQ(got.size(), size_t(nPairs) * nTx * nRx, label << ": no port sweep");
    NS_TEST_ASSERT_MSG_EQ(masked.size(),
                          size_t(nPairs) * nTx * sPorts * nRx * uPorts,
                          label << ": no masked sweep");
    for (uint32_t p = 0; p < nPairs; ++p)
    {
        for (uint32_t bt = 0; bt < nTx; ++bt)
        {
            for (uint32_t br = 0; br < nRx; ++br)
            {
                double want = 0.0;
                for (uint32_t sp = 0; sp < sPorts; ++sp)
                {
                    for (uint32_t up = 0; up < uPorts; ++up)
                    {
                        want += masked[((size_t(p) * nTx + bt) * sPorts + sp) * nRx * uPorts +
                                       br * uPorts + up];
                    }
                }
                const double v = got[(size_t(p) * nTx + bt) * nRx + br];
                NS_TEST_EXPECT_MSG_EQ_TOL(v,
                                          want,
                                          1e-4 * want,
                                          label << ": pair " << p << ", tx " << bt << ", rx "
                                                << br);
            }
        }
    }
}

void
ThreeGppGpuPortSweepTest::DoRun()
{
    // 4x4 tx array, two ports of 4 rows x 2 columns each; 4 rx elements as two
    // interleaved (cross-polarized) ports.
    std::vector<uint32_t> sTwo(16);
    for (uint32_t e = 0; e < 16; ++e)
    {
        sTwo[e] = (e % 4) / 2;
    }
    Check(sTwo, {0, 1, 0, 1}, "2 x 2 ports");
    // Four tx ports (one column each) against two rx ports: 8 port pairs, more
    // than one pass of the kernel holds.
    std::vector<uint32_t> sFour(16);
    for (uint32_t e = 0; e < 16; ++e)
    {
        sFour[e] = e % 4;
    }
    Check(sFour, {0, 1, 0, 1}, "4 x 2 ports");
}

/**
 * @ingroup spectrum-tests
 *
 * The beam-pair sweep fed from the device matches the sweep of the same
 * matrices read back to the host, and reads nothing back itself: the element
 * matrices of a resident channel are regenerated and swept on the device.
 */
class ThreeGppGpuDeviceBeamSweepTest : public TestCase
{
  public:
    ThreeGppGpuDeviceBeamSweepTest();

  private:
    void DoRun() override;
};

ThreeGppGpuDeviceBeamSweepTest::ThreeGppGpuDeviceBeamSweepTest()
    : TestCase("A beam sweep fed from the device matches the host sweep of the same matrices")
{
}

void
ThreeGppGpuDeviceBeamSweepTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    // The device route of the default configuration: the ray long term serves
    // the host, so a refresh leaves the matrices on the device.
    const char* prevRay = std::getenv("MEZ_LT_RAY");
    const std::string savedRay = prevRay ? prevRay : "";
    setenv("MEZ_LT_RAY", "1", 1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    if (prevRay)
    {
        setenv("MEZ_LT_RAY", savedRay.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_LT_RAY");
    }
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    auto [siteMob, siteAnt] = makeEnd(Vector(0.0, 0.0, 25.0), 2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 5; ++u)
    {
        const double a = 2.0 * M_PI * u / 5;
        auto [ueMob, ueAnt] = makeEnd(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2);
        specs.push_back({siteMob, ueMob, siteAnt, ueAnt});
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto txPsd = Create<SpectrumValue>(spectrumModel);
    (*txPsd) = 1.0;
    auto evaluateAll = [&]() {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = txPsd->Copy();
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
    };

    // Candidate weights: a few phase ramps on each side.
    auto ramp = [](size_t n, double step) {
        PhasedArrayModel::ComplexVector w(n);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = std::polar(1.0 / std::sqrt(double(n)), step * double(e));
        }
        return w;
    };
    std::vector<PhasedArrayModel::ComplexVector> txW;
    std::vector<PhasedArrayModel::ComplexVector> rxW;
    for (double step : {0.0, 0.7, -1.3})
    {
        txW.push_back(ramp(siteAnt->GetNumElems(), step));
        rxW.push_back(ramp(specs[0].bAntenna->GetNumElems(), -step));
    }

    std::vector<float> onDevice;
    std::vector<float> onHost;
    std::vector<bool> served;
    uint32_t readBack = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 110; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&, ms]() {
            if (ms != 110)
            {
                evaluateAll();
                channel->EnsureBatchFresh();
                return;
            }
            std::vector<uint64_t> keys;
            std::vector<std::vector<double>> delays;
            std::vector<PhasedArrayModel::ComplexVector> doppler;
            for (const auto& spec : specs)
            {
                keys.push_back(MatrixBasedChannelModel::GetKey(spec.aAntenna->GetId(),
                                                               spec.bAntenna->GetId()));
                auto par = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                    channel->GetParams(spec.a, spec.b));
                delays.push_back(par->m_delay);
                PhasedArrayModel::ComplexVector unit(par->m_delay.size());
                for (size_t c = 0; c < par->m_delay.size(); ++c)
                {
                    unit[c] = 1.0;
                }
                doppler.push_back(unit);
            }
            // A link the device does not carry is left to the caller; the
            // others are still swept on the device.
            keys.push_back(MatrixBasedChannelModel::GetKey(siteAnt->GetId(), siteAnt->GetId()));
            delays.push_back(delays.front());
            doppler.push_back(doppler.front());
            onDevice = channel->ComputeBeamPairSweepOnDevice(keys,
                                                             delays,
                                                             txW,
                                                             rxW,
                                                             txPsd,
                                                             1,
                                                             doppler,
                                                             served);
            keys.pop_back();
            delays.pop_back();
            doppler.pop_back();
            std::vector<MatrixBasedChannelModel::Complex3DVector> chans;
            for (const auto& spec : specs)
            {
                readBack += channel->HostMatrixMaterialised(
                    channel->GetChannel(spec.a, spec.b, spec.aAntenna, spec.bAntenna));
            }
            channel->MaterializeHostMatrices(keys);
            for (const auto& spec : specs)
            {
                chans.push_back(
                    channel->GetChannel(spec.a, spec.b, spec.aAntenna, spec.bAntenna)->m_channel);
            }
            onHost = channel->ComputeBeamPairSweep(chans, delays, txW, rxW, txPsd, 1, doppler);
        });
    }
    Simulator::Stop(MilliSeconds(120));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(onDevice.size(),
                          (specs.size() + 1) * txW.size() * rxW.size(),
                          "the device sweep has another shape");
    NS_TEST_ASSERT_MSG_EQ(served.size(), specs.size() + 1, "no served mask for every link");
    for (size_t l = 0; l < specs.size(); ++l)
    {
        NS_TEST_EXPECT_MSG_EQ(served[l], true, "the device did not sweep link " << l);
    }
    NS_TEST_EXPECT_MSG_EQ(served.back(), false, "the device swept a link it does not carry");
    NS_TEST_ASSERT_MSG_EQ(onHost.size(),
                          specs.size() * txW.size() * rxW.size(),
                          "the host sweep has another shape");
    NS_TEST_EXPECT_MSG_EQ(readBack, 0, "the device sweep read matrices back to the host");
    double peak = 0;
    for (float v : onHost)
    {
        peak = std::max<double>(peak, v);
    }
    NS_TEST_ASSERT_MSG_GT(peak, 0.0, "the host sweep found no power");
    for (size_t i = 0; i < onHost.size(); ++i)
    {
        NS_TEST_EXPECT_MSG_EQ_TOL(onDevice[i],
                                  onHost[i],
                                  1e-5 * peak,
                                  "device and host sweeps differ at " << i);
    }
}

/**
 * @ingroup spectrum-tests
 *
 * A terminal that stands still but reports a velocity, as the TR 38.901
 * calibration terminals do to model fast fading. Its position never changes.
 */
class StaticFadingTerminalMobility : public ConstantPositionMobilityModel
{
  public:
    /**
     * Set the velocity the terminal reports.
     *
     * @param velocity the velocity [m/s]
     */
    void SetFadingVelocity(const Vector& velocity)
    {
        m_velocity = velocity;
    }

  private:
    Vector DoGetVelocity() const override
    {
        return m_velocity;
    }

    Vector m_velocity; ///< reported velocity [m/s]
};

/**
 * @ingroup spectrum-tests
 *
 * A wave with more deliveries than the long-term ring holds is dispatched in
 * several waves, each filling the ring, and every delivery is still served on
 * the device with the power of an undivided wave. A full ring used to make the
 * rest of the wave decline and evaluate on the host.
 */
class ThreeGppGpuWaveSplitTest : public TestCase
{
  public:
    ThreeGppGpuWaveSplitTest();

  private:
    void DoRun() override;

    /**
     * Deliver one transmission from a site to every terminal around it.
     * @param rayLongTerm whether the long terms come from the ray route
     * @param regionCap slots per long-term ring region, 0 for the whole ring
     * @param splits set to the number of waves dispatched early
     * @return the power delivered to each terminal
     */
    std::vector<double> Deliver(bool rayLongTerm, uint32_t regionCap, uint64_t& splits);
};

ThreeGppGpuWaveSplitTest::ThreeGppGpuWaveSplitTest()
    : TestCase("A wave larger than the long-term ring is served on the device in several waves")
{
}

std::vector<double>
ThreeGppGpuWaveSplitTest::Deliver(bool rayLongTerm, uint32_t regionCap, uint64_t& splits)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    const char* prevRay = std::getenv("MEZ_LT_RAY");
    const std::string savedRay = prevRay ? prevRay : "";
    setenv("MEZ_LT_RAY", rayLongTerm ? "1" : "0", 1);
    auto mez = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    if (prevRay)
    {
        setenv("MEZ_LT_RAY", savedRay.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_LT_RAY");
    }
    mez->m_ltRegionCap = regionCap;
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(mez);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    auto condition = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true));
    // Both deliveries must draw the same realization.
    condition->AssignStreams(100);
    mez->AssignStreams(200);
    splm->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condition));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto makePhy = [&](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto phy = CreateObject<DeliveredSignalPhy>();
        phy->m_mobility = mob;
        phy->m_antenna = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                        UintegerValue(rows),
                                                                        "NumColumns",
                                                                        UintegerValue(cols));
        phy->m_model = txPsd->GetSpectrumModel();
        channel->AddRx(phy);
        return phy;
    };
    auto site = makePhy(Vector(0.0, 0.0, 25.0), 2, 2);
    auto siteAnt = DynamicCast<PhasedArrayModel>(site->m_antenna);
    std::vector<Ptr<DeliveredSignalPhy>> terms;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 6; ++u)
    {
        const double a = 2.0 * M_PI * u / 6;
        terms.push_back(makePhy(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2));
        auto termAnt = DynamicCast<PhasedArrayModel>(terms.back()->m_antenna);
        termAnt->SetBeamformingVector(termAnt->GetBeamformingVector(
            Angles(site->m_mobility->GetPosition(), terms.back()->m_mobility->GetPosition())));
        specs.push_back({site->m_mobility, terms.back()->m_mobility, siteAnt, termAnt});
    }
    siteAnt->SetBeamformingVector(siteAnt->GetBeamformingVector(
        Angles(terms[0]->m_mobility->GetPosition(), site->m_mobility->GetPosition())));
    mez->PrepareLinks(specs);

    Simulator::Schedule(MilliSeconds(10), [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = site;
        channel->StartTx(p);
    });
    Simulator::Schedule(MilliSeconds(11), [&]() {
        mez->FlushDeferredSpec();
        std::vector<Ptr<const MatrixBasedChannelModel::Complex3DVector>> held;
        for (const auto& t : terms)
        {
            if (t->m_rx && t->m_rx->spectrumChannelMatrix)
            {
                held.push_back(t->m_rx->spectrumChannelMatrix);
            }
        }
        mez->MaterializeResidentHBatch(held);
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    splits = mez->m_waveSplits;
    std::vector<double> power;
    for (const auto& t : terms)
    {
        power.push_back(t->m_rx ? Sum(*t->m_rx->psd) : -1.0);
    }
    Simulator::Destroy();
    return power;
}

void
ThreeGppGpuWaveSplitTest::DoRun()
{
    for (bool ray : {false, true})
    {
        const std::string route = ray ? "ray route" : "host long-term route";
        uint64_t wholeSplits = 0;
        uint64_t cappedSplits = 0;
        const auto whole = Deliver(ray, 0, wholeSplits);
        const auto capped = Deliver(ray, 2, cappedSplits);
        NS_TEST_EXPECT_MSG_EQ(wholeSplits, 0, route << ": a wave the ring holds was split");
        // Six links in regions of two slots: every third and fifth delivery
        // finds the region full. A delivery served on the host takes no slot,
        // which would leave fewer splits.
        NS_TEST_EXPECT_MSG_EQ(cappedSplits, 2, route << ": the wave was not split per region");
        for (size_t i = 0; i < whole.size(); ++i)
        {
            NS_TEST_ASSERT_MSG_GT(whole[i], 0.0, route << ": terminal " << i << " got no power");
            NS_TEST_EXPECT_MSG_EQ_TOL(capped[i],
                                      whole[i],
                                      1e-5 * whole[i],
                                      route << ": terminal " << i << " differs once split");
        }
    }
}

/**
 * @ingroup spectrum-tests
 *
 * The deliveries of one instant, started on the device in sub-waves while
 * the rest of the instant is still being evaluated and read back at the
 * flush, deliver exactly the power of the same instant run as one wave.
 */
class ThreeGppGpuSubWaveTest : public TestCase
{
  public:
    ThreeGppGpuSubWaveTest();

  private:
    void DoRun() override;

    /**
     * Deliver one transmission from a site to every terminal around it.
     * @param rayLongTerm whether the long terms come from the ray route
     * @param subWave queue length that starts a sub-wave, 0 for none
     * @param started set to the number of sub-waves started
     * @return the power delivered to each terminal
     */
    std::vector<double> Deliver(bool rayLongTerm, size_t subWave, uint64_t& started);
};

ThreeGppGpuSubWaveTest::ThreeGppGpuSubWaveTest()
    : TestCase("Sub-waves started during an instant deliver the power of one wave")
{
}

std::vector<double>
ThreeGppGpuSubWaveTest::Deliver(bool rayLongTerm, size_t subWave, uint64_t& started)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    const char* prevRay = std::getenv("MEZ_LT_RAY");
    const std::string savedRay = prevRay ? prevRay : "";
    setenv("MEZ_LT_RAY", rayLongTerm ? "1" : "0", 1);
    auto mez = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    if (prevRay)
    {
        setenv("MEZ_LT_RAY", savedRay.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_LT_RAY");
    }
    if (subWave > 0)
    {
        mez->m_subWaveRequests = subWave;
    }
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(mez);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    auto condition = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true));
    // Both deliveries must draw the same realization.
    condition->AssignStreams(100);
    mez->AssignStreams(200);
    splm->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condition));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto makePhy = [&](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto phy = CreateObject<DeliveredSignalPhy>();
        phy->m_mobility = mob;
        phy->m_antenna = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                        UintegerValue(rows),
                                                                        "NumColumns",
                                                                        UintegerValue(cols));
        phy->m_model = txPsd->GetSpectrumModel();
        channel->AddRx(phy);
        return phy;
    };
    auto site = makePhy(Vector(0.0, 0.0, 25.0), 2, 2);
    auto siteAnt = DynamicCast<PhasedArrayModel>(site->m_antenna);
    std::vector<Ptr<DeliveredSignalPhy>> terms;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 6; ++u)
    {
        const double a = 2.0 * M_PI * u / 6;
        terms.push_back(makePhy(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2));
        auto termAnt = DynamicCast<PhasedArrayModel>(terms.back()->m_antenna);
        termAnt->SetBeamformingVector(termAnt->GetBeamformingVector(
            Angles(site->m_mobility->GetPosition(), terms.back()->m_mobility->GetPosition())));
        specs.push_back({site->m_mobility, terms.back()->m_mobility, siteAnt, termAnt});
    }
    siteAnt->SetBeamformingVector(siteAnt->GetBeamformingVector(
        Angles(terms[0]->m_mobility->GetPosition(), site->m_mobility->GetPosition())));
    mez->PrepareLinks(specs);

    Simulator::Schedule(MilliSeconds(10), [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = site;
        channel->StartTx(p);
    });
    Simulator::Schedule(MilliSeconds(11), [&]() {
        mez->FlushDeferredSpec();
        std::vector<Ptr<const MatrixBasedChannelModel::Complex3DVector>> held;
        for (const auto& t : terms)
        {
            if (t->m_rx && t->m_rx->spectrumChannelMatrix)
            {
                held.push_back(t->m_rx->spectrumChannelMatrix);
            }
        }
        mez->MaterializeResidentHBatch(held);
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    started = mez->m_subWavesStarted;
    std::vector<double> power;
    for (const auto& t : terms)
    {
        power.push_back(t->m_rx ? Sum(*t->m_rx->psd) : -1.0);
    }
    Simulator::Destroy();
    return power;
}

void
ThreeGppGpuSubWaveTest::DoRun()
{
    for (bool ray : {false, true})
    {
        const std::string route = ray ? "ray route" : "host long-term route";
        uint64_t wholeStarted = 0;
        uint64_t splitStarted = 0;
        const auto whole = Deliver(ray, 0, wholeStarted);
        const auto split = Deliver(ray, 2, splitStarted);
        NS_TEST_EXPECT_MSG_EQ(wholeStarted,
                              0,
                              route << ": a sub-wave started at the default length");
        // Six deliveries, a sub-wave every two: each pair starts one.
        NS_TEST_EXPECT_MSG_EQ(splitStarted,
                              3,
                              route << ": the instant was not started in sub-waves");
        for (size_t i = 0; i < whole.size(); ++i)
        {
            NS_TEST_ASSERT_MSG_GT(whole[i], 0.0, route << ": terminal " << i << " got no power");
            NS_TEST_EXPECT_MSG_EQ(split[i],
                                  whole[i],
                                  route << ": terminal " << i << " differs in sub-waves");
        }
    }
}

/**
 * @ingroup spectrum-tests
 *
 * A device wave stays in the pool while a receiver still holds a channel it
 * serves, and that channel reads back intact; at the first sweep after the
 * last receiver lets go, the wave returns to the pool and its host targets are
 * dropped, with nothing read back. The pool and the host matrices then follow
 * what the receivers hold, not the pool ceiling.
 */
class ThreeGppGpuIdleWaveReleaseTest : public TestCase
{
  public:
    ThreeGppGpuIdleWaveReleaseTest();

  private:
    void DoRun() override;
};

ThreeGppGpuIdleWaveReleaseTest::ThreeGppGpuIdleWaveReleaseTest()
    : TestCase("A device wave is released once no receiver holds its channels")
{
}

void
ThreeGppGpuIdleWaveReleaseTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto mez = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(mez);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    auto condition = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true));
    condition->AssignStreams(100);
    mez->AssignStreams(200);
    splm->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condition));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto makePhy = [&](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto phy = CreateObject<DeliveredSignalPhy>();
        phy->m_mobility = mob;
        phy->m_antenna = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                        UintegerValue(rows),
                                                                        "NumColumns",
                                                                        UintegerValue(cols));
        phy->m_model = txPsd->GetSpectrumModel();
        channel->AddRx(phy);
        return phy;
    };
    auto site = makePhy(Vector(0.0, 0.0, 25.0), 2, 2);
    auto siteAnt = DynamicCast<PhasedArrayModel>(site->m_antenna);
    std::vector<Ptr<DeliveredSignalPhy>> terms;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 6; ++u)
    {
        const double a = 2.0 * M_PI * u / 6;
        terms.push_back(makePhy(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2));
        auto termAnt = DynamicCast<PhasedArrayModel>(terms.back()->m_antenna);
        termAnt->SetBeamformingVector(termAnt->GetBeamformingVector(
            Angles(site->m_mobility->GetPosition(), terms.back()->m_mobility->GetPosition())));
        specs.push_back({site->m_mobility, terms.back()->m_mobility, siteAnt, termAnt});
    }
    siteAnt->SetBeamformingVector(siteAnt->GetBeamformingVector(
        Angles(terms[0]->m_mobility->GetPosition(), site->m_mobility->GetPosition())));
    mez->PrepareLinks(specs);

    Simulator::Schedule(MilliSeconds(10), [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = site;
        channel->StartTx(p);
    });
    Simulator::Schedule(MilliSeconds(11), [&]() {
        mez->FlushDeferredSpec();
        SlsChanDataPlane* gpu = mez->DataPlane();
        NS_TEST_ASSERT_MSG_NE(gpu, nullptr, "no device data plane");
        std::vector<const void*> delivered;
        for (const auto& t : terms)
        {
            NS_TEST_ASSERT_MSG_NE(t->m_rx, nullptr, "a terminal received nothing");
            NS_TEST_ASSERT_MSG_NE(t->m_rx->spectrumChannelMatrix,
                                  nullptr,
                                  "a delivery carries no channel matrix");
            delivered.push_back(PeekPointer(t->m_rx->spectrumChannelMatrix));
        }
        const auto* first = mez->m_residentH.Find(delivered[0]);
        NS_TEST_ASSERT_MSG_NE(first, nullptr, "the delivered channel is not resident");
        const uint64_t wave = first->waveId;
        NS_TEST_ASSERT_MSG_EQ(gpu->isWaveAlive(wave), true, "the wave is not in the pool");

        mez->ReleaseIdleWaves();
        NS_TEST_EXPECT_MSG_EQ(gpu->isWaveAlive(wave),
                              true,
                              "a wave whose channels are all held was released");

        Ptr<const MatrixBasedChannelModel::Complex3DVector> kept =
            terms[0]->m_rx->spectrumChannelMatrix;
        for (const auto& t : terms)
        {
            t->m_rx = nullptr;
            t->m_all.clear();
        }
        mez->ReleaseIdleWaves();
        NS_TEST_EXPECT_MSG_EQ(gpu->isWaveAlive(wave),
                              true,
                              "a wave was released while a receiver holds one of its channels");
        NS_TEST_EXPECT_MSG_EQ(mez->m_idleWaveReleases, 0, "a wave was released early");

        NS_TEST_EXPECT_MSG_EQ(mez->MaterializeResidentHBatch({kept}),
                              true,
                              "the held channel did not read back");
        double norm = 0.0;
        for (size_t i = 0; i < kept->GetSize(); ++i)
        {
            norm += std::norm(kept->GetValues()[i]);
        }
        NS_TEST_EXPECT_MSG_GT(norm, 0.0, "the held channel read back empty");

        mez->ReleaseIdleWaves();
        NS_TEST_EXPECT_MSG_EQ(gpu->isWaveAlive(wave),
                              false,
                              "the wave stayed in the pool after its last channel was read");
        NS_TEST_EXPECT_MSG_EQ(mez->m_idleWaveReleases, 1, "the idle wave was not released");
        NS_TEST_EXPECT_MSG_EQ(mez->m_waveTargets.count(wave),
                              0,
                              "the released wave still pins its host targets");
        NS_TEST_EXPECT_MSG_EQ(mez->m_evictionReadbacks, 0, "an idle wave was read back");
        for (const void* m : delivered)
        {
            NS_TEST_EXPECT_MSG_EQ(mez->m_residentH.Find(m),
                                  nullptr,
                                  "a dropped channel is still registered as resident");
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * The out-of-cell covariance formed on the device from the interferers' raw
 * channels and precoders matches the host's sum of (H P)(H P)^H, for channels
 * still resident on the device and channels held on the host, with and without
 * precoders, and leaves the resident channels on the device. Without a
 * precoder the power is split evenly across the transmit ports, P = I/sqrt(N).
 * The receivers used to read every interferer channel back to form it.
 */
class ThreeGppGpuPrecodedCovarianceTest : public TestCase
{
  public:
    ThreeGppGpuPrecodedCovarianceTest();

  private:
    void DoRun() override;
};

ThreeGppGpuPrecodedCovarianceTest::ThreeGppGpuPrecodedCovarianceTest()
    : TestCase("The device covariance of precoded interferers matches the host")
{
}

void
ThreeGppGpuPrecodedCovarianceTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto mez = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(mez);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    splm->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto makePhy = [&](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto phy = CreateObject<DeliveredSignalPhy>();
        phy->m_mobility = mob;
        phy->m_antenna = CreateObjectWithAttributes<UniformPlanarArray>(
            "NumRows",
            UintegerValue(rows),
            "NumColumns",
            UintegerValue(cols),
            "IsDualPolarized",
            BooleanValue(true),
            "NumVerticalPorts",
            UintegerValue(1),
            "NumHorizontalPorts",
            UintegerValue(cols),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
        phy->m_model = txPsd->GetSpectrumModel();
        channel->AddRx(phy);
        return phy;
    };
    auto site = makePhy(Vector(0.0, 0.0, 25.0), 2, 2);
    auto siteAnt = DynamicCast<PhasedArrayModel>(site->m_antenna);
    std::vector<Ptr<DeliveredSignalPhy>> terms;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 6; ++u)
    {
        const double a = 2.0 * M_PI * u / 6;
        terms.push_back(makePhy(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2));
        auto termAnt = DynamicCast<PhasedArrayModel>(terms.back()->m_antenna);
        termAnt->SetBeamformingVector(termAnt->GetBeamformingVector(
            Angles(site->m_mobility->GetPosition(), terms.back()->m_mobility->GetPosition())));
        specs.push_back({site->m_mobility, terms.back()->m_mobility, siteAnt, termAnt});
    }
    siteAnt->SetBeamformingVector(siteAnt->GetBeamformingVector(
        Angles(terms[0]->m_mobility->GetPosition(), site->m_mobility->GetPosition())));
    mez->PrepareLinks(specs);

    // Deterministic precoders: a rank-1 and a rank-2 one shared by several
    // interferers, as one transmission reaches several receivers.
    auto precoder = [](uint32_t nTx, uint32_t rank, uint32_t nRb, double seed) {
        auto p = Create<ComplexMatrixArray>(nTx, rank, nRb);
        for (uint32_t rb = 0; rb < nRb; ++rb)
        {
            for (uint32_t k = 0; k < rank; ++k)
            {
                for (uint32_t t = 0; t < nTx; ++t)
                {
                    (*p)(t, k, rb) = std::polar(0.5, seed * (1.0 + t) + 0.3 * k + 0.05 * rb);
                }
            }
        }
        return p;
    };

    std::vector<Ptr<ComplexMatrixArray>> onDevice;
    bool stayedResident = true;
    std::vector<std::vector<Ptr<const ComplexMatrixArray>>> chans(2);
    std::vector<std::vector<Ptr<const ComplexMatrixArray>>> precs(2);
    std::vector<std::vector<double>> noise(2);
    Simulator::Schedule(MilliSeconds(10), [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MilliSeconds(1);
        p->txPhy = site;
        channel->StartTx(p);
    });
    Simulator::Schedule(MilliSeconds(11), [&]() {
        mez->FlushDeferredSpec();
        std::vector<Ptr<const ComplexMatrixArray>> h;
        for (const auto& t : terms)
        {
            NS_TEST_ASSERT_MSG_NE(t->m_rx, nullptr, "a terminal received nothing");
            h.push_back(t->m_rx->spectrumChannelMatrix);
        }
        // One channel held on the host, the others resident on the device.
        mez->MaterializeResidentHBatch({h[0]});
        NS_TEST_ASSERT_MSG_EQ(mez->m_residentH.Find(PeekPointer(h[0])),
                              nullptr,
                              "the host channel is still resident");
        for (size_t i = 1; i < h.size(); ++i)
        {
            NS_TEST_ASSERT_MSG_NE(mez->m_residentH.Find(PeekPointer(h[i])),
                                  nullptr,
                                  "channel " << i << " was not left on the device");
        }
        const uint32_t nTx = h[0]->GetNumCols();
        const uint32_t nRb = h[0]->GetNumPages();
        auto pa = precoder(nTx, 1, nRb, 0.4);
        auto pb = precoder(nTx, 2, nRb, -1.1);
        chans[0] = {h[1], h[0], h[2]};
        precs[0] = {pa, nullptr, pb};
        chans[1] = {h[3], h[4], h[5]};
        precs[1] = {pb, pa, nullptr};
        for (uint32_t c = 0; c < 2; ++c)
        {
            for (uint32_t rb = 0; rb < nRb; ++rb)
            {
                noise[c].push_back(1e-14 * (1.0 + c + 0.1 * rb));
            }
        }
        onDevice = mez->ComputeInterfCovPrecodedBatchGpu(chans,
                                                         precs,
                                                         noise,
                                                         uint32_t(h[0]->GetNumRows()),
                                                         nTx);
        for (size_t i = 1; i < h.size(); ++i)
        {
            stayedResident &= mez->m_residentH.Find(PeekPointer(h[i])) != nullptr;
        }
        mez->MaterializeResidentHBatch(h);
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();

    NS_TEST_ASSERT_MSG_EQ(onDevice.size(), 2, "the device formed no covariance");
    NS_TEST_EXPECT_MSG_EQ(stayedResident, true, "the covariance read channels back to the host");
    for (uint32_t c = 0; c < 2; ++c)
    {
        const auto& h0 = *chans[c][0];
        ComplexMatrixArray ref(h0.GetNumRows(), h0.GetNumRows(), h0.GetNumPages());
        for (size_t rb = 0; rb < h0.GetNumPages(); ++rb)
        {
            for (size_t r = 0; r < h0.GetNumRows(); ++r)
            {
                ref(r, r, rb) = noise[c][rb];
            }
        }
        for (size_t i = 0; i < chans[c].size(); ++i)
        {
            // Without precoding the power is split evenly across the transmit ports.
            const ComplexMatrixArray eff =
                precs[c][i]
                    ? (*chans[c][i]) * (*precs[c][i])
                    : (*chans[c][i]) *
                          std::complex<double>{1.0 / std::sqrt(double(chans[c][i]->GetNumCols())),
                                               0.0};
            ref += eff * eff.HermitianTranspose();
        }
        double peak = 0;
        for (const auto& v : ref.GetValues())
        {
            peak = std::max(peak, std::abs(v));
        }
        NS_TEST_ASSERT_MSG_GT(peak, 1e-13, "the interferers carry no power");
        for (size_t rb = 0; rb < ref.GetNumPages(); ++rb)
        {
            for (size_t r = 0; r < ref.GetNumRows(); ++r)
            {
                for (size_t rp = 0; rp < ref.GetNumCols(); ++rp)
                {
                    NS_TEST_EXPECT_MSG_LT(std::abs((*onDevice[c])(r, rp, rb) - ref(r, rp, rb)),
                                          1e-4 * peak,
                                          "chunk " << c << " rb " << rb << " (" << r << "," << rp
                                                   << ") differs");
                }
            }
        }
    }
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * A periodic device refresh leaves the realization of a link whose endpoints
 * did not move unchanged, as the CPU model does (no displacement, no channel
 * update), and still updates a link whose terminal walked. The device used to
 * apply the procedure A drift to every link within 1 m, also to terminals that
 * only report a velocity, so their clusters changed at every refresh.
 */
class ThreeGppGpuStaticTerminalTest : public TestCase
{
  public:
    ThreeGppGpuStaticTerminalTest();

  private:
    void DoRun() override;
};

ThreeGppGpuStaticTerminalTest::ThreeGppGpuStaticTerminalTest()
    : TestCase("A device refresh keeps the realization of links whose endpoints did not move")
{
}

void
ThreeGppGpuStaticTerminalTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeAntenna = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto attach = [](Ptr<MobilityModel> mob) {
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        return mob;
    };

    auto siteMob = attach(CreateObject<ConstantPositionMobilityModel>());
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = makeAntenna(2, 2);

    // Four terminals that stand still at 3 km/h of fading velocity, and one
    // that walks at the same speed (a fifth of a metre in the test window).
    const uint32_t numStatic = 4;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u <= numStatic; ++u)
    {
        const double a = 2.0 * M_PI * u / (numStatic + 1);
        const Vector pos(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5);
        Ptr<MobilityModel> mob;
        if (u < numStatic)
        {
            auto still = CreateObject<StaticFadingTerminalMobility>();
            still->SetPosition(pos);
            still->SetFadingVelocity(Vector(0.8333, 0.0, 0.0));
            mob = still;
        }
        else
        {
            // SetPosition resets the velocity, so it goes first.
            auto walking = CreateObject<ConstantVelocityMobilityModel>();
            walking->SetPosition(pos);
            walking->SetVelocity(Vector(0.8333, 0.0, 0.0));
            mob = walking;
        }
        specs.push_back({siteMob, attach(mob), siteAnt, makeAntenna(1, 2)});
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluateAll = [&]() {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = Create<SpectrumValue>(spectrumModel);
            (*params->psd) = 1.0;
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
    };
    using Snapshot = std::pair<std::vector<double>, std::vector<double>>;
    auto snapshot = [&]() {
        std::vector<Snapshot> out;
        for (const auto& spec : specs)
        {
            auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channel->GetParams(spec.a, spec.b));
            out.emplace_back(params ? params->m_delay : std::vector<double>{},
                             params ? params->m_clusterPower : std::vector<double>{});
        }
        return out;
    };

    // Evaluate every 10 ms, as a simulation's slots would; the device arms its
    // periodic refresh from these calls and redraws or drifts on its own clock.
    std::vector<Snapshot> before;
    std::vector<Snapshot> after;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 250; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&, ms]() {
            evaluateAll();
            channel->EnsureBatchFresh();
            evaluateAll();
            if (ms == 20)
            {
                before = snapshot();
            }
            else if (ms == 250)
            {
                after = snapshot();
            }
        });
    }
    Simulator::Stop(MilliSeconds(300));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(before.size(), specs.size(), "the first evaluation did not run");
    NS_TEST_ASSERT_MSG_EQ(after.size(), specs.size(), "the second evaluation did not run");
    for (uint32_t u = 0; u < numStatic; ++u)
    {
        NS_TEST_ASSERT_MSG_EQ(before[u].first.empty(), false, "no parameters for a static link");
        NS_TEST_EXPECT_MSG_EQ((before[u] == after[u]),
                              true,
                              "the realization of static terminal " << u << " changed");
    }
    NS_TEST_EXPECT_MSG_EQ((before[numStatic] == after[numStatic]),
                          false,
                          "the walking terminal's link was not updated, so no refresh ran");
}

/**
 * @ingroup spectrum-tests
 *
 * A refresh that grows the device grid (here a second site joins the same
 * terminals) redraws every link. The grid buffers are resized for the new
 * dimensions, so a link that kept its slot index used to keep, or drift,
 * clusters its slot no longer held: it came back with no clusters and its
 * matrix was never rewritten.
 */
class ThreeGppGpuGridResizeTest : public TestCase
{
  public:
    ThreeGppGpuGridResizeTest();

  private:
    void DoRun() override;
};

ThreeGppGpuGridResizeTest::ThreeGppGpuGridResizeTest()
    : TestCase("A refresh that grows the grid redraws every link")
{
}

void
ThreeGppGpuGridResizeTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeAntenna = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto attach = [](Ptr<MobilityModel> mob) {
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        return mob;
    };
    auto makeSite = [&](const Vector& pos) {
        auto mob = attach(CreateObject<ConstantPositionMobilityModel>());
        mob->SetPosition(pos);
        return mob;
    };

    // Terminals that stand still, so the first site's links keep their slots
    // and clusters across refreshes.
    std::vector<Ptr<MobilityModel>> terms;
    std::vector<Ptr<PhasedArrayModel>> termAnts;
    for (uint32_t u = 0; u < 4; ++u)
    {
        const double a = 2.0 * M_PI * u / 4;
        auto still = CreateObject<StaticFadingTerminalMobility>();
        still->SetPosition(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5));
        still->SetFadingVelocity(Vector(0.8333, 0.0, 0.0));
        terms.push_back(attach(still));
        termAnts.push_back(makeAntenna(1, 2));
    }
    auto linksOf = [&](Ptr<MobilityModel> site, Ptr<PhasedArrayModel> siteAnt) {
        std::vector<MatrixBasedChannelModel::LinkSpec> specs;
        for (size_t u = 0; u < terms.size(); ++u)
        {
            specs.push_back({site, terms[u], siteAnt, termAnts[u]});
        }
        return specs;
    };
    auto first = linksOf(makeSite(Vector(0.0, 0.0, 25.0)), makeAntenna(2, 2));
    auto second = linksOf(makeSite(Vector(200.0, 0.0, 25.0)), makeAntenna(2, 2));

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluate = [&](const std::vector<MatrixBasedChannelModel::LinkSpec>& specs) {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = Create<SpectrumValue>(spectrumModel);
            (*params->psd) = 1.0;
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
    };

    uint32_t withoutClusters = 0;
    uint32_t notRewritten = 0;
    Time gridGen;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(first); });
    for (uint32_t ms = 10; ms <= 30; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&]() {
            evaluate(first);
            channel->EnsureBatchFresh();
        });
    }
    Simulator::Schedule(MilliSeconds(35), [&]() {
        auto both = first;
        both.insert(both.end(), second.begin(), second.end());
        channel->PrepareLinks(both);
        channel->EnsureBatchFresh();
        gridGen = channel->m_rayGridGen;
        for (const auto& spec : first)
        {
            auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channel->GetParams(spec.a, spec.b));
            withoutClusters += !params || params->m_reducedClusterNumber == 0;
            auto it = channel->m_channelMatrixMap.find(
                MatrixBasedChannelModel::GetKey(spec.aAntenna->GetId(), spec.bAntenna->GetId()));
            notRewritten += it == channel->m_channelMatrixMap.end() ||
                            it->second->m_generatedTime != channel->m_rayGridGen;
        }
    });
    Simulator::Stop(MilliSeconds(50));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(gridGen, MilliSeconds(35), "the second site did not refresh the grid");
    NS_TEST_EXPECT_MSG_EQ(withoutClusters, 0, "links of the first site lost their clusters");
    NS_TEST_EXPECT_MSG_EQ(notRewritten, 0, "matrices of the first site were not rewritten");
}

/**
 * @ingroup spectrum-tests
 *
 * A parameter set the device fills keeps one cluster shadowing term per
 * cluster of its table, as the CPU model draws them, because the host
 * procedure A walks that many terms. The fill kept only the clusters that
 * survived the pruning, so a host update of a pruned link wrote past the end
 * of the vector.
 */
class ThreeGppGpuHostUpdateShapeTest : public TestCase
{
  public:
    ThreeGppGpuHostUpdateShapeTest();

  private:
    void DoRun() override;
};

ThreeGppGpuHostUpdateShapeTest::ThreeGppGpuHostUpdateShapeTest()
    : TestCase("A device parameter set has a shadowing term per cluster of its table")
{
}

void
ThreeGppGpuHostUpdateShapeTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeAntenna = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto attach = [](Ptr<MobilityModel> mob) {
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        return mob;
    };
    auto site = attach(CreateObject<ConstantPositionMobilityModel>());
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = makeAntenna(2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 16; ++u)
    {
        const double a = 2.0 * M_PI * u / 16;
        const double r = 40.0 + 30.0 * u;
        auto term = attach(CreateObject<ConstantPositionMobilityModel>());
        term->SetPosition(Vector(r * std::cos(a), r * std::sin(a), 1.5));
        specs.push_back({site, term, siteAnt, makeAntenna(1, 2)});
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);

    uint32_t populated = 0;
    uint32_t pruned = 0;
    uint32_t shortSets = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(specs); });
    Simulator::Schedule(MilliSeconds(10) + MicroSeconds(1), [&]() {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = Create<SpectrumValue>(spectrumModel);
            (*params->psd) = 1.0;
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
        channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channel->GetParams(spec.a, spec.b));
            if (!params || params->m_reducedClusterNumber == 0)
            {
                continue;
            }
            auto table = channel->GetThreeGppTable(
                spec.a,
                spec.b,
                channel->m_channelConditionModel->GetChannelCondition(spec.a, spec.b));
            ++populated;
            pruned += params->m_reducedClusterNumber < table->m_numOfCluster;
            shortSets += params->m_clusterShadowing.size() < table->m_numOfCluster;
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(populated, specs.size(), "the device did not fill every link");
    NS_TEST_ASSERT_MSG_GT(pruned, 0, "no link lost a cluster to the pruning");
    NS_TEST_EXPECT_MSG_EQ(shortSets, 0, "parameter sets with fewer shadowing terms than clusters");
}

/**
 * @ingroup spectrum-tests
 *
 * The sub-clusters of the two strongest clusters of a parameter set the
 * device fills are delayed by 1.28 and 2.56 times the cluster delay spread of
 * the link's table (TR 38.901 Table 7.5-5), as the CPU model and the device's
 * CIR kernel place them. The device spectrum kernels take these delays from
 * the parameter set; the fill used a zero delay spread, which put every
 * sub-cluster on its cluster's delay.
 */
class ThreeGppGpuSubClusterDelayTest : public TestCase
{
  public:
    ThreeGppGpuSubClusterDelayTest();

  private:
    void DoRun() override;
};

ThreeGppGpuSubClusterDelayTest::ThreeGppGpuSubClusterDelayTest()
    : TestCase("Device parameter sets delay the strongest sub-clusters by the cluster delay spread")
{
}

void
ThreeGppGpuSubClusterDelayTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeAntenna = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto attach = [](Ptr<MobilityModel> mob) {
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        return mob;
    };
    auto site = attach(CreateObject<ConstantPositionMobilityModel>());
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = makeAntenna(2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 16; ++u)
    {
        const double a = 2.0 * M_PI * u / 16;
        const double r = 40.0 + 30.0 * u;
        auto term = attach(CreateObject<ConstantPositionMobilityModel>());
        term->SetPosition(Vector(r * std::cos(a), r * std::sin(a), 1.5));
        specs.push_back({site, term, siteAnt, makeAntenna(1, 2)});
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);

    uint32_t populated = 0;
    uint32_t misplaced = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { channel->PrepareLinks(specs); });
    Simulator::Schedule(MilliSeconds(10) + MicroSeconds(1), [&]() {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = Create<SpectrumValue>(spectrumModel);
            (*params->psd) = 1.0;
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
        channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channel->GetParams(spec.a, spec.b));
            if (!params || params->m_reducedClusterNumber == 0)
            {
                continue;
            }
            auto table = channel->GetThreeGppTable(
                spec.a,
                spec.b,
                channel->m_channelConditionModel->GetChannelCondition(spec.a, spec.b));
            ++populated;
            // Sub-clusters follow the clusters: 1.28 and 2.56 cDS after the
            // strongest, then after the second strongest when it differs.
            const auto& d = params->m_delay;
            const uint8_t n = params->m_reducedClusterNumber;
            std::vector<double> expected;
            const uint8_t c1 = params->m_cluster1st;
            const uint8_t c2 = params->m_cluster2nd;
            const auto split = [&](uint8_t c) {
                expected.push_back(d[c] + 1.28 * table->m_cDS);
                expected.push_back(d[c] + 2.56 * table->m_cDS);
            };
            if (c1 == c2)
            {
                split(c1);
            }
            else
            {
                split(std::min(c1, c2));
                split(std::max(c1, c2));
            }
            bool ok = d.size() == n + expected.size();
            for (size_t k = 0; ok && k < expected.size(); ++k)
            {
                ok = std::abs(d[n + k] - expected[k]) < 1e-12;
            }
            misplaced += !ok;
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(populated, specs.size(), "the device did not fill every link");
    NS_TEST_EXPECT_MSG_EQ(misplaced, 0, "parameter sets with misplaced sub-cluster delays");
}

/**
 * @ingroup spectrum-tests
 *
 * The periodic refresh of the device falls on multiples of the update period.
 * An evaluation of a link at the same instant that was scheduled before the
 * refresh was armed runs first, and checks the batch without refreshing it,
 * since the periodic refresh owns the updates; the refresh must still update
 * the channel at that instant rather than take the check for a refresh already
 * done. A terminal walks through 41 ms evaluated every millisecond, and its
 * cluster delays must change across every update.
 */
class ThreeGppGpuRefreshAtEvaluationTest : public TestCase
{
  public:
    ThreeGppGpuRefreshAtEvaluationTest()
        : TestCase("A refresh due at the instant of an earlier evaluation still runs")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppGpuRefreshAtEvaluationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(10)));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObject<NeverLosChannelConditionModel>()));

    auto makeAntenna = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    CreateObject<Node>()->AggregateObject(siteMob);
    // SetPosition resets the velocity, so it goes first.
    auto termMob = CreateObject<ConstantVelocityMobilityModel>();
    termMob->SetPosition(Vector(60.0, 0.0, 1.5));
    termMob->SetVelocity(Vector(0.0, 8.33, 0.0));
    CreateObject<Node>()->AggregateObject(termMob);
    auto siteAnt = makeAntenna(2, 2);
    auto termAnt = makeAntenna(1, 2);
    channel->PrepareLinks({{siteMob, termMob, siteAnt, termAnt}});

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluate = [&]() {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = Create<SpectrumValue>(spectrumModel);
        (*params->psd) = 1.0;
        spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                 siteMob,
                                                 termMob,
                                                 siteAnt,
                                                 termAnt,
                                                 siteAnt->GetBeamformingVector(),
                                                 termAnt->GetBeamformingVector());
    };
    // Every evaluation is scheduled before the run starts, so the one at each
    // multiple of the update period precedes the refresh due there.
    std::vector<std::vector<double>> delays(42);
    for (uint32_t ms = 0; ms <= 41; ++ms)
    {
        Simulator::Schedule(MilliSeconds(ms), [&, ms]() {
            evaluate();
            auto par = channel->GetParams(siteMob, termMob);
            delays[ms] = par ? par->m_delay : std::vector<double>{};
        });
    }
    Simulator::Stop(MilliSeconds(45));
    Simulator::Run();
    Simulator::Destroy();

    for (uint32_t ms : {10u, 20u, 30u, 40u})
    {
        NS_TEST_ASSERT_MSG_EQ(delays[ms - 1].empty(),
                              false,
                              "no parameters before " << ms << " ms");
        NS_TEST_EXPECT_MSG_EQ((delays[ms + 1] == delays[ms - 1]),
                              false,
                              "the update due at " << ms << " ms did not run");
    }
}

#endif // NS3_3GPP_GPU

/**
 * @ingroup spectrum-tests
 *
 * A Procedure A update (TR 38.901 Sec. 7.6.3.2) moves the rays of a cluster
 * with the cluster: every ray keeps its offset from its own cluster mean, on the
 * arrival and on the departure side. The update shifted the rays by the
 * opposite of the cluster displacement and took the departure deltas for the
 * arrival rays and the other way round.
 */
class ThreeGppRayShiftTest : public TestCase
{
  public:
    /**
     * Constructor
     * @param los whether the link is LOS
     */
    explicit ThreeGppRayShiftTest(bool los);

  private:
    void DoRun() override;
    bool m_los; ///< whether the link is LOS
};

ThreeGppRayShiftTest::ThreeGppRayShiftTest(bool los)
    : TestCase(std::string("A channel update keeps every ray on its cluster, ") +
               (los ? "LOS" : "NLOS")),
      m_los(los)
{
}

void
ThreeGppRayShiftTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModel>();
    channel->SetAttribute("Frequency", DoubleValue(4e9));
    channel->SetAttribute("Scenario", StringValue("UMa"));
    channel->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(10)));
    if (m_los)
    {
        channel->SetAttribute("ChannelConditionModel",
                              PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    }
    else
    {
        channel->SetAttribute("ChannelConditionModel",
                              PointerValue(CreateObject<NeverLosChannelConditionModel>()));
    }
    channel->AssignStreams(1);

    auto makeNode = [](const Vector& pos) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        return mob;
    };
    auto site = makeNode(Vector(0.0, 0.0, 25.0));
    // The update moves the clusters with the terminal velocity (7.6-10, 7.6-11).
    auto term = CreateObject<ConstantVelocityMobilityModel>();
    term->SetPosition(Vector(80.0, 40.0, 1.5));
    term->SetVelocity(Vector(24.0, 18.0, 0.0));
    CreateObject<Node>()->AggregateObject(term);
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
    auto termAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(1),
                                                                  "NumColumns",
                                                                  UintegerValue(2));

    // Offset of every ray from its cluster mean, in degrees, per direction. The
    // terminal covers 0.33 m before the update: an update (Procedure A), not a
    // new realization.
    using Offsets = std::array<std::vector<std::vector<double>>, 4>;
    auto offsets = [](Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> p) {
        Offsets out;
        const std::array<const MatrixBasedChannelModel::Double2DVector*, 4> rays{
            &p->m_rayAoaRadian,
            &p->m_rayZoaRadian,
            &p->m_rayAodRadian,
            &p->m_rayZodRadian};
        const std::array<uint8_t, 4> dir{MatrixBasedChannelModel::AOA_INDEX,
                                         MatrixBasedChannelModel::ZOA_INDEX,
                                         MatrixBasedChannelModel::AOD_INDEX,
                                         MatrixBasedChannelModel::ZOD_INDEX};
        for (size_t k = 0; k < 4; ++k)
        {
            for (size_t n = 0; n < p->m_reducedClusterNumber; ++n)
            {
                std::vector<double> row;
                for (double r : (*rays[k])[n])
                {
                    double d = r * 180.0 / M_PI - p->m_angle[dir[k]][n];
                    d = std::remainder(d, 360.0);
                    row.push_back(d);
                }
                out[k].push_back(row);
            }
        }
        return out;
    };
    auto nearPole =
        [](Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> p, size_t n, size_t m) {
            for (double z : {p->m_rayZoaRadian[n][m], p->m_rayZodRadian[n][m]})
            {
                const double deg = z * 180.0 / M_PI;
                if (deg < 2.0 || deg > 178.0)
                {
                    return true;
                }
            }
            return false;
        };

    Offsets before;
    MatrixBasedChannelModel::Double2DVector anglesBefore;
    Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> after;
    Simulator::Schedule(MilliSeconds(1), [&]() {
        channel->GetChannel(site, term, siteAnt, termAnt);
        auto p = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(site, term));
        before = offsets(p);
        anglesBefore = p->m_angle;
    });
    Simulator::Schedule(MilliSeconds(12), [&]() {
        channel->GetChannel(site, term, siteAnt, termAnt);
        after = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(site, term));
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_NE(after, nullptr, "no channel parameters after the update");
    const Offsets now = offsets(after);
    NS_TEST_ASSERT_MSG_EQ(now[0].size(), before[0].size(), "the update changed the clusters");
    uint32_t checked = 0;
    uint32_t moved = 0;
    double worst = 0.0;
    for (size_t k = 0; k < 4; ++k)
    {
        for (size_t n = 0; n < now[k].size(); ++n)
        {
            for (size_t m = 0; m < now[k][n].size(); ++m)
            {
                if (nearPole(after, n, m))
                {
                    continue;
                }
                ++checked;
                const double d = std::abs(std::remainder(now[k][n][m] - before[k][n][m], 360.0));
                worst = std::max(worst, d);
                moved += d > 1e-6;
            }
        }
    }
    NS_TEST_ASSERT_MSG_GT(checked, 0, "no ray to check");
    double clusterMove = 0.0;
    for (size_t k = 0; k < anglesBefore.size(); ++k)
    {
        for (size_t n = 0; n < after->m_reducedClusterNumber; ++n)
        {
            clusterMove =
                std::max(clusterMove, std::abs(after->m_angle[k][n] - anglesBefore[k][n]));
        }
    }
    NS_TEST_ASSERT_MSG_GT(clusterMove, 0.0, "the update did not move the clusters");
    NS_TEST_EXPECT_MSG_EQ(moved,
                          0,
                          "rays left their cluster mean in the update (largest offset change "
                              << worst << " deg)");
}

/**
 * @ingroup spectrum-tests
 *
 * A channel matrix built from either end of a link is the transpose of the
 * one built from the other, also between dual-polarized arrays. The cross-
 * polarized phases of a ray (7.5-28) belong to the direction the parameters
 * were drawn in, so built the other way they trade places. They did not, so
 * an update triggered by the terminal's transmission redrew the cross-
 * polarized part of the channel.
 */
class ThreeGppDualPolarizedReciprocityTest : public TestCase
{
  public:
    /**
     * Constructor
     * @param los whether the link is LOS
     */
    explicit ThreeGppDualPolarizedReciprocityTest(bool los);

  private:
    void DoRun() override;
    bool m_los; ///< whether the link is LOS

    /// Exposes the matrix generation of the model.
    class Replay : public ThreeGppChannelModel
    {
      public:
        /// @copydoc ThreeGppChannelModel::GetNewChannel
        using ThreeGppChannelModel::GetNewChannel;
        /// @copydoc ThreeGppChannelModel::GetThreeGppTable
        using ThreeGppChannelModel::GetThreeGppTable;
    };
};

ThreeGppDualPolarizedReciprocityTest::ThreeGppDualPolarizedReciprocityTest(bool los)
    : TestCase(std::string("A dual-polarized channel built from either end is the transpose, ") +
               (los ? "LOS" : "NLOS")),
      m_los(los)
{
}

void
ThreeGppDualPolarizedReciprocityTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<Replay>();
    channel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channel->SetAttribute("Scenario", StringValue("UMa"));
    Ptr<ChannelConditionModel> conditions;
    if (m_los)
    {
        conditions = CreateObject<AlwaysLosChannelConditionModel>();
    }
    else
    {
        conditions = CreateObject<NeverLosChannelConditionModel>();
    }
    channel->SetAttribute("ChannelConditionModel", PointerValue(conditions));
    channel->AssignStreams(1);

    auto makeArray = [](uint32_t rows, uint32_t cols, uint32_t hPorts) {
        return CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                              UintegerValue(rows),
                                                              "NumColumns",
                                                              UintegerValue(cols),
                                                              "IsDualPolarized",
                                                              BooleanValue(true),
                                                              "NumHorizontalPorts",
                                                              UintegerValue(hPorts));
    };
    auto site = CreateObject<ConstantPositionMobilityModel>();
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    CreateObject<Node>()->AggregateObject(site);
    auto term = CreateObject<ConstantPositionMobilityModel>();
    term->SetPosition(Vector(80.0, 40.0, 1.5));
    CreateObject<Node>()->AggregateObject(term);
    auto siteArray = makeArray(4, 4, 4);
    auto termArray = makeArray(1, 2, 2);

    auto forward = channel->GetChannel(site, term, siteArray, termArray);
    auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channel->GetParams(site, term));
    NS_TEST_ASSERT_MSG_NE(params, nullptr, "no channel parameters");
    auto table = channel->GetThreeGppTable(site, term, conditions->GetChannelCondition(site, term));
    auto reverse = channel->GetNewChannel(params, table, term, site, termArray, siteArray);

    const auto& f = forward->m_channel;
    const auto& r = reverse->m_channel;
    NS_TEST_ASSERT_MSG_EQ(r.GetNumRows(), f.GetNumCols(), "the reverse matrix has another shape");
    NS_TEST_ASSERT_MSG_EQ(r.GetNumCols(), f.GetNumRows(), "the reverse matrix has another shape");
    NS_TEST_ASSERT_MSG_EQ(r.GetNumPages(), f.GetNumPages(), "the reverse matrix has another shape");
    double error = 0.0;
    double power = 0.0;
    for (size_t c = 0; c < f.GetNumPages(); ++c)
    {
        for (size_t i = 0; i < f.GetNumRows(); ++i)
        {
            for (size_t j = 0; j < f.GetNumCols(); ++j)
            {
                error += std::norm(f(i, j, c) - r(j, i, c));
                power += std::norm(f(i, j, c));
            }
        }
    }
    NS_TEST_ASSERT_MSG_GT(power, 0.0, "the channel carries no power");
    NS_TEST_EXPECT_MSG_LT(error / power,
                          1e-20,
                          "the reverse matrix is not the transpose of the forward one");
}

/**
 * @ingroup spectrum-tests
 *
 * In LOS the first cluster points along the LOS direction (TR 38.901 Step 7)
 * and its delay is the LOS distance, so the Procedure A angle updates
 * (7.6-11)-(7.6-14) must move it as the geometric LOS direction moves. The
 * test walks LOS terminals 16.7 m past a site with 10 ms updates and compares
 * the four angles of the first cluster with the geometry of the final
 * positions.
 */
class ThreeGppProcedureALosTrackingTest : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppProcedureALosTrackingTest();

  private:
    void DoRun() override;
};

ThreeGppProcedureALosTrackingTest::ThreeGppProcedureALosTrackingTest()
    : TestCase("Check that Procedure A moves the LOS cluster with the LOS direction")
{
}

void
ThreeGppProcedureALosTrackingTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModel>();
    channel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channel->SetAttribute("Scenario", StringValue("UMa"));
    channel->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(10)));
    channel->SetAttribute("ChannelConditionModel",
                          PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    channel->AssignStreams(1);

    auto site = CreateObject<ConstantPositionMobilityModel>();
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteNode = CreateObject<Node>();
    siteNode->AggregateObject(site);
    auto siteAnt = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));

    // Terminals at 30 km/h in different directions, 60 m to 130 m from the site
    const uint32_t numLinks = 20;
    std::vector<Ptr<MobilityModel>> terms;
    std::vector<Ptr<UniformPlanarArray>> termAnts;
    for (uint32_t u = 0; u < numLinks; ++u)
    {
        const double a = 2.0 * M_PI * u / numLinks;
        const double r = 60.0 + 3.5 * u;
        auto moving = CreateObject<ConstantVelocityMobilityModel>();
        moving->SetPosition(Vector(r * std::cos(a), r * std::sin(a), 1.5));
        moving->SetVelocity(Vector(8.33 * std::cos(2.3 * u), 8.33 * std::sin(2.3 * u), 0.0));
        CreateObject<Node>()->AggregateObject(moving);
        terms.push_back(moving);
        termAnts.push_back(CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                          UintegerValue(1),
                                                                          "NumColumns",
                                                                          UintegerValue(1)));
    }

    for (uint32_t step = 0; step <= 200; ++step)
    {
        Simulator::Schedule(MilliSeconds(10 * step), [&]() {
            for (uint32_t l = 0; l < numLinks; ++l)
            {
                channel->GetChannel(site, terms[l], siteAnt, termAnts[l]);
            }
        });
    }
    Simulator::Stop(MilliSeconds(2001));
    Simulator::Run();

    double worst = 0.0;
    double moved = 0.0;
    for (uint32_t l = 0; l < numLinks; ++l)
    {
        auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(site, terms[l]));
        NS_TEST_ASSERT_MSG_EQ(params->m_nodeIds.first,
                              siteNode->GetId(),
                              "the site is the transmitter of the drawn link");
        NS_TEST_ASSERT_MSG_EQ((params->m_generatedTime > Seconds(0)),
                              true,
                              "the link was updated, not drawn at the end");
        const Vector d = terms[l]->GetPosition() - site->GetPosition();
        const double d2d = std::hypot(d.x, d.y);
        const double aod = RadiansToDegrees(std::atan2(d.y, d.x));
        const double zod = RadiansToDegrees(std::atan2(d2d, d.z));
        const double aoa = RadiansToDegrees(std::atan2(-d.y, -d.x));
        const double zoa = 180.0 - zod;
        auto azDiff = [](double a, double b) {
            const double x = std::fmod(a - b + 540.0, 360.0) - 180.0;
            return std::abs(x);
        };
        worst = std::max({worst,
                          azDiff(params->m_angle[MatrixBasedChannelModel::AOD_INDEX][0], aod),
                          std::abs(params->m_angle[MatrixBasedChannelModel::ZOD_INDEX][0] - zod),
                          azDiff(params->m_angle[MatrixBasedChannelModel::AOA_INDEX][0], aoa),
                          std::abs(params->m_angle[MatrixBasedChannelModel::ZOA_INDEX][0] - zoa)});
        const Vector d0 = d - terms[l]->GetVelocity() * 2.0;
        moved =
            std::max(moved,
                     std::abs(zod - RadiansToDegrees(std::atan2(std::hypot(d0.x, d0.y), d0.z))));
    }
    NS_TEST_ASSERT_MSG_GT(moved, 1.0, "the terminals move far enough for the check to matter");
    NS_TEST_ASSERT_MSG_LT(worst,
                          0.1,
                          "the LOS cluster ends " << worst
                                                  << " deg from the geometric LOS direction");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * A Procedure A update (TR 38.901 Sec. 7.6.3.2) evolves the received spectrum
 * as the motion since the previous update does, without a jump of its own.
 * The Doppler term already rotates every cluster by the phase of that motion,
 * so neither the updated cluster delays nor the updated LOS distance may turn
 * it again: the delays phase the sub-bands by their offset from the carrier,
 * and the LOS ray keeps the distance it was drawn at. The cluster powers of a
 * LOS link are drawn from the delays before their LOS scaling (7.5-4), at the
 * draw and at every update. Turning the LOS ray at the carrier frequency made
 * each update a jump worth the Doppler rotation of the whole period, and the
 * scaled delays moved the LOS cluster powers at the first update.
 */
class ThreeGppUpdateContinuityTest : public TestCase
{
  public:
    /**
     * Constructor
     * @param los whether the links are LOS
     */
    explicit ThreeGppUpdateContinuityTest(bool los);

  private:
    void DoRun() override;
    bool m_los; ///< whether the links are LOS
};

ThreeGppUpdateContinuityTest::ThreeGppUpdateContinuityTest(bool los)
    : TestCase(std::string("A channel update evolves the spectrum without a jump, ") +
               (los ? "LOS" : "NLOS")),
      m_los(los)
{
}

void
ThreeGppUpdateContinuityTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObject<ThreeGppChannelModel>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(10)));
    if (m_los)
    {
        spectrumLoss->SetChannelModelAttribute(
            "ChannelConditionModel",
            PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    }
    else
    {
        spectrumLoss->SetChannelModelAttribute(
            "ChannelConditionModel",
            PointerValue(CreateObject<NeverLosChannelConditionModel>()));
    }
    channel->AssignStreams(1);

    auto makeAntenna = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto site = CreateObject<ConstantPositionMobilityModel>();
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    CreateObject<Node>()->AggregateObject(site);
    auto siteAnt = makeAntenna(4, 4);

    // Terminals walking at 3 km/h in different directions.
    const uint32_t numLinks = 40;
    std::vector<Ptr<MobilityModel>> terms;
    std::vector<Ptr<UniformPlanarArray>> termAnts;
    for (uint32_t u = 0; u < numLinks; ++u)
    {
        const double a = 2.0 * M_PI * u / numLinks;
        const double r = 50.0 + 4.0 * u;
        auto walking = CreateObject<ConstantVelocityMobilityModel>();
        walking->SetPosition(Vector(r * std::cos(a), r * std::sin(a), 1.5));
        walking->SetVelocity(Vector(0.8333 * std::cos(1.7 * u), 0.8333 * std::sin(1.7 * u), 0.0));
        CreateObject<Node>()->AggregateObject(walking);
        terms.push_back(walking);
        termAnts.push_back(makeAntenna(1, 2));
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 51; ++rb)
    {
        BandInfo bi;
        bi.fl = 3.5e9 - 9.18e6 + rb * 360e3;
        bi.fc = bi.fl + 180e3;
        bi.fh = bi.fl + 360e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);

    // Per link and per 1 ms step: the normalized change of the received PSD,
    // and whether the parameters were updated within the step.
    std::vector<std::vector<double>> last(numLinks);
    std::vector<Time> lastGenerated(numLinks);
    std::vector<uint32_t> updates(numLinks, 0);
    double updateStep = 0.0;
    uint32_t numUpdateSteps = 0;
    double plainStep = 0.0;
    uint32_t numPlainSteps = 0;
    for (uint32_t ms = 1; ms <= 60; ++ms)
    {
        Simulator::Schedule(MilliSeconds(ms), [&]() {
            for (uint32_t l = 0; l < numLinks; ++l)
            {
                auto params = Create<SpectrumSignalParameters>();
                params->psd = Create<SpectrumValue>(spectrumModel);
                (*params->psd) = 1.0;
                auto rx =
                    spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                             site,
                                                             terms[l],
                                                             siteAnt,
                                                             termAnts[l],
                                                             siteAnt->GetBeamformingVector(),
                                                             termAnts[l]->GetBeamformingVector());
                std::vector<double> psd(rx->psd->ConstValuesBegin(), rx->psd->ConstValuesEnd());
                const Time generated = channel->GetParams(site, terms[l])->m_generatedTime;
                if (!last[l].empty())
                {
                    double num = 0.0;
                    double den = 0.0;
                    for (size_t rb = 0; rb < psd.size(); ++rb)
                    {
                        num += (psd[rb] - last[l][rb]) * (psd[rb] - last[l][rb]);
                        den += psd[rb] * psd[rb] + last[l][rb] * last[l][rb];
                    }
                    if (generated != lastGenerated[l])
                    {
                        updateStep += num / den;
                        ++numUpdateSteps;
                        ++updates[l];
                    }
                    else
                    {
                        plainStep += num / den;
                        ++numPlainSteps;
                    }
                }
                last[l] = std::move(psd);
                lastGenerated[l] = generated;
            }
        });
    }
    Simulator::Stop(MilliSeconds(70));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_GT(numUpdateSteps, 3 * numLinks, "the channel was not updated");
    NS_TEST_ASSERT_MSG_GT(numPlainSteps, 0u, "no step without an update");
    updateStep /= numUpdateSteps;
    plainStep /= numPlainSteps;
    // An update step spans one 1 ms step of motion, as a plain step does; the
    // cluster drift and the shadowing walk add little at 3 km/h.
    NS_TEST_EXPECT_MSG_LT(updateStep,
                          4.0 * plainStep,
                          "a channel update jumps by "
                              << updateStep / plainStep
                              << " times the change of a step without one");
}

#ifdef NS3_3GPP_GPU

/**
 * @ingroup spectrum-tests
 *
 * Shared fixture of the sparse link table tests: a UMa model whose transmitting
 * terminals ride the device on the sparse link table, a 12-RB band and node
 * builders. A terminal carries a NetDevice that is not a base station's, which
 * is how the refresh tells a transmitting terminal from a device-free site.
 */
struct SparseTableFixture
{
    /**
     * Build the model.
     *
     * @param conditions the channel condition model
     */
    explicit SparseTableFixture(Ptr<ChannelConditionModel> conditions)
    {
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(1);
        channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
        channel->m_gridAll = true;
        spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
        spectrumLoss->SetChannelModel(channel);
        spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
        spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
        spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(100)));
        spectrumLoss->SetChannelModelAttribute("ChannelConditionModel", PointerValue(conditions));
        Bands bands;
        for (uint32_t rb = 0; rb < 12; ++rb)
        {
            BandInfo bi;
            bi.fl = 4e9 + rb * 180e3;
            bi.fc = bi.fl + 90e3;
            bi.fh = bi.fl + 180e3;
            bands.push_back(bi);
        }
        spectrumModel = Create<SpectrumModel>(bands);
    }

    /**
     * @param rows antenna rows
     * @param cols antenna columns
     * @return a uniformly weighted planar array
     */
    static Ptr<PhasedArrayModel> MakeAntenna(uint32_t rows, uint32_t cols)
    {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    }

    /**
     * Put a mobility model on a new node.
     *
     * @param mob the mobility model
     * @param terminal whether the node is a terminal (gets a NetDevice)
     * @return mob
     */
    static Ptr<MobilityModel> Attach(Ptr<MobilityModel> mob, bool terminal)
    {
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        if (terminal)
        {
            node->AddDevice(CreateObject<SimpleNetDevice>());
        }
        return mob;
    }

    /**
     * Evaluate the received PSD of every link once.
     *
     * @param specs the links
     */
    void Evaluate(const std::vector<MatrixBasedChannelModel::LinkSpec>& specs)
    {
        for (const auto& spec : specs)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = Create<SpectrumValue>(spectrumModel);
            (*params->psd) = 1.0;
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     spec.a,
                                                     spec.b,
                                                     spec.aAntenna,
                                                     spec.bAntenna,
                                                     spec.aAntenna->GetBeamformingVector(),
                                                     spec.bAntenna->GetBeamformingVector());
        }
    }

    /**
     * @param spec a link
     * @return the link's channel parameters, or nullptr
     */
    Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> Params(
        const MatrixBasedChannelModel::LinkSpec& spec) const
    {
        return DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(spec.a, spec.b));
    }

    Ptr<ThreeGppChannelModelWgpuMezzanine> channel;         ///< the model
    Ptr<ThreeGppSpectrumPropagationLossModel> spectrumLoss; ///< its spectrum model
    Ptr<SpectrumModel> spectrumModel;                       ///< the band
};

/**
 * @ingroup spectrum-tests
 *
 * With inter-UE spatial consistency, the CPU model draws the large-scale
 * parameters of a site's links from fields keyed by the channel condition
 * model, which gives co-located sectors one key (SiteConsistentLargeScale), so
 * a terminal's links to the sectors of one site carry the same parameters. The
 * device drew one field per sector, which made them independent.
 */
class ThreeGppGpuSharedSiteFieldTest : public TestCase
{
  public:
    ThreeGppGpuSharedSiteFieldTest();

  private:
    void DoRun() override;
};

ThreeGppGpuSharedSiteFieldTest::ThreeGppGpuSharedSiteFieldTest()
    : TestCase("Co-sited sectors draw a terminal's large-scale parameters from one field")
{
}

void
ThreeGppGpuSharedSiteFieldTest::DoRun()
{
    SparseTableFixture f(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true),
        "InterUeSpatialConsistency",
        BooleanValue(true),
        "SiteConsistentLargeScale",
        BooleanValue(true)));
    f.channel->m_gridAll = false;

    // Two sectors of one site: the same position, different bearings.
    std::vector<Ptr<MobilityModel>> sectors;
    std::vector<Ptr<PhasedArrayModel>> sectorAnts;
    for (double bearing : {0.0, 2.0 * M_PI / 3.0})
    {
        auto mob = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
        mob->SetPosition(Vector(0.0, 0.0, 25.0));
        sectors.push_back(mob);
        auto ant = SparseTableFixture::MakeAntenna(2, 2);
        ant->SetAttribute("BearingAngle", DoubleValue(bearing));
        sectorAnts.push_back(ant);
    }
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 6; ++u)
    {
        const double a = 2.0 * M_PI * u / 6;
        auto term = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
        term->SetPosition(
            Vector((50.0 + 25.0 * u) * std::cos(a), (50.0 + 25.0 * u) * std::sin(a), 1.5));
        auto termAnt = SparseTableFixture::MakeAntenna(1, 2);
        for (uint32_t c = 0; c < sectors.size(); ++c)
        {
            specs.push_back({sectors[c], term, sectorAnts[c], termAnt});
        }
    }

    uint32_t compared = 0;
    uint32_t different = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { f.channel->PrepareLinks(specs); });
    Simulator::Schedule(MilliSeconds(10) + MicroSeconds(1), [&]() {
        f.Evaluate(specs);
        f.channel->EnsureBatchFresh();
        for (size_t l = 0; l + 1 < specs.size(); l += 2)
        {
            auto p0 = f.Params(specs[l]);
            auto p1 = f.Params(specs[l + 1]);
            if (!p0 || !p1 || p0->m_reducedClusterNumber == 0 || p1->m_reducedClusterNumber == 0)
            {
                continue;
            }
            ++compared;
            const auto close = [](double a, double b) {
                return std::abs(a - b) <= 1e-4 * std::max(std::abs(a), std::abs(b));
            };
            different += !(close(p0->m_DS, p1->m_DS) && close(p0->m_ASD, p1->m_ASD) &&
                           close(p0->m_ASA, p1->m_ASA) && close(p0->m_ZSD, p1->m_ZSD) &&
                           close(p0->m_ZSA, p1->m_ZSA));
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(compared, 6, "the device did not fill both sectors' links");
    NS_TEST_EXPECT_MSG_EQ(different, 0, "co-sited sectors drew different large-scale parameters");
}

/**
 * @ingroup spectrum-tests
 *
 * The device samples its spatially consistent fields continuously.
 *
 * The fields are drawn on a grid of about 10 m. Reading the nearest grid point
 * gave every terminal within one cell the same large-scale parameters, so a
 * fine map showed blocks of the grid step that the CPU fields do not have.
 * Terminals a metre apart must draw close but distinct parameters.
 */
class ThreeGppGpuContinuousFieldTest : public TestCase
{
  public:
    ThreeGppGpuContinuousFieldTest()
        : TestCase("Terminals within one grid cell draw distinct large-scale parameters")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppGpuContinuousFieldTest::DoRun()
{
    SparseTableFixture f(
        CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>("InterUeSpatialConsistency",
                                                                     BooleanValue(true)));
    f.channel->m_gridAll = false;
    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u <= 40; ++u)
    {
        auto term = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
        term->SetPosition(Vector(60.0 + u, 30.0, 1.5));
        specs.push_back({site, term, siteAnt, SparseTableFixture::MakeAntenna(1, 2)});
    }
    std::vector<double> ds;
    Simulator::Schedule(MilliSeconds(10), [&]() {
        f.channel->PrepareLinks(specs);
        f.Evaluate(specs);
        f.channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            auto p = f.Params(spec);
            ds.push_back(p ? p->m_DS : -1.0);
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(ds.size(), specs.size(), "the device did not fill the links");
    uint32_t repeated = 0;
    for (size_t l = 0; l < ds.size(); ++l)
    {
        NS_TEST_ASSERT_MSG_GT(ds[l], 0.0, "no delay spread for link " << l);
        if (l > 0 && ds[l] == ds[l - 1])
        {
            ++repeated;
        }
    }
    NS_TEST_EXPECT_MSG_EQ(repeated, 0, "terminals a metre apart drew the same delay spread");
}

/**
 * @ingroup spectrum-tests
 *
 * A declared field extent keeps one realization across batches over
 * different areas.
 *
 * The device draws its random fields over the bounds of the links it is given
 * and keeps them while later links stay inside. A radio environment map
 * evaluates its points in batches over successive strips, so without the
 * extent every batch drew its own field and the map was a patchwork of
 * realizations with a seam at every batch edge.
 */
class ThreeGppGpuFieldExtentTest : public TestCase
{
  public:
    ThreeGppGpuFieldExtentTest()
        : TestCase("A declared extent keeps one random field across distant batches")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppGpuFieldExtentTest::DoRun()
{
    SparseTableFixture f(
        CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>("InterUeSpatialConsistency",
                                                                     BooleanValue(true)));
    f.channel->m_gridAll = false;
    f.channel->SetRandomFieldExtent(-100.0, 1100.0, -100.0, 100.0);
    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> near;
    for (uint32_t u = 0; u < 4; ++u)
    {
        auto term = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
        term->SetPosition(Vector(40.0 + 15.0 * u, 20.0, 1.5));
        near.push_back({site, term, siteAnt, SparseTableFixture::MakeAntenna(1, 2)});
    }
    auto far = near;
    auto farTerm = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
    farTerm->SetPosition(Vector(1000.0, 0.0, 1.5));
    far.push_back({site, farTerm, siteAnt, SparseTableFixture::MakeAntenna(1, 2)});

    std::vector<double> before;
    std::vector<double> after;
    auto record = [&](const std::vector<MatrixBasedChannelModel::LinkSpec>& specs,
                      std::vector<double>& ds) {
        f.channel->PrepareLinks(specs);
        f.Evaluate(specs);
        f.channel->EnsureBatchFresh();
        for (size_t l = 0; l < near.size(); ++l)
        {
            auto p = f.Params(specs[l]);
            ds.push_back(p ? p->m_DS : -1.0);
        }
    };
    Simulator::Schedule(MilliSeconds(10), [&]() { record(near, before); });
    Simulator::Schedule(MilliSeconds(20), [&]() { record(far, after); });
    Simulator::Stop(MilliSeconds(30));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(after.size(), near.size(), "the second batch did not run");
    for (size_t l = 0; l < near.size(); ++l)
    {
        NS_TEST_EXPECT_MSG_GT(before[l], 0.0, "no delay spread for link " << l);
        NS_TEST_EXPECT_MSG_EQ_TOL(after[l],
                                  before[l],
                                  1e-6 * before[l],
                                  "a distant batch redrew the field of link " << l);
    }
}

/**
 * @ingroup spectrum-tests
 *
 * With inter-UE spatial consistency the device draws the cluster and ray
 * variables of nearby terminals from the same fields.
 *
 * TR 38.901 Sec. 7.6.3.1 correlates the cluster and ray variables of a site's
 * links over a few tens of metres, as the CPU model does. The device drew them
 * from a random stream per link, so terminals a metre apart got independent
 * clusters and a fine map looked grainy where the CPU map was smooth.
 */
class ThreeGppGpuSmallScaleFieldTest : public TestCase
{
  public:
    ThreeGppGpuSmallScaleFieldTest()
        : TestCase("Terminals a metre apart draw nearly the same clusters")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppGpuSmallScaleFieldTest::DoRun()
{
    SparseTableFixture f(
        CreateObjectWithAttributes<NeverLosChannelConditionModel>("InterUeSpatialConsistency",
                                                                  BooleanValue(true)));
    f.channel->m_gridAll = false;
    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    // Terminals on a ring around the site, each with a partner one metre away:
    // links 2k and 2k + 1 are a near pair, and terminals on opposite sides of
    // the ring are about 300 m apart.
    const size_t numPairs = 8;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (size_t k = 0; k < numPairs; ++k)
    {
        const double a = 2 * M_PI * k / numPairs;
        const Vector base(150.0 * std::cos(a), 150.0 * std::sin(a), 1.5);
        for (const Vector& pos : {base, Vector(base.x + 1.0, base.y, base.z)})
        {
            auto term =
                SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
            term->SetPosition(pos);
            specs.push_back({site, term, siteAnt, SparseTableFixture::MakeAntenna(1, 2)});
        }
    }
    std::vector<std::vector<double>> delays;
    Simulator::Schedule(MilliSeconds(10), [&]() {
        f.channel->PrepareLinks(specs);
        f.Evaluate(specs);
        f.channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            auto p = f.Params(spec);
            delays.push_back(p ? std::vector<double>(p->m_delay.begin(), p->m_delay.end())
                               : std::vector<double>{});
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(delays.size(), specs.size(), "the device did not fill the links");
    // Mean gap between the cluster delays of two links, over their mean delay.
    auto gap = [&](size_t a, size_t b) {
        const size_t n = std::min(delays[a].size(), delays[b].size());
        double diff = 0;
        double scale = 0;
        for (size_t c = 0; c < n; ++c)
        {
            diff += std::abs(delays[a][c] - delays[b][c]);
            scale += 0.5 * (delays[a][c] + delays[b][c]);
        }
        return scale > 0 ? diff / scale : 1.0;
    };
    NS_TEST_ASSERT_MSG_GT(delays[0].size(), 1, "no clusters drawn");
    // One pair is a single draw of the fields: the sorted delays of two close
    // terminals can swap order, so the gaps are averaged over the ring. Over 30
    // runs the near mean stayed within 0.09-0.20 and the far mean within
    // 0.48-1.33; independent draws give about 0.9.
    double nearGap = 0;
    double farGap = 0;
    for (size_t k = 0; k < numPairs; ++k)
    {
        nearGap += gap(2 * k, 2 * k + 1) / numPairs;
        farGap += gap(2 * k, 2 * ((k + numPairs / 2) % numPairs)) / numPairs;
    }
    NS_TEST_EXPECT_MSG_LT(nearGap,
                          0.3,
                          "terminals a metre apart drew unrelated cluster delays (gap "
                              << nearGap << ", far pair " << farGap << ")");
    NS_TEST_EXPECT_MSG_GT(farGap, 0.3, "terminals 300 m apart drew the same cluster delays");
}

/**
 * @ingroup spectrum-tests
 *
 * The device draws a sign for each angle of a cluster, see ThreeGppClusterAngleSignTest.
 */
class ThreeGppGpuClusterAngleSignTest : public TestCase
{
  public:
    /**
     * Constructor
     *
     * @param spatialConsistency whether the signs come from the fields of TR 38.901 Sec. 7.6.3.1
     */
    ThreeGppGpuClusterAngleSignTest(bool spatialConsistency)
        : TestCase(std::string("The device gives the angles of a cluster independent signs, ") +
                   (spatialConsistency ? "drawn from the spatial fields" : "drawn per link")),
          m_spatialConsistency(spatialConsistency)
    {
    }

  private:
    void DoRun() override;

    bool m_spatialConsistency; ///< whether the signs come from the spatial fields
};

void
ThreeGppGpuClusterAngleSignTest::DoRun()
{
    SparseTableFixture f(CreateObjectWithAttributes<NeverLosChannelConditionModel>(
        "InterUeSpatialConsistency",
        BooleanValue(m_spatialConsistency)));
    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = SparseTableFixture::MakeAntenna(1, 1);
    const size_t numTerminals = 120;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    std::vector<double> azimuthDeg;
    for (size_t t = 0; t < numTerminals; ++t)
    {
        const double azimuth = 2.0 * M_PI * t / numTerminals;
        auto term = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
        term->SetPosition(Vector(1000.0 * std::cos(azimuth), 1000.0 * std::sin(azimuth), 1.5));
        specs.push_back({site, term, siteAnt, SparseTableFixture::MakeAntenna(1, 1)});
        azimuthDeg.push_back(RadiansToDegrees(azimuth));
    }
    std::vector<Ptr<const ThreeGppChannelModel::ThreeGppChannelParams>> links;
    Simulator::Schedule(MilliSeconds(10), [&]() {
        f.channel->PrepareLinks(specs);
        f.Evaluate(specs);
        f.channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            if (auto params = f.Params(spec))
            {
                links.push_back(params);
            }
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(links.size(), specs.size(), "the device did not fill the links");
    NS_TEST_EXPECT_MSG_LT(GetMaxClusterAngleSignCorrelation(links, azimuthDeg),
                          0.1,
                          "two angles of a cluster share their sign");
}

/**
 * @ingroup spectrum-tests
 *
 * A refresh that keeps every realization draws nothing on the device, however
 * many slots of the grid no link uses.
 *
 * The device grid has a slot per site and terminal, and only some of them
 * carry a link. The slots no link used were drawn afresh at every refresh;
 * nothing reads them, and with the spatial fields each draw costs thousands of
 * field samples, which made every refresh a third slower.
 */
class ThreeGppGpuUnusedSlotTest : public TestCase
{
  public:
    ThreeGppGpuUnusedSlotTest()
        : TestCase("A refresh does not draw the grid slots no link uses")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppGpuUnusedSlotTest::DoRun()
{
    SparseTableFixture f(
        CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>("InterUeSpatialConsistency",
                                                                     BooleanValue(true)));
    f.channel->m_gridAll = true;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    std::vector<Ptr<MobilityModel>> sites;
    for (uint32_t s = 0; s < 2; ++s)
    {
        auto site =
            SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
        site->SetPosition(Vector(400.0 * s, 0.0, 25.0));
        sites.push_back(site);
    }
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    // Each terminal is linked to one site only, so half of the grid is unused.
    for (uint32_t u = 0; u < 6; ++u)
    {
        auto term = SparseTableFixture::Attach(CreateObject<ConstantVelocityMobilityModel>(), true);
        term->SetPosition(Vector(50.0 + 60.0 * u, 30.0, 1.5));
        DynamicCast<ConstantVelocityMobilityModel>(term)->SetVelocity(Vector(1.0, 0.0, 0.0));
        specs.push_back({sites[u % 2], term, siteAnt, SparseTableFixture::MakeAntenna(1, 2)});
    }
    std::vector<uint32_t> draws;
    Time lastGen = Seconds(-1);
    Simulator::Schedule(MilliSeconds(10), [&]() { f.channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 350; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&]() {
            f.Evaluate(specs);
            f.channel->EnsureBatchFresh();
            if (f.channel->m_rayGridGen != lastGen)
            {
                lastGen = f.channel->m_rayGridGen;
                draws.push_back(f.channel->m_lastClusterDraws);
            }
        });
    }
    Simulator::Stop(MilliSeconds(360));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_GT(draws.size(), 1, "no refresh ran after the first draw");
    for (size_t r = 1; r < draws.size(); ++r)
    {
        NS_TEST_EXPECT_MSG_EQ(draws[r], 0, "refresh " << r << " drew slots afresh");
    }
}

/**
 * @ingroup spectrum-tests
 *
 * A spatially consistent random field is a realization: it is kept while it
 * covers the deployment, so a terminal walking out of the bounds does not
 * redraw the large-scale parameters of every other link. The device drew a new
 * field whenever the bounds moved by half a grid step.
 */
class ThreeGppGpuStableFieldTest : public TestCase
{
  public:
    ThreeGppGpuStableFieldTest();

  private:
    void DoRun() override;
};

ThreeGppGpuStableFieldTest::ThreeGppGpuStableFieldTest()
    : TestCase("A terminal leaving the bounds does not redraw the random fields")
{
}

void
ThreeGppGpuStableFieldTest::DoRun()
{
    SparseTableFixture f(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true),
        "InterUeSpatialConsistency",
        BooleanValue(true)));
    f.channel->m_gridAll = false;

    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    Ptr<MobilityModel> mover;
    for (uint32_t u = 0; u < 5; ++u)
    {
        const double a = 2.0 * M_PI * u / 5;
        auto term = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
        mover = term;
        term->SetPosition(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5));
        specs.push_back({site, term, siteAnt, SparseTableFixture::MakeAntenna(1, 2)});
    }
    // The last terminal walks 12 m out of the deployment between the refreshes.

    std::vector<double> before;
    std::vector<double> after;
    Time lastGen = Seconds(-1);
    Simulator::Schedule(MilliSeconds(10), [&]() { f.channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 250; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&]() {
            f.Evaluate(specs);
            f.channel->EnsureBatchFresh();
            if (f.channel->m_rayGridGen == lastGen)
            {
                return;
            }
            lastGen = f.channel->m_rayGridGen;
            std::vector<double> ds;
            for (size_t l = 0; l + 1 < specs.size(); ++l)
            {
                auto p = f.Params(specs[l]);
                ds.push_back(p ? p->m_DS : -1.0);
            }
            if (before.empty())
            {
                before = ds;
                const Vector pos = mover->GetPosition();
                mover->SetPosition(Vector(pos.x * 1.2, pos.y * 1.2, pos.z));
            }
            else if (after.empty())
            {
                after = ds;
            }
        });
    }
    Simulator::Stop(MilliSeconds(260));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(after.empty(), false, "no refresh ran after the terminal moved");
    for (size_t l = 0; l < before.size(); ++l)
    {
        NS_TEST_EXPECT_MSG_GT(before[l], 0.0, "no delay spread for link " << l);
        NS_TEST_EXPECT_MSG_EQ_TOL(after[l],
                                  before[l],
                                  1e-6 * before[l],
                                  "the delay spread of unmoved link " << l << " was redrawn");
    }
}

/**
 * @ingroup spectrum-tests
 *
 * A terminal that starts transmitting, or joins, adds links to the sparse link
 * table without moving the links already on it, so links whose endpoints did
 * not move keep their realization. On the dense site x terminal grid the new
 * node resized the grid and every link redrew.
 */
class ThreeGppGpuSparseTableTest : public TestCase
{
  public:
    ThreeGppGpuSparseTableTest();

  private:
    void DoRun() override;
};

ThreeGppGpuSparseTableTest::ThreeGppGpuSparseTableTest()
    : TestCase("A terminal joining the sparse link table keeps the links already on it")
{
}

void
ThreeGppGpuSparseTableTest::DoRun()
{
    SparseTableFixture f(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true)));

    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    auto makeTerminal = [](double angle) {
        auto still = CreateObject<StaticFadingTerminalMobility>();
        still->SetPosition(Vector(60.0 * std::cos(angle), 60.0 * std::sin(angle), 1.5));
        still->SetFadingVelocity(Vector(0.8333, 0.0, 0.0));
        return SparseTableFixture::Attach(still, true);
    };
    std::vector<Ptr<MobilityModel>> terms;
    std::vector<Ptr<PhasedArrayModel>> termAnts;
    for (uint32_t u = 0; u < 5; ++u)
    {
        terms.push_back(makeTerminal(2.0 * M_PI * u / 5));
        termAnts.push_back(SparseTableFixture::MakeAntenna(1, 2));
    }
    // The site serves the first four terminals and terminal 0 transmits to
    // terminal 1; the fifth terminal and its links join later.
    std::vector<MatrixBasedChannelModel::LinkSpec> first;
    for (uint32_t u = 0; u < 4; ++u)
    {
        first.push_back({site, terms[u], siteAnt, termAnts[u]});
    }
    first.push_back({terms[0], terms[1], termAnts[0], termAnts[1]});
    auto all = first;
    all.push_back({site, terms[4], siteAnt, termAnts[4]});
    all.push_back({terms[0], terms[4], termAnts[0], termAnts[4]});

    using Snapshot = std::pair<std::vector<double>, std::vector<double>>;
    auto snapshot = [&]() {
        std::vector<Snapshot> out;
        for (const auto& spec : first)
        {
            auto params = f.Params(spec);
            out.emplace_back(params ? params->m_delay : std::vector<double>{},
                             params ? params->m_clusterPower : std::vector<double>{});
        }
        return out;
    };

    std::vector<Snapshot> before;
    std::vector<Snapshot> after;
    Time joinGen;
    bool joinedHasClusters = false;
    Simulator::Schedule(MilliSeconds(10), [&]() { f.channel->PrepareLinks(first); });
    for (uint32_t ms = 10; ms <= 30; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&]() {
            f.Evaluate(first);
            f.channel->EnsureBatchFresh();
            f.Evaluate(first);
            before = snapshot();
        });
    }
    Simulator::Schedule(MilliSeconds(35), [&]() {
        f.channel->PrepareLinks(all);
        f.channel->EnsureBatchFresh();
        joinGen = f.channel->m_rayGridGen;
        after = snapshot();
        auto joined = f.Params(all.back());
        joinedHasClusters = joined && joined->m_reducedClusterNumber > 0;
    });
    Simulator::Stop(MilliSeconds(50));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(joinGen, MilliSeconds(35), "the joining terminal did not refresh");
    NS_TEST_EXPECT_MSG_EQ(joinedHasClusters, true, "the joining terminal's link has no clusters");
    NS_TEST_ASSERT_MSG_EQ(before.size(), first.size(), "the first links were not evaluated");
    for (size_t l = 0; l < first.size(); ++l)
    {
        NS_TEST_ASSERT_MSG_EQ(before[l].first.empty(), false, "no parameters for link " << l);
        NS_TEST_EXPECT_MSG_EQ((before[l] == after[l]),
                              true,
                              "link " << l << " was redrawn when a terminal joined");
    }
}

/**
 * @ingroup spectrum-tests
 *
 * The device drift of a terminal-to-terminal link follows the transmitter's
 * motion, as the host procedure A does. The drift took every transmitter for a
 * static base station, so a link whose receiver stood still did not drift at
 * all.
 */
class ThreeGppGpuMovingTransmitterTest : public TestCase
{
  public:
    ThreeGppGpuMovingTransmitterTest();

  private:
    void DoRun() override;
};

ThreeGppGpuMovingTransmitterTest::ThreeGppGpuMovingTransmitterTest()
    : TestCase("The device drift of a terminal-to-terminal link follows the transmitter")
{
}

void
ThreeGppGpuMovingTransmitterTest::DoRun()
{
    // LOS keeps the angle update free of the per-cluster sign the device draws
    // on its own, so the host update below is the device's exact reference.
    SparseTableFixture f(CreateObject<AlwaysLosChannelConditionModel>());

    // The transmitter is created first, so it is the first endpoint of the
    // parameters, as the device draws them.
    auto walking = CreateObject<ConstantVelocityMobilityModel>();
    walking->SetPosition(Vector(0.0, 0.0, 1.5));
    walking->SetVelocity(Vector(0.8333, 0.0, 0.0));
    auto tx = SparseTableFixture::Attach(walking, true);
    auto rx = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), true);
    rx->SetPosition(Vector(40.0, 30.0, 1.5));
    const std::vector<MatrixBasedChannelModel::LinkSpec> specs{
        {tx, rx, SparseTableFixture::MakeAntenna(1, 2), SparseTableFixture::MakeAntenna(1, 2)}};

    // At every refresh after the first, the host procedure A runs on a copy of
    // the previous realization at the same instant, and the device's drifted
    // delays are compared with it.
    Time lastGen = Seconds(-1);
    Ptr<ThreeGppChannelModel::ThreeGppChannelParams> previous;
    std::vector<double> before;
    std::vector<double> host;
    std::vector<double> device;
    uint32_t clusters = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() { f.channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 250; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&]() {
            f.Evaluate(specs);
            f.channel->EnsureBatchFresh();
            f.Evaluate(specs);
            auto params = f.Params(specs.front());
            if (!params || f.channel->m_rayGridGen == lastGen)
            {
                return;
            }
            lastGen = f.channel->m_rayGridGen;
            if (previous && device.empty())
            {
                before = previous->m_delay;
                clusters = previous->m_reducedClusterNumber;
                f.channel->UpdateChannelParameters(
                    previous,
                    f.channel->m_channelConditionModel->GetChannelCondition(tx, rx),
                    tx,
                    rx);
                host = previous->m_delay;
                device = params->m_delay;
            }
            previous = Create<ThreeGppChannelModel::ThreeGppChannelParams>(*params);
        });
    }
    Simulator::Stop(MilliSeconds(260));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(device.empty(), false, "no drifting refresh ran");
    NS_TEST_ASSERT_MSG_EQ(device.size(), host.size(), "the drift changed the number of clusters");
    // The sub-cluster entries the strongest clusters append after the first
    // m_reducedClusterNumber are rebuilt from the drifted clusters, not drifted.
    NS_TEST_ASSERT_MSG_GT(clusters, 0, "the realization has no clusters");
    double change = 0.0;
    double error = 0.0;
    for (size_t c = 0; c < clusters; ++c)
    {
        change = std::max(change, std::abs(host[c] - before[c]));
        error = std::max(error, std::abs(host[c] - device[c]));
    }
    NS_TEST_ASSERT_MSG_GT(change, 0.0, "the host update did not move the delays");
    NS_TEST_EXPECT_MSG_LT(error,
                          0.1 * change,
                          "the device drift differs from the host update (largest host change "
                              << change * 1e9 << " ns)");
}

/**
 * @ingroup spectrum-tests
 *
 * A device drift of a LOS link evolves it as the host procedure A does: the
 * cluster powers come from the delays without the LOS scaling (7.5-4), as at
 * the draw, and the LOS ray keeps the phase of the distance it was drawn at,
 * the Doppler term carrying the motion since. The device recomputed the powers
 * from the scaled delays and the LOS phase from the current distance.
 */
class ThreeGppGpuLosDriftTest : public TestCase
{
  public:
    ThreeGppGpuLosDriftTest();

  private:
    void DoRun() override;
};

ThreeGppGpuLosDriftTest::ThreeGppGpuLosDriftTest()
    : TestCase("The device drift of a LOS link keeps the powers and the LOS phase of the host")
{
}

void
ThreeGppGpuLosDriftTest::DoRun()
{
    SparseTableFixture f(CreateObject<AlwaysLosChannelConditionModel>());
    auto site = SparseTableFixture::Attach(CreateObject<ConstantPositionMobilityModel>(), false);
    site->SetPosition(Vector(0.0, 0.0, 25.0));
    auto walking = CreateObject<ConstantVelocityMobilityModel>();
    walking->SetPosition(Vector(60.0, 40.0, 1.5));
    walking->SetVelocity(Vector(0.8333, 0.0, 0.0));
    auto term = SparseTableFixture::Attach(walking, true);
    auto siteAnt = SparseTableFixture::MakeAntenna(2, 2);
    auto termAnt = SparseTableFixture::MakeAntenna(1, 2);
    const std::vector<MatrixBasedChannelModel::LinkSpec> specs{{site, term, siteAnt, termAnt}};

    Time lastGen = Seconds(-1);
    Ptr<ThreeGppChannelModel::ThreeGppChannelParams> previous;
    std::vector<double> hostPower;
    std::vector<double> devicePower;
    double coherence = -1.0;
    Simulator::Schedule(MilliSeconds(10), [&]() { f.channel->PrepareLinks(specs); });
    for (uint32_t ms = 10; ms <= 250; ms += 10)
    {
        Simulator::Schedule(MilliSeconds(ms) + MicroSeconds(1), [&]() {
            f.Evaluate(specs);
            f.channel->EnsureBatchFresh();
            f.Evaluate(specs);
            auto params = f.Params(specs.front());
            if (!params || f.channel->m_rayGridGen == lastGen)
            {
                return;
            }
            lastGen = f.channel->m_rayGridGen;
            if (previous && devicePower.empty())
            {
                f.channel->UpdateChannelParameters(
                    previous,
                    f.channel->m_channelConditionModel->GetChannelCondition(site, term),
                    site,
                    term);
                hostPower = previous->m_clusterPower;
                devicePower = params->m_clusterPower;

                f.channel->MaterializeHostMatrices(
                    {MatrixBasedChannelModel::GetKey(siteAnt->GetId(), termAnt->GetId())});
                auto device = f.channel->GetChannel(site, term, siteAnt, termAnt);
                auto replay = CreateObject<CpuChannelReplay>();
                replay->SetAttribute("Frequency", DoubleValue(4e9));
                replay->SetAttribute("Scenario", StringValue("UMa"));
                auto table = replay->GetThreeGppTable(
                    site,
                    term,
                    f.channel->m_channelConditionModel->GetChannelCondition(site, term));
                auto copy = Create<ThreeGppChannelModel::ThreeGppChannelParams>(*params);
                copy->m_numRaysPerCluster = uint8_t(params->m_rayAodRadian[0].size());
                auto rebuilt = replay->GetNewChannel(copy, table, site, term, siteAnt, termAnt);
                const auto& dv = device->m_channel.GetValues();
                const auto& rv = rebuilt->m_channel.GetValues();
                double pa = 0.0;
                double pb = 0.0;
                std::complex<double> dot{0.0, 0.0};
                for (size_t e = 0; e < dv.size() && e < rv.size(); ++e)
                {
                    pa += std::norm(dv[e]);
                    pb += std::norm(rv[e]);
                    dot += dv[e] * std::conj(rv[e]);
                }
                coherence = (pa > 0.0 && pb > 0.0 && dv.size() == rv.size())
                                ? std::abs(dot) / std::sqrt(pa * pb)
                                : 0.0;
            }
            previous = Create<ThreeGppChannelModel::ThreeGppChannelParams>(*params);
        });
    }
    Simulator::Stop(MilliSeconds(260));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(devicePower.empty(), false, "no drifting refresh ran");
    NS_TEST_ASSERT_MSG_EQ(devicePower.size(),
                          hostPower.size(),
                          "the drift changed the number of clusters");
    // The per-cluster shadowing walks on separate random streams, by about
    // 0.2 dB per cluster over the step.
    double worstDb = 0.0;
    double meanDb = 0.0;
    uint32_t compared = 0;
    for (size_t c = 0; c < hostPower.size(); ++c)
    {
        if (hostPower[c] > 1e-4)
        {
            const double db = std::abs(10.0 * std::log10(devicePower[c] / hostPower[c]));
            worstDb = std::max(worstDb, db);
            meanDb += db;
            ++compared;
        }
    }
    NS_TEST_ASSERT_MSG_GT(compared, 0u, "no cluster to compare");
    meanDb /= compared;
    NS_TEST_EXPECT_MSG_LT(meanDb,
                          0.5,
                          "the device drifted the cluster powers "
                              << meanDb << " dB away from the host update");
    NS_TEST_EXPECT_MSG_LT(worstDb,
                          2.0,
                          "the device drifted a cluster power " << worstDb
                                                                << " dB away from the host update");
    NS_TEST_EXPECT_MSG_GT(coherence,
                          0.999,
                          "the drifted device matrix and the rebuild of its parameters differ");
}

/**
 * @ingroup spectrum-tests
 *
 * Without the channel hook every delivery contracts the host matrix, so a
 * refresh reads all matrices back at once; with the hook they stay on the
 * device. The hook-less drop-in path used to read each matrix back on demand,
 * delivery by delivery, which made it slower than the CPU.
 */
class ThreeGppGpuHostMatrixWithoutHookTest : public TestCase
{
  public:
    ThreeGppGpuHostMatrixWithoutHookTest();

  private:
    void DoRun() override;

    /**
     * Refresh a few links and count the matrices already on the host.
     * @param hook value of MEZ_CHANNEL_HOOK while the model is built
     * @param links set to the number of links refreshed
     * @return the number of matrices materialised on the host
     */
    uint32_t HostMatrices(const char* hook, uint32_t& links);
};

ThreeGppGpuHostMatrixWithoutHookTest::ThreeGppGpuHostMatrixWithoutHookTest()
    : TestCase("Without the channel hook a refresh reads every matrix back to the host")
{
}

uint32_t
ThreeGppGpuHostMatrixWithoutHookTest::HostMatrices(const char* hook, uint32_t& links)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    // The device route of path D: ray long terms on, the hook as given.
    std::vector<std::pair<const char*, std::optional<std::string>>> saved;
    for (const char* knob : {"MEZ_CHANNEL_HOOK", "MEZ_LT_RAY"})
    {
        const char* prev = std::getenv(knob);
        saved.emplace_back(knob, prev ? std::optional<std::string>(prev) : std::nullopt);
    }
    setenv("MEZ_CHANNEL_HOOK", hook, 1);
    setenv("MEZ_LT_RAY", "1", 1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    for (const auto& [knob, prev] : saved)
    {
        if (prev)
        {
            setenv(knob, prev->c_str(), 1);
        }
        else
        {
            unsetenv(knob);
        }
    }
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    auto [siteMob, siteAnt] = makeEnd(Vector(0.0, 0.0, 25.0), 2, 2);
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t u = 0; u < 4; ++u)
    {
        const double a = 2.0 * M_PI * u / 4;
        auto [ueMob, ueAnt] = makeEnd(Vector(60.0 * std::cos(a), 60.0 * std::sin(a), 1.5), 1, 2);
        specs.push_back({siteMob, ueMob, siteAnt, ueAnt});
    }

    uint32_t onHost = 0;
    Simulator::Schedule(MilliSeconds(10), [&]() {
        channel->PrepareLinks(specs);
        channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            onHost += channel->HostMatrixMaterialised(
                channel->GetChannel(spec.a, spec.b, spec.aAntenna, spec.bAntenna));
        }
    });
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();
    Simulator::Destroy();
    links = specs.size();
    return onHost;
}

void
ThreeGppGpuHostMatrixWithoutHookTest::DoRun()
{
    uint32_t links = 0;
    NS_TEST_EXPECT_MSG_EQ(HostMatrices("0", links),
                          links,
                          "a refresh without the hook left matrices on the device");
    NS_TEST_EXPECT_MSG_EQ(HostMatrices("1", links),
                          0,
                          "a refresh with the hook read matrices back to the host");
}

/**
 * @ingroup spectrum-tests
 *
 * Check that an error on the WebGPU device reaches the device error handler,
 * whose default aborts, instead of letting the simulation continue with
 * dropped dispatches and stale readbacks.
 */
class ThreeGppGpuDeviceErrorTest : public TestCase
{
  public:
    ThreeGppGpuDeviceErrorTest();

  private:
    void DoRun() override;
};

ThreeGppGpuDeviceErrorTest::ThreeGppGpuDeviceErrorTest()
    : TestCase("A WebGPU device error reaches the device error handler")
{
}

namespace
{
uint32_t g_deviceErrors{0}; ///< device errors seen by RecordDeviceError

/**
 * Device error handler counting the errors instead of aborting.
 *
 * @param message description of the error
 */
void
RecordDeviceError([[maybe_unused]] const char* message)
{
    ++g_deviceErrors;
}
} // namespace

void
ThreeGppGpuDeviceErrorTest::DoRun()
{
    g_deviceErrors = 0;
    auto previous = SetSlsDeviceErrorHandler(&RecordDeviceError);
    RaiseSlsDeviceValidationErrorForTesting();
    SetSlsDeviceErrorHandler(previous);
    NS_TEST_EXPECT_MSG_EQ(g_deviceErrors, 1, "The validation error did not reach the handler");
}

#endif // NS3_3GPP_GPU

/**
 * @ingroup spectrum-tests
 *
 * A beamforming vector that changes while the signal is in flight. With terrestrial delays
 * (below a microsecond) this never happens, because beam selections and transmissions are both
 * scheduled on slot boundaries; with the hundreds of milliseconds of an NTN link it is the
 * normal case. The test drives one transmission through MultiModelSpectrumChannel over a
 * 600 km link, re-steers the receiver halfway through the flight, and compares the delivered
 * PSD with the two references computed directly from the propagation loss model: the beam
 * held at transmission and the beam held at arrival. It pins which of the two the channel uses,
 * on the CPU channel model and, when the GPU back-end is compiled in, on the
 * device-resident one, so that the two can never diverge unnoticed.
 */
class ThreeGppBeamChangeInFlightTest : public TestCase
{
  public:
    ThreeGppBeamChangeInFlightTest();

  private:
    void DoRun() override;

    /**
     * Run the transmission with a beam change in flight on one channel model.
     * @param channelModel the channel model to install (CPU or GPU back-end)
     * @param label name used in the failure messages
     */
    void CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel, const std::string& label);

    /// Receiver that records the last delivered signal and its arrival time.
    class RecordingPhy : public SpectrumPhy
    {
      public:
        static TypeId GetTypeId();

        void SetDevice(Ptr<NetDevice> d) override
        {
            m_device = d;
        }

        Ptr<NetDevice> GetDevice() const override
        {
            return m_device;
        }

        void SetMobility(Ptr<MobilityModel> m) override
        {
            m_mobility = m;
        }

        Ptr<MobilityModel> GetMobility() const override
        {
            return m_mobility;
        }

        void SetChannel(Ptr<SpectrumChannel> c) override
        {
            m_channel = c;
        }

        Ptr<const SpectrumModel> GetRxSpectrumModel() const override
        {
            return m_model;
        }

        Ptr<Object> GetAntenna() const override
        {
            return m_antenna;
        }

        void StartRx(Ptr<SpectrumSignalParameters> params) override
        {
            m_rxPsd = params->psd->Copy();
            m_rxTime = Simulator::Now();
        }

        Ptr<NetDevice> m_device;          ///< the device
        Ptr<MobilityModel> m_mobility;    ///< the mobility
        Ptr<SpectrumChannel> m_channel;   ///< the channel
        Ptr<const SpectrumModel> m_model; ///< the spectrum model
        Ptr<PhasedArrayModel> m_antenna;  ///< the antenna
        Ptr<SpectrumValue> m_rxPsd;       ///< the last delivered PSD
        Time m_rxTime{Seconds(0)};        ///< when it was delivered
    };
};

TypeId
ThreeGppBeamChangeInFlightTest::RecordingPhy::GetTypeId()
{
    static TypeId tid = TypeId("ns3::ThreeGppBeamChangeInFlightTestRecordingPhy")
                            .SetParent<SpectrumPhy>()
                            .SetGroupName("Spectrum");
    return tid;
}

ThreeGppBeamChangeInFlightTest::ThreeGppBeamChangeInFlightTest()
    : TestCase("A beamforming vector that changes while the signal is in flight")
{
}

void
ThreeGppBeamChangeInFlightTest::CheckOneModel(Ptr<MatrixBasedChannelModel> channelModel,
                                              const std::string& label)
{
    // 3 km apart: a 10 us one-way delay, inside the validity of the UMa tables and already two
    // orders of magnitude above a terrestrial cell's. The NTN case, hundreds of milliseconds,
    // is the same situation with a much wider window.
    const double distance = 3e3;
    const double frequency = 2e9;
    const Time flight = Seconds(distance / 299792458.0);

    // The channel model keys its cache on node ids, so the mobility models must belong to nodes.
    NodeContainer nodes;
    nodes.Create(2);
    auto txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 10.0));
    nodes.Get(0)->AggregateObject(txMob);
    auto rxMob = CreateObject<ConstantPositionMobilityModel>();
    rxMob->SetPosition(Vector(distance, 0.0, 10.0));
    nodes.Get(1)->AggregateObject(rxMob);

    auto txAnt = CreateObject<UniformPlanarArray>();
    txAnt->SetAttribute("NumRows", UintegerValue(2));
    txAnt->SetAttribute("NumColumns", UintegerValue(2));
    auto rxAnt = CreateObject<UniformPlanarArray>();
    rxAnt->SetAttribute("NumRows", UintegerValue(2));
    rxAnt->SetAttribute("NumColumns", UintegerValue(2));

    auto condModel = CreateObject<AlwaysLosChannelConditionModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(frequency));
    channelModel->SetAttribute("Scenario", StringValue("UMa"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(condModel));
    // Never regenerate: the references and the delivered signal must see one realization.
    channelModel->SetAttribute("UpdatePeriod", TimeValue(Seconds(0)));

    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(channelModel);

    // A fixed transmit beam; the receive side is what changes in flight.
    PhasedArrayModel::ComplexVector txBeam(txAnt->GetNumElems());
    for (size_t i = 0; i < txBeam.GetSize(); ++i)
    {
        txBeam[i] =
            std::complex<double>(1.0 / std::sqrt(static_cast<double>(txBeam.GetSize())), 0.0);
    }
    txAnt->SetBeamformingVector(txBeam);

    // Two distinct receive beams: the one held at transmission and the one held at arrival.
    PhasedArrayModel::ComplexVector beamAtTx(rxAnt->GetNumElems());
    PhasedArrayModel::ComplexVector beamAtRx(rxAnt->GetNumElems());
    for (size_t i = 0; i < beamAtTx.GetSize(); ++i)
    {
        const double n = 1.0 / std::sqrt(static_cast<double>(beamAtTx.GetSize()));
        beamAtTx[i] = std::complex<double>(n, 0.0);
        beamAtRx[i] = std::complex<double>(0.0, (i % 2 == 0) ? n : -n);
    }

    // A plain 10-band model around the carrier; the factory's fixed channel raster is not needed.
    Bands bands;
    for (int i = 0; i < 10; ++i)
    {
        BandInfo bi;
        bi.fl = frequency + i * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto txPsd = Create<SpectrumValue>(spectrumModel);
    (*txPsd) = 1e-9;

    auto makeParams = [&]() {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = txPsd->Copy();
        p->duration = MicroSeconds(100);
        return p;
    };

    // References: the same evaluation with each of the two receive beams.
    rxAnt->SetBeamformingVector(beamAtTx);
    auto refTxBeam = splm->CalcRxPowerSpectralDensity(makeParams(),
                                                      txMob,
                                                      rxMob,
                                                      txAnt,
                                                      rxAnt,
                                                      txAnt->GetBeamformingVector(),
                                                      beamAtTx);
    rxAnt->SetBeamformingVector(beamAtRx);
    auto refRxBeam = splm->CalcRxPowerSpectralDensity(makeParams(),
                                                      txMob,
                                                      rxMob,
                                                      txAnt,
                                                      rxAnt,
                                                      txAnt->GetBeamformingVector(),
                                                      beamAtRx);
    const double sumTxBeam = Sum(*refTxBeam->psd);
    const double sumRxBeam = Sum(*refRxBeam->psd);
    NS_TEST_ASSERT_MSG_GT(std::abs(sumTxBeam - sumRxBeam) / sumTxBeam,
                          1e-3,
                          label + ": the two beams must give different received power, otherwise "
                                  "the test cannot tell them apart");

    // Now the same transmission through the channel, with the receiver re-steered in flight.
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    // No propagation loss model: the delivered PSD is then exactly what the phased-array
    // spectrum loss model produces, so it can be compared with the references below.
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    auto txPhy = CreateObject<RecordingPhy>();
    txPhy->m_mobility = txMob;
    txPhy->m_antenna = txAnt;
    txPhy->m_model = txPsd->GetSpectrumModel();
    auto rxPhy = CreateObject<RecordingPhy>();
    rxPhy->m_mobility = rxMob;
    rxPhy->m_antenna = rxAnt;
    rxPhy->m_model = txPsd->GetSpectrumModel();
    channel->AddRx(rxPhy);

    rxAnt->SetBeamformingVector(beamAtTx);
    auto params = makeParams();
    params->txPhy = txPhy;
    // txAntenna is the AntennaModel view; the phased array is reached through the PHY.

    Simulator::Schedule(Seconds(1.0), [channel, params]() { channel->StartTx(params); });
    // Re-steer the receiver in the middle of the flight.
    Simulator::Schedule(Seconds(1.0) + flight / 2,
                        [rxAnt, beamAtRx]() { rxAnt->SetBeamformingVector(beamAtRx); });
    Simulator::Stop(Seconds(2.0));
    Simulator::Run();

    NS_TEST_ASSERT_MSG_NE(rxPhy->m_rxPsd, nullptr, label + ": nothing was delivered");
    NS_TEST_ASSERT_MSG_EQ_TOL(rxPhy->m_rxTime.GetSeconds(),
                              (Seconds(1.0) + flight).GetSeconds(),
                              1e-7,
                              label + ": wrong arrival time");
    const double delivered = Sum(*rxPhy->m_rxPsd);
    // ns-3 evaluates the receive beam when the signal arrives; the wave of the GPU-resident
    // pipeline evaluates it at transmission. Whichever is in force, both back-ends must agree,
    // which is what this comparison pins (ns-3 MR 3000 moves the transmit side to the transmit
    // instant, leaving the receive side at arrival).
    const double relTx = std::abs(delivered - sumTxBeam) / sumTxBeam;
    const double relRx = std::abs(delivered - sumRxBeam) / sumRxBeam;
    NS_TEST_ASSERT_MSG_EQ(relTx < 1e-6 || relRx < 1e-6,
                          true,
                          label +
                              ": the delivered power matches neither the transmit-time nor "
                              "the arrival-time beam (relTx=" +
                              std::to_string(relTx) + ", relRx=" + std::to_string(relRx) + ")");
    std::cout << "  " << label << ": delivered power matches the "
              << (relTx < 1e-6 ? "transmit-time" : "arrival-time") << " beam" << std::endl;
    Simulator::Destroy();
}

void
ThreeGppBeamChangeInFlightTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    // The property under test belongs to the channel, not to the channel
    // model: whichever model generates it, an evaluation that resolves both
    // beams when the transmission is enqueued cannot see a receiver that is
    // re-steered while the signal is still in flight.
    CheckOneModel(CreateObject<ThreeGppChannelModel>(), "CPU channel model");
}

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * Element-exactness of the device channel in one scenario: every element matrix
 * the device builds must be the matrix the CPU builds from the parameters the
 * device published for that link. The relative Frobenius error
 * ||H_dev - H_cpu||_F / ||H_cpu||_F over a site and a ring of terminals (LOS,
 * NLOS and, where the scenario has them, O2I links, dual-polarized arrays at
 * both ends) is bounded by the single-precision arithmetic of the device. The
 * comparison needs no matching random draw: the CPU is handed the device's own
 * realization.
 */
class ThreeGppGpuElementExactnessTest : public TestCase
{
  public:
    /**
     * Constructor
     *
     * @param scenario the TR 38.901 scenario, as the Scenario attribute names it
     */
    ThreeGppGpuElementExactnessTest(const std::string& scenario);

  private:
    void DoRun() override;

    std::string m_scenario; ///< the scenario under test
};

ThreeGppGpuElementExactnessTest::ThreeGppGpuElementExactnessTest(const std::string& scenario)
    : TestCase("The device channel of " + scenario +
               " is the CPU channel of the device's parameters"),
      m_scenario(scenario)
{
}

void
ThreeGppGpuElementExactnessTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    Ptr<ChannelConditionModel> condModel;
    double hBs = 25.0;
    double dMin = 35.0;
    double dMax = 400.0;
    if (m_scenario == "RMa")
    {
        condModel = CreateObject<ThreeGppRmaChannelConditionModel>();
        hBs = 35.0;
        dMax = 1500.0;
    }
    else if (m_scenario == "UMi-StreetCanyon")
    {
        condModel = CreateObject<ThreeGppUmiStreetCanyonChannelConditionModel>();
        hBs = 10.0;
        dMin = 15.0;
        dMax = 300.0;
    }
    else if (m_scenario == "InH-OfficeOpen")
    {
        condModel = CreateObject<ThreeGppIndoorOpenOfficeChannelConditionModel>();
        hBs = 3.0;
        dMin = 3.0;
        dMax = 60.0;
    }
    else
    {
        condModel = CreateObject<ThreeGppUmaChannelConditionModel>();
    }

    auto channelModel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channelModel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue(m_scenario));
    spectrumLoss->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condModel));

    auto makeArray = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols),
                                                                  "IsDualPolarized",
                                                                  BooleanValue(true));
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = std::complex<double>(1.0 / std::sqrt(double(n)), 0.0);
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto siteAnt = makeArray(4, 4);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, hBs));
    auto siteNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);

    const size_t kTerms = 40;
    std::vector<Ptr<ConstantPositionMobilityModel>> termMob;
    std::vector<Ptr<UniformPlanarArray>> termAnt;
    std::vector<MatrixBasedChannelModel::LinkSpec> links;
    for (size_t j = 0; j < kTerms; ++j)
    {
        // Spread over azimuth and distance, so that the ring holds LOS and NLOS
        // links at every range the scenario's tables cover.
        const double az = 2.39996 * double(j);
        const double d = dMin + (dMax - dMin) * std::fmod(0.618034 * double(j + 1), 1.0);
        // Indoors, one terminal in four is at the height of the site: a zero height
        // difference is an edge case of the zenith angle.
        const double z = m_scenario == "InH-OfficeOpen" && j % 4 == 0 ? hBs : 1.5;
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(Vector(d * std::cos(az), d * std::sin(az), z));
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        termMob.push_back(mob);
        termAnt.push_back(makeArray(1, 2));
        links.push_back({siteMob, mob, siteAnt, termAnt.back()});
    }
    // The device generates only the links it was handed before their first
    // evaluation; any other link would be drawn by the CPU base class.
    channelModel->PrepareLinks(links);

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    std::vector<uint64_t> keys;
    for (size_t j = 0; j < kTerms; ++j)
    {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = txPsd->Copy();
        spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                 siteMob,
                                                 termMob[j],
                                                 siteAnt,
                                                 termAnt[j],
                                                 siteAnt->GetBeamformingVector(),
                                                 termAnt[j]->GetBeamformingVector());
        keys.push_back(MatrixBasedChannelModel::GetKey(siteAnt->GetId(), termAnt[j]->GetId()));
    }
    // A resident channel keeps its element values on the device.
    channelModel->MaterializeHostMatrices(keys);

    std::vector<double> errs;
    size_t nLos = 0;
    double worstLos = 0.0;
    double worstNlos = 0.0;
    for (size_t j = 0; j < kTerms; ++j)
    {
        auto par = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channelModel->GetParams(siteMob, termMob[j]));
        NS_TEST_ASSERT_MSG_NE(par, nullptr, m_scenario << ", terminal " << j << ": no parameters");
        NS_TEST_ASSERT_MSG_EQ(par->m_rayAodRadian.empty(),
                              false,
                              m_scenario << ", terminal " << j << ": no rays published");
        auto device = channelModel->GetChannel(siteMob, termMob[j], siteAnt, termAnt[j]);
        NS_TEST_ASSERT_MSG_NE(device, nullptr, m_scenario << ", terminal " << j << ": no matrix");

        auto replay = CreateObject<CpuChannelReplay>();
        replay->SetAttribute("Frequency", DoubleValue(3.5e9));
        replay->SetAttribute("Scenario", StringValue(m_scenario));
        auto cond = condModel->GetChannelCondition(siteMob, termMob[j]);
        nLos += cond->IsLos() ? 1 : 0;
        auto table = replay->GetThreeGppTable(siteMob, termMob[j], cond);
        // The device publishes the rays but not their count.
        auto copy = Create<ThreeGppChannelModel::ThreeGppChannelParams>(*par);
        copy->m_numRaysPerCluster = uint8_t(par->m_rayAodRadian[0].size());
        auto rebuilt = replay->GetNewChannel(copy, table, siteMob, termMob[j], siteAnt, termAnt[j]);

        const auto& dv = device->m_channel.GetValues();
        const auto& rv = rebuilt->m_channel.GetValues();
        NS_TEST_ASSERT_MSG_EQ(dv.size(),
                              rv.size(),
                              m_scenario << ", terminal " << j
                                         << ": the rebuild has another shape");
        double num = 0.0;
        double den = 0.0;
        for (size_t e = 0; e < dv.size(); ++e)
        {
            num += std::norm(dv[e] - rv[e]);
            den += std::norm(rv[e]);
        }
        NS_TEST_ASSERT_MSG_GT(den, 0.0, m_scenario << ", terminal " << j << ": empty rebuild");
        const double err = std::sqrt(num / den);
        errs.push_back(err);
        (cond->IsLos() ? worstLos : worstNlos) =
            std::max(cond->IsLos() ? worstLos : worstNlos, err);
        // The LOS ray carries one more single-precision term than the others,
        // its phase 2 pi d3D / lambda: the quotient keeps about 2^-24 of
        // itself, 1e-3 of a cycle at a kilometre. The device publishes its own
        // d3D, so that is the whole of the allowance.
        const Vector dp = termMob[j]->GetPosition() - siteMob->GetPosition();
        const double cycles = dp.GetLength() / (3e8 / 3.5e9);
        const double limit =
            cond->IsLos() ? 1e-5 + 2.0 * M_PI * 2.0 * std::ldexp(1.0, -24) * cycles : 1e-5;
        NS_TEST_ASSERT_MSG_LT(err,
                              limit,
                              m_scenario << ", terminal " << j << " (" << dp.GetLength()
                                         << " m, LOS " << cond->IsLos() << "): the device matrix "
                                         << "is " << err << " (relative Frobenius) from the CPU "
                                         << "rebuild of its parameters");
    }
    std::vector<double> sorted = errs;
    std::sort(sorted.begin(), sorted.end());
    const double p99 = sorted[std::min(sorted.size() - 1, size_t(0.99 * double(sorted.size())))];
    NS_LOG_INFO(m_scenario << ": " << sorted.size() << " links (" << nLos
                           << " LOS), relative Frobenius error median " << sorted[sorted.size() / 2]
                           << " p99 " << p99 << " max " << sorted.back() << ", NLOS max "
                           << worstNlos << ", LOS max " << worstLos);
    if (std::getenv("THREE_GPP_EXACTNESS_REPORT"))
    {
        std::cerr << "[EXACTNESS] " << m_scenario << " links " << sorted.size() << " los " << nLos
                  << " median " << sorted[sorted.size() / 2] << " p99 " << p99 << " max "
                  << sorted.back() << " nlosMax " << worstNlos << " losMax " << worstLos
                  << std::endl;
    }
    NS_TEST_ASSERT_MSG_GT(nLos, 0, m_scenario << ": the ring holds no LOS link");
    NS_TEST_ASSERT_MSG_LT(nLos, kTerms, m_scenario << ": the ring holds no NLOS link");
    Simulator::Destroy();
}
#endif // NS3_3GPP_GPU

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * The rays the device draws within a cluster follow TR 38.901 7.5 steps 7
 * and 8: in each of the four angle dimensions the offsets from the cluster
 * angle are the signed offsets of Table 7.5-3 scaled by the cluster spread, a
 * fan balanced about the cluster angle, and the four dimensions are coupled
 * by independent random permutations. A ray must not carry the same offset
 * magnitude in every dimension, which would couple a wide azimuth offset with
 * a wide zenith offset in every cluster. Checked with and without
 * InterUeSpatialConsistency, which draws the permutations from the spatially
 * correlated fields.
 */
class ThreeGppGpuRayCouplingTest : public TestCase
{
  public:
    /**
     * Constructor
     *
     * @param spatialConsistency whether the channel condition model enables
     *        InterUeSpatialConsistency
     */
    ThreeGppGpuRayCouplingTest(bool spatialConsistency);

  private:
    void DoRun() override;

    bool m_spatialConsistency; ///< whether InterUeSpatialConsistency is enabled
};

ThreeGppGpuRayCouplingTest::ThreeGppGpuRayCouplingTest(bool spatialConsistency)
    : TestCase(std::string("The device couples the rays of a cluster at random") +
               (spatialConsistency ? " (spatially consistent)" : "")),
      m_spatialConsistency(spatialConsistency)
{
}

void
ThreeGppGpuRayCouplingTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto condModel = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "InterUeSpatialConsistency",
        BooleanValue(m_spatialConsistency));
    auto channelModel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channelModel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condModel));

    auto makeArray = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = std::complex<double>(1.0 / std::sqrt(double(n)), 0.0);
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto siteAnt = makeArray(2, 2);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);

    const size_t kTerms = 40;
    std::vector<Ptr<ConstantPositionMobilityModel>> termMob;
    std::vector<Ptr<UniformPlanarArray>> termAnt;
    std::vector<MatrixBasedChannelModel::LinkSpec> links;
    for (size_t j = 0; j < kTerms; ++j)
    {
        const double az = 2.39996 * double(j);
        const double d = 35.0 + 365.0 * std::fmod(0.618034 * double(j + 1), 1.0);
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(Vector(d * std::cos(az), d * std::sin(az), 1.5));
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        termMob.push_back(mob);
        termAnt.push_back(makeArray(1, 2));
        links.push_back({siteMob, mob, siteAnt, termAnt.back()});
    }
    channelModel->PrepareLinks(links);
    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    for (size_t j = 0; j < kTerms; ++j)
    {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = txPsd->Copy();
        spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                 siteMob,
                                                 termMob[j],
                                                 siteAnt,
                                                 termAnt[j],
                                                 siteAnt->GetBeamformingVector(),
                                                 termAnt[j]->GetBeamformingVector());
    }

    // Table 7.5-3, sorted.
    std::vector<double> fan =
        {0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844, 1.1481, 1.5195, 2.1551};
    for (size_t i = 0, n = fan.size(); i < n; ++i)
    {
        fan.push_back(-fan[i]);
    }
    std::sort(fan.begin(), fan.end());

    auto replay = CreateObject<CpuChannelReplay>();
    replay->SetAttribute("Frequency", DoubleValue(3.5e9));
    replay->SetAttribute("Scenario", StringValue("UMa"));
    // Offset of a ray from its cluster, in units of the cluster spread.
    auto offset = [](double rayRad, double clusterDeg, double spread, bool zenith) {
        double d = rayRad * 180.0 / M_PI - clusterDeg;
        if (!zenith)
        {
            d = std::remainder(d, 360.0);
        }
        return d / spread;
    };
    size_t fans = 0;
    size_t rays = 0;
    size_t sameMagnitude = 0;
    for (size_t j = 0; j < kTerms; ++j)
    {
        auto par = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channelModel->GetParams(siteMob, termMob[j]));
        NS_TEST_ASSERT_MSG_NE(par, nullptr, "terminal " << j << ": no parameters");
        NS_TEST_ASSERT_MSG_EQ(par->m_rayAodRadian.empty(),
                              false,
                              "terminal " << j << ": no rays published");
        auto cond = condModel->GetChannelCondition(siteMob, termMob[j]);
        auto table = replay->GetThreeGppTable(siteMob, termMob[j], cond);
        const double spread[4] = {table->m_cASA,
                                  table->m_cZSA,
                                  table->m_cASD,
                                  0.375 * std::pow(10.0, table->m_uLgZSD)};
        for (size_t c = 0; c < par->m_rayAodRadian.size(); ++c)
        {
            const MatrixBasedChannelModel::Double2DVector* rayAngles[4] = {&par->m_rayAoaRadian,
                                                                           &par->m_rayZoaRadian,
                                                                           &par->m_rayAodRadian,
                                                                           &par->m_rayZodRadian};
            std::vector<std::vector<double>> off(4);
            for (size_t dir = 0; dir < 4; ++dir)
            {
                const bool zenith = (dir == 1 || dir == 3);
                const double center = par->m_angle[dir][c];
                // A zenith that crosses a pole is folded back and turns the
                // azimuth of its ray by 180 degrees, so both fans are skipped.
                const size_t zdir = zenith ? dir : dir + 1;
                const double zc = par->m_angle[zdir][c];
                if (zc - 2.2 * spread[zdir] < 0.0 || zc + 2.2 * spread[zdir] > 180.0)
                {
                    continue;
                }
                for (double ray : (*rayAngles[dir])[c])
                {
                    off[dir].push_back(offset(ray, center, spread[dir], zenith));
                }
                auto sorted = off[dir];
                std::sort(sorted.begin(), sorted.end());
                NS_TEST_ASSERT_MSG_EQ(sorted.size(), fan.size(), "terminal " << j << ": ray count");
                for (size_t m = 0; m < fan.size(); ++m)
                {
                    NS_TEST_ASSERT_MSG_EQ_TOL(sorted[m],
                                              fan[m],
                                              1e-3,
                                              "terminal " << j << ", cluster " << c
                                                          << ", dimension " << dir
                                                          << ": the ray offsets are not "
                                                          << "the balanced fan of Table 7.5-3");
                }
                ++fans;
            }
            if (off[0].size() == fan.size() && off[2].size() == fan.size())
            {
                for (size_t m = 0; m < fan.size(); ++m)
                {
                    ++rays;
                    sameMagnitude += std::abs(std::abs(off[0][m]) - std::abs(off[2][m])) < 1e-3;
                }
            }
        }
    }
    NS_TEST_ASSERT_MSG_GT(fans, 400, "too few clusters checked");
    // Under independent permutations a ray has the same AOA and AOD offset
    // magnitude with probability 1/10.
    const double share = double(sameMagnitude) / double(rays);
    NS_LOG_INFO("fans " << fans << ", rays " << rays << ", same AOA/AOD magnitude " << share);
    NS_TEST_ASSERT_MSG_LT(share,
                          0.2,
                          "the AOA and AOD offsets of a ray have the same magnitude in "
                              << 100.0 * share << "% of the rays");
    Simulator::Destroy();
}
#endif // NS3_3GPP_GPU

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * The large-scale parameters the device draws from its spatially correlated
 * random fields (InterUeSpatialConsistency) must have the spread of the CPU
 * draws. Each parameter reads its own field, and the fields must be N(0,1) and
 * independent of each other: fields that repeat part of their white noise
 * correlate parameters that the TR 38.901 cross-correlation matrix then mixes,
 * which widens some spreads and narrows others. One site serves terminals
 * spread over a disc several correlation distances wide, all of them indoors,
 * and the standard deviation of each log10 parameter of the O2I links is
 * compared between the device and the CPU on the same layout.
 */
class ThreeGppGpuLargeScaleFieldTest : public TestCase
{
  public:
    ThreeGppGpuLargeScaleFieldTest();

  private:
    void DoRun() override;

    /**
     * Draw the O2I links of the layout with one channel model.
     *
     * @param channel the channel model
     * @return per link, log10 of DS [s], ASD, ASA, ZSD and ZSA [deg]
     */
    std::vector<std::array<double, 5>> Draw(Ptr<MatrixBasedChannelModel> channel);
};

ThreeGppGpuLargeScaleFieldTest::ThreeGppGpuLargeScaleFieldTest()
    : TestCase("The device's spatially consistent large-scale parameters have the CPU spread")
{
}

std::vector<std::array<double, 5>>
ThreeGppGpuLargeScaleFieldTest::Draw(Ptr<MatrixBasedChannelModel> channel)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto condModel = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true),
        "InterUeSpatialConsistency",
        BooleanValue(true));
    condModel->AssignStreams(1000);
    if (auto tgpp = DynamicCast<ThreeGppChannelModel>(channel))
    {
        tgpp->AssignStreams(2000);
    }
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condModel));

    auto makeArray = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = std::complex<double>(1.0 / std::sqrt(double(n)), 0.0);
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto siteAnt = makeArray(2, 2);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);

    // A disc of 500 m holds about 1500 independent cells of the 11 m O2I ASD
    // field, enough to resolve its standard deviation to about 0.01.
    const size_t kTerms = 3000;
    const double radius = 500.0;
    std::vector<Ptr<ConstantPositionMobilityModel>> termMob;
    std::vector<Ptr<UniformPlanarArray>> termAnt;
    std::vector<MatrixBasedChannelModel::LinkSpec> links;
    for (size_t j = 0; j < kTerms; ++j)
    {
        // A low-discrepancy fill of the disc, the same on both generators.
        const double r =
            std::max(20.0, radius * std::sqrt(std::fmod(0.7548777 * double(j + 1), 1.0)));
        const double az = 2.0 * M_PI * std::fmod(0.5698403 * double(j + 1), 1.0);
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(Vector(r * std::cos(az), r * std::sin(az), 4.5));
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        termMob.push_back(mob);
        termAnt.push_back(makeArray(1, 1));
        links.push_back({siteMob, mob, siteAnt, termAnt.back()});
    }
    channel->PrepareLinks(links);

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto evaluateAll = [&]() {
        for (size_t j = 0; j < kTerms; ++j)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = txPsd->Copy();
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     siteMob,
                                                     termMob[j],
                                                     siteAnt,
                                                     termAnt[j],
                                                     siteAnt->GetBeamformingVector(),
                                                     termAnt[j]->GetBeamformingVector());
        }
    };
    // The first evaluation registers each link; a batching back-end serves the
    // second from its own draw.
    evaluateAll();
    std::vector<std::array<double, 5>> rows;
    Simulator::Schedule(MilliSeconds(1), [&]() {
        channel->EnsureBatchFresh();
        evaluateAll();
        for (size_t j = 0; j < kTerms; ++j)
        {
            auto par = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channel->GetParams(siteMob, termMob[j]));
            if (!par || par->m_o2iCondition != ChannelCondition::O2I)
            {
                continue;
            }
            rows.push_back({std::log10(par->m_DS),
                            std::log10(par->m_ASD),
                            std::log10(par->m_ASA),
                            std::log10(par->m_ZSD),
                            std::log10(par->m_ZSA)});
        }
    });
    Simulator::Stop(MilliSeconds(2));
    Simulator::Run();
    Simulator::Destroy();
    return rows;
}

void
ThreeGppGpuLargeScaleFieldTest::DoRun()
{
    const auto cpu = Draw(CreateObject<ThreeGppChannelModel>());
    const auto dev = Draw(CreateObject<ThreeGppChannelModelWgpuMezzanine>());
    NS_TEST_ASSERT_MSG_GT(cpu.size(), 2000, "too few O2I links on the CPU");
    NS_TEST_ASSERT_MSG_GT(dev.size(), 2000, "too few O2I links on the device");

    auto stddev = [](const std::vector<std::array<double, 5>>& rows, size_t k) {
        double m1 = 0.0;
        double m2 = 0.0;
        for (const auto& r : rows)
        {
            m1 += r[k];
            m2 += r[k] * r[k];
        }
        m1 /= double(rows.size());
        return std::sqrt(m2 / double(rows.size()) - m1 * m1);
    };
    // Every parameter reads its own field, so a field defect shows in all of
    // them: the relative difference of the standard deviations is averaged
    // over the five, which resolves it to about 1%. Fields that repeated
    // part of each other's noise widened them by 4% on this layout.
    const char* names[] = {"lgDS", "lgASD", "lgASA", "lgZSD", "lgZSA"};
    double meanRel = 0.0;
    for (size_t k = 0; k < 5; ++k)
    {
        const double sCpu = stddev(cpu, k);
        const double sDev = stddev(dev, k);
        const double rel = sDev / sCpu - 1.0;
        meanRel += rel / 5.0;
        NS_LOG_INFO(names[k] << " O2I std: CPU " << sCpu << ", device " << sDev);
        NS_TEST_EXPECT_MSG_LT(std::abs(rel),
                              0.075,
                              "O2I " << names[k] << ": device std " << sDev << ", CPU std "
                                     << sCpu);
    }
    NS_TEST_EXPECT_MSG_LT(std::abs(meanRel),
                          0.025,
                          "the device O2I large-scale parameters are " << 100.0 * meanRel
                                                                       << "% wider than the CPU's");
}
#endif // NS3_3GPP_GPU

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * The spatially consistent large-scale parameters of the device must correlate
 * across terminals as those of the CPU do (TR 38.901 Sec. 7.6.3.1): with the
 * exponential autocorrelation of Table 7.5-6 between terminals of one floor,
 * and independently between floors (Sec. 7.5 step 4). Terminals come in
 * triplets: one indoor terminal, a second 10 m away on the same floor and a
 * third above the first on the next floor. The correlation of each log10
 * parameter over the same-floor pairs must match that of the CPU on the same
 * layout, and over the pairs across floors it must vanish. A field filtered on
 * a pixel grid correlated the same-floor pairs by 0.17 more than the CPU, and a
 * field without floors correlated the pairs across floors by 0.9.
 */
class ThreeGppGpuLargeScaleCorrelationTest : public TestCase
{
  public:
    ThreeGppGpuLargeScaleCorrelationTest();

  private:
    void DoRun() override;

    /**
     * Correlations of the O2I large-scale parameters of the triplets.
     *
     * @param channel the channel model
     * @param sameFloor out: per parameter, the correlation over the same-floor pairs
     * @param otherFloor out: per parameter, the correlation over the pairs across floors
     */
    void Correlate(Ptr<MatrixBasedChannelModel> channel,
                   std::array<double, 5>& sameFloor,
                   std::array<double, 5>& otherFloor);
};

ThreeGppGpuLargeScaleCorrelationTest::ThreeGppGpuLargeScaleCorrelationTest()
    : TestCase("The device's large-scale parameters correlate across terminals as the CPU's")
{
}

void
ThreeGppGpuLargeScaleCorrelationTest::Correlate(Ptr<MatrixBasedChannelModel> channel,
                                                std::array<double, 5>& sameFloor,
                                                std::array<double, 5>& otherFloor)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto condModel = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true),
        "InterUeSpatialConsistency",
        BooleanValue(true));
    condModel->AssignStreams(1000);
    if (auto tgpp = DynamicCast<ThreeGppChannelModel>(channel))
    {
        tgpp->AssignStreams(2000);
    }
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condModel));

    auto makeArray = [](uint32_t rows, uint32_t cols) {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        const size_t n = ant->GetNumElems();
        PhasedArrayModel::ComplexVector w(n);
        for (size_t e = 0; e < n; ++e)
        {
            w[e] = std::complex<double>(1.0 / std::sqrt(double(n)), 0.0);
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    auto siteAnt = makeArray(2, 2);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    auto siteNode = CreateObject<Node>();
    siteNode->AggregateObject(siteMob);

    // 1000 triplets over a disc of 500 m, about 30 m apart, which holds the
    // 10 to 25 m O2I fields to a residual correlation between triplets of a
    // few percent.
    const size_t kTriplets = 1000;
    const double radius = 500.0;
    const double separation = 10.0;
    std::vector<Ptr<ConstantPositionMobilityModel>> termMob;
    std::vector<Ptr<UniformPlanarArray>> termAnt;
    std::vector<MatrixBasedChannelModel::LinkSpec> links;
    auto addTerminal = [&](double x, double y, double z) {
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(Vector(x, y, z));
        auto node = CreateObject<Node>();
        node->AggregateObject(mob);
        termMob.push_back(mob);
        termAnt.push_back(makeArray(1, 1));
        links.push_back({siteMob, mob, siteAnt, termAnt.back()});
    };
    for (size_t j = 0; j < kTriplets; ++j)
    {
        const double r =
            std::max(40.0, radius * std::sqrt(std::fmod(0.7548777 * double(j + 1), 1.0)));
        const double az = 2.0 * M_PI * std::fmod(0.5698403 * double(j + 1), 1.0);
        const double dir = 2.0 * M_PI * std::fmod(0.6180340 * double(j + 1), 1.0);
        const double x = r * std::cos(az);
        const double y = r * std::sin(az);
        addTerminal(x, y, 4.5);
        addTerminal(x + separation * std::cos(dir), y + separation * std::sin(dir), 4.5);
        addTerminal(x, y, 7.5);
    }
    channel->PrepareLinks(links);

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    auto evaluateAll = [&]() {
        for (size_t j = 0; j < termMob.size(); ++j)
        {
            auto params = Create<SpectrumSignalParameters>();
            params->psd = txPsd->Copy();
            spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                     siteMob,
                                                     termMob[j],
                                                     siteAnt,
                                                     termAnt[j],
                                                     siteAnt->GetBeamformingVector(),
                                                     termAnt[j]->GetBeamformingVector());
        }
    };
    evaluateAll();
    std::vector<std::array<double, 5>> lsp(termMob.size());
    std::vector<bool> o2i(termMob.size(), false);
    Simulator::Schedule(MilliSeconds(1), [&]() {
        channel->EnsureBatchFresh();
        evaluateAll();
        for (size_t j = 0; j < termMob.size(); ++j)
        {
            auto par = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                channel->GetParams(siteMob, termMob[j]));
            if (!par || par->m_o2iCondition != ChannelCondition::O2I)
            {
                continue;
            }
            o2i[j] = true;
            lsp[j] = {std::log10(par->m_DS),
                      std::log10(par->m_ASD),
                      std::log10(par->m_ASA),
                      std::log10(par->m_ZSD),
                      std::log10(par->m_ZSA)};
        }
    });
    Simulator::Stop(MilliSeconds(2));
    Simulator::Run();
    Simulator::Destroy();

    // Standardize each parameter over the O2I terminals of each floor. The
    // mean of lgZSD falls with the distance, so lgZSD is taken as the residual
    // of a linear fit on it.
    for (size_t k = 0; k < 5; ++k)
    {
        for (const double z : {4.5, 7.5})
        {
            std::vector<size_t> idx;
            for (size_t j = 0; j < termMob.size(); ++j)
            {
                if (o2i[j] && termMob[j]->GetPosition().z == z)
                {
                    idx.push_back(j);
                }
            }
            double sd = 0;
            double sv = 0;
            double sdd = 0;
            double sdv = 0;
            for (const size_t j : idx)
            {
                const Vector p = termMob[j]->GetPosition();
                const double d = std::hypot(p.x, p.y);
                sd += d;
                sv += lsp[j][k];
                sdd += d * d;
                sdv += d * lsp[j][k];
            }
            const double n = double(idx.size());
            const double slope = (k == 3) ? (sdv - sd * sv / n) / (sdd - sd * sd / n) : 0.0;
            const double icpt = (sv - slope * sd) / n;
            double ss = 0;
            for (const size_t j : idx)
            {
                const Vector p = termMob[j]->GetPosition();
                lsp[j][k] -= icpt + slope * std::hypot(p.x, p.y);
                ss += lsp[j][k] * lsp[j][k];
            }
            const double sdev = std::sqrt(ss / n);
            for (const size_t j : idx)
            {
                lsp[j][k] /= sdev;
            }
        }
    }
    for (size_t k = 0; k < 5; ++k)
    {
        double same = 0;
        double other = 0;
        size_t nSame = 0;
        size_t nOther = 0;
        for (size_t t = 0; t < kTriplets; ++t)
        {
            const size_t a = 3 * t;
            if (o2i[a] && o2i[a + 1])
            {
                same += lsp[a][k] * lsp[a + 1][k];
                ++nSame;
            }
            if (o2i[a] && o2i[a + 2])
            {
                other += lsp[a][k] * lsp[a + 2][k];
                ++nOther;
            }
        }
        NS_TEST_ASSERT_MSG_GT(nSame, 900u, "too few same-floor O2I pairs");
        NS_TEST_ASSERT_MSG_GT(nOther, 900u, "too few O2I pairs across floors");
        sameFloor[k] = same / double(nSame);
        otherFloor[k] = other / double(nOther);
    }
}

void
ThreeGppGpuLargeScaleCorrelationTest::DoRun()
{
    std::array<double, 5> cpuSame{};
    std::array<double, 5> cpuOther{};
    std::array<double, 5> devSame{};
    std::array<double, 5> devOther{};
    Correlate(CreateObject<ThreeGppChannelModel>(), cpuSame, cpuOther);
    Correlate(CreateObject<ThreeGppChannelModelWgpuMezzanine>(), devSame, devOther);

    // Over 1000 pairs a correlation is resolved to about 0.03; the mean over
    // the five parameters, which read independent fields, to about 0.015.
    const char* names[] = {"lgDS", "lgASD", "lgASA", "lgZSD", "lgZSA"};
    double meanDiff = 0;
    double meanOther = 0;
    for (size_t k = 0; k < 5; ++k)
    {
        NS_LOG_INFO(names[k] << " at " << 10 << " m: CPU " << cpuSame[k] << ", device "
                             << devSame[k] << "; across floors: CPU " << cpuOther[k] << ", device "
                             << devOther[k]);
        NS_TEST_EXPECT_MSG_LT(std::abs(devSame[k] - cpuSame[k]),
                              0.12,
                              "O2I " << names[k] << " correlation at 10 m: device " << devSame[k]
                                     << ", CPU " << cpuSame[k]);
        NS_TEST_EXPECT_MSG_LT(std::abs(cpuOther[k]),
                              0.12,
                              "O2I " << names[k] << " correlation across floors on the CPU");
        NS_TEST_EXPECT_MSG_LT(std::abs(devOther[k]),
                              0.12,
                              "O2I " << names[k] << " correlation across floors on the device");
        meanDiff += (devSame[k] - cpuSame[k]) / 5.0;
        meanOther += devOther[k] / 5.0;
    }
    NS_TEST_EXPECT_MSG_LT(std::abs(meanDiff),
                          0.06,
                          "the device O2I large-scale parameters correlate by "
                              << meanDiff << " more than the CPU's at 10 m");
    NS_TEST_EXPECT_MSG_LT(std::abs(meanOther),
                          0.06,
                          "the device O2I large-scale parameters correlate by "
                              << meanOther << " across floors");
}
#endif // NS3_3GPP_GPU

#ifdef NS3_3GPP_GPU
/**
 * @ingroup spectrum-tests
 *
 * Several sites transmitting at one instant to several terminals, the way a
 * simulation's wave puts a cell layout through the device: every delivered
 * signal, serving or interfering, must carry the power the CPU computes on the
 * published realization of its own link with the beams in force. The
 * single-link checks above pass while a layout still hands a terminal another
 * link's slot, beam or instant.
 */
class ThreeGppGpuMultiCellTest : public ThreeGppGpuPortMappingTest
{
  public:
    ThreeGppGpuMultiCellTest();

  private:
    void DoRun() override;

    /**
     * Deliver one instant of the layout and check every delivered signal.
     * @param channelModel the channel model to install
     * @param label name used in the failure messages
     * @param quasiOmni transmit the control channel's quasi-omni beam instead of a steered one
     * @param scale 0: one site and a sector of another; 1: the seven-site, 21-sector,
     *        210-terminal layout of the calibration; 2: the same sites with three terminals each
     * @param gains out: per link class, the delivered gain of every signal relative to its
     *        path loss, in dB
     */
    void CheckLayout(Ptr<MatrixBasedChannelModel> channelModel,
                     const std::string& label,
                     bool quasiOmni,
                     int scale = 0,
                     std::map<std::string, std::vector<double>>* gains = nullptr);

    /**
     * The delivered gain distributions of the two generators on one layout
     * must agree per link class: the realizations are independent draws, so
     * the quantiles are compared, not the links.
     */
    void CheckEnsemble();

    /// Read the delivered matrices only after every instant was dispatched.
    bool m_lateRead{false};
    /// Read each instant together with a target whose device copy was lost.
    bool m_lostTarget{false};
    /// Re-steer the sites after transmitting, before the channel evaluates.
    bool m_resteerBeforeEval{false};
};

ThreeGppGpuMultiCellTest::ThreeGppGpuMultiCellTest()
    : ThreeGppGpuPortMappingTest(
          "Every signal of a multi-cell instant matches the CPU on its own realization")
{
}

void
ThreeGppGpuMultiCellTest::CheckLayout(Ptr<MatrixBasedChannelModel> channelModel,
                                      const std::string& label,
                                      bool quasiOmni,
                                      int scale,
                                      std::map<std::string, std::vector<double>>* gains)
{
    const bool calibrationScale = scale != 0;
    // Three co-located sectors of one site, as the hexagonal layout has them,
    // and one sector of another site.
    // Or, at the calibration's scale, the seven sites of one ring with their
    // 21 sectors and ten terminals each, whose one instant fills the device's
    // slot rings and chunks the way a simulation's wave does.
    std::vector<Vector> sitePos;
    std::vector<double> bearing;
    const double sectorBearing[3] = {M_PI / 6.0, 5.0 * M_PI / 6.0, -M_PI / 2.0};
    const Vector sectorOffset[3] = {Vector(0.866, 0.5, 0.0),
                                    Vector(-0.866, 0.5, 0.0),
                                    Vector(0.0, -1.0, 0.0)};
    std::vector<Vector> centres{Vector(0.0, 0.0, 25.0)};
    if (calibrationScale)
    {
        for (int k = 0; k < 6; ++k)
        {
            const double a = M_PI / 6.0 + k * M_PI / 3.0;
            centres.emplace_back(200.0 * std::cos(a), 200.0 * std::sin(a), 25.0);
        }
    }
    for (const auto& c : centres)
    {
        for (int q = 0; q < 3; ++q)
        {
            sitePos.push_back(c + sectorOffset[q]);
            bearing.push_back(sectorBearing[q]);
        }
    }
    if (!calibrationScale)
    {
        sitePos.emplace_back(173.2, 100.0, 25.0);
        bearing.push_back(-5.0 * M_PI / 6.0);
    }
    const size_t kSites = sitePos.size();
    const size_t kTermsPerSite = scale == 1 ? 10 : (scale == 2 ? 3 : 2);

    std::vector<Ptr<MobilityModel>> siteMob;
    std::vector<Ptr<UniformPlanarArray>> siteAnt;
    std::vector<Ptr<MobilityModel>> termMob;
    std::vector<Ptr<UniformPlanarArray>> termAnt;
    std::vector<size_t> serving;
    // Every site node before any terminal node, as the calibration's grid
    // creates them: the CPU model draws a link from its lower node id, so a
    // terminal created before its site would take the site's departure
    // spreads (ASD, ZSD) and the comparison would be of two conventions.
    // Only the ensemble needs that; the per-link legs create each site just
    // before its terminals, so that most sites have a larger node id than some
    // terminal, which is where a wrongly oriented parameter set shows.
    std::vector<Ptr<Node>> siteNodes(kSites);
    for (auto& nd : siteNodes)
    {
        nd = gains ? CreateObject<Node>() : nullptr;
    }
    for (size_t i = 0; i < kSites; ++i)
    {
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(sitePos[i]);
        if (!siteNodes[i])
        {
            siteNodes[i] = CreateObject<Node>();
        }
        siteNodes[i]->AggregateObject(mob);
        siteMob.push_back(mob);
        siteAnt.push_back(CreateObjectWithAttributes<UniformPlanarArray>(
            "NumRows",
            UintegerValue(8),
            "NumColumns",
            UintegerValue(8),
            "IsDualPolarized",
            BooleanValue(true),
            "NumVerticalPorts",
            UintegerValue(1),
            "NumHorizontalPorts",
            UintegerValue(8),
            "BearingAngle",
            DoubleValue(bearing[i]),
            "PolSlantAngle",
            DoubleValue(M_PI / 4.0),
            "DowntiltAngle",
            DoubleValue(10.0 * M_PI / 180.0),
            "AntennaElement",
            PointerValue(CreateObject<ThreeGppAntennaModel>())));
        for (size_t t = 0; t < kTermsPerSite; ++t)
        {
            // Along the sector's bearing, turned a little off it, at several
            // ranges; at scale also on the floors of the calibration's buildings.
            const double r = 40.0 + (calibrationScale ? 14.0 : 50.0) * double(t);
            const double ang = bearing[i] + (t % 2 == 0 ? 0.2 : -0.35) + 0.05 * double(t);
            const double h = calibrationScale ? 1.5 + 3.0 * double(t % 5) : 1.5;
            // On foot, as the calibration terminals are: the Doppler of every
            // instant and the geometry the device evaluates at must follow.
            auto ue = CreateObject<ConstantVelocityMobilityModel>();
            ue->SetPosition(sitePos[i] + Vector(r * std::cos(ang), r * std::sin(ang), h - 25.0));
            ue->SetVelocity(Vector(0.6 * std::cos(ang + 1.0), 0.6 * std::sin(ang + 1.0), 0.0));
            CreateObject<Node>()->AggregateObject(ue);
            termMob.push_back(ue);
            termAnt.push_back(CreateObjectWithAttributes<UniformPlanarArray>(
                "NumRows",
                UintegerValue(1),
                "NumColumns",
                UintegerValue(2),
                "IsDualPolarized",
                BooleanValue(true),
                "NumVerticalPorts",
                UintegerValue(1),
                "NumHorizontalPorts",
                UintegerValue(2),
                "AntennaElement",
                PointerValue(CreateObject<IsotropicAntennaModel>())));
            serving.push_back(i);
        }
    }

    // A site's beam: steered at its first terminal, or the control channel's
    // quasi-omni quadratic phase over every element. A terminal's beam is
    // steered at its serving site. The instants alternate between the two
    // site beams as a slot's control and data symbols do.
    auto setBeams = [&](bool omni) {
        for (size_t i = 0; i < kSites; ++i)
        {
            if (omni)
            {
                const uint32_t rows = siteAnt[i]->GetNumRows();
                const uint32_t cols = siteAnt[i]->GetNumColumns();
                const uint32_t pols = siteAnt[i]->IsDualPol() ? 2 : 1;
                PhasedArrayModel::ComplexVector v(rows * cols * pols);
                const double power = 1.0 / std::sqrt(double(siteAnt[i]->GetNumElemsPerPort()));
                size_t k = 0;
                for (uint32_t pol = 0; pol < pols; ++pol)
                {
                    for (uint32_t r = 0; r < rows; ++r)
                    {
                        for (uint32_t c = 0; c < cols; ++c)
                        {
                            v[k++] = std::polar(power, M_PI * r * r / rows + M_PI * c * c / cols);
                        }
                    }
                }
                siteAnt[i]->SetBeamformingVector(v);
            }
            else
            {
                const auto& ue = termMob[i * kTermsPerSite];
                siteAnt[i]->SetBeamformingVector(siteAnt[i]->GetBeamformingVector(
                    Angles(ue->GetPosition(), siteMob[i]->GetPosition())));
            }
        }
        for (size_t j = 0; j < termMob.size(); ++j)
        {
            termAnt[j]->SetBeamformingVector(termAnt[j]->GetBeamformingVector(
                Angles(siteMob[serving[j]]->GetPosition(), termMob[j]->GetPosition())));
        }
    };

    auto condModel = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true));
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(channelModel);
    splm->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    splm->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    splm->SetChannelModelAttribute("ChannelConditionModel", PointerValue(condModel));
    // Every receiver of a transmission gets its own path loss before the
    // fading: a deferred request served with another receiver's scaling keeps
    // every marginal and breaks every ratio, which no lossless layout shows.
    auto pathLoss =
        CreateObjectWithAttributes<ThreeGppUmaPropagationLossModel>("Frequency",
                                                                    DoubleValue(4e9),
                                                                    "ShadowingEnabled",
                                                                    BooleanValue(true),
                                                                    "ChannelConditionModel",
                                                                    PointerValue(condModel));

    SpectrumValue5MhzFactory sf;
    auto txPsd = sf.CreateTxPowerSpectralDensity(0.1, 1);

    // The link states of both generators must be the same, or the classes hold
    // different geometries: draw every link's condition up front, from a fixed
    // stream, before any channel model consumes random numbers.
    condModel->AssignStreams(4242);
    for (size_t si = 0; si < kSites; ++si)
    {
        for (size_t tj = 0; tj < termMob.size(); ++tj)
        {
            condModel->GetChannelCondition(siteMob[si], termMob[tj]);
        }
    }

    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (size_t i = 0; i < kSites; ++i)
    {
        for (size_t j = 0; j < termMob.size(); ++j)
        {
            specs.push_back({siteMob[i], termMob[j], siteAnt[i], termAnt[j]});
        }
    }
    setBeams(quasiOmni); // the links are prepared with beams in place
    channelModel->PrepareLinks(specs);

    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPropagationLossModel(pathLoss);
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);

    std::vector<Ptr<DeliveredSignalPhy>> sitePhy;
    std::vector<Ptr<DeliveredSignalPhy>> termPhy;
    for (size_t i = 0; i < kSites; ++i)
    {
        // A site only transmits here: what a site hears from another site
        // during a downlink slot is not this test's subject.
        auto phy = CreateObject<DeliveredSignalPhy>();
        phy->m_mobility = siteMob[i];
        phy->m_antenna = siteAnt[i];
        phy->m_model = txPsd->GetSpectrumModel();
        sitePhy.push_back(phy);
    }
    for (size_t j = 0; j < termMob.size(); ++j)
    {
        auto phy = CreateObject<DeliveredSignalPhy>();
        phy->m_mobility = termMob[j];
        phy->m_antenna = termAnt[j];
        phy->m_model = txPsd->GetSpectrumModel();
        channel->AddRx(phy);
        termPhy.push_back(phy);
    }

    // Four instants half a slot apart: every site transmits in each, with the
    // site beams alternating between the two kinds, starting with the one
    // asked for. The CPU reference of every link is taken in the same
    // instant, after the transmissions, on the realization then published;
    // the terminals ask for the device's batch before the next instant.
    const size_t kInstants = calibrationScale ? 2 : 4;
    std::vector<std::vector<Ptr<SpectrumSignalParameters>>> references(kInstants);
    auto mez = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(channelModel);
    for (size_t n = 0; n < kInstants; ++n)
    {
        const Time at = MilliSeconds(10) + MicroSeconds(500 * n);
        const bool omni = (n % 2 == 0) ? quasiOmni : !quasiOmni;
        Simulator::Schedule(at, [&, omni]() {
            setBeams(omni);
            for (const auto& from : sitePhy)
            {
                auto p = Create<SpectrumSignalParameters>();
                p->psd = txPsd->Copy();
                p->duration = MicroSeconds(400);
                p->txPhy = from;
                channel->StartTx(p);
            }
        });
        Simulator::Schedule(at, [&, n, omni]() {
            for (size_t i = 0; i < kSites; ++i)
            {
                for (size_t j = 0; j < termMob.size(); ++j)
                {
                    // The realization published for a link must be the
                    // realization of THAT link: its first cluster of a LOS
                    // link leaves the site towards the terminal, and the
                    // clusters of any link centre on that direction. Two
                    // links whose realizations were swapped keep every
                    // marginal and still fail here.
                    auto par = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                        channelModel->GetParams(siteMob[i], termMob[j]));
                    // Whichever way round the pair was generated, one angle row
                    // of the parameters (departure or arrival) is seen from the
                    // site, and the LOS cluster of a LOS link lies on the
                    // terminal in that row. Realizations swapped between two
                    // links keep every marginal and match neither row. (The
                    // other clusters are no invariant: the CPU model too puts a
                    // fifth of them, the weak ones, on the far side.)
                    if (par && n == 0 && !par->m_rayAodRadian.empty() &&
                        !par->m_rayAodRadian[0].empty())
                    {
                        // The published parameters must describe the matrix the
                        // device built: rebuilt on the CPU from them, the element
                        // matrix is the same. A parameter set labelled with the
                        // wrong endpoint first keeps every marginal and rebuilds a
                        // different, uncorrelated channel.
                        // A resident channel keeps its element values on the
                        // device; read them back for the comparison.
                        if (auto mez = DynamicCast<ThreeGppChannelModelWgpuMezzanine>(channelModel))
                        {
                            mez->MaterializeHostMatrices(
                                {MatrixBasedChannelModel::GetKey(siteAnt[i]->GetId(),
                                                                 termAnt[j]->GetId())});
                        }
                        auto device = channelModel->GetChannel(siteMob[i],
                                                               termMob[j],
                                                               siteAnt[i],
                                                               termAnt[j]);
                        auto replay = CreateObject<CpuChannelReplay>();
                        replay->SetAttribute("Frequency", DoubleValue(4e9));
                        replay->SetAttribute("Scenario", StringValue("UMa"));
                        auto table = replay->GetThreeGppTable(
                            siteMob[i],
                            termMob[j],
                            condModel->GetChannelCondition(siteMob[i], termMob[j]));
                        // The device publishes the rays but not their count.
                        auto copy = Create<ThreeGppChannelModel::ThreeGppChannelParams>(*par);
                        copy->m_numRaysPerCluster = uint8_t(par->m_rayAodRadian[0].size());
                        auto rebuilt = replay->GetNewChannel(copy,
                                                             table,
                                                             siteMob[i],
                                                             termMob[j],
                                                             siteAnt[i],
                                                             termAnt[j]);
                        NS_TEST_ASSERT_MSG_NE(device, nullptr, label << ": no device matrix");
                        const auto& dv = device->m_channel.GetValues();
                        const auto& rv = rebuilt->m_channel.GetValues();
                        NS_TEST_ASSERT_MSG_EQ(dv.size(),
                                              rv.size(),
                                              label << ", site " << i << " to terminal " << j
                                                    << ": the rebuild has another shape");
                        double pa = 0.0;
                        double pb = 0.0;
                        std::complex<double> dot{0.0, 0.0};
                        for (size_t e = 0; e < dv.size() && e < rv.size(); ++e)
                        {
                            pa += std::norm(dv[e]);
                            pb += std::norm(rv[e]);
                            dot += dv[e] * std::conj(rv[e]);
                        }
                        const double coherence =
                            (pa > 0.0 && pb > 0.0) ? std::abs(dot) / std::sqrt(pa * pb) : 0.0;
                        NS_TEST_ASSERT_MSG_GT(coherence,
                                              0.999,
                                              label << ", site " << i << " to terminal " << j
                                                    << " (parameters labelled "
                                                    << par->m_nodeIds.first << ","
                                                    << par->m_nodeIds.second
                                                    << "): the device matrix and the rebuild of "
                                                       "its published parameters differ, coherence "
                                                    << coherence);
                    }
                    // Only a link with a LOS ray centres its first cluster on the
                    // LOS direction; an O2I link has none.
                    if (par && par->m_angle.size() > 3 && !par->m_angle[2].empty() &&
                        par->HasLosRay())
                    {
                        const Vector sp = siteMob[i]->GetPosition();
                        const Vector tp = termMob[j]->GetPosition();
                        const double geoAod = std::atan2(tp.y - sp.y, tp.x - sp.x) * 180.0 / M_PI;
                        auto off = [](double a) { return std::abs(std::remainder(a, 360.0)); };
                        const double firstErr = std::min(off(par->m_angle[0][0] - geoAod),
                                                         off(par->m_angle[2][0] - geoAod));
                        NS_TEST_ASSERT_MSG_LT(firstErr,
                                              1.0,
                                              label << ", instant " << n << ", site " << i
                                                    << " to terminal " << j
                                                    << ": the LOS cluster is " << firstErr
                                                    << " deg off the terminal in both rows");
                    }
                    auto fixed = CreateObject<FixedChannelModel>();
                    fixed->m_matrix =
                        channelModel->GetChannel(siteMob[i], termMob[j], siteAnt[i], termAnt[j]);
                    fixed->m_params = channelModel->GetParams(siteMob[i], termMob[j]);
                    fixed->SetAttribute("Frequency", DoubleValue(4e9));
                    fixed->SetAttribute("Scenario", StringValue("UMa"));
                    auto cpu = CreateObject<ThreeGppSpectrumPropagationLossModel>();
                    cpu->SetChannelModel(fixed);
                    auto p = Create<SpectrumSignalParameters>();
                    p->psd = txPsd->Copy();
                    *p->psd *=
                        std::pow(10.0, pathLoss->CalcRxPower(0.0, siteMob[i], termMob[j]) / 10.0);
                    references[n].push_back(
                        fixed->m_matrix
                            ? cpu->CalcRxPowerSpectralDensity(p,
                                                              siteMob[i],
                                                              termMob[j],
                                                              siteAnt[i],
                                                              termAnt[j],
                                                              siteAnt[i]->GetBeamformingVector(),
                                                              termAnt[j]->GetBeamformingVector())
                            : nullptr);
                }
            }
            if (m_resteerBeforeEval)
            {
                // A site that has already moved on to its next beam when the
                // channel evaluates this instant's signals: they keep the
                // beams they were transmitted with.
                setBeams(!omni);
            }
        });
        // The sites turn to their data beams while the control signals are
        // still in flight, as a slot does: what was delivered keeps the beams
        // of its own transmission.
        Simulator::Schedule(at + MicroSeconds(100), [&, omni]() { setBeams(!omni); });
        // Normally each instant is read before the next is dispatched; read
        // late, the device's wave pool has to keep (or save) every earlier
        // wave's matrices until the receivers ask for them.
        Simulator::Schedule(m_lateRead ? MilliSeconds(18) : at + MicroSeconds(450), [&]() {
            if (!mez)
            {
                return;
            }
            mez->FlushDeferredSpec();
            std::vector<Ptr<const MatrixBasedChannelModel::Complex3DVector>> mats;
            for (const auto& phy : termPhy)
            {
                for (const auto& rx : phy->m_all)
                {
                    if (rx->spectrumChannelMatrix)
                    {
                        mats.push_back(rx->spectrumChannelMatrix);
                    }
                }
            }
            if (m_lostTarget)
            {
                // Its wave was evicted before anyone saved it: the device copy
                // is gone, and the rest of the batch must still be read.
                auto lost = Create<MatrixBasedChannelModel::Complex3DVector>(1, 1, 1);
                mez->m_residentH.Assign(PeekPointer(lost),
                                        ThreeGppChannelModelWgpuMezzanine::ResidentH{
                                            std::numeric_limits<uint64_t>::max(),
                                            0,
                                            1,
                                            1});
                mats.insert(mats.begin(), lost);
            }
            mez->MaterializeResidentHBatch(mats);
        });
    }
    Simulator::Stop(MilliSeconds(20));
    Simulator::Run();

    for (size_t j = 0; j < termPhy.size(); ++j)
    {
        NS_TEST_ASSERT_MSG_EQ(termPhy[j]->m_all.size(),
                              kSites * kInstants,
                              label << ": terminal " << j
                                    << " did not receive every site in every instant");
        for (size_t n = 0; n < kInstants; ++n)
        {
            for (size_t k = 0; k < kSites && n * kSites + k < termPhy[j]->m_all.size(); ++k)
            {
                const auto& delivered = termPhy[j]->m_all[n * kSites + k];
                size_t i = 0;
                while (i < kSites && PeekPointer(sitePhy[i]) != PeekPointer(delivered->txPhy))
                {
                    ++i;
                }
                NS_TEST_ASSERT_MSG_LT(i, kSites, label << ": a signal came from no site");
                std::ostringstream tag;
                tag << label << ", instant " << n << ", site " << i << " to terminal " << j
                    << (serving[j] == i ? " (serving)" : " (interfering)");
                NS_TEST_ASSERT_MSG_NE(references[n][i * termMob.size() + j],
                                      nullptr,
                                      tag.str() << ": no realization was published");
                CheckAgainstCpu(delivered, references[n][i * termMob.size() + j], tag.str());
                if (gains && delivered->psd)
                {
                    // Path loss is evaluated at the terminal's current position;
                    // the deliveries were half a millimetre ago, which is nothing.
                    const double got = Sum(*delivered->psd);
                    const double sent = Sum(*txPsd);
                    const double pl = pathLoss->CalcRxPower(0.0, siteMob[i], termMob[j]);
                    const bool los =
                        condModel->GetChannelCondition(siteMob[i], termMob[j])->GetLosCondition() ==
                        ChannelCondition::LosConditionValue::LOS;
                    if (got > 0.0)
                    {
                        const bool o2iG =
                            condModel->GetChannelCondition(siteMob[i], termMob[j])
                                ->GetO2iCondition() == ChannelCondition::O2iConditionValue::O2I;
                        (*gains)[std::string(los ? "LOS" : "NLOS") + (o2iG ? "-O2I" : "-OUT")]
                            .push_back(10.0 * std::log10(got / sent) - pl);
                    }
                }
            }
        }
    }
    Simulator::Destroy();
}

void
ThreeGppGpuMultiCellTest::DoRun()
{
    for (const bool quasiOmni : {false, true})
    {
        const std::string beam = quasiOmni ? ", quasi-omni" : ", steered";
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(1);
        CheckLayout(CreateObject<ThreeGppChannelModel>(), "CPU channel model" + beam, quasiOmni);
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(1);
        CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                    "GPU channel model" + beam,
                    quasiOmni);
        setenv("MEZ_LT_RAY", "1", 1);
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(1);
        CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                    "GPU channel model, long terms from the ray parameters" + beam,
                    quasiOmni);
        setenv("MEZ_LT_RAY", "0", 1);
    }
    // The calibration's own scale, on the device routes only: the CPU
    // references are what the layout is checked against.
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                "GPU channel model, calibration scale",
                true,
                1);
    setenv("MEZ_LT_RAY", "1", 1);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                "GPU channel model, long terms from the ray parameters, calibration scale",
                true,
                1);
    setenv("MEZ_LT_RAY", "0", 1);

    // The receivers read only after all four instants: with the suite's
    // 1 MB wave pool every earlier wave is evicted before it is read, so
    // what a receiver still holds must be saved ahead of the eviction, or it
    // is delivered as a zero channel with its interferers missing.
    m_lateRead = true;
    for (const bool ray : {false, true})
    {
        if (ray)
        {
            setenv("MEZ_LT_RAY", "1", 1);
        }
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(1);
        CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                    ray ? "GPU channel model, long terms from the ray parameters, read late"
                        : "GPU channel model, read late",
                    true);
        setenv("MEZ_LT_RAY", "0", 1);
    }
    m_lateRead = false;

    m_lostTarget = true;
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                "GPU channel model, read with a lost target",
                true);
    m_lostTarget = false;

    m_resteerBeforeEval = true;
    setenv("MEZ_LT_RAY", "1", 1);
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(),
                "GPU channel model, long terms from the ray parameters, sites re-steered before "
                "the evaluation",
                true);
    setenv("MEZ_LT_RAY", "0", 1);
    m_resteerBeforeEval = false;

    CheckEnsemble();
}

void
ThreeGppGpuMultiCellTest::CheckEnsemble()
{
    // Independent draws on the same 21 sectors and 63 terminals, with the same
    // link states, quasi-omni and steered site beams in turn: per link class,
    // the distribution of the delivered gain relative to the path loss must be
    // the same on both generators. It is what the calibration's SINR tails
    // come from, and no per-link comparison can see it.
    std::map<std::string, std::vector<double>> cpu;
    std::map<std::string, std::vector<double>> gpu;
    RngSeedManager::SetSeed(3);
    RngSeedManager::SetRun(1);
    CheckLayout(CreateObject<ThreeGppChannelModel>(), "CPU ensemble", true, 2, &cpu);
    RngSeedManager::SetSeed(3);
    RngSeedManager::SetRun(1);
    CheckLayout(CreateObject<ThreeGppChannelModelWgpuMezzanine>(), "GPU ensemble", true, 2, &gpu);
    NS_TEST_ASSERT_MSG_EQ(cpu.size(), 4u, "expected the four LOS / O2I link classes");
    for (const auto& [cls, c] : cpu)
    {
        std::vector<double> cs = c;
        std::vector<double> g = gpu[cls];
        NS_TEST_ASSERT_MSG_EQ(g.size(), cs.size(), cls << ": the classes hold other links");
        std::sort(cs.begin(), cs.end());
        std::sort(g.begin(), g.end());
        // Two-sample Kolmogorov-Smirnov distance, against the 0.1% critical
        // value for the number of distinct links (two deliveries per link).
        double ks = 0.0;
        for (size_t a = 0, b = 0; a < cs.size() && b < g.size();)
        {
            (cs[a] <= g[b]) ? ++a : ++b;
            ks = std::max(ks, std::abs(double(a) / cs.size() - double(b) / g.size()));
        }
        const double links = cs.size() / 2.0;
        const double critical = 1.95 * std::sqrt(2.0 / links);
        auto q = [](const std::vector<double>& v, double p) {
            return v[std::min(v.size() - 1, size_t(p * v.size()))];
        };
        NS_TEST_ASSERT_MSG_LT(ks,
                              critical,
                              cls << ": delivered gain relative to path loss differs, KS " << ks
                                  << " (critical " << critical << "); median " << q(g, 0.5)
                                  << " dB on the device against " << q(cs, 0.5)
                                  << " dB on the CPU, 5th percentile " << q(g, 0.05) << " against "
                                  << q(cs, 0.05));
    }
}
#endif // NS3_3GPP_GPU

#ifdef NS3_CU3GPPCHAN
/**
 * @ingroup spectrum-tests
 *
 * The CUDA generator writes each link's element matrix on the host, and a
 * host evaluation outside a channel delivery (the calibration example, a
 * radio environment map) reads it there. The model once recorded only the
 * WebGPU refresh's copies as materialised, so such an evaluation of a CUDA
 * link aborted as if its matrix lived only on the device.
 */
class ThreeGppCudaHostEvaluationTest : public TestCase
{
  public:
    ThreeGppCudaHostEvaluationTest();

  private:
    void DoRun() override;
};

ThreeGppCudaHostEvaluationTest::ThreeGppCudaHostEvaluationTest()
    : TestCase("Check host evaluations of links the CUDA generator produced")
{
}

void
ThreeGppCudaHostEvaluationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    const char* previous = std::getenv("MEZ_BACKEND");
    const std::string saved = previous ? previous : "";
    setenv("MEZ_BACKEND", "aerial", 1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    if (previous)
    {
        setenv("MEZ_BACKEND", saved.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_BACKEND");
    }

    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(3.5e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> sites;
    for (uint32_t s = 0; s < 3; ++s)
    {
        const double a = 2.0 * M_PI * s / 3.0;
        sites.push_back(makeEnd(Vector(300.0 * std::cos(a), 300.0 * std::sin(a), 25.0), 2, 2));
    }
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> terminals;
    for (uint32_t u = 0; u < 8; ++u)
    {
        const double a = 2.0 * M_PI * u / 8.0;
        const double h = (u % 2) ? 1.5 : 7.5; // some terminals on an upper floor
        terminals.push_back(makeEnd(Vector(150.0 * std::cos(a), 150.0 * std::sin(a), h), 1, 2));
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 3.5e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluate = [&](size_t s, size_t u) {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = Create<SpectrumValue>(spectrumModel);
        (*params->psd) = 1.0;
        return Sum(*spectrumLoss
                        ->CalcRxPowerSpectralDensity(params,
                                                     sites[s].first,
                                                     terminals[u].first,
                                                     sites[s].second,
                                                     terminals[u].second,
                                                     sites[s].second->GetBeamformingVector(),
                                                     terminals[u].second->GetBeamformingVector())
                        ->psd);
    };

    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (const auto& site : sites)
    {
        for (const auto& terminal : terminals)
        {
            specs.push_back({site.first, terminal.first, site.second, terminal.second});
        }
    }
    channel->PrepareLinks(specs);
    for (size_t s = 0; s < sites.size(); ++s)
    {
        for (size_t u = 0; u < terminals.size(); ++u)
        {
            evaluate(s, u);
        }
    }
    channel->EnsureBatchFresh();
    uint32_t bad = 0;
    for (size_t s = 0; s < sites.size(); ++s)
    {
        for (size_t u = 0; u < terminals.size(); ++u)
        {
            const double p = evaluate(s, u);
            bad += !(std::isfinite(p) && p > 0.0);
        }
    }
    NS_TEST_ASSERT_MSG_EQ(bad, 0, "a CUDA link evaluated on the host carried no power");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Check that the Ricean K-factor the CUDA generator publishes follows the
 * TR 38.901 UMa LOS distribution (mean 9 dB, deviation 3.5 dB). The library
 * stores K in dB, and converting it to dB a second time compressed the spread.
 */
class ThreeGppCudaKFactorTest : public TestCase
{
  public:
    ThreeGppCudaKFactorTest();

  private:
    void DoRun() override;
};

ThreeGppCudaKFactorTest::ThreeGppCudaKFactorTest()
    : TestCase("Check the K-factor distribution of links the CUDA generator produced")
{
}

void
ThreeGppCudaKFactorTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    const char* previous = std::getenv("MEZ_BACKEND");
    const std::string saved = previous ? previous : "";
    setenv("MEZ_BACKEND", "aerial", 1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    if (previous)
    {
        setenv("MEZ_BACKEND", saved.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_BACKEND");
    }

    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(4e9));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };

    // Every site draws K from its own field, and terminals within 18 m of a
    // site are always in LOS. Terminals of one site sit about 17 m apart, past
    // the 12 m correlation distance of K, so the draws are nearly independent.
    const uint32_t numSites = 30;
    const uint32_t terminalsPerSite = 4;
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> sites;
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> terminals;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t s = 0; s < numSites; ++s)
    {
        const Vector sitePos(60.0 * (s % 6), 60.0 * (s / 6), 25.0);
        sites.push_back(makeEnd(sitePos, 2, 2));
        for (uint32_t u = 0; u < terminalsPerSite; ++u)
        {
            const double a = 2.0 * M_PI * u / terminalsPerSite;
            terminals.push_back(
                makeEnd(Vector(sitePos.x + 12.0 * std::cos(a), sitePos.y + 12.0 * std::sin(a), 1.5),
                        1,
                        2));
            specs.push_back({sites.back().first,
                             terminals.back().first,
                             sites.back().second,
                             terminals.back().second});
        }
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = 4e9 + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluate = [&](const MatrixBasedChannelModel::LinkSpec& spec) {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = Create<SpectrumValue>(spectrumModel);
        (*params->psd) = 1.0;
        spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                 spec.a,
                                                 spec.b,
                                                 spec.aAntenna,
                                                 spec.bAntenna,
                                                 spec.aAntenna->GetBeamformingVector(),
                                                 spec.bAntenna->GetBeamformingVector());
    };

    channel->PrepareLinks(specs);
    for (const auto& spec : specs)
    {
        evaluate(spec);
    }
    channel->EnsureBatchFresh();
    std::vector<double> kDb;
    for (const auto& spec : specs)
    {
        evaluate(spec);
        auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(spec.a, spec.b));
        NS_TEST_ASSERT_MSG_NE(params, nullptr, "no parameters for a CUDA link");
        NS_TEST_ASSERT_MSG_EQ(params->m_losCondition,
                              ChannelCondition::LOS,
                              "a link within 18 m of its site is not in LOS");
        kDb.push_back(params->m_K_factor);
    }
    double mean = 0;
    for (const double k : kDb)
    {
        mean += k;
    }
    mean /= kDb.size();
    double var = 0;
    for (const double k : kDb)
    {
        var += (k - mean) * (k - mean);
    }
    const double sd = std::sqrt(var / (kDb.size() - 1));
    NS_TEST_EXPECT_MSG_EQ_TOL(mean, 9.0, 1.2, "K-factor mean is not that of UMa LOS");
    NS_TEST_EXPECT_MSG_EQ_TOL(sd, 3.5, 0.75, "K-factor deviation is not that of UMa LOS");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Every tap of the CUDA generator is one cluster or sub-cluster, and rotates
 * between two channel refreshes at the Doppler rate of its cluster, so that a link
 * evaluated just before a refresh resembles the channel that the refresh
 * generates. A channel held for the whole update period jumps at every refresh.
 */
class ThreeGppCudaDopplerBetweenRefreshesTest : public TestCase
{
  public:
    ThreeGppCudaDopplerBetweenRefreshesTest();

  private:
    void DoRun() override;
};

ThreeGppCudaDopplerBetweenRefreshesTest::ThreeGppCudaDopplerBetweenRefreshesTest()
    : TestCase("Check that CUDA links evolve between channel refreshes")
{
}

void
ThreeGppCudaDopplerBetweenRefreshesTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    const char* previous = std::getenv("MEZ_BACKEND");
    const std::string saved = previous ? previous : "";
    setenv("MEZ_BACKEND", "aerial", 1);
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    if (previous)
    {
        setenv("MEZ_BACKEND", saved.c_str(), 1);
    }
    else
    {
        unsetenv("MEZ_BACKEND");
    }

    const double frequency = 3.5e9;
    const Time period = MilliSeconds(4);
    auto spectrumLoss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(frequency));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue("UMa"));
    spectrumLoss->SetChannelModelAttribute("UpdatePeriod", TimeValue(period));
    spectrumLoss->SetChannelModelAttribute(
        "ChannelConditionModel",
        PointerValue(CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
            "LinkO2iConditionToAntennaHeight",
            BooleanValue(true))));

    auto makeEnd = [](const Vector& pos, const Vector& speed, uint32_t rows, uint32_t cols) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantVelocityMobilityModel>();
        mob->SetPosition(pos);
        mob->SetVelocity(speed);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < ant->GetNumElems(); ++e)
        {
            w[e] = 1.0 / std::sqrt(double(ant->GetNumElems()));
        }
        ant->SetBeamformingVector(w);
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> sites;
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> terminals;
    std::vector<MatrixBasedChannelModel::LinkSpec> specs;
    for (uint32_t s = 0; s < 3; ++s)
    {
        const double a = 2.0 * M_PI * s / 3.0;
        sites.push_back(
            makeEnd(Vector(300.0 * std::cos(a), 300.0 * std::sin(a), 25.0), Vector(), 2, 2));
    }
    // 120 km/h, about 1.6 Doppler periods within an update period
    const double speed = 120.0 / 3.6;
    for (uint32_t u = 0; u < 24; ++u)
    {
        const double a = 2.0 * M_PI * u / 24.0;
        const double heading = 2.4 * u;
        terminals.push_back(
            makeEnd(Vector(150.0 * std::cos(a), 150.0 * std::sin(a), 1.5),
                    Vector(speed * std::cos(heading), speed * std::sin(heading), 0.0),
                    1,
                    2));
    }
    for (const auto& site : sites)
    {
        for (const auto& terminal : terminals)
        {
            specs.push_back({site.first, terminal.first, site.second, terminal.second});
        }
    }

    Bands bands;
    for (uint32_t rb = 0; rb < 12; ++rb)
    {
        BandInfo bi;
        bi.fl = frequency + rb * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto evaluate = [&](const MatrixBasedChannelModel::LinkSpec& spec) {
        auto params = Create<SpectrumSignalParameters>();
        params->psd = Create<SpectrumValue>(spectrumModel);
        (*params->psd) = 1.0;
        spectrumLoss->CalcRxPowerSpectralDensity(params,
                                                 spec.a,
                                                 spec.b,
                                                 spec.aAntenna,
                                                 spec.bAntenna,
                                                 spec.aAntenna->GetBeamformingVector(),
                                                 spec.bAntenna->GetBeamformingVector());
    };

    // Frequency response of every element pair of a link at the time of the call,
    // with and without the Doppler phase accumulated since the last refresh
    const std::vector<double> tones{0.0, 7e6, 23e6, 61e6};
    using Response = std::vector<std::vector<std::complex<double>>>;
    auto response = [&](const MatrixBasedChannelModel::LinkSpec& spec, bool advance) {
        evaluate(spec);
        auto matrix = channel->GetChannel(spec.a, spec.b, spec.aAntenna, spec.bAntenna);
        auto params = channel->GetParams(spec.a, spec.b);
        auto doppler = spectrumLoss->ComputeClusterDoppler(matrix,
                                                           params,
                                                           spec.a->GetVelocity(),
                                                           spec.b->GetVelocity());
        const auto& h = matrix->m_channel;
        Response out;
        for (const double tone : tones)
        {
            std::vector<std::complex<double>> v;
            for (size_t u = 0; u < h.GetNumRows(); ++u)
            {
                for (size_t s = 0; s < h.GetNumCols(); ++s)
                {
                    std::complex<double> sum{0.0, 0.0};
                    for (size_t t = 0; t < h.GetNumPages(); ++t)
                    {
                        sum += h(u, s, t) * (advance ? doppler[t] : 1.0) *
                               std::polar(1.0, -2.0 * M_PI * tone * params->m_delay[t]);
                    }
                    v.push_back(sum);
                }
            }
            out.push_back(v);
        }
        return out;
    };
    // Mean over the tones of the normalized inner product over the element pairs
    auto coherence = [](const Response& a, const Response& b) {
        double mean = 0.0;
        for (size_t f = 0; f < a.size(); ++f)
        {
            std::complex<double> dot{0.0, 0.0};
            double pa = 0.0;
            double pb = 0.0;
            for (size_t i = 0; i < a[f].size(); ++i)
            {
                dot += std::conj(a[f][i]) * b[f][i];
                pa += std::norm(a[f][i]);
                pb += std::norm(b[f][i]);
            }
            mean += dot.real() / std::sqrt(pa * pb) / a.size();
        }
        return mean;
    };

    std::vector<Response> held;
    std::vector<Response> advanced;
    std::vector<Response> fresh;
    Simulator::Schedule(Seconds(0), [&]() {
        channel->PrepareLinks(specs);
        for (const auto& spec : specs)
        {
            evaluate(spec);
        }
        channel->EnsureBatchFresh();
        for (const auto& spec : specs)
        {
            evaluate(spec);
        }
        channel->EnsureBatchFresh();
    });
    Simulator::Schedule(period - MicroSeconds(1), [&]() {
        for (const auto& spec : specs)
        {
            held.push_back(response(spec, false));
            advanced.push_back(response(spec, true));
        }
    });
    Simulator::Schedule(period + MicroSeconds(1), [&]() {
        for (const auto& spec : specs)
        {
            fresh.push_back(response(spec, true));
        }
    });
    Simulator::Stop(period + MicroSeconds(2));
    Simulator::Run();

    double meanHeld = 0.0;
    double meanAdvanced = 0.0;
    for (size_t l = 0; l < specs.size(); ++l)
    {
        meanHeld += coherence(held[l], fresh[l]) / specs.size();
        meanAdvanced += coherence(advanced[l], fresh[l]) / specs.size();
    }
    NS_LOG_INFO("Coherence with the next refresh: held " << meanHeld << ", advanced "
                                                         << meanAdvanced);
    // The match is not exact, because the clusters drift. Rays that rotate at their
    // own rates, or clusters that share a tap, stay below 0.95.
    NS_TEST_EXPECT_MSG_GT(meanAdvanced,
                          0.98,
                          "a CUDA link does not evolve towards the channel of the next refresh");
    NS_TEST_EXPECT_MSG_LT(meanHeld, 0.5, "the terminals are too slow for this test to tell");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Without precoding, the ports of a link add without a common phase: the
 * PSD of a resource block is the power of every port product divided by
 * the transmit ports. The CUDA data plane once summed the transmit ports of
 * each receive port coherently, which keeps the mean power but makes every
 * realization fade (about 2 dB low on average, in dB) on multi-port links.
 */
class ThreeGppCudaUnprecodedPsdTest : public TestCase
{
  public:
    ThreeGppCudaUnprecodedPsdTest();

  private:
    void DoRun() override;
};

ThreeGppCudaUnprecodedPsdTest::ThreeGppCudaUnprecodedPsdTest()
    : TestCase("Check the unprecoded PSD of the CUDA data plane on multi-port links")
{
}

void
ThreeGppCudaUnprecodedPsdTest::DoRun()
{
    SlsChanCuda plane;
    if (!plane.IsReady())
    {
        return; // no CUDA device
    }
    const uint32_t nRx = 2;
    const uint32_t nTx = 4;
    const uint32_t rxtx = nRx * nTx;
    const uint32_t nClus = 3;
    const uint32_t numRb = 6;
    const uint32_t nReq = 2;

    std::vector<std::array<uint32_t, 4>> meta;
    std::vector<std::complex<float>> lt;
    std::vector<float> delay;
    std::vector<std::complex<float>> dop;
    std::vector<float> svit;
    std::vector<float> rbf(numRb);
    for (uint32_t rb = 0; rb < numRb; ++rb)
    {
        rbf[rb] = 180e3F * rb;
    }
    for (uint32_t r = 0; r < nReq; ++r)
    {
        meta.push_back(
            {r * nClus * rxtx, r * nClus, nClus | (nRx << 8) | (nTx << 16), r * numRb * rxtx});
        for (uint32_t c = 0; c < nClus; ++c)
        {
            const double d = 1e-7 * (1 + c + 2 * r);
            delay.push_back(float(std::fmod(3.5e9 * d, 1.0)));
            delay.push_back(float(d));
            dop.emplace_back(std::polar(1.0F, 0.7F * float(c + r)));
            for (uint32_t i = 0; i < rxtx; ++i)
            {
                // Port products with unrelated phases, as the beams of
                // different ports see a cluster
                lt.emplace_back(
                    std::polar(0.3F + 0.1F * float((i + c) % 3), 2.1F * float(i * (c + 1) + r)));
            }
        }
        for (uint32_t rb = 0; rb < numRb; ++rb)
        {
            svit.push_back(0.5F + 0.1F * float(rb));
        }
    }
    std::vector<std::complex<float>> h;
    std::vector<float> psd;
    NS_TEST_ASSERT_MSG_EQ(plane.deferredContract(nReq,
                                                 numRb,
                                                 rxtx,
                                                 meta,
                                                 lt,
                                                 delay,
                                                 dop,
                                                 rbf,
                                                 svit,
                                                 h,
                                                 nullptr,
                                                 false,
                                                 false,
                                                 &psd),
                          true,
                          "The CUDA deferred contraction failed");
    NS_TEST_ASSERT_MSG_EQ(psd.size(), size_t(nReq) * numRb, "One PSD value per request and RB");

    for (uint32_t r = 0; r < nReq; ++r)
    {
        for (uint32_t rb = 0; rb < numRb; ++rb)
        {
            double pw = 0.0;
            for (uint32_t i = 0; i < rxtx; ++i)
            {
                std::complex<double> acc{0.0, 0.0};
                for (uint32_t c = 0; c < nClus; ++c)
                {
                    const double cyc =
                        delay[2 * (r * nClus + c)] + rbf[rb] * delay[2 * (r * nClus + c) + 1];
                    const std::complex<double> ph = std::polar(1.0, -2.0 * M_PI * cyc);
                    acc += std::complex<double>(lt[(r * nClus + c) * rxtx + i]) * ph *
                           std::complex<double>(dop[r * nClus + c]);
                }
                pw += std::norm(acc);
            }
            const double sc = svit[r * numRb + rb];
            const double expected = pw / nTx * sc * sc;
            NS_TEST_ASSERT_MSG_EQ_TOL(psd[r * numRb + rb] / expected,
                                      1.0,
                                      1e-4,
                                      "Request " << r << " RB " << rb
                                                 << ": the unprecoded PSD must add the ports "
                                                    "without a common phase");
        }
    }
}

/**
 * @ingroup spectrum-tests
 *
 * The CUDA data plane evaluates a batch of uncached links, such as the points of a
 * radio environment map, on the channels the generator left on the device: the power
 * of every link and resource block must be that of a host evaluation of the same
 * channels. Three batches move the terminals, the last one with fewer of them.
 */
class ThreeGppCudaUncachedBatchTest : public TestCase
{
  public:
    ThreeGppCudaUncachedBatchTest();

  private:
    void DoRun() override;

    /**
     * Evaluate the three batches.
     *
     * @param plane value of MEZ_CUDA_PLANE: "1" on the device, "0" on the host
     * @return the powers of every batch
     */
    std::vector<std::vector<float>> Evaluate(const std::string& plane);
};

ThreeGppCudaUncachedBatchTest::ThreeGppCudaUncachedBatchTest()
    : TestCase("Check batches of uncached links on the CUDA data plane against the host")
{
}

std::vector<std::vector<float>>
ThreeGppCudaUncachedBatchTest::Evaluate(const std::string& plane)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    std::map<std::string, std::optional<std::string>> saved;
    for (const auto& [name, value] :
         std::map<std::string, std::string>{{"MEZ_BACKEND", "aerial"}, {"MEZ_CUDA_PLANE", plane}})
    {
        const char* previous = std::getenv(name.c_str());
        saved[name] = previous ? std::optional<std::string>(previous) : std::nullopt;
        setenv(name.c_str(), value.c_str(), 1);
    }
    auto channel = CreateObject<ThreeGppChannelModelWgpuMezzanine>();
    for (const auto& [name, value] : saved)
    {
        if (value)
        {
            setenv(name.c_str(), value->c_str(), 1);
        }
        else
        {
            unsetenv(name.c_str());
        }
    }
    channel->SetAttribute("Frequency", DoubleValue(3.5e9));
    channel->SetAttribute("Scenario", StringValue("UMa"));
    auto condition = CreateObject<ThreeGppUmaChannelConditionModel>();
    condition->AssignStreams(1);
    channel->SetAttribute("ChannelConditionModel", PointerValue(condition));

    auto makeEnd = [](uint32_t rows, uint32_t cols, uint32_t hPorts) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(rows),
                                                                  "NumColumns",
                                                                  UintegerValue(cols),
                                                                  "NumHorizontalPorts",
                                                                  UintegerValue(hPorts),
                                                                  "IsDualPolarized",
                                                                  BooleanValue(true));
        return std::make_pair(Ptr<MobilityModel>(mob), Ptr<PhasedArrayModel>(ant));
    };
    auto setBeam = [](const Ptr<PhasedArrayModel>& ant, double phase) {
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t e = 0; e < w.GetSize(); ++e)
        {
            w[e] = std::polar(1.0 / std::sqrt(double(w.GetSize())), phase * double(e));
        }
        ant->SetBeamformingVector(w);
    };
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> sites;
    for (uint32_t s = 0; s < 2; ++s)
    {
        sites.push_back(makeEnd(2, 4, 2));
        sites.back().first->SetPosition(Vector(400.0 * s, 0.0, 25.0));
        setBeam(sites.back().second, 0.4 + s);
    }
    std::vector<std::pair<Ptr<MobilityModel>, Ptr<PhasedArrayModel>>> terminals;
    for (uint32_t u = 0; u < 12; ++u)
    {
        terminals.push_back(makeEnd(1, 2, 1));
        setBeam(terminals.back().second, 0.3 * u);
    }

    SpectrumValue5MhzFactory sf;
    const auto psd = sf.CreateTxPowerSpectralDensity(0.1, 1);
    std::vector<std::vector<float>> powers;
    for (const uint32_t nTerminals : {12, 12, 7})
    {
        std::vector<ThreeGppChannelModelWgpuMezzanine::UncachedBatchLink> links;
        for (uint32_t u = 0; u < nTerminals; ++u)
        {
            const double k = double(powers.size() * terminals.size() + u);
            terminals[u].first->SetPosition(Vector(30.0 + 9.0 * k, 40.0 + 5.0 * k, 1.5));
            for (const auto& site : sites)
            {
                ThreeGppChannelModelWgpuMezzanine::UncachedBatchLink link;
                link.sMob = site.first;
                link.uMob = terminals[u].first;
                link.sAnt = site.second;
                link.uAnt = terminals[u].second;
                links.push_back(link);
            }
        }
        uint32_t numRb = 0;
        powers.push_back(channel->ComputeUncachedBatchPerRb(links, psd, numRb));
        NS_TEST_EXPECT_MSG_EQ(powers.back().size(), links.size() * numRb, "links without power");
    }
    Simulator::Destroy();
    return powers;
}

void
ThreeGppCudaUncachedBatchTest::DoRun()
{
    if (!SlsChanCuda().IsReady())
    {
        return; // no CUDA device
    }
    const auto device = Evaluate("1");
    const auto host = Evaluate("0");
    for (size_t b = 0; b < host.size(); ++b)
    {
        NS_TEST_ASSERT_MSG_EQ(device[b].size(), host[b].size(), "sizes of batch " << b);
        const float peak = *std::max_element(host[b].begin(), host[b].end());
        NS_TEST_EXPECT_MSG_GT(peak, 0.0F, "batch " << b << " has no power");
        for (size_t i = 0; i < host[b].size(); ++i)
        {
            NS_TEST_EXPECT_MSG_EQ_TOL(device[b][i],
                                      host[b][i],
                                      1e-4F * peak,
                                      "batch " << b << ", value " << i);
        }
    }
    // The second batch has the terminals of the first one at other positions
    NS_TEST_EXPECT_MSG_NE(device[0][0], device[1][0], "the channels did not change");
}
#endif // NS3_CU3GPPCHAN

/**
 * @ingroup spectrum-tests
 *
 * A channel matrix is rebuilt when its parameters are rewritten in place with
 * fewer clusters within the instant the matrix was built, as a back-end does
 * when it fills a link the CPU drew. The parameters keep their stamp and their
 * identity, so the model used to keep the matrix, with more clusters than the
 * parameters carry (numCluster <= m_alpha.size() in CalcBeamformingGain).
 */
class ThreeGppChannelParamsRewrittenInPlaceTest : public TestCase
{
  public:
    ThreeGppChannelParamsRewrittenInPlaceTest();

  private:
    void DoRun() override;
};

ThreeGppChannelParamsRewrittenInPlaceTest::ThreeGppChannelParamsRewrittenInPlaceTest()
    : TestCase("Check that a matrix follows parameters rewritten in place with fewer clusters")
{
}

void
ThreeGppChannelParamsRewrittenInPlaceTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObjectWithAttributes<ThreeGppChannelModel>(
        "Frequency",
        DoubleValue(3.5e9),
        "Scenario",
        StringValue("UMa"),
        "ChannelConditionModel",
        PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    auto makeEnd = [](const Vector& pos) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
        return std::make_pair(Ptr<MobilityModel>(mob), ant);
    };
    auto [bsMob, bsAnt] = makeEnd(Vector(0.0, 0.0, 25.0));

    struct Link
    {
        Ptr<MobilityModel> mob;
        Ptr<UniformPlanarArray> ant;
        size_t pages;
    };

    std::vector<Link> links;
    for (uint32_t u = 0; u < 20; ++u)
    {
        auto [ueMob, ueAnt] = makeEnd(Vector(50.0 + 10.0 * u, 20.0, 1.5));
        auto matrix = channel->GetChannel(bsMob, ueMob, bsAnt, ueAnt);
        links.push_back({ueMob, ueAnt, matrix->m_channel.GetNumPages()});
    }
    // A link with more clusters takes, in place, the parameters of one with fewer.
    auto longer = std::max_element(links.begin(), links.end(), [](auto& x, auto& y) {
        return x.pages < y.pages;
    });
    auto shorter = std::min_element(links.begin(), links.end(), [](auto& x, auto& y) {
        return x.pages < y.pages;
    });
    NS_TEST_ASSERT_MSG_GT(longer->pages,
                          shorter->pages,
                          "the links all have the same number of clusters");
    auto target = ConstCast<ThreeGppChannelModel::ThreeGppChannelParams>(
        DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(bsMob, longer->mob)));
    auto source = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channel->GetParams(bsMob, shorter->mob));
    const auto ids = target->m_nodeIds;
    *target = *source;
    target->m_nodeIds = ids;

    auto matrix = channel->GetChannel(bsMob, longer->mob, bsAnt, longer->ant);
    NS_TEST_EXPECT_MSG_LT_OR_EQ(matrix->m_channel.GetNumPages(),
                                target->m_alpha.size(),
                                "a matrix has more clusters than the parameters it is used with");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * A channel matrix is rebuilt when the parameters it was generated from are
 * replaced, also when the replacement happens at the instant the matrix was
 * built. The model used to compare generation times only, so parameters
 * redrawn within the same instant (a terminal seen more than a metre away by a
 * second caller) left the old matrix in place, whose cluster count no longer
 * matched the parameters: out-of-bounds reads in the beamforming gain.
 */
class ThreeGppChannelMatrixRegenerationTest : public TestCase
{
  public:
    ThreeGppChannelMatrixRegenerationTest();

  private:
    void DoRun() override;
};

ThreeGppChannelMatrixRegenerationTest::ThreeGppChannelMatrixRegenerationTest()
    : TestCase("Check that a matrix follows parameters redrawn in the same instant")
{
}

void
ThreeGppChannelMatrixRegenerationTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    auto channel = CreateObjectWithAttributes<ThreeGppChannelModel>(
        "Frequency",
        DoubleValue(3.5e9),
        "Scenario",
        StringValue("UMa"),
        "UpdatePeriod",
        TimeValue(MilliSeconds(100)),
        "ChannelConditionModel",
        PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    auto makeEnd = [](const Vector& pos) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
        return std::make_pair(Ptr<MobilityModel>(mob), ant);
    };
    auto [bsMob, bsAnt] = makeEnd(Vector(0.0, 0.0, 25.0));
    uint32_t stale = 0;
    uint32_t mismatched = 0;
    for (uint32_t u = 0; u < 20; ++u)
    {
        auto [ueMob, ueAnt] = makeEnd(Vector(50.0 + 10.0 * u, 20.0, 1.5));
        auto first = channel->GetChannel(bsMob, ueMob, bsAnt, ueAnt);
        // The same instant, the terminal 5 m further: the parameters are redrawn.
        ueMob->SetPosition(ueMob->GetPosition() + Vector(5.0, 0.0, 0.0));
        auto second = channel->GetChannel(bsMob, ueMob, bsAnt, ueAnt);
        auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channel->GetParams(bsMob, ueMob));
        stale += second == first;
        mismatched += second->m_channel.GetNumPages() > params->m_alpha.size();
    }
    NS_TEST_ASSERT_MSG_EQ(stale, 0, "a matrix outlived the parameters it was built from");
    NS_TEST_ASSERT_MSG_EQ(mismatched, 0, "a matrix has more clusters than its parameters");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * Under wraparound a link keeps one geometry whichever direction a signal
 * takes: the site stands at its image closest to the terminal, which stays
 * where its node is. The channel used to place the transmitter at its image,
 * so an uplink moved the terminal instead, the endpoint displacement of the
 * consistency procedure jumped by an inter-site distance and the link's
 * parameters were redrawn at every change of direction, and the fields sampled
 * at the terminal's position were sampled at its image.
 */
class ThreeGppWraparoundLinkGeometryTest : public TestCase
{
  public:
    ThreeGppWraparoundLinkGeometryTest();

  private:
    void DoRun() override;

    /// A phy that only receives.
    class SinkPhy : public SpectrumPhy
    {
      public:
        /**
         * Get the type ID.
         * @return the object TypeId
         */
        static TypeId GetTypeId();

        void SetDevice(Ptr<NetDevice> d) override
        {
            m_device = d;
        }

        Ptr<NetDevice> GetDevice() const override
        {
            return m_device;
        }

        void SetMobility(Ptr<MobilityModel> m) override
        {
            m_mobility = m;
        }

        Ptr<MobilityModel> GetMobility() const override
        {
            return m_mobility;
        }

        void SetChannel(Ptr<SpectrumChannel> c) override
        {
        }

        Ptr<const SpectrumModel> GetRxSpectrumModel() const override
        {
            return m_model;
        }

        Ptr<Object> GetAntenna() const override
        {
            return m_antenna;
        }

        void StartRx(Ptr<SpectrumSignalParameters> params) override
        {
            ++m_received;
        }

        Ptr<NetDevice> m_device;          ///< the device
        Ptr<MobilityModel> m_mobility;    ///< the mobility
        Ptr<const SpectrumModel> m_model; ///< the spectrum model
        Ptr<PhasedArrayModel> m_antenna;  ///< the antenna
        uint32_t m_received{0};           ///< signals delivered
    };
};

TypeId
ThreeGppWraparoundLinkGeometryTest::SinkPhy::GetTypeId()
{
    static TypeId tid = TypeId("ns3::ThreeGppWraparoundLinkGeometryTestSinkPhy")
                            .SetParent<SpectrumPhy>()
                            .SetGroupName("Spectrum");
    return tid;
}

ThreeGppWraparoundLinkGeometryTest::ThreeGppWraparoundLinkGeometryTest()
    : TestCase("Check that a wrapped link keeps one geometry in both directions")
{
}

void
ThreeGppWraparoundLinkGeometryTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    const double isd = 500.0;
    const double frequency = 3.5e9;

    // A terminal far from its site, so that the site's nearest image is not
    // the site itself.
    NodeContainer nodes;
    nodes.Create(2);
    auto siteMob = CreateObject<ConstantPositionMobilityModel>();
    siteMob->SetPosition(Vector(0.0, 0.0, 25.0));
    nodes.Get(0)->AggregateObject(siteMob);
    auto termMob = CreateObject<ConstantPositionMobilityModel>();
    termMob->SetPosition(Vector(2.0 * isd, 0.0, 1.5));
    nodes.Get(1)->AggregateObject(termMob);
    auto wrap = CreateObject<HexagonalWraparoundModel>(isd, 7);
    wrap->AddSitePosition(Vector3D(0.0, 0.0, 25.0));
    NS_TEST_ASSERT_MSG_GT(
        CalculateDistance(siteMob->GetPosition(), termMob->GetPosition()) -
            CalculateDistance(wrap->GetVirtualMobilityModel(siteMob, termMob)->GetPosition(),
                              termMob->GetPosition()),
        1.0,
        "the scenario does not exercise wraparound");

    auto channelModel = CreateObjectWithAttributes<ThreeGppChannelModel>(
        "Frequency",
        DoubleValue(frequency),
        "Scenario",
        StringValue("UMa"),
        "UpdatePeriod",
        TimeValue(MilliSeconds(100)),
        "ChannelConditionModel",
        PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));
    auto splm = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    splm->SetChannelModel(channelModel);
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->AddPhasedArraySpectrumPropagationLossModel(splm);
    channel->AggregateObject(wrap);

    Bands bands;
    for (int i = 0; i < 10; ++i)
    {
        BandInfo bi;
        bi.fl = frequency + i * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    auto spectrumModel = Create<SpectrumModel>(bands);
    auto makePhy = [&](Ptr<MobilityModel> mob) {
        auto phy = CreateObject<SinkPhy>();
        phy->m_mobility = mob;
        phy->m_model = spectrumModel;
        phy->m_antenna = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                        UintegerValue(2),
                                                                        "NumColumns",
                                                                        UintegerValue(2));
        PhasedArrayModel::ComplexVector w(phy->m_antenna->GetNumElems());
        for (size_t i = 0; i < w.GetSize(); ++i)
        {
            w[i] = 1.0 / std::sqrt(static_cast<double>(w.GetSize()));
        }
        phy->m_antenna->SetBeamformingVector(w);
        channel->AddRx(phy);
        return phy;
    };
    auto sitePhy = makePhy(siteMob);
    auto termPhy = makePhy(termMob);
    auto send = [&](Ptr<SinkPhy> from) {
        auto p = Create<SpectrumSignalParameters>();
        p->psd = Create<SpectrumValue>(spectrumModel);
        (*p->psd) = 1e-9;
        p->duration = MicroSeconds(100);
        p->txPhy = from;
        channel->StartTx(p);
    };

    Ptr<const MatrixBasedChannelModel::ChannelParams> afterDownlink;
    Simulator::Schedule(Seconds(1.0), [&]() { send(sitePhy); });
    Simulator::Schedule(Seconds(1.001),
                        [&]() { afterDownlink = channelModel->GetParams(siteMob, termMob); });
    Simulator::Schedule(Seconds(1.002), [&]() { send(termPhy); });
    Simulator::Stop(Seconds(1.01));
    Simulator::Run();

    NS_TEST_ASSERT_MSG_EQ(termPhy->m_received, 1, "the downlink was not delivered");
    NS_TEST_ASSERT_MSG_EQ(sitePhy->m_received, 1, "the uplink was not delivered");
    NS_TEST_ASSERT_MSG_NE(afterDownlink, nullptr, "the downlink produced no channel parameters");
    auto afterUplink = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
        channelModel->GetParams(siteMob, termMob));
    NS_TEST_ASSERT_MSG_EQ(afterUplink,
                          afterDownlink,
                          "the uplink redrew the parameters of the link");
    // The site has the lower node id, so the terminal is the second endpoint.
    NS_TEST_ASSERT_MSG_LT(
        CalculateDistance(afterUplink->m_lastPositionSecond, termMob->GetPosition()),
        1e-6,
        "the terminal was not evaluated at its own position");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * A wave of requests is evaluated as the per-request path would evaluate each
 * of them, also for a subclass that changes the per-link evaluation. The wave
 * path used to resolve and contract links itself, so a subclass overriding
 * DoCalcRxPowerSpectralDensity (a distance cut, for instance) was bypassed and
 * the links it removes were delivered at full power.
 */
class ThreeGppWaveSubclassTest : public TestCase
{
  public:
    ThreeGppWaveSubclassTest();

  private:
    void DoRun() override;

    /// A loss model that removes every link through the per-link evaluation.
    class ZeroingModel : public ThreeGppSpectrumPropagationLossModel
    {
      private:
        Ptr<SpectrumSignalParameters> DoCalcRxPowerSpectralDensity(
            Ptr<const SpectrumSignalParameters> params,
            Ptr<const MobilityModel> a,
            Ptr<const MobilityModel> b,
            Ptr<const PhasedArrayModel> aPhasedArrayModel,
            Ptr<const PhasedArrayModel> bPhasedArrayModel,
            const PhasedArrayModel::ComplexVector& aBeamformingVector,
            const PhasedArrayModel::ComplexVector& bBeamformingVector) const override
        {
            auto rx = params->Copy();
            *(rx->psd) = 0.0;
            return rx;
        }
    };

    /**
     * Evaluate one link as a wave of one request.
     * @param model the loss model
     * @return the received power
     */
    double Evaluate(Ptr<ThreeGppSpectrumPropagationLossModel> model);
};

ThreeGppWaveSubclassTest::ThreeGppWaveSubclassTest()
    : TestCase("Check that a wave honours a subclass's per-link evaluation")
{
}

double
ThreeGppWaveSubclassTest::Evaluate(Ptr<ThreeGppSpectrumPropagationLossModel> model)
{
    model->SetChannelModel(CreateObjectWithAttributes<ThreeGppChannelModel>(
        "Frequency",
        DoubleValue(3.5e9),
        "Scenario",
        StringValue("UMa"),
        "ChannelConditionModel",
        PointerValue(CreateObject<AlwaysLosChannelConditionModel>())));
    auto makeEnd = [](const Vector& pos) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(pos);
        node->AggregateObject(mob);
        return mob;
    };
    auto makeAnt = []() {
        auto ant = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                  UintegerValue(2),
                                                                  "NumColumns",
                                                                  UintegerValue(2));
        PhasedArrayModel::ComplexVector w(ant->GetNumElems());
        for (size_t i = 0; i < w.GetSize(); ++i)
        {
            w[i] = 1.0 / std::sqrt(static_cast<double>(w.GetSize()));
        }
        ant->SetBeamformingVector(w);
        return ant;
    };
    Bands bands;
    for (int i = 0; i < 10; ++i)
    {
        BandInfo bi;
        bi.fl = 3.5e9 + i * 180e3;
        bi.fc = bi.fl + 90e3;
        bi.fh = bi.fl + 180e3;
        bands.push_back(bi);
    }
    ChannelEvalRequest req;
    req.params = Create<SpectrumSignalParameters>();
    req.params->psd = Create<SpectrumValue>(Create<SpectrumModel>(bands));
    *(req.params->psd) = 1.0;
    req.txMobility = makeEnd(Vector(0.0, 0.0, 25.0));
    req.rxMobility = makeEnd(Vector(100.0, 0.0, 1.5));
    auto txAnt = makeAnt();
    auto rxAnt = makeAnt();
    req.txAntenna = txAnt;
    req.rxAntenna = rxAnt;
    req.txBeamformingVector =
        std::make_shared<const PhasedArrayModel::ComplexVector>(txAnt->GetBeamformingVector());
    req.rxBeamformingVector =
        std::make_shared<const PhasedArrayModel::ComplexVector>(rxAnt->GetBeamformingVector());
    std::vector<ChannelEvalRequest> wave{req};
    model->CalcRxPowerSpectralDensityBatch(wave);
    return Sum(*wave[0].params->psd);
}

void
ThreeGppWaveSubclassTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);
    NS_TEST_ASSERT_MSG_GT(Evaluate(CreateObject<ThreeGppSpectrumPropagationLossModel>()),
                          0.0,
                          "the base model delivered no power, the test is blind");
    NS_TEST_ASSERT_MSG_EQ(Evaluate(CreateObject<ZeroingModel>()),
                          0.0,
                          "a wave bypassed the subclass's per-link evaluation");
    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * The UMa NLOS and O2I zenith offset of departure, TR 38.901 Table 7.5-7,
 * carries a terminal-height term inside the exponent. The term vanishes for a
 * terminal at 1.5 m, so the test also places the terminal on an upper floor.
 */
class ThreeGppUmaZodOffsetTest : public TestCase
{
  public:
    ThreeGppUmaZodOffsetTest();

  private:
    void DoRun() override;
};

ThreeGppUmaZodOffsetTest::ThreeGppUmaZodOffsetTest()
    : TestCase("Check the terminal-height term of the UMa ZOD offset")
{
}

void
ThreeGppUmaZodOffsetTest::DoRun()
{
    // Above 6 GHz, where TR 38.901 evaluates the frequency terms at fc itself.
    const double fcGHz = 7.0;
    auto model = CreateObjectWithAttributes<ThreeGppChannelModel>("Frequency",
                                                                  DoubleValue(fcGHz * 1e9),
                                                                  "Scenario",
                                                                  StringValue("UMa"));
    auto bs = CreateObject<ConstantPositionMobilityModel>();
    bs->SetPosition(Vector(0.0, 0.0, 25.0));
    auto ut = CreateObject<ConstantPositionMobilityModel>();

    const double d2D = 200.0;
    const double afc = 0.208 * std::log10(fcGHz) - 0.782;
    const double bfc = 25.0;
    const double cfc = -0.13 * std::log10(fcGHz) + 2.03;
    const double efc = 7.66 * std::log10(fcGHz) - 5.96;
    for (double hUT : {1.5, 10.5, 22.5})
    {
        ut->SetPosition(Vector(d2D, 0.0, hUT));
        const double expected =
            efc - std::pow(10.0, afc * std::log10(std::max(bfc, d2D)) + cfc - 0.07 * (hUT - 1.5));
        for (auto o2i : {ChannelCondition::O2O, ChannelCondition::O2I})
        {
            auto cond = CreateObject<ChannelCondition>(ChannelCondition::NLOS, o2i);
            auto table = model->GetThreeGppTable(bs, ut, cond);
            NS_TEST_ASSERT_MSG_EQ_TOL(table->m_offsetZOD,
                                      expected,
                                      1e-9,
                                      "UMa ZOD offset at hUT " << hUT << " m");
        }
    }
}

/**
 * @ingroup spectrum-tests
 *
 * Test that the RMa ZOD offset of TR 38.901 Table 7.5-9, given through
 * arctangents, is converted from radians to degrees, as required by
 * Equation 7.5-19, for the NLOS and O2I links.
 */
class ThreeGppRmaZodOffsetTest : public TestCase
{
  public:
    ThreeGppRmaZodOffsetTest()
        : TestCase("Check the unit of the RMa ZOD offset")
    {
    }

  private:
    void DoRun() override
    {
        auto channelModel = CreateObject<ThreeGppChannelModel>();
        channelModel->SetAttribute("Frequency", DoubleValue(3.5e9));
        channelModel->SetAttribute("Scenario", StringValue("RMa"));
        channelModel->SetAttribute("ChannelConditionModel",
                                   PointerValue(CreateObject<AlwaysLosChannelConditionModel>()));

        NodeContainer nodes(2);
        auto siteMob = CreateObject<ConstantPositionMobilityModel>();
        siteMob->SetPosition(Vector(0, 0, 35));
        auto utMob = CreateObject<ConstantPositionMobilityModel>();
        utMob->SetPosition(Vector(500, 0, 1.5));
        nodes.Get(0)->AggregateObject(siteMob);
        nodes.Get(1)->AggregateObject(utMob);

        const double expectedDeg = (std::atan((35 - 3.5) / 500.0) - std::atan((35 - 1.5) / 500.0)) *
                                   180 / M_PI; // about -0.23 degrees
        for (auto o2i : {ChannelCondition::O2O, ChannelCondition::O2I})
        {
            auto cond = CreateObject<ChannelCondition>(ChannelCondition::NLOS, o2i);
            NS_TEST_EXPECT_MSG_EQ_TOL(
                channelModel->GetThreeGppTable(siteMob, utMob, cond)->m_offsetZOD,
                expectedDeg,
                1e-9,
                "The RMa ZOD offset should be in degrees");
        }
        Simulator::Destroy();
    }
};

/**
 * @ingroup spectrum-tests
 *
 * Test the K-factor of indoor LOS links. The LOS and O2I states are drawn
 * independently, so an indoor link can be LOS. Scenarios without an O2I column
 * in TR 38.901 Table 7.5-6, such as V2V-Urban, load the LOS column for it, so
 * the K-factor of such a link must be drawn.
 */
class ThreeGppIndoorLosLspOrderingTest : public TestCase
{
  public:
    ThreeGppIndoorLosLspOrderingTest()
        : TestCase("Check the K-factor of indoor LOS links without an O2I column")
    {
    }

  private:
    void DoRun() override;
};

void
ThreeGppIndoorLosLspOrderingTest::DoRun()
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    // Every link is O2I, and LOS below the 18 m breakpoint of the UMa LOS probability.
    Ptr<ChannelConditionModel> condModel = CreateObject<ThreeGppUmaChannelConditionModel>();
    condModel->SetAttribute("O2iThreshold", DoubleValue(1.0));

    Ptr<ThreeGppChannelModel> channelModel = CreateObject<ThreeGppChannelModel>();
    channelModel->SetAttribute("Frequency", DoubleValue(5.9e9));
    channelModel->SetAttribute("Scenario", StringValue("V2V-Urban"));
    channelModel->SetAttribute("ChannelConditionModel", PointerValue(condModel));

    auto makeAntenna = []() {
        return CreateObjectWithAttributes<UniformPlanarArray>(
            "NumColumns",
            UintegerValue(1),
            "NumRows",
            UintegerValue(1),
            "AntennaElement",
            PointerValue(CreateObject<IsotropicAntennaModel>()));
    };

    constexpr uint32_t nUes = 8;
    NodeContainer nodes;
    nodes.Create(1 + nUes);
    Ptr<MobilityModel> txMob = CreateObject<ConstantPositionMobilityModel>();
    txMob->SetPosition(Vector(0.0, 0.0, 1.5));
    nodes.Get(0)->AggregateObject(txMob);
    Ptr<PhasedArrayModel> txAntenna = makeAntenna();

    bool anyKFactor = false;
    for (uint32_t i = 0; i < nUes; i++)
    {
        Ptr<MobilityModel> rxMob = CreateObject<ConstantPositionMobilityModel>();
        rxMob->SetPosition(Vector(5.0 + i, 2.0, 1.5));
        nodes.Get(1 + i)->AggregateObject(rxMob);
        channelModel->GetChannel(txMob, rxMob, txAntenna, makeAntenna());
        const auto params = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
            channelModel->GetParams(txMob, rxMob));
        NS_TEST_ASSERT_MSG_NE(params, nullptr, "Channel params not found for generated link");
        NS_TEST_ASSERT_MSG_EQ(params->m_losCondition,
                              ChannelCondition::LOS,
                              "The link should be LOS");
        NS_TEST_ASSERT_MSG_EQ(params->m_o2iCondition,
                              ChannelCondition::O2I,
                              "The link should be O2I");
        anyKFactor |= params->m_K_factor != 0.0;
    }
    NS_TEST_ASSERT_MSG_EQ(anyKFactor,
                          true,
                          "The K-factor of indoor LOS links must be drawn from the LOS column");

    Simulator::Destroy();
}

/**
 * @ingroup spectrum-tests
 *
 * A signal reaches its receiver in the receiver's node context, whichever
 * delivery route the channel takes. The hooked route evaluates every receiver
 * of a transmission at StartTx, in the transmitter's context, and used to
 * schedule the deliveries in that context too.
 */
class MultiModelSpectrumChannelRxContextTest : public TestCase
{
  public:
    MultiModelSpectrumChannelRxContextTest();

  private:
    void DoRun() override;
};

MultiModelSpectrumChannelRxContextTest::MultiModelSpectrumChannelRxContextTest()
    : TestCase("A signal reaches its receiver in the receiver's node context")
{
}

void
MultiModelSpectrumChannelRxContextTest::DoRun()
{
    NodeContainer nodes;
    nodes.Create(2);
    for (uint32_t i = 0; i < nodes.GetN(); ++i)
    {
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(Vector(5.0 * i, 0.0, 0.0));
        nodes.Get(i)->AggregateObject(mob);
    }

    SpectrumChannelHelper channelHelper;
    channelHelper.SetChannel("ns3::MultiModelSpectrumChannel");
    channelHelper.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    Ptr<SpectrumChannel> channel = channelHelper.Create();

    SpectrumValue5MhzFactory sf;
    AdhocAlohaNoackIdealPhyHelper deviceHelper;
    deviceHelper.SetChannel(channel);
    deviceHelper.SetTxPowerSpectralDensity(sf.CreateTxPowerSpectralDensity(0.1, 1));
    deviceHelper.SetNoisePowerSpectralDensity(sf.CreateConstant(1e-20));
    NetDeviceContainer devices = deviceHelper.Install(nodes);

    std::vector<std::pair<uint32_t, uint32_t>> starts; // (receiver node, context)
    auto rxDevice = DynamicCast<AlohaNoackNetDevice>(devices.Get(1));
    auto rxPhy = DynamicCast<HalfDuplexIdealPhy>(rxDevice->GetPhy());
    rxPhy->TraceConnectWithoutContext(
        "RxStart",
        Callback<void, Ptr<const Packet>>(
            [&starts](Ptr<const Packet>) { starts.emplace_back(1, Simulator::GetContext()); }));

    Simulator::ScheduleWithContext(nodes.Get(0)->GetId(), MilliSeconds(1), [&devices]() {
        devices.Get(0)->Send(Create<Packet>(100), devices.Get(1)->GetAddress(), 1);
    });
    Simulator::Stop(MilliSeconds(10));
    Simulator::Run();
    Simulator::Destroy();

    NS_TEST_ASSERT_MSG_EQ(starts.size(), 1, "the receiver did not see the signal");
    NS_TEST_EXPECT_MSG_EQ(starts[0].second,
                          nodes.Get(starts[0].first)->GetId(),
                          "the signal arrived in another node's context");
}

/**
 * @ingroup spectrum-tests
 *
 * Test suite for the ThreeGppChannelModel class
 */
class ThreeGppChannelTestSuite : public TestSuite
{
  public:
    /**
     * Constructor
     */
    ThreeGppChannelTestSuite();

  private:
    /**
     * Select the device route the GPU tests check. The knobs are set here
     * rather than in the constructor, which every suite of a test runner
     * process constructs: there they leaked into the other suites.
     */
    void DoSetup() override;
};

void
ThreeGppChannelTestSuite::DoSetup()
{
#ifdef NS3_3GPP_GPU
    // The device publishes its per-ray angles, cross-polarisation ratios and
    // initial phases only on request; the CPU replay of a device realization
    // needs all of them, and the back-end reads the flag once. (MEZ_DIAG_H
    // would publish them too, but it also turns the deferred delivery off,
    // which is the route the tests are here to check.)
    setenv("MEZ_PUBLISH_RAYS", "1", 0);
    // A small resident wave pool, so that the device evicts waves while
    // receivers still hold their matrices (the multi-cell test reads late).
    setenv("MEZ_DH_POOL_MB", "1", 0);
    // The device serves long terms from its ray parameters by default; the
    // legs not named after the rays check the host long-term route, which
    // every request the ray route declines takes.
    setenv("MEZ_LT_RAY", "0", 0);
    // The rest of the default device route (what MEZ_USE_GPU=1 turns on, read
    // too early for a suite to set): matrices delivered through the channel's
    // waves stay on the device until a receiver reads them.
    for (const char* knob : {"MEZ_CHANNEL_HOOK",
                             "MEZ_WAVE",
                             "MEZ_DEFER_H",
                             "MEZ_H_RESIDENT",
                             "MEZ_LT_RESIDENT",
                             "MEZ_PSD_KERNEL"})
    {
        setenv(knob, "1", 0);
    }
    setenv("MEZ_DH_POOL", "3", 0);
    setenv("MEZ_DH_NOZERO", "1", 0);
#endif
}

ThreeGppChannelTestSuite::ThreeGppChannelTestSuite()
    : TestSuite("three-gpp-channel", Type::UNIT)
{
    AddTestCase(new ThreeGppDopplerContinuityTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppDopplerContinuityTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppReverseDopplerTest(), TestCase::Duration::QUICK);
    // First: the port-to-element contract every ported evaluation, on the CPU
    // or on a device, is checked against further down.
    AddTestCase(new ThreeGppCalcLongTermPortOffsetTest(), TestCase::Duration::QUICK);
    AddTestCase(new MultiModelSpectrumChannelRxContextTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppLongTermCacheRefillTest(), TestCase::Duration::QUICK);
#ifdef NS3_3GPP_GPU
    AddTestCase(new ThreeGppGpuElementPatternTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuMixedElementTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuReverseLinkTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuDeliveredPowerTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuRbLayoutTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuStorageBindingCapTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuPortMappingTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuMultiCellTest(), TestCase::Duration::QUICK);
    for (const char* scenario : {"UMa", "RMa", "UMi-StreetCanyon", "InH-OfficeOpen"})
    {
        AddTestCase(new ThreeGppGpuElementExactnessTest(scenario), TestCase::Duration::QUICK);
    }
    AddTestCase(new ThreeGppGpuLargeScaleFieldTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuLargeScaleCorrelationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuRayCouplingTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuRayCouplingTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuWraparoundTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuCachedLongTermBeamTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuDeviceErrorTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuStaticTerminalTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuRefreshAtEvaluationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuGridResizeTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuHostUpdateShapeTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuSubClusterDelayTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuSharedSiteFieldTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuStableFieldTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuContinuousFieldTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuFieldExtentTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuSmallScaleFieldTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuClusterAngleSignTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuClusterAngleSignTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuUnusedSlotTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuSparseTableTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuMovingTransmitterTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuLosDriftTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuHostMatrixWithoutHookTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuMatrixRegistrationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuOnDemandHostMatrixTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuDeviceBeamSweepTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuLargeBeamSweepTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuPortSweepTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuWaveSplitTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuPrecodedCovarianceTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuSubWaveTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppGpuIdleWaveReleaseTest(), TestCase::Duration::QUICK);
#endif
#ifdef NS3_CU3GPPCHAN
    AddTestCase(new ThreeGppCudaHostEvaluationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppCudaKFactorTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppCudaDopplerBetweenRefreshesTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppCudaUncachedBatchTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppCudaUnprecodedPsdTest(), TestCase::Duration::QUICK);
#endif
    AddTestCase(new ThreeGppBeamChangeInFlightTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelWrapAnglesTest(), TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::LOS, 30, 4e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::NLOS, 30, 4e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::LOS, 30, 30e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::NLOS, 30, 30e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::LOS, 10, 30e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::NLOS, 10, 30e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::LOS, 10, 4e9),
        TestCase::Duration::QUICK);
    AddTestCase(
        new ThreeGppChannelConsistencyTest(ChannelCondition::LosConditionValue::NLOS, 10, 4e9),
        TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppRayShiftTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppRayShiftTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppDualPolarizedReciprocityTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppDualPolarizedReciprocityTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppProcedureALosTrackingTest, TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppUpdateContinuityTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppUpdateContinuityTest(false), TestCase::Duration::QUICK);

    AddTestCase(new ThreeGppChannelMatrixComputationTest(2, 2, 1, 1), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixComputationTest(2, 2, 1, 1, true),
                TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixComputationTest(4, 2, 2, 2, true),
                TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelReciprocityTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelReciprocityTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelReciprocityTest(false, true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelReciprocityTest(true, true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixComputationTest(4, 2, 1, 1), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixComputationTest(2, 2, 2, 2), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixComputationTest(4, 4, 2, 2), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixComputationTest(4, 2, 2, 1), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixUpdateTest(2, 4, 1, 1), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixUpdateTest(2, 2, 1, 1), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixUpdateTest(2, 4, 2, 2), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixUpdateTest(2, 2, 2, 2), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppAntennaSetupChangedTest(), TestCase::Duration::QUICK);
    using LbConfig = ThreeGppLargeBandwidthModelingTest::Config;
    // Single-element arrays: the bandwidth term alone sets the ray count.
    AddTestCase(new ThreeGppLargeBandwidthModelingTest(LbConfig{.expectedRaysBw = 24}),
                TestCase::Duration::QUICK);
    // Below the lower bound of 20 rays of (7.6-8).
    AddTestCase(new ThreeGppLargeBandwidthModelingTest(LbConfig{.expectedRaysBw = 8}),
                TestCase::Duration::QUICK);
    // MaxRaysPerCluster caps the count below the lower bound.
    AddTestCase(new ThreeGppLargeBandwidthModelingTest(
                    LbConfig{.expectedRaysBw = 24, .maxRaysPerCluster = 10}),
                TestCase::Duration::QUICK);
    // A 64-element row triples the count through the horizontal aperture term.
    AddTestCase(
        new ThreeGppLargeBandwidthModelingTest(LbConfig{.columns = 64, .expectedRaysBw = 8}),
        TestCase::Duration::QUICK);
    // A 64-element column tilted by 60 degrees keeps a zero horizontal aperture in
    // the panel frame, so the count stays at the lower bound (a global-frame
    // horizontal extent would triple the bandwidth term instead).
    AddTestCase(new ThreeGppLargeBandwidthModelingTest(
                    LbConfig{.rows = 64, .downtiltDeg = 60.0, .expectedRaysBw = 12}),
                TestCase::Duration::QUICK);
    // UMa NLOS has 20 clusters: the 400 taps of the lower bound exceed 8-bit
    // cluster indexing.
    AddTestCase(
        new ThreeGppLargeBandwidthModelingTest(LbConfig{.scenario = "UMa", .expectedRaysBw = 8}),
        TestCase::Duration::QUICK);
    // The aperture term uses the maximum over both ends, so the same array at the
    // rx end gives the same count.
    AddTestCase(new ThreeGppLargeBandwidthModelingTest(
                    LbConfig{.columns = 64, .expectedRaysBw = 8, .largeArrayAtRx = true}),
                TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppInterUeSpatialConsistencyTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppShadowFadingLspCorrelationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppFloorSpatialConsistencyTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppIndoorLosLspOrderingTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppRmaZodOffsetTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppUmaZodOffsetTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppSubClusterMappingTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppLosBlockageAttenuationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppXprDistributionTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppClusterAngleSignTest(false), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppClusterAngleSignTest(true), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppNlosBeamSymmetryTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelMatrixRegenerationTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppChannelParamsRewrittenInPlaceTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppWraparoundLinkGeometryTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppWaveSubclassTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppSpectrumPropagationLossModelTest(4, 4, 1, 1),
                TestCase::Duration::QUICK);

    AddTestCase(new ThreeGppSpectrumPropagationLossModelTest(4, 4, 2, 2),
                TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppSpectrumPropagationLossModelTest(4, 2, 2, 2),
                TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppSpectrumPropagationLossModelTest(4, 2, 2, 1),
                TestCase::Duration::QUICK);

    AddTestCase(new ThreeGppCalcLongTermMultiPortTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppReversedDirectionFieldPatternTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppBeamformingDirectionTest(), TestCase::Duration::QUICK);
    AddTestCase(new ThreeGppUnprecodedMultiPortPsdTest(), TestCase::Duration::QUICK);

    /**
     *  The TX and RX antennas are configured face-to-face.
     *  When polarization slant angles are 0 and 0 at TX and RX,
     *  we expect the strongest cluster to be similar to the following matrix:
     *   (5.9,0) (5.9,0) (0,0)     (0,0)
     *   (5.9,0) (5.9,0) (0,0)     (0,0)
     *   (0,0)   (0,0)   (-5.8,)   (-5.8,0)
     *   (0,0)   (0,0)   (-5.8,0)  (-5.8,0)
     */

    std::valarray<std::complex<double>> testChannel1 =
        {5.9, 5.9, 0, 0, 5.9, 5.9, 0, 0, 0, 0, -5.8, -5.8, 0, 0, -5.8, -5.8};
    AddTestCase(new ThreeGppMimoPolarizationTest("Face-to-face. 0 and 0 pol. slant angles.",
                                                 Vector{0, 0, 3},
                                                 MimoPolarizationAntennaParams(false, 0, 0),
                                                 Vector{9, 0, 3},
                                                 MimoPolarizationAntennaParams(false, 0, M_PI),
                                                 testChannel1,
                                                 0.9),
                TestCase::Duration::QUICK);

    /**
     *  The TX and RX antennas are configured face-to-face.
     *  When polarization slant angles are 30 and 0 at TX and RX,
     *  we expect the strongest cluster to be similar to the following matrix:
     *   (5,0)   (5,0)   (3,0)   (3,0)
     *   (5,0)   (5,0)   (3,0)   (3,0)
     *   (3,0)   (3,0)   (-5,0)  (-5,0)
     *   (3,0)   (3,0)   (-5,0)  (-5,0)
     */

    AddTestCase(
        new ThreeGppMimoPolarizationTest("Face-to-face. 30 and 0 pol. slant angles.",
                                         Vector{0, 0, 3},
                                         MimoPolarizationAntennaParams(false, M_PI / 6, 0),
                                         Vector{6, 0, 3},
                                         MimoPolarizationAntennaParams(false, 0, M_PI),
                                         {5, 5, 3, 3, 5, 5, 3, 3, 3, 3, -5, -5, 3, 3, -5, -5},
                                         0.8),
        TestCase::Duration::QUICK);

    /**
     *  The TX and RX antennas are configured face-to-face.
     *  When polarization slant angles are 45 and 0 at TX and RX,
     *  we expect the strongest cluster to be similar to the following matrix:
     *  (4,0)  (4,0)  (4,0)  (4,0)
     *  (4,0)  (4,0)  (4,0)  (4,0)
     *  (4,0)  (4,0)  (4,0)  (4,0)
     *  (4,0)  (4,0)  (4,0)  (4,0)
     */

    AddTestCase(
        new ThreeGppMimoPolarizationTest("Face-to-face. 45 and 0 pol. slant angles.",
                                         Vector{0, 0, 3},
                                         MimoPolarizationAntennaParams(false, M_PI / 4, 0),
                                         Vector{6, 0, 3},
                                         MimoPolarizationAntennaParams(false, 0, M_PI),
                                         {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, -4, -4, 4, 4, -4, -4},
                                         0.7),
        TestCase::Duration::QUICK);

    /**
     *  The TX and RX antennas are configured face-to-face.
     *  When polarization slant angles are 45 and 0 at TX and RX,
     *  we expect the strongest cluster to be similar to the following matrix:
     *  (0,0)  (0,0)  (5.9,0)  (5.9,0)
     *  (0,0)  (0,0)  (5.9,0)  (5.9,0)
     *  (5.8,0)  (5.8,0)  (0,0)  (0,0)
     *  (5.8,0)  (5.8,0)  (0,0)  (0,0)
     */

    AddTestCase(new ThreeGppMimoPolarizationTest(
                    "Face-to-face. 90 and 0 pol. slant angles.",
                    Vector{0, 0, 3},
                    MimoPolarizationAntennaParams(false, M_PI / 2, 0),
                    Vector{6, 0, 3},
                    MimoPolarizationAntennaParams(false, 0, M_PI),
                    {0, 0, 5.8, 5.8, 0, 0, 5.8, 5.8, 5.9, 5.9, 0, 0, 5.9, 5.9, 0, 0},
                    0.9),
                TestCase::Duration::QUICK);

    /**
     *  The TX and RX antennas are face to face. We test the configuration of
     *  the bearing angle along with the configuration of the different position
     *  of the RX antenna, and the bearing angles.
     *  When polarization slant angles are 0 and 0 at TX and RX,
     *  we expect the strongest cluster to be similar to the following matrix:
     *   (5.9,0) (5.9,0) (0,0)     (0,0)
     *   (5.9,0) (5.9,0) (0,0)     (0,0)
     *   (0,0)   (0,0)   (-5.8,)   (-5.8,0)
     *   (0,0)   (0,0)   (-5.8,0)  (-5.8,0)
     *  Notice that we expect almost the same matrix as in the first case in
     *  which
     */

    AddTestCase(
        new ThreeGppMimoPolarizationTest("Face-to-face. Different positions. Different bearing "
                                         "angles. 0 and 0 pol. slant angles.",
                                         Vector{0, 0, 3},
                                         MimoPolarizationAntennaParams(false, 0, M_PI / 4),
                                         Vector{6.363961031, 6.363961031, 3},
                                         MimoPolarizationAntennaParams(false, 0, -(M_PI / 4) * 3),
                                         testChannel1,
                                         0.9),
        TestCase::Duration::QUICK);

    /**
     *  The TX and RX antenna have different height.
     *  Bearing angle is configured to point one toward the other.
     *  When polarization slant angles are 0 and 0 at TX and RX,
     *  we expect the strongest cluster to be similar to the following matrix:
     *   (2.7,-4.7)  (2.7,-4.7)   (0,0)     (0,0)
     *   (2.7,-4.7)  (2.7,-4.7)   (0,0)     (0,0)
     *   (0,0)   (0,0)    (-2.6,4.4)    (-2.6,4.4)
     *   (0,0)   (0,0)    (-2.6,4.4)    (-2.6,4.4)
     */
    AddTestCase(new ThreeGppMimoPolarizationTest(
                    "Not face-to-face. Different heights. 0 and 0 pol. slant angles.",
                    Vector{0, 0, 10},
                    MimoPolarizationAntennaParams(false, 0, 0),
                    Vector{30, 0, 3},
                    MimoPolarizationAntennaParams(false, 0, M_PI),
                    {{2.7, -4.7},
                     {2.7, -4.7},
                     0,
                     0,
                     {2.7, -4.7},
                     {2.7, -4.7},
                     0,
                     0,
                     0,
                     0,
                     {-2.6, 4.4},
                     {-2.6, 4.4},
                     0,
                     0,
                     {-2.6, 4.4},
                     {-2.6, 4.4}},
                    0.5),
                TestCase::Duration::QUICK);
}

/// Static variable for test initialization
static ThreeGppChannelTestSuite myTestSuite;

/**
 * @ingroup spectrum-tests
 *
 * Host evaluations inside the channel's own delivery, without the device knobs
 * that the three-gpp-channel suite sets for its device route: the reduction
 * straight to the PSD runs only when no PSD kernel takes it over.
 */
class ThreeGppHostDeliveryTestSuite : public TestSuite
{
  public:
    ThreeGppHostDeliveryTestSuite()
        : TestSuite("three-gpp-channel-host-delivery", Type::UNIT)
    {
        AddTestCase(new ThreeGppDeclinedDeferralTest(), TestCase::Duration::QUICK);
    }

  private:
    void DoSetup() override
    {
        unsetenv("MEZ_PSD_KERNEL");
    }
};

/// Static variable for test initialization
static ThreeGppHostDeliveryTestSuite g_threeGppHostDeliveryTestSuite;
