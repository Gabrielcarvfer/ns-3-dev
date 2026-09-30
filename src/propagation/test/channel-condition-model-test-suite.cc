/*
 * Copyright (c) 2019 SIGNET Lab, Department of Information Engineering,
 * University of Padova
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "ns3/abort.h"
#include "ns3/boolean.h"
#include "ns3/channel-condition-model.h"
#include "ns3/config.h"
#include "ns3/constant-position-mobility-model.h"
#include "ns3/double.h"
#include "ns3/log.h"
#include "ns3/node-container.h"
#include "ns3/node.h"
#include "ns3/pointer.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/test.h"
#include "ns3/three-gpp-propagation-loss-model.h"

#include <cmath>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("ChannelConditionModelsTest");

/**
 * @ingroup propagation-tests
 *
 * Test case for the 3GPP channel condition models. It determines the
 * channel condition multiple times, estimates the LOS probability and
 * compares it with the value given by the formulas in 3GPP TR 38.901,
 * Table Table 7.4.2-1.
 */
class ThreeGppChannelConditionModelTestCase : public TestCase
{
  public:
    /**
     * Constructor
     */
    ThreeGppChannelConditionModelTestCase();

    /**
     * Destructor
     */
    ~ThreeGppChannelConditionModelTestCase() override;

  private:
    /**
     * Builds the simulation scenario and perform the tests
     */
    void DoRun() override;

    /**
     * Evaluates the channel condition between two nodes by calling the method
     * GetChannelCondition on m_condModel. If the channel condition is LOS it
     * increments m_numLos
     * @param a the mobility model of the first node
     * @param b the mobility model of the second node
     */
    void EvaluateChannelCondition(Ptr<MobilityModel> a, Ptr<MobilityModel> b);

    /**
     * Struct containing the parameters for each test
     */
    struct TestVector
    {
        Vector m_positionA; //!< the position of the first node
        Vector m_positionB; //!< the position of the second node
        double m_pLos;      //!< LOS probability
        TypeId m_typeId;    //!< the type ID of the channel condition model to be used
    };

    TestVectors<TestVector> m_testVectors;          //!< array containing all the test vectors
    Ptr<ThreeGppChannelConditionModel> m_condModel; //!< the channel condition model
    uint64_t m_numLos;                              //!< the number of LOS occurrences
    double m_tolerance;                             //!< tolerance
};

ThreeGppChannelConditionModelTestCase::ThreeGppChannelConditionModelTestCase()
    : TestCase("Test case for the child classes of ThreeGppChannelConditionModel"),
      m_testVectors(),
      m_tolerance(2.5e-3)
{
}

ThreeGppChannelConditionModelTestCase::~ThreeGppChannelConditionModelTestCase()
{
}

void
ThreeGppChannelConditionModelTestCase::EvaluateChannelCondition(Ptr<MobilityModel> a,
                                                                Ptr<MobilityModel> b)
{
    Ptr<ChannelCondition> cond = m_condModel->GetChannelCondition(a, b);
    if (cond->GetLosCondition() == ChannelCondition::LosConditionValue::LOS)
    {
        m_numLos++;
    }
}

void
ThreeGppChannelConditionModelTestCase::DoRun()
{
    // create the test vector
    TestVector testVector;

    // tests for the RMa scenario
    testVector.m_positionA = Vector(0, 0, 35.0);
    testVector.m_positionB = Vector(10, 0, 1.5);
    testVector.m_pLos = 1;
    testVector.m_typeId = ThreeGppRmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 35.0);
    testVector.m_positionB = Vector(100, 0, 1.5);
    testVector.m_pLos = exp(-(100.0 - 10.0) / 1000.0);
    testVector.m_typeId = ThreeGppRmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 35.0);
    testVector.m_positionB = Vector(1000, 0, 1.5);
    testVector.m_pLos = exp(-(1000.0 - 10.0) / 1000.0);
    testVector.m_typeId = ThreeGppRmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    // tests for the UMa scenario
    testVector.m_positionA = Vector(0, 0, 25.0);
    testVector.m_positionB = Vector(18, 0, 1.5);
    testVector.m_pLos = 1;
    testVector.m_typeId = ThreeGppUmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 25.0);
    testVector.m_positionB = Vector(50, 0, 1.5);
    testVector.m_pLos = (18.0 / 50.0 + exp(-50.0 / 63.0) * (1.0 - 18.0 / 50.0)) * (1.0 + 0);
    testVector.m_typeId = ThreeGppUmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 25.0);
    testVector.m_positionB = Vector(50, 0, 15);
    testVector.m_pLos =
        (18.0 / 50.0 + exp(-50.0 / 63.0) * (1.0 - 18.0 / 50.0)) *
        (1.0 + pow(2.0 / 10.0, 1.5) * 5.0 / 4.0 * pow(50.0 / 100.0, 3) * exp(-50.0 / 150.0));
    testVector.m_typeId = ThreeGppUmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 25.0);
    testVector.m_positionB = Vector(100, 0, 1.5);
    testVector.m_pLos = (18.0 / 100.0 + exp(-100.0 / 63.0) * (1.0 - 18.0 / 100.0)) * (1.0 + 0);
    testVector.m_typeId = ThreeGppUmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 25.0);
    testVector.m_positionB = Vector(100, 0, 15);
    testVector.m_pLos = (18.0 / 100.0 + exp(-100.0 / 63.0) * (1.0 - 18.0 / 100.0)) *
                        (1.0 + pow(2.0 / 10.0, 1.5) * 5.0 / 4.0 * 1.0 * exp(-100.0 / 150.0));
    testVector.m_typeId = ThreeGppUmaChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    // tests for the UMi-Street Canyon scenario
    testVector.m_positionA = Vector(0, 0, 10.0);
    testVector.m_positionB = Vector(18, 0, 1.5);
    testVector.m_pLos = 1;
    testVector.m_typeId = ThreeGppUmiStreetCanyonChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 10.0);
    testVector.m_positionB = Vector(50, 0, 1.5);
    testVector.m_pLos = (18.0 / 50.0 + exp(-50.0 / 36.0) * (1.0 - 18.0 / 50.0));
    testVector.m_typeId = ThreeGppUmiStreetCanyonChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    m_testVectors.Add(testVector);
    testVector.m_positionA = Vector(0, 0, 10.0);
    testVector.m_positionB = Vector(100, 0, 15);
    testVector.m_pLos = (18.0 / 100.0 + exp(-100.0 / 36.0) * (1.0 - 18.0 / 100.0));
    testVector.m_typeId = ThreeGppUmiStreetCanyonChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    // tests for the Indoor Mixed Office scenario
    testVector.m_positionA = Vector(0, 0, 2.0);
    testVector.m_positionB = Vector(1.2, 0, 1.5);
    testVector.m_pLos = 1;
    testVector.m_typeId = ThreeGppIndoorMixedOfficeChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 2.0);
    testVector.m_positionB = Vector(5, 0, 1.5);
    testVector.m_pLos = exp(-(5.0 - 1.2) / 4.7);
    testVector.m_typeId = ThreeGppIndoorMixedOfficeChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 2.0);
    testVector.m_positionB = Vector(10, 0, 1.5);
    testVector.m_pLos = exp(-(10.0 - 6.5) / 32.6) * 0.32;
    testVector.m_typeId = ThreeGppIndoorMixedOfficeChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    // tests for the Indoor Open Office scenario
    testVector.m_positionA = Vector(0, 0, 3.0);
    testVector.m_positionB = Vector(5, 0, 1.5);
    testVector.m_pLos = 1;
    testVector.m_typeId = ThreeGppIndoorOpenOfficeChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 3.0);
    testVector.m_positionB = Vector(30, 0, 1.5);
    testVector.m_pLos = exp(-(30.0 - 5.0) / 70.8);
    testVector.m_typeId = ThreeGppIndoorOpenOfficeChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    testVector.m_positionA = Vector(0, 0, 3.0);
    testVector.m_positionB = Vector(100, 0, 1.5);
    testVector.m_pLos = exp(-(100.0 - 49.0) / 211.7) * 0.54;
    testVector.m_typeId = ThreeGppIndoorOpenOfficeChannelConditionModel::GetTypeId();
    m_testVectors.Add(testVector);

    // create the factory for the channel condition models
    ObjectFactory condModelFactory;

    // create the two nodes
    NodeContainer nodes;
    nodes.Create(2);

    // create the mobility models
    Ptr<MobilityModel> a = CreateObject<ConstantPositionMobilityModel>();
    Ptr<MobilityModel> b = CreateObject<ConstantPositionMobilityModel>();

    // aggregate the nodes and the mobility models
    nodes.Get(0)->AggregateObject(a);
    nodes.Get(1)->AggregateObject(b);

    // Get the channel condition multiple times and compute the LOS probability
    uint32_t numberOfReps = 500000;
    for (uint32_t i = 0; i < m_testVectors.GetN(); ++i)
    {
        testVector = m_testVectors.Get(i);

        // set the distance between the two nodes
        a->SetPosition(testVector.m_positionA);
        b->SetPosition(testVector.m_positionB);

        // create the channel condition model
        condModelFactory.SetTypeId(testVector.m_typeId);
        m_condModel = condModelFactory.Create<ThreeGppChannelConditionModel>();
        m_condModel->SetAttribute("UpdatePeriod", TimeValue(MilliSeconds(9)));

        m_numLos = 0;
        for (uint32_t j = 0; j < numberOfReps; j++)
        {
            Simulator::Schedule(MilliSeconds(10 * j),
                                &ThreeGppChannelConditionModelTestCase::EvaluateChannelCondition,
                                this,
                                a,
                                b);
        }

        Simulator::Run();
        Simulator::Destroy();

        double resultPlos = double(m_numLos) / double(numberOfReps);
        NS_LOG_DEBUG(testVector.m_typeId << "  a pos " << testVector.m_positionA << " b pos "
                                         << testVector.m_positionB << " numLos " << m_numLos
                                         << " numberOfReps " << numberOfReps << " resultPlos "
                                         << resultPlos << " ref " << testVector.m_pLos);
        NS_TEST_EXPECT_MSG_EQ_TOL(resultPlos,
                                  testVector.m_pLos,
                                  m_tolerance,
                                  "Got unexpected LOS probability");
    }
}

/**
 * @ingroup propagation-tests
 *
 * With SiteConsistentLargeScale, transmitters at the same position share the
 * LOS state, the O2I state and the shadowing of their links to a terminal, and
 * a terminal's O2I building-loss type is the same towards every site. Without
 * it every link draws its own, which is what the negative control checks.
 */
class SiteConsistentLargeScaleTestCase : public TestCase
{
  public:
    SiteConsistentLargeScaleTestCase();

  private:
    void DoRun() override;

    /**
     * Run the scenario once.
     * @param siteConsistent the attribute value under test
     * @param losDiffers out: terminals whose LOS state differs between the two co-located sites
     * @param o2iTypeDiffers out: O2I terminals whose loss type differs between sites
     * @param shadowDiffers out: terminals whose received power differs between the co-located sites
     * @param redraws out: evaluations of an unchanged link that returned another shadowing value,
     *        or that moved by more than half a dB for a centimetre of terminal motion
     */
    void Run(bool siteConsistent,
             uint32_t& losDiffers,
             uint32_t& o2iTypeDiffers,
             uint32_t& shadowDiffers,
             uint32_t& redraws);
};

SiteConsistentLargeScaleTestCase::SiteConsistentLargeScaleTestCase()
    : TestCase("Co-located transmitters share the large-scale state of a link")
{
}

void
SiteConsistentLargeScaleTestCase::Run(bool siteConsistent,
                                      uint32_t& losDiffers,
                                      uint32_t& o2iTypeDiffers,
                                      uint32_t& shadowDiffers,
                                      uint32_t& redraws)
{
    auto place = [](const Vector& p) {
        auto node = CreateObject<Node>();
        auto mob = CreateObject<ConstantPositionMobilityModel>();
        mob->SetPosition(p);
        node->AggregateObject(mob);
        return mob;
    };
    // Two sectors of one site, a metre from its centre as a hexagonal grid
    // places them, and a second site.
    Ptr<MobilityModel> sectorA = place(Vector(0.866, 0.5, 25.0));
    Ptr<MobilityModel> sectorB = place(Vector(-0.866, 0.5, 25.0));
    Ptr<MobilityModel> otherSite = place(Vector(300.0, 0.0, 25.0));

    auto condModel =
        CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>("O2iThreshold",
                                                                     DoubleValue(0.8),
                                                                     "O2iLowLossThreshold",
                                                                     DoubleValue(0.5),
                                                                     "SiteConsistentLargeScale",
                                                                     BooleanValue(siteConsistent));
    auto lossModel =
        CreateObjectWithAttributes<ThreeGppUmaPropagationLossModel>("Frequency",
                                                                    DoubleValue(4e9),
                                                                    "ShadowingEnabled",
                                                                    BooleanValue(true),
                                                                    "ChannelConditionModel",
                                                                    PointerValue(condModel),
                                                                    "SiteConsistentLargeScale",
                                                                    BooleanValue(siteConsistent));
    // The same model without shadowing isolates the draw from the distance
    // term, which the metre between the sectors changes.
    auto plainModel =
        CreateObjectWithAttributes<ThreeGppUmaPropagationLossModel>("Frequency",
                                                                    DoubleValue(4e9),
                                                                    "ShadowingEnabled",
                                                                    BooleanValue(false),
                                                                    "ChannelConditionModel",
                                                                    PointerValue(condModel),
                                                                    "SiteConsistentLargeScale",
                                                                    BooleanValue(siteConsistent));
    auto shadowing = [&](Ptr<MobilityModel> sector, Ptr<MobilityModel> ue) {
        return lossModel->CalcRxPower(0.0, sector, ue) - plainModel->CalcRxPower(0.0, sector, ue);
    };

    losDiffers = 0;
    o2iTypeDiffers = 0;
    shadowDiffers = 0;
    redraws = 0;
    std::vector<Ptr<MobilityModel>> ues;
    std::vector<double> firstPass;
    for (uint32_t i = 0; i < 60; ++i)
    {
        const double ang = 2.0 * M_PI * i / 60.0;
        const double r = 30.0 + 2.0 * i;
        Ptr<MobilityModel> ue = place(Vector(r * std::cos(ang), r * std::sin(ang), 1.5));
        auto ca = condModel->GetChannelCondition(sectorA, ue);
        auto cb = condModel->GetChannelCondition(sectorB, ue);
        auto cc = condModel->GetChannelCondition(otherSite, ue);
        losDiffers += ca->GetLosCondition() != cb->GetLosCondition() ||
                      ca->GetO2iCondition() != cb->GetO2iCondition();
        if (ca->GetO2iCondition() == ChannelCondition::O2iConditionValue::O2I &&
            cc->GetO2iCondition() == ChannelCondition::O2iConditionValue::O2I)
        {
            o2iTypeDiffers += ca->GetO2iLowHighCondition() != cc->GetO2iLowHighCondition();
        }
        const double sa = shadowing(sectorA, ue);
        // The first evaluation of a link must not be re-drawn by the second:
        // the entry once kept no geometry and saw the whole link as motion.
        redraws += std::abs(shadowing(sectorA, ue) - sa) > 1e-9;
        const double sb = shadowing(sectorB, ue);
        shadowDiffers += std::abs(sa - sb) > 1e-9;
        // The sectors evaluate the link in turn every slot; a static terminal
        // must see one value throughout (a sector is not a displacement), and
        // another site, with its own LOS state, evaluates in between.
        for (uint32_t k = 0; k < 6 && siteConsistent; ++k)
        {
            shadowing(otherSite, ue);
            shadowDiffers += std::abs(shadowing(k % 2 ? sectorB : sectorA, ue) - sa) > 1e-9;
        }
        // A centimetre of motion decorrelates the value by a few hundredths.
        ue->SetPosition(ue->GetPosition() + Vector(0.01, 0.0, 0.0));
        redraws += std::abs(shadowing(sectorA, ue) - sa) > 0.5;
        ues.push_back(ue);
        firstPass.push_back(shadowing(sectorA, ue));
        firstPass.push_back(shadowing(otherSite, ue));
    }
    // Every link once more after all the others: two links must not share
    // an entry (a key collision shows as one link disturbing another).
    for (size_t i = 0; i < ues.size(); ++i)
    {
        redraws += std::abs(shadowing(sectorA, ues[i]) - firstPass[2 * i]) > 1e-9;
        redraws += std::abs(shadowing(otherSite, ues[i]) - firstPass[2 * i + 1]) > 1e-9;
    }
}

void
SiteConsistentLargeScaleTestCase::DoRun()
{
    uint32_t los;
    uint32_t o2i;
    uint32_t shadow;
    uint32_t redraws;
    RngSeedManager::SetSeed(7);
    RngSeedManager::SetRun(1);
    Run(true, los, o2i, shadow, redraws);
    NS_TEST_ASSERT_MSG_EQ(los, 0, "co-located sectors disagree on the LOS or O2I state of a link");
    NS_TEST_ASSERT_MSG_EQ(o2i, 0, "a terminal's building loss type differs between sites");
    NS_TEST_ASSERT_MSG_EQ(shadow, 0, "co-located sectors disagree on the shadowing of a link");
    NS_TEST_ASSERT_MSG_EQ(redraws, 0, "an unchanged or barely moved link was re-drawn");

    // Negative control: the per-link draws of the default model differ, and
    // that model must not re-draw an unchanged link either.
    RngSeedManager::SetSeed(7);
    RngSeedManager::SetRun(1);
    Run(false, los, o2i, shadow, redraws);
    NS_TEST_ASSERT_MSG_GT(shadow, 0, "the default model did not draw per link, the test is blind");
    NS_TEST_ASSERT_MSG_EQ(redraws,
                          0,
                          "the default model re-drew an unchanged or barely moved link");
}

/**
 * @ingroup propagation-tests
 *
 * Test suite for the channel condition models
 */
class ChannelConditionModelsTestSuite : public TestSuite
{
  public:
    ChannelConditionModelsTestSuite();
};

ChannelConditionModelsTestSuite::ChannelConditionModelsTestSuite()
    : TestSuite("propagation-channel-condition-model", Type::UNIT)
{
    AddTestCase(new ThreeGppChannelConditionModelTestCase, TestCase::Duration::QUICK);
    AddTestCase(new SiteConsistentLargeScaleTestCase, TestCase::Duration::QUICK);
}

/// Static variable for test initialization
static ChannelConditionModelsTestSuite g_channelConditionModelsTestSuite;
