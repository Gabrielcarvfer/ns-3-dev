/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/**
 * @file three-gpp-channel-calibration-example.cc
 * @ingroup examples
 *
 * @brief Dumps the per-link small-scale parameters of a TR 38.901 channel
 * model, so that two implementations of it can be calibrated against each
 * other.
 *
 * The example drops terminals around a set of sites, forces one channel
 * realization per link, and writes one row per link with the large-scale
 * parameters the model drew and the statistics of the realization they
 * produced. Running it once per channel model and comparing the resulting
 * distributions, condition class by condition class, is what tells whether two
 * implementations draw the same channel; three-gpp-channel-calibration.py does
 * that comparison.
 *
 * Nothing above the spectrum module is involved: the quantities compared are
 * the ones the channel model itself produces, not the throughput or the
 * signal-to-interference ratio a particular radio technology would derive from
 * them.
 *
 * A back-end that generates on a device needs to know which end of a link is
 * the base station and which the terminal, which the deployment helpers of a
 * radio module set up and this example does not. Such a back-end therefore
 * serves these links from its host path, and comparing it here checks that the
 * host path agrees with the reference model rather than that the device does.
 *
 *   ./ns3 run "three-gpp-channel-calibration-example --output=cpu.csv"
 *   ./ns3 run "three-gpp-channel-calibration-example
 *              --channelModel=ns3::ThreeGppChannelModelWgpuMezzanine --output=gpu.csv"
 */

#include "ns3/abort.h"
#include "ns3/boolean.h"
#include "ns3/channel-condition-model.h"
#include "ns3/command-line.h"
#include "ns3/constant-position-mobility-model.h"
#include "ns3/double.h"
#include "ns3/node-container.h"
#include "ns3/node.h"
#include "ns3/pointer.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/spectrum-signal-parameters.h"
#include "ns3/string.h"
#include "ns3/three-gpp-antenna-model.h"
#include "ns3/three-gpp-channel-model.h"
#include "ns3/three-gpp-spectrum-propagation-loss-model.h"
#include "ns3/uinteger.h"
#include "ns3/uniform-planar-array.h"

#include <cmath>
#include <complex>
#include <fstream>
#include <limits>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("ThreeGppChannelCalibrationExample");

/// Statistics of one channel realization, as written to one row of the output.
struct LinkRow
{
    std::string cond;     ///< condition class: L, Li, N or Ni
    uint32_t site{0};     ///< site node id
    uint32_t terminal{0}; ///< terminal node id
    double dsNs{0};       ///< drawn delay spread [ns]
    double kFactor{0};    ///< drawn Rician K-factor [dB]
    double asd{0};        ///< drawn azimuth spread of departure [deg]
    double asa{0};        ///< drawn azimuth spread of arrival [deg]
    double zsd{0};        ///< drawn zenith spread of departure [deg]
    double zsa{0};        ///< drawn zenith spread of arrival [deg]
    uint16_t clusters{0}; ///< clusters kept after the power pruning of step 6
    double dominant{0};   ///< power fraction of the strongest cluster
    double rmsDelayNs{0}; ///< RMS delay spread of the realized cluster powers [ns]
    double meanXpr{0};    ///< mean cross-polarization power ratio [dB]
};

/**
 * Mean power of the elements of a channel matrix, over every element pair and
 * cluster page: the channel gain a link carries before any beamforming.
 * @param matrix the channel matrix
 * @return the mean element power [dB], or NaN for an empty matrix
 */
double
MeanElementPowerDb(Ptr<const MatrixBasedChannelModel::ChannelMatrix> matrix)
{
    const auto& h = matrix->m_channel;
    const size_t n = h.GetNumRows() * h.GetNumCols() * h.GetNumPages();
    if (n == 0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0;
    for (size_t page = 0; page < h.GetNumPages(); ++page)
    {
        for (size_t r = 0; r < h.GetNumRows(); ++r)
        {
            for (size_t c = 0; c < h.GetNumCols(); ++c)
            {
                sum += std::norm(h(r, c, page));
            }
        }
    }
    return 10.0 * std::log10(sum / double(n));
}

/**
 * Names the condition class of a link the way the calibration tables do.
 * @param params the channel parameters of the link
 * @return "L", "Li", "N" or "Ni" (outdoor/indoor, LOS/NLOS)
 */
std::string
ConditionClass(Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> params)
{
    const bool los = params->m_losCondition == ChannelCondition::LOS;
    const bool indoor = params->m_o2iCondition == ChannelCondition::O2I;
    return std::string(los ? "L" : "N") + (indoor ? "i" : "");
}

/**
 * Reduces one channel realization to the statistics the calibration compares.
 * @param params the channel parameters of the link
 * @return the row to write, or an empty row when the link was never realized
 */
LinkRow
Summarize(Ptr<const ThreeGppChannelModel::ThreeGppChannelParams> params)
{
    LinkRow row;
    row.cond = ConditionClass(params);
    row.dsNs = params->m_DS * 1e9;
    row.kFactor = params->m_K_factor;
    row.asd = params->m_ASD;
    row.asa = params->m_ASA;
    row.zsd = params->m_ZSD;
    row.zsa = params->m_ZSA;
    row.clusters = params->m_reducedClusterNumber;

    // Power-weighted moments of the realized clusters: the dominant fraction
    // separates a channel the line of sight carries from a diffuse one, and the
    // RMS delay spread is what the drawn delay spread should reproduce.
    const size_t n = std::min(params->m_clusterPower.size(), params->m_delay.size());
    double sum = 0;
    double strongest = 0;
    double m1 = 0;
    double m2 = 0;
    for (size_t c = 0; c < n; ++c)
    {
        const double p = params->m_clusterPower[c];
        sum += p;
        strongest = std::max(strongest, p);
        m1 += p * params->m_delay[c];
        m2 += p * params->m_delay[c] * params->m_delay[c];
    }
    if (sum > 0)
    {
        row.dominant = strongest / sum;
        const double mean = m1 / sum;
        row.rmsDelayNs = std::sqrt(std::max(0.0, m2 / sum - mean * mean)) * 1e9;
    }

    double xprSum = 0;
    size_t xprCount = 0;
    for (const auto& cluster : params->m_crossPolarizationPowerRatios)
    {
        for (const double xpr : cluster)
        {
            if (xpr > 0)
            {
                xprSum += 10.0 * std::log10(xpr);
                ++xprCount;
            }
        }
    }
    row.meanXpr = xprCount ? xprSum / double(xprCount) : 0.0;
    return row;
}

int
main(int argc, char* argv[])
{
    std::string channelModel = "ns3::ThreeGppChannelModel";
    std::string scenario = "UMa";
    double indoorRatio = 0.8;
    std::string output = "calibration.csv";
    std::string label;
    double frequency = 4.0e9;
    uint32_t numSites = 7;
    uint32_t numTerminals = 300;
    double isd = 200.0;
    uint32_t rngRun = 1;
    uint32_t siteRows = 4;
    uint32_t siteCols = 4;
    uint32_t sectors = 1;
    bool siteDualPol = false;
    bool siteDirectional = false;
    double downtiltDeg = 0.0;
    double siteVSpacing = 0.5;
    double rbWidth = 180e3;
    bool termDualPol = false;
    bool singleElement = false;

    CommandLine cmd(__FILE__);
    cmd.AddValue("channelModel", "TypeId of the MatrixBasedChannelModel to exercise", channelModel);
    cmd.AddValue("scenario",
                 "3GPP scenario (UMa, UMi-StreetCanyon, RMa, InH-OfficeOpen)",
                 scenario);
    cmd.AddValue("frequency", "carrier frequency [Hz]", frequency);
    cmd.AddValue("numSites", "number of sites", numSites);
    cmd.AddValue("numTerminals", "number of terminals per site", numTerminals);
    cmd.AddValue("isd", "inter-site distance [m]", isd);
    cmd.AddValue("siteRows", "rows of the site antenna array", siteRows);
    cmd.AddValue("siteCols", "columns of the site antenna array", siteCols);
    cmd.AddValue("sectors", "sectors per site (1, or 3 facing 30, 150 and 270 degrees)", sectors);
    cmd.AddValue("siteDualPol", "dual-polarized (+-45 degrees) site arrays", siteDualPol);
    cmd.AddValue("siteDirectional", "TR 38.901 directive site elements", siteDirectional);
    cmd.AddValue("downtiltDeg", "site array downtilt [deg]", downtiltDeg);
    cmd.AddValue("siteVSpacing",
                 "vertical element spacing of the site arrays [wavelengths]",
                 siteVSpacing);
    cmd.AddValue("rbWidth", "width of each of the 52 resource blocks [Hz]", rbWidth);
    cmd.AddValue("rngRun", "run number, to draw a different set of links", rngRun);
    cmd.AddValue("label",
                 "name for this run in the output (defaults to the channel model type)",
                 label);
    cmd.AddValue("indoorRatio",
                 "share of terminals placed indoors, which produces the O2I classes",
                 indoorRatio);
    cmd.AddValue("termDualPol", "dual-polarized (0 and 90 degrees) terminal arrays", termDualPol);
    cmd.AddValue("singleElement",
                 "weight one element at each end, so that the per-RB gain spread is that of a "
                 "single element pair",
                 singleElement);
    cmd.AddValue("output", "CSV file to write", output);
    cmd.Parse(argc, argv);

    if (label.empty())
    {
        label = channelModel;
    }

    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(rngRun);

    ObjectFactory channelModelFactory(channelModel);
    Ptr<MatrixBasedChannelModel> channel = channelModelFactory.Create<MatrixBasedChannelModel>();
    NS_ABORT_MSG_IF(!channel, "Could not create a channel model of type " << channelModel);

    Ptr<ThreeGppSpectrumPropagationLossModel> spectrumLoss =
        CreateObject<ThreeGppSpectrumPropagationLossModel>();
    spectrumLoss->SetChannelModel(channel);
    spectrumLoss->SetChannelModelAttribute("Frequency", DoubleValue(frequency));
    spectrumLoss->SetChannelModelAttribute("Scenario", StringValue(scenario));
    // The O2I classes only exist if some terminals are indoors. Whether a
    // terminal is indoors is a property of the terminal, so the condition is
    // taken from its height rather than drawn per link: a per-link draw can
    // make one terminal indoors towards one site and outdoors towards the
    // next, and in FDD the two carriers hold separate condition models, which
    // would put the same terminal on both sides of the wall at once. The
    // terminal heights below carry --indoorRatio.
    auto conditionModel = CreateObjectWithAttributes<ThreeGppUmaChannelConditionModel>(
        "LinkO2iConditionToAntennaHeight",
        BooleanValue(true));
    spectrumLoss->SetChannelModelAttribute("ChannelConditionModel", PointerValue(conditionModel));
    // Fixed streams: the models of different generators construct a different
    // number of random variables, so automatic stream numbers would give each
    // generator other terminal positions and other condition draws, and the
    // links could not be compared one by one.
    conditionModel->AssignStreams(1000);
    if (auto tgpp = DynamicCast<ThreeGppChannelModel>(channel))
    {
        tgpp->AssignStreams(2000);
    }

    // Sites on a hexagonal ring around the origin, terminals uniformly in the
    // disc that covers them. Positions only decide which condition class each
    // link falls in; the comparison is within a class.
    // Each site carries `sectors` transmitters at its position, the sectors
    // of a site facing 120 degrees apart as on a hexagonal grid.
    const uint32_t siteCount = numSites * sectors;
    NodeContainer siteNodes;
    siteNodes.Create(siteCount);
    std::vector<Ptr<MobilityModel>> siteMob(siteCount);
    std::vector<Ptr<PhasedArrayModel>> siteAnt(siteCount);
    for (uint32_t s = 0; s < siteCount; ++s)
    {
        const uint32_t site = s / sectors;
        const double angle = 2.0 * M_PI * double(site) / double(std::max(1u, numSites - 1));
        const Vector pos = (site == 0) ? Vector(0, 0, 25.0)
                                       : Vector(isd * std::cos(angle), isd * std::sin(angle), 25.0);
        siteMob[s] = CreateObject<ConstantPositionMobilityModel>();
        siteMob[s]->SetPosition(pos);
        siteNodes.Get(s)->AggregateObject(siteMob[s]);
        siteAnt[s] = CreateObjectWithAttributes<UniformPlanarArray>(
            "NumRows",
            UintegerValue(siteRows),
            "NumColumns",
            UintegerValue(siteCols),
            "AntennaVerticalSpacing",
            DoubleValue(siteVSpacing),
            "IsDualPolarized",
            BooleanValue(siteDualPol),
            "PolSlantAngle",
            DoubleValue(siteDualPol ? M_PI / 4.0 : 0.0),
            "DowntiltAngle",
            DoubleValue(downtiltDeg * M_PI / 180.0),
            "BearingAngle",
            DoubleValue(sectors > 1 ? std::remainder(30.0 + 120.0 * double(s % sectors), 360.0) *
                                          M_PI / 180.0
                                    : 0.0));
        if (siteDirectional)
        {
            siteAnt[s]->SetAttribute("AntennaElement",
                                     PointerValue(CreateObject<ThreeGppAntennaModel>()));
        }
        {
            const size_t n = siteAnt[s]->GetNumElems();
            PhasedArrayModel::ComplexVector w(n);
            const std::complex<double> v(1.0 / std::sqrt(double(n)), 0.0);
            for (size_t e = 0; e < n; ++e)
            {
                w[e] = singleElement ? std::complex<double>(e == 0 ? 1.0 : 0.0, 0.0) : v;
            }
            siteAnt[s]->SetBeamformingVector(w);
        }
    }

    NodeContainer termNodes;
    termNodes.Create(numTerminals);
    Ptr<UniformRandomVariable> uniform = CreateObject<UniformRandomVariable>();
    uniform->SetStream(3000);
    std::vector<Ptr<MobilityModel>> termMob(numTerminals);
    std::vector<Ptr<PhasedArrayModel>> termAnt(numTerminals);
    for (uint32_t u = 0; u < numTerminals; ++u)
    {
        const double r = isd * std::sqrt(uniform->GetValue(0.0, 1.0));
        const double a = uniform->GetValue(0.0, 2.0 * M_PI);
        // A share of the terminals sits on an upper floor. The zenith-spread
        // and ZOD-offset formulas are the only ones that read the terminal
        // height, so a run with every terminal at 1.5 m cannot tell two
        // implementations of them apart.
        const double height = (uniform->GetValue(0.0, 1.0) < indoorRatio)
                                  ? 1.5 + 3.0 * std::floor(uniform->GetValue(0.0, 8.0))
                                  : 1.5;
        termMob[u] = CreateObject<ConstantPositionMobilityModel>();
        termMob[u]->SetPosition(Vector(r * std::cos(a), r * std::sin(a), height));
        termNodes.Get(u)->AggregateObject(termMob[u]);
        termAnt[u] = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                    UintegerValue(1),
                                                                    "NumColumns",
                                                                    UintegerValue(2),
                                                                    "IsDualPolarized",
                                                                    BooleanValue(termDualPol));
        {
            const size_t n = termAnt[u]->GetNumElems();
            PhasedArrayModel::ComplexVector w(n);
            const std::complex<double> v(1.0 / std::sqrt(double(n)), 0.0);
            for (size_t e = 0; e < n; ++e)
            {
                w[e] = singleElement ? std::complex<double>(e == 0 ? 1.0 : 0.0, 0.0) : v;
            }
            termAnt[u]->SetBeamformingVector(w);
        }
    }

    // A flat transmitted spectrum: the evaluation exists only to force one
    // realization per link, so its shape does not matter.
    Bands bands;
    for (uint32_t rb = 0; rb < 52; ++rb)
    {
        BandInfo bi;
        bi.fl = frequency + rb * rbWidth;
        bi.fc = bi.fl + rbWidth / 2;
        bi.fh = bi.fl + rbWidth;
        bands.push_back(bi);
    }
    Ptr<SpectrumModel> spectrumModel = Create<SpectrumModel>(bands);

    std::ofstream out(output);
    NS_ABORT_MSG_IF(!out.is_open(), "Could not open " << output);
    out << "model,cond,site,terminal,DS_ns,K,ASD,ASA,ZSD,ZSA,nCluster,dominant,rmsDelay_ns,"
           "meanXpr,dist2D_m,elemPow_dB,bfGain_dB,rbSd_dB,rbRange_dB,termX_m,termY_m,termZ_m\n";

    // One evaluation of a link is what registers it with the channel model, and
    // a model that generates on a device only has it from the following batch.
    // So every link is evaluated once to register it, the batch is refreshed,
    // and the rows written below come from a second evaluation, which is the
    // one the back-end serves. This is also the order a simulation produces.
    auto evaluate = [&](uint32_t s, uint32_t u) {
        auto txPsd = Create<SpectrumValue>(spectrumModel);
        (*txPsd) = 1.0;
        auto sigParams = Create<SpectrumSignalParameters>();
        sigParams->psd = txPsd;
        return spectrumLoss
            ->CalcRxPowerSpectralDensity(sigParams,
                                         siteMob[s],
                                         termMob[u],
                                         siteAnt[s],
                                         termAnt[u],
                                         siteAnt[s]->GetBeamformingVector(),
                                         termAnt[u]->GetBeamformingVector())
            ->psd;
    };

    // A batching back-end only generates on its own device for the links it
    // was handed; without this it serves every request from the base class's
    // per-link path and the run silently measures the CPU generator twice.
    {
        std::vector<MatrixBasedChannelModel::LinkSpec> specs;
        specs.reserve(size_t(siteCount) * numTerminals);
        for (uint32_t s = 0; s < siteCount; ++s)
        {
            for (uint32_t u = 0; u < numTerminals; ++u)
            {
                specs.push_back({siteMob[s], termMob[u], siteAnt[s], termAnt[u]});
            }
        }
        channel->PrepareLinks(specs);
    }

    for (uint32_t s = 0; s < siteCount; ++s)
    {
        for (uint32_t u = 0; u < numTerminals; ++u)
        {
            evaluate(s, u);
        }
    }
    uint32_t written = 0;
    auto secondPass = [&]() {
        channel->EnsureBatchFresh();
        for (uint32_t s = 0; s < siteCount; ++s)
        {
            for (uint32_t u = 0; u < numTerminals; ++u)
            {
                const auto rxPsd = evaluate(s, u);
                const double gain = Sum(*rxPsd) / 52.0;
                // Frequency selectivity of the link: spread of the per-RB gain in dB.
                double m1 = 0.0;
                double m2 = 0.0;
                double lo = 1e300;
                double hi = -1e300;
                for (auto it = rxPsd->ConstValuesBegin(); it != rxPsd->ConstValuesEnd(); ++it)
                {
                    const double db = 10.0 * std::log10(std::max(*it, 1e-300));
                    m1 += db;
                    m2 += db * db;
                    lo = std::min(lo, db);
                    hi = std::max(hi, db);
                }
                m1 /= 52.0;
                const double rbSd = std::sqrt(std::max(0.0, m2 / 52.0 - m1 * m1));

                auto cp = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                    channel->GetParams(siteMob[s], termMob[u]));
                if (!cp || cp->m_reducedClusterNumber == 0)
                {
                    continue;
                }
                const LinkRow row = Summarize(cp);
                out << label << ',' << row.cond << ',' << siteNodes.Get(s)->GetId() << ','
                    << termNodes.Get(u)->GetId() << ',' << row.dsNs << ',' << row.kFactor << ','
                    << row.asd << ',' << row.asa << ',' << row.zsd << ',' << row.zsa << ','
                    << row.clusters << ',' << row.dominant << ',' << row.rmsDelayNs << ','
                    << row.meanXpr << ',' << cp->m_dis2D << ','
                    << MeanElementPowerDb(
                           channel->GetChannel(siteMob[s], termMob[u], siteAnt[s], termAnt[u]))
                    << ',' << 10.0 * std::log10(gain) << ',' << rbSd << ',' << hi - lo;
                const Vector pos = termMob[u]->GetPosition();
                out << ',' << pos.x << ',' << pos.y << ',' << pos.z << '\n';
                ++written;
            }
        }
    };
    Simulator::Schedule(MilliSeconds(1), secondPass);
    Simulator::Stop(MilliSeconds(2));
    Simulator::Run();
    out.close();

    std::cout << "wrote " << written << " links of " << label << " to " << output << std::endl;

    Simulator::Destroy();
    return 0;
}
