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
#include "ns3/constant-velocity-mobility-model.h"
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

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <functional>
#include <limits>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("ThreeGppChannelCalibrationExample");

/**
 * Gives the calibration output access to the shadow fading variate of a link,
 * the one the propagation loss model applies and the SF entry of the
 * large-scale parameter vector under inter-UE spatial consistency.
 */
class SfProbe : public ThreeGppChannelModel
{
  public:
    using ThreeGppChannelModel::GetAppliedShadowingVariate;
};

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
    double aodSpread{0};  ///< power-weighted spread of the cluster AODs [deg]
    double aoaSpread{0};  ///< power-weighted spread of the cluster AOAs [deg]
    double zodSpread{0};  ///< power-weighted spread of the cluster ZODs [deg]
    double zoaSpread{0};  ///< power-weighted spread of the cluster ZOAs [deg]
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

    // Circular angular spread of TR 38.901 Annex A.1 over the clusters of step 6,
    // each weighted by its power: weak clusters, which an unweighted spread
    // counts like the strongest one, barely move it.
    auto spread = [&](uint8_t index) {
        if (params->m_angle.size() <= index)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const auto& angles = params->m_angle[index];
        // Only the N clusters of step 6: a back-end may append the sub-cluster
        // copies of the two strongest clusters after them.
        const size_t count = std::min({n, angles.size(), size_t(params->m_reducedClusterNumber)});
        std::complex<double> acc{0.0, 0.0};
        double total = 0;
        for (size_t c = 0; c < count; ++c)
        {
            const double p = params->m_clusterPower[c];
            acc += p * std::polar(1.0, angles[c] * M_PI / 180.0);
            total += p;
        }
        if (total <= 0)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double r = std::min(1.0, std::abs(acc) / total);
        return std::sqrt(-2.0 * std::log(std::max(r, 1e-300))) * 180.0 / M_PI;
    };
    row.aodSpread = spread(MatrixBasedChannelModel::AOD_INDEX);
    row.aoaSpread = spread(MatrixBasedChannelModel::AOA_INDEX);
    row.zodSpread = spread(MatrixBasedChannelModel::ZOD_INDEX);
    row.zoaSpread = spread(MatrixBasedChannelModel::ZOA_INDEX);
    return row;
}

/**
 * Eigenvalues of a Hermitian matrix, by the cyclic Jacobi method on its real
 * symmetric embedding [[Re, -Im], [Im, Re]], which holds every eigenvalue of
 * the matrix twice.
 * @param a the matrix, row by row
 * @param n its dimension
 * @return the eigenvalues, largest first
 */
std::vector<double>
HermitianEigenvalues(const std::vector<std::complex<double>>& a, size_t n)
{
    const size_t m = 2 * n;
    std::vector<double> b(m * m);
    for (size_t r = 0; r < n; ++r)
    {
        for (size_t c = 0; c < n; ++c)
        {
            const auto v = a[r * n + c];
            b[r * m + c] = v.real();
            b[(r + n) * m + c + n] = v.real();
            b[r * m + c + n] = -v.imag();
            b[(r + n) * m + c] = v.imag();
        }
    }
    for (int sweep = 0; sweep < 50; ++sweep)
    {
        double off = 0;
        for (size_t p = 0; p < m; ++p)
        {
            for (size_t q = p + 1; q < m; ++q)
            {
                off += b[p * m + q] * b[p * m + q];
            }
        }
        if (off < 1e-24)
        {
            break;
        }
        for (size_t p = 0; p < m; ++p)
        {
            for (size_t q = p + 1; q < m; ++q)
            {
                const double apq = b[p * m + q];
                if (std::abs(apq) < 1e-300)
                {
                    continue;
                }
                const double theta = (b[q * m + q] - b[p * m + p]) / (2.0 * apq);
                const double t =
                    (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double sn = t * c;
                for (size_t k = 0; k < m; ++k)
                {
                    const double bkp = b[k * m + p];
                    const double bkq = b[k * m + q];
                    b[k * m + p] = c * bkp - sn * bkq;
                    b[k * m + q] = sn * bkp + c * bkq;
                }
                for (size_t k = 0; k < m; ++k)
                {
                    const double bpk = b[p * m + k];
                    const double bqk = b[q * m + k];
                    b[p * m + k] = c * bpk - sn * bqk;
                    b[q * m + k] = sn * bpk + c * bqk;
                }
            }
        }
    }
    std::vector<double> ev(m);
    for (size_t k = 0; k < m; ++k)
    {
        ev[k] = b[k * m + k];
    }
    std::sort(ev.begin(), ev.end(), std::greater<>());
    std::vector<double> out(n);
    for (size_t k = 0; k < n; ++k)
    {
        out[k] = std::max(ev[2 * k], 0.0);
    }
    return out;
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
    uint32_t termRows = 1;
    uint32_t termCols = 2;
    std::string mimoOutput;
    double speed = 0.0;
    double durationMs = 0.0;
    double sampleMs = 1.0;
    std::string timeOutput;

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
    cmd.AddValue("termRows", "rows of the terminal arrays", termRows);
    cmd.AddValue("termCols", "columns of the terminal arrays", termCols);
    cmd.AddValue("mimoOutput",
                 "CSV file for the eigenvalues of the per-RB element channel matrix of every link "
                 "(empty: not written)",
                 mimoOutput);
    cmd.AddValue("speed", "terminal speed [m/s], each terminal in its own direction", speed);
    cmd.AddValue("durationMs",
                 "evaluate every link for this long after the snapshot [ms] (0: snapshot only)",
                 durationMs);
    cmd.AddValue("sampleMs", "interval between two evaluations of a link [ms]", sampleMs);
    cmd.AddValue("timeOutput",
                 "CSV file for the received power of every evaluation of a link over time",
                 timeOutput);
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
    // sfVar: with inter-UE spatial consistency the SF entry of the large-scale
    // parameter vector is the shadowing the propagation loss model applies, so
    // the correlation of the other parameters with it can be checked against
    // Table 7.5-6. Without it the shadowing is drawn independently and the
    // column is nan.
    Ptr<SfProbe> sfProbe = CreateObject<SfProbe>();
    sfProbe->SetAttribute("Frequency", DoubleValue(frequency));
    sfProbe->SetAttribute("Scenario", StringValue(scenario));
    sfProbe->SetAttribute("ChannelConditionModel", PointerValue(conditionModel));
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
    Ptr<UniformRandomVariable> heading = CreateObject<UniformRandomVariable>();
    heading->SetStream(3001);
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
        termMob[u] = (speed > 0.0)
                         ? Ptr<MobilityModel>(CreateObject<ConstantVelocityMobilityModel>())
                         : Ptr<MobilityModel>(CreateObject<ConstantPositionMobilityModel>());
        termMob[u]->SetPosition(Vector(r * std::cos(a), r * std::sin(a), height));
        if (speed > 0.0)
        {
            // A separate stream for the directions keeps the layout of the
            // static runs. The velocity is set after the position, which
            // resets it.
            const double dir = heading->GetValue(0.0, 2.0 * M_PI);
            DynamicCast<ConstantVelocityMobilityModel>(termMob[u])
                ->SetVelocity(Vector(speed * std::cos(dir), speed * std::sin(dir), 0.0));
        }
        termNodes.Get(u)->AggregateObject(termMob[u]);
        termAnt[u] = CreateObjectWithAttributes<UniformPlanarArray>("NumRows",
                                                                    UintegerValue(termRows),
                                                                    "NumColumns",
                                                                    UintegerValue(termCols),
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
           "meanXpr,dist2D_m,elemPow_dB,bfGain_dB,rbSd_dB,rbRange_dB,termX_m,termY_m,termZ_m,"
           "aodSpread_deg,aoaSpread_deg,zodSpread_deg,zoaSpread_deg,sfVar\n";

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
    std::ofstream mimo;
    if (!mimoOutput.empty())
    {
        mimo.open(mimoOutput);
        NS_ABORT_MSG_IF(!mimo.is_open(), "Could not open " << mimoOutput);
        mimo << "model,cond,site,terminal,rb,gain_dB,lam1Frac,cond_dB,e2_dB,e3_dB,e4_dB\n";
    }
    // The eigenvalues of H(f) H(f)^H of the element channel matrix at every
    // fourth RB, H(f) = sum_c H_c exp(-j 2 pi (f - fc) tau_c) as the spectrum
    // model forms it (without the Doppler term, which is a phase per cluster).
    auto writeMimo = [&](uint32_t s, uint32_t u, const std::string& cond) {
        auto cm = channel->GetChannel(siteMob[s], termMob[u], siteAnt[s], termAnt[u]);
        auto cp = channel->GetParams(siteMob[s], termMob[u]);
        const auto& h = cm->m_channel;
        const size_t nr = h.GetNumRows();
        const size_t nc = h.GetNumCols();
        const size_t nClus = std::min<size_t>(h.GetNumPages(), cp->m_delay.size());
        const size_t n = std::min(nr, nc);
        std::vector<std::complex<double>> hf(nr * nc);
        std::vector<std::complex<double>> g(n * n);
        for (uint32_t rb = 0; rb < bands.size(); rb += 4)
        {
            std::fill(hf.begin(), hf.end(), std::complex<double>(0.0, 0.0));
            for (size_t c = 0; c < nClus; ++c)
            {
                const double ph = -2.0 * M_PI * (bands[rb].fc - frequency) * cp->m_delay[c];
                const std::complex<double> rot(std::cos(ph), std::sin(ph));
                for (size_t r = 0; r < nr; ++r)
                {
                    for (size_t k = 0; k < nc; ++k)
                    {
                        hf[r * nc + k] += h(r, k, c) * rot;
                    }
                }
            }
            for (size_t i = 0; i < n; ++i)
            {
                for (size_t j = 0; j < n; ++j)
                {
                    std::complex<double> acc(0.0, 0.0);
                    if (nr <= nc)
                    {
                        for (size_t k = 0; k < nc; ++k)
                        {
                            acc += hf[i * nc + k] * std::conj(hf[j * nc + k]);
                        }
                    }
                    else
                    {
                        for (size_t k = 0; k < nr; ++k)
                        {
                            acc += std::conj(hf[k * nc + i]) * hf[k * nc + j];
                        }
                    }
                    g[i * n + j] = acc;
                }
            }
            const auto ev = HermitianEigenvalues(g, n);
            double sum = 0;
            for (const double e : ev)
            {
                sum += e;
            }
            if (sum <= 0 || ev[0] <= 0)
            {
                continue;
            }
            auto rel = [&](size_t k) {
                return k < n ? 10.0 * std::log10(std::max(ev[k], 1e-300) / ev[0])
                             : std::numeric_limits<double>::quiet_NaN();
            };
            mimo << label << ',' << cond << ',' << siteNodes.Get(s)->GetId() << ','
                 << termNodes.Get(u)->GetId() << ',' << rb << ','
                 << 10.0 * std::log10(sum / double(nr * nc)) << ',' << ev[0] / sum << ','
                 << -rel(n - 1) << ',' << rel(1) << ',' << rel(2) << ',' << rel(3) << '\n';
        }
    };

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
                if (mimo.is_open())
                {
                    writeMimo(s, u, row.cond);
                }
                out << label << ',' << row.cond << ',' << siteNodes.Get(s)->GetId() << ','
                    << termNodes.Get(u)->GetId() << ',' << row.dsNs << ',' << row.kFactor << ','
                    << row.asd << ',' << row.asa << ',' << row.zsd << ',' << row.zsa << ','
                    << row.clusters << ',' << row.dominant << ',' << row.rmsDelayNs << ','
                    << row.meanXpr << ',' << cp->m_dis2D << ','
                    << MeanElementPowerDb(
                           channel->GetChannel(siteMob[s], termMob[u], siteAnt[s], termAnt[u]))
                    << ',' << 10.0 * std::log10(gain) << ',' << rbSd << ',' << hi - lo;
                const Vector pos = termMob[u]->GetPosition();
                out << ',' << pos.x << ',' << pos.y << ',' << pos.z << ',' << row.aodSpread << ','
                    << row.aoaSpread << ',' << row.zodSpread << ',' << row.zoaSpread << ',';
                if (conditionModel->IsInterUeSpatialConsistencyEnabled())
                {
                    out << sfProbe->GetAppliedShadowingVariate(
                        conditionModel->GetChannelCondition(siteMob[s], termMob[u]),
                        siteMob[s],
                        termMob[u]);
                }
                else
                {
                    out << "nan";
                }
                out << '\n';
                ++written;
            }
        }
    };
    Simulator::Schedule(MilliSeconds(1), secondPass);

    // The received power of every link over time, at the first and the middle
    // RB: the temporal correlation of the fading of moving terminals, and its
    // continuity across the channel updates.
    std::ofstream timeOut;
    std::function<void(uint32_t)> sample;
    if (durationMs > 0.0)
    {
        timeOut.open(timeOutput.empty() ? output + ".time.csv" : timeOutput);
        NS_ABORT_MSG_IF(!timeOut.is_open(), "Could not open the time output");
        timeOut << "model,cond,site,terminal,t_ms,x_m,y_m,rb0_dB,rb26_dB,DS_ns,nClus,tau1_ns,p0,"
                   "zoa0,aoa0,pMax,elemPow_dB\n";
        // Each sample schedules the next, as a radio stack schedules its slots
        // shortly ahead: a sample scheduled at the start would run before a
        // channel refresh due at the same instant, which a back-end that
        // refreshes once per instant then skips.
        const auto nSamples = static_cast<uint32_t>(durationMs / sampleMs);
        const Time step = MicroSeconds(static_cast<int64_t>(std::llround(sampleMs * 1000.0)));
        sample = [&](uint32_t k) {
            channel->EnsureBatchFresh();
            for (uint32_t s = 0; s < siteCount; ++s)
            {
                for (uint32_t u = 0; u < numTerminals; ++u)
                {
                    const auto psd = evaluate(s, u);
                    auto cp = DynamicCast<const ThreeGppChannelModel::ThreeGppChannelParams>(
                        channel->GetParams(siteMob[s], termMob[u]));
                    timeOut << label << ',' << (cp ? ConditionClass(cp) : std::string("?")) << ','
                            << siteNodes.Get(s)->GetId() << ',' << termNodes.Get(u)->GetId() << ','
                            << Simulator::Now().GetSeconds() * 1000.0 << ','
                            << termMob[u]->GetPosition().x << ',' << termMob[u]->GetPosition().y
                            << ',' << 10.0 * std::log10(std::max((*psd)[0], 1e-300)) << ','
                            << 10.0 * std::log10(std::max((*psd)[26], 1e-300));
                    if (cp && cp->m_delay.size() > 1 && !cp->m_clusterPower.empty())
                    {
                        timeOut << ',' << cp->m_DS * 1e9 << ',' << cp->m_delay.size() << ','
                                << cp->m_delay[1] * 1e9 << ',' << cp->m_clusterPower[0] << ','
                                << cp->m_angle[MatrixBasedChannelModel::ZOA_INDEX][0] << ','
                                << cp->m_angle[MatrixBasedChannelModel::AOA_INDEX][0] << ','
                                << *std::max_element(cp->m_clusterPower.begin(),
                                                     cp->m_clusterPower.end())
                                << ','
                                << MeanElementPowerDb(channel->GetChannel(siteMob[s],
                                                                          termMob[u],
                                                                          siteAnt[s],
                                                                          termAnt[u]))
                                << '\n';
                    }
                    else
                    {
                        timeOut << ",,,,,,,,\n";
                    }
                }
            }
            if (k < nSamples)
            {
                Simulator::Schedule(step, [&sample, k]() { sample(k + 1); });
            }
        };
        Simulator::Schedule(MilliSeconds(1), [&sample]() { sample(0); });
    }
    Simulator::Stop(MicroSeconds(static_cast<int64_t>(std::llround((2.0 + durationMs) * 1000.0))));
    Simulator::Run();
    out.close();

    std::cout << "wrote " << written << " links of " << label << " to " << output << std::endl;

    Simulator::Destroy();
    return 0;
}
