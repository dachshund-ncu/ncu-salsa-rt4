// Capture tagged Desktop science (not a SALSA implementation).
// Compile against archived tag 2.10 data sources; inputs are read-only.
#include "data/spectral_container.h"
#include "data/spectral_analysis.h"
#include "data/velocity_grid.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using Selection = spectral_container::IntegrationSelection;

template<class Range>
void fields(std::ostream& out, const Range& values) {
    for (const auto value : values) out << '\t' << value;
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    spectral_container data;
    data.setLoadConfiguration({1, 1});
    data.load({fs::absolute(argv[1]).string()});
    const fs::path dest = argv[2];
    fs::create_directories(dest);
    std::ofstream rows(dest / "samples.tsv"), epochs(dest / "epochs.tsv");
    std::ofstream integrals(dest / "integrals.tsv"), aov(dest / "aov.tsv");
    std::ofstream common(dest / "common.tsv");
    for (auto* out : {&rows, &epochs, &integrals, &aov, &common}) *out << std::setprecision(17);
    rows << "epoch\tchannel\tvelocity\tI\tV\tLHC\tRHC\n";
    epochs << "epoch\tfilename\tISO\tMJD\tdecimal_year\tJD\tRMS_I\tRMS_V\tRMS_LHC\tRMS_RHC\n";
    for (std::size_t i = 0; i < data.size(); ++i) {
        const auto& obs = data.observation(i);
        epochs << i+1 << '\t' << fs::path(obs.absolutePath).filename().string() << '\t' << obs.isoTime
               << '\t' << obs.mjd << '\t' << obs.decimalYear << '\t' << obs.jd;
        fields(epochs, obs.rms); epochs << '\n';
        for (std::size_t j = 0; j < obs.channels.size(); ++j) {
            rows << i+1 << '\t' << j+1 << '\t' << obs.velocityKmPerSecond[j];
            for (const auto& pol : obs.flux) rows << '\t' << pol[j];
            rows << '\n';
        }
    }
    integrals << "selection\tepoch\tI\tV\tLHC\tRHC\terror_I\terror_V\terror_LHC\terror_RHC\n";
    data.setExportFormat(spectral_container::ExportFormat::Csv, ',');
    data.setIncludeVelocityInfo(true);
    std::ofstream rejected(dest / "rejections.tsv");
    rejected << "operation\treason\n";
    const auto nativeCenter = data.observation(0).velocityKmPerSecond[50];
    const std::pair<const char*, Selection> selections[] = {
        {"full", Selection::full()}, {"physical", Selection::velocity(-2, 4)},
        {"single", Selection::velocity(1.2, 1.2)},
        {"single_center", Selection::velocity(nativeCenter, nativeCenter)}, {"disjoint", Selection::velocity(1000, 1001)},
        {"legacy", Selection::channels(25, 60)}
    };
    for (const auto& [label, selection] : selections) {
        std::shared_ptr<const spectral_container::IntegrationResult> result;
        try { result = data.integrationResult(selection); }
        catch (const std::invalid_argument& e) { rejected << label << '\t' << e.what() << '\n'; continue; }
        for (std::size_t i = 0; i < data.size(); ++i) {
            integrals << label << '\t' << i+1;
            for (const auto& series : *result->flux) integrals << '\t' << series[i];
            for (const auto& series : *result->errors) integrals << '\t' << series[i];
            integrals << '\n';
        }
        data.exportIntegration(*result, true, (dest / (std::string(label) + ".csv")).string());
    }
    aov << "selection\tepoch\tfirst\tlast\tcount\tmin\tmax\tmean\tI\tV\tLHC\tRHC\tRMS_I\tRMS_V\tRMS_LHC\tRMS_RHC\n";
    auto average = [&](const char* label, const auto& result) {
        for (const auto& epoch : result.epochs) {
            const auto& n = epoch.native;
            aov << label << '\t' << epoch.observationNumber << '\t' << n.first << '\t' << n.last
                << '\t' << n.count << '\t' << n.minimum << '\t' << n.maximum << '\t' << n.mean;
            fields(aov, epoch.flux); fields(aov, epoch.rms); aov << '\n';
        }
        data.exportVelocityAverage(result, true, (dest / (std::string(label) + "-aov.csv")).string());
    };
    average("nearest", data.lightCurveAtVelocity(1.2));
    average("interval", data.averageVelocityInterval(-2, 4));
    average("out_of_coverage", data.lightCurveAtVelocity(1000));
    try { average("local_channels", data.averageOverVelocity(25, 60)); }
    catch (const std::invalid_argument& e) { rejected << "local_channels\t" << e.what() << '\n'; }
    average("reference_channels", data.averageReferenceChannels(1, 25, 60));

    // Use a compatible complete subset; never index-pair different axes.
    std::vector<Observation> matched;
    for (const auto& obs : data.observations())
        if (spectral_analysis::compatibleVelocityGrids(data.observation(0), obs) &&
            !spectral_analysis::hasMissingSamples(obs)) matched.push_back(obs);
    if (matched.size() < 2) throw std::runtime_error("Need at least two common-grid complete observations");
    auto count = static_cast<int>(matched.size());
    auto mean = spectral_analysis::averageOverTime(matched, 0, count);
    auto variability = spectral_analysis::variability(matched, 0, count, .05);
    common << "channel\tvelocity\tmean_I\tmean_V\tmean_LHC\tmean_RHC\tVI_I\tVI_V\tVI_LHC\tVI_RHC"
              "\tFI_I\tFI_V\tFI_LHC\tFI_RHC\tchi2_I\tchi2_V\tchi2_LHC\tchi2_RHC\n";
    for (std::size_t j = 0; j < matched.front().channels.size(); ++j) {
        common << j+1 << '\t' << matched.front().velocityKmPerSecond[j];
        for (const auto* series : {&mean.flux, &variability.vi, &variability.fi, &variability.reducedChiSquared})
            for (const auto& pol : *series) common << '\t' << pol[j];
        common << '\n';
    }
    std::ofstream peaks(dest / "peaks.tsv");
    peaks << std::setprecision(17) << "filename\tvelocity\tI\tV\tLHC\tRHC\n";
    for (const auto& obs : matched) {
        const auto peak = spectral_analysis::peakMean(obs, 25, 60);
        peaks << fs::path(obs.absolutePath).filename().string() << '\t' << peak.velocity;
        fields(peaks, peak.flux); peaks << '\n';
    }
    std::ofstream noise(dest / "mean_rms.tsv");
    noise << std::setprecision(17) << "I\tV\tLHC\tRHC\n" << mean.rms[0];
    for (int i = 1; i < 4; ++i) noise << '\t' << mean.rms[i];
    noise << '\n';
    return 0;
}
