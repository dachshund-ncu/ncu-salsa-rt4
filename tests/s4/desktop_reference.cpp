// Reference-only probe: compile against checksum-verified RT4SV++ tag 2.10.
// Never linked into SALSA or installed as a runtime backend.
#include "data/time_series_analysis.h"
#include <filesystem>
#include <chrono>
#include <ctime>
#include <sys/resource.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs=std::filesystem;
namespace ts=time_series;

auto read(const fs::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot read "+path.string());
    std::vector<std::vector<double>> rows;
    std::string line,token;
    while(std::getline(input,line)) {
        std::istringstream stream(line);
        std::vector<double> values;
        while(stream>>token) values.push_back(std::stod(token));
        rows.push_back(std::move(values));
    }
    return rows;
}
auto output(const fs::path& path) {
    std::ofstream stream(path);
    stream<<std::setprecision(17);
    return stream;
}
// Read exactly the same 17-digit input rows and grid as the Python benchmark.
int benchmark(const fs::path& sourcePath, const fs::path& configPath) {
    const auto config=read(configPath).front();
    auto source=std::make_shared<ts::Snapshot>();
    for(const auto& row:read(sourcePath)) {
        spectral_container::VelocityAverageEpoch e{};
        e.mjd=row[0];e.flux.fill(row[1]);e.rms.fill(row[2]);
        e.observationNumber=source->epochs.size()+1;source->epochs.push_back(e);
    }
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();auto cpu=std::clock();
    auto p=ts::prepare(source,StokesI,{config[0],config[1],bool(config[2]),bool(config[3]),config[4]});
    double prep=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    auto r=ts::scan(p,{config[5],config[6],(config[6]-config[5])/(config[7]-1),std::size_t(config[7])},1);
    start=Clock::now();
    auto folded=ts::fold(p,1/r.trials[r.peaks.front()].frequency,p.origin);
    double fold=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
    std::cout<<std::setprecision(17)<<"{\"samples\":"<<p.samples.size()<<",\"frequencies\":"<<r.grid.count
        <<",\"prepare_ms\":"<<prep<<",\"scan_ms\":"<<r.scanMs<<",\"fap_ms\":"<<r.fapMs
        <<",\"peak_ms\":"<<r.peakMs<<",\"fold_ms\":"<<fold<<",\"cpu_ms\":"<<1000.*(std::clock()-cpu)/CLOCKS_PER_SEC
        <<",\"peak_rss_kib\":"<<usage.ru_maxrss<<",\"best_index\":"<<r.peaks.front()
        <<",\"best_power\":"<<r.trials[r.peaks.front()].power<<"}\n";
    return 0;
}
int main(int argc,char** argv) {
    if(argc==4 && std::string(argv[1])=="benchmark") return benchmark(argv[2],argv[3]);
    if(argc!=3) return 2;
    const fs::path root=argv[1],destination=argv[2];
    if(fs::exists(destination)) throw std::runtime_error("Reference destination must be new");
    fs::create_directories(destination);
    std::size_t count=0;
    for(const auto& entry:fs::directory_iterator(root)) {
        auto d=entry.path();
        if(!fs::is_regular_file(d/"config.tsv"))continue;
        auto config=read(d/"config.tsv").front();
        auto source=std::make_shared<ts::Snapshot>();
        source->mode=ts::Snapshot::Mode::NearestVelocity;
        source->intensityUnit="K";
        for(const auto& row:read(d/"source.tsv")) {
            spectral_container::VelocityAverageEpoch e{};
            e.mjd=row[0];e.flux.fill(row[1]);e.rms.fill(row[2]);
            e.observationNumber=source->epochs.size()+1;
            source->epochs.push_back(e);
        }
        auto p=ts::prepare(source,StokesI,{config[0],config[1],bool(config[2]),bool(config[3]),config[4]});
        ts::Grid grid{config[5],config[6],(config[6]-config[5])/(config[7]-1),std::size_t(config[7])};
        auto r=ts::scan(p,grid,1);
        auto model=ts::fit(p,1/config[14]);
        auto fold=ts::fold(p,config[14],config[15]);
        auto dir=destination/d.filename();
        fs::create_directory(dir);
        auto trials=output(dir/"trials.tsv");
        for(const auto& t:r.trials) trials<<t.frequency<<'\t'<<t.power<<'\t'<<t.window<<'\t'<<t.weightedWindow<<'\t'<<t.fap<<'\n';
        auto prepared=output(dir/"prepared.tsv");
        for(const auto& s:p.samples) prepared<<s.sourceIndex<<'\t'<<s.mjd<<'\t'<<s.amplitude<<'\t'<<s.rms<<'\t'<<s.effective<<'\t'<<s.weight<<'\n';
        auto stats=output(dir/"statistics.tsv");
        const auto& s=p.statistics;
        stats<<s.source<<'\t'<<s.interval<<'\t'<<s.invalid<<'\t'<<s.invalidTime<<'\t'<<s.duplicates<<'\t'<<s.unique<<'\t'<<s.baseline<<'\t'<<p.origin<<'\t'<<p.varianceTime<<'\n';
        auto peaks=output(dir/"peaks.tsv");
        for(auto i:r.peaks)peaks<<i<<'\n';
        auto levels=output(dir/"levels.tsv");
        for(auto v:r.thresholds)levels<<v<<'\n';
        auto coefficients=output(dir/"model.tsv");
        coefficients<<model.origin<<'\t'<<model.frequency<<'\t'<<model.offset<<'\t'<<model.cosine<<'\t'<<model.sine<<'\t'<<model.power<<'\n';
        auto folded=output(dir/"folded.tsv");
        for(auto v:fold)folded<<v.sampleIndex<<'\t'<<v.phase<<'\t'<<model.evaluatePhase(v.phase,config[15])<<'\n';
        ++count;
    }
    if(count!=18)throw std::runtime_error("Expected all 18 pinned cases");
    std::cout<<"Captured "<<count<<" tagged Desktop cases\n";
}
