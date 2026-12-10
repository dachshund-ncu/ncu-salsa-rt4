"""S.4 staged scalar time-series benchmark, no spectral matrix or GUI.

Each case is a fresh process. Optional tagged reference-only executable
reads exactly the serialized input rows and grid used by SALSA, one worker.
"""
from pathlib import Path
from time import perf_counter, process_time
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

from benchmarks.metrics import process_metrics, reset_peak
from ncu_salsa_rt4.time_series_analysis import (
    TimeSeries, TimeSeriesSelection, FrequencyGrid, prepare_time_series,
    _scan_trials, _storage, _BLOCK_CELLS, spectral_window, false_alarm_probability,
    false_alarm_level, rank_periodogram_peaks, fit_periodic_model, phase_fold,
    SignificanceLevel, PeriodogramResult,
)
from ncu_salsa_rt4.scientific_exports import serialize_result, TimeSeriesExportKind

ROOT=Path(__file__).resolve().parents[1]
MATRIX=(
    (128,1000,True,"irregular",2),
    (1000,10000,True,"seasonal",2),
    (3600,10000,False,"seasonal",1),
    (10000,1000,True,"seasonal",1),
    (128,100000,False,"irregular",1),
    (1000,100000,True,"seasonal",1),
)


def generate(n,mode):
    rng=np.random.default_rng(726141+n)
    indices=np.arange(n)
    if mode=="seasonal":
        offset=(indices//60)*365.25+(indices%60)*1.01+rng.uniform(0,.3,n)
    else:
        offset=np.cumsum(rng.uniform(.2,4.,n))
    time=55000.+offset
    amplitude=2*np.sin(offset*.17)+.3*np.cos(offset*.284)+rng.normal(0,.15,n)
    rms=rng.uniform(.1,.6,n)
    return np.column_stack((time,amplitude,rms))


def measure(operation):
    gc.collect()
    before=process_metrics()
    reset=reset_peak()
    wall,cpu=perf_counter(),process_time()
    value=operation()
    stats={"wall_s":perf_counter()-wall,"cpu_s":process_time()-cpu,
           "before_rss_bytes":before["rss_bytes"],"peak_reset":reset,**process_metrics()}
    return value,stats


def worker(source_path,config_path):
    rows=np.loadtxt(source_path)
    config=np.loadtxt(config_path)
    source=TimeSeries.from_arrays(*rows.T,unit="K",label="synthetic")
    selection=TimeSeriesSelection(config[0],config[1],bool(config[2]),bool(config[3]),config[4])
    grid=FrequencyGrid.from_bounds(config[5],config[6],int(config[7]))
    p,prep=measure(lambda:prepare_time_series(source,selection))
    f=grid.values
    (power,status,_,_),gls=measure(lambda:_scan_trials(p,f,False))
    window,win=measure(lambda:spectral_window(p,grid))
    (combined,combined_status,ordinary,weighted),both=measure(lambda:_scan_trials(p,f,True))
    np.testing.assert_array_equal(combined,power)
    np.testing.assert_array_equal(combined_status,status)
    np.testing.assert_array_equal(ordinary,window.ordinary)
    np.testing.assert_array_equal(weighted,window.weighted)
    del combined,combined_status,ordinary,weighted
    def significance():
        return (false_alarm_probability(p,power,grid.maximum),
                tuple(SignificanceLevel(q,false_alarm_level(p,q,grid.maximum)) for q in (.1,.01,.001)))
    (fap,levels),fap_t=measure(significance)
    peaks,rank_t=measure(lambda:rank_periodogram_peaks(f,power,fap))
    model,fit_t=measure(lambda:fit_periodic_model(p,peaks[0].frequency))
    folded,fold_t=measure(lambda:phase_fold(p,peaks[0].period,p.origin))
    result=PeriodogramResult(p,grid,_storage(power),_storage(fap),_storage(status,np.uint8),window,peaks,levels,model)
    # Model evaluation is optional; include it in exported folded result.
    export_fold=phase_fold(p,peaks[0].period,p.origin,fit_model=True)
    exports={}
    for name,r,kind in (
        ("prepared",p,None),("periodogram",result,None),
        ("ordinary_window",window,None),("weighted_window",window,TimeSeriesExportKind.WEIGHTED_WINDOW),
        ("peaks",result,TimeSeriesExportKind.PEAKS),("significance",result,TimeSeriesExportKind.SIGNIFICANCE),
        ("folded",export_fold,None),("model",model,None),
    ):
        text,timing=measure(lambda:serialize_result(r,time_series_kind=kind))
        timing["text_bytes"]=len(text.encode("utf-8"))
        exports[name]=timing
        del text
    for timing in (gls,win,both):
        timing["frequencies_per_second"]=grid.count/timing["wall_s"]
    return {"source_count":len(source),"unique":len(p),"frequencies":grid.count,
            "weighted":selection.weighted,"source_array_bytes":source.array_nbytes,
            "prepared_retained_array_bytes":p.array_nbytes,
            "periodogram_retained_array_bytes":result.array_nbytes,
            "folded_additional_array_bytes":folded.phases.nbytes,
            "max_block_cells":max(len(p),_BLOCK_CELLS),
            "best_index":peaks[0].index,"best_power":peaks[0].power,"best_period_days":peaks[0].period,
            "operations":{"prepare":prep,"gls":gls,"window":win,"combined_gls_window":both,
                          "fap_levels":fap_t,"rank":rank_t,"fit":fit_t,"fold":fold_t},
            "serialization":exports}


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--worker",action="store_true")
    ap.add_argument("--source",type=Path)
    ap.add_argument("--config",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--desktop-executable",type=Path)
    args=ap.parse_args()
    if args.worker:
        print(json.dumps(worker(args.source,args.config)))
        return
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    for n,m,weighted,mode,repetitions in MATRIX:
        name=f"n{n}-f{m}-w{int(weighted)}-{mode}"
        case=out/name
        case.mkdir()
        samples=generate(n,mode)
        config=np.array([samples[:,0].min(),samples[:,0].max(),int(weighted),1,.1,.0001,.45,m])
        source_path,config_path=case/"source.tsv",case/"config.tsv"
        np.savetxt(source_path,samples,fmt="%.17g",delimiter="\t")
        np.savetxt(config_path,[config],fmt="%.17g",delimiter="\t")
        np.testing.assert_array_equal(np.loadtxt(source_path),samples)
        np.testing.assert_array_equal(np.loadtxt(config_path),config)
        for repetition in range(repetitions):
            command=[sys.executable,"-m","benchmarks.s4_time_series","--worker",
                     "--source",str(source_path),"--config",str(config_path)]
            value=json.loads(subprocess.check_output(command,cwd=ROOT,text=True,
                    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}))
            value["mode"]=mode
            value["repetition"]=repetition
            value["fixture_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_path,config_path)}
            if args.desktop_executable:
                ref=json.loads(subprocess.check_output([str(args.desktop_executable.resolve()),"benchmark",
                                    str(source_path),str(config_path)],text=True,cwd=ROOT))
                assert ref["samples"]==value["unique"] and ref["frequencies"]==value["frequencies"]
                assert ref["best_index"]==value["best_index"]
                np.testing.assert_allclose(ref["best_power"],value["best_power"],rtol=2e-9,atol=2e-9)
                value["desktop_matched_one_worker"]=ref
            (case/f"run-{repetition}.json").write_text(json.dumps(value,indent=2)+"\n")
            print(name,repetition,flush=True)


if __name__=="__main__":
    main()
