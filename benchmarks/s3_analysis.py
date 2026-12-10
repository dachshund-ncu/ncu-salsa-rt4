"""S.3 initial native-analysis baseline; one fresh process per workload.

Synthetic in-memory inputs, exact shared axes, distinct immutable float32
rows, no I/O in computation timing. Serialization timed separately.
"""
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter, process_time
import argparse
import gc
import json
import os
import subprocess
import sys

import numpy as np

from benchmarks.metrics import process_metrics, reset_peak
from ncu_salsa_rt4 import NativeSpectrum, NativeVelocityAxis, SpectralDataset
from ncu_salsa_rt4.observation import ObservationIdentity, PolarizationRms, _ArrayStorage
from ncu_salsa_rt4.spectral_analysis import (
    ChannelInterval, VelocityInterval, FullNative, NearestVelocity, ReferenceChannels,
    average_over_velocity, integrated_flux_density, average_over_time, peak_light_curve,
    variability, CurveResult, TimeAverageResult, VariabilityResult, IncompatibleGridError,
)
from ncu_salsa_rt4.scientific_exports import serialize_result, VariabilityStatistic

ROOT = Path(__file__).resolve().parents[1]


def make_dataset(count, heterogeneous):
    base = NativeSpectrum.from_fits(ROOT/"tests/data/fits_files/cepa_58341422_AVR.fits")
    widths = [1024, 2048, 8192, 22000] if heterogeneous else [2048]
    axes = [NativeVelocityAxis.from_values(np.linspace(-20+i*.2, 20+i*.2, width))
            for i,width in enumerate(widths)]
    templates = [np.sin(axis.values*.7) + 2*np.exp(-axis.values**2/8) for axis in axes]
    records = []
    for i in range(count):
        j = i%len(axes)
        axis = axes[j]
        # Distinct buffers with deterministic, nonidentical observations.
        rows = [np.asarray((1+(i%23)*.01)*templates[j] + (k+1)*.03*np.cos(axis.values+i*.01),
                           dtype=np.float32) for k in range(4)]
        date = datetime(2024,1,1)+timedelta(seconds=i)
        metadata = replace(base.metadata, iso_time=date.isoformat(), mjd=60310+i/86400)
        records.append(NativeSpectrum(ObservationIdentity.create(f"epoch-{i:05d}.fits", input_index=i),
                       metadata,axis,PolarizationRms(.1,.12,.14,.16),
                       *(_ArrayStorage.capture(row) for row in rows)))
    return SpectralDataset(tuple(records))


def elapsed(operation):
    gc.collect()
    baseline = process_metrics()
    reset = reset_peak()
    wall, cpu = perf_counter(), process_time()
    obj = operation()
    timing = {"wall_s":perf_counter()-wall, "cpu_s":process_time()-cpu,
              "before_rss_bytes":baseline["rss_bytes"], "peak_reset":reset,
              **process_metrics()}
    return obj, timing


def result_bytes(obj):
    # Numerical array payload exact; curve result numbers are Python scalars
    # and metadata refs, not another matrix.
    if isinstance(obj, TimeAverageResult):
        return {"retained_array_bytes":obj.flux.nbytes,"shared_axis_bytes":obj.axis.nbytes}
    if isinstance(obj, VariabilityResult):
        return {"retained_array_bytes":sum(x.nbytes for x in (obj.vi,obj.fi,obj.reduced_chi_squared,obj.flags)),
                "shared_axis_bytes":obj.axis.nbytes}
    return {"retained_array_bytes":0,"curve_rows":len(obj.rows)}


def worker(count, mixed):
    dataset, construction = elapsed(lambda: make_dataset(count,mixed))
    selections = {
        "nearest":lambda: average_over_velocity(dataset,NearestVelocity(1.2)),
        "local_aov":lambda:average_over_velocity(dataset,ChannelInterval(101,120)),
        "physical_aov":lambda:average_over_velocity(dataset,VelocityInterval(-2.,4.)),
        "reference_aov":lambda:average_over_velocity(dataset,ReferenceChannels(dataset[0].identity.observation_id,101,120)),
        "integration_full":lambda:integrated_flux_density(dataset,FullNative()),
        "integration_physical":lambda:integrated_flux_density(dataset,VelocityInterval(-2.,4.)),
        "integration_channels":lambda:integrated_flux_density(dataset,ChannelInterval(101,120)),
        "aot":lambda:average_over_time(dataset),
        "peak":lambda:peak_light_curve(dataset,ChannelInterval(101,120)),
        "variability":lambda:variability(dataset,relative_error=.05),
    }
    results = {}
    for name,operation in selections.items():
        try:
            obj,timing = elapsed(operation)
        except IncompatibleGridError as exc:
            results[name] = {"status":"incompatible_grid", "reason":str(exc)}
            continue
        timing.update(result_bytes(obj))
        def export():
            if isinstance(obj,VariabilityResult):
                return [serialize_result(obj,statistic=stat) for stat in VariabilityStatistic]
            return [serialize_result(obj)]
        text,serialization = elapsed(export)
        serialization["text_bytes"] = sum(len(s.encode("utf-8")) for s in text)
        results[name] = {"computation":timing,"serialization":serialization}
        del obj,text
    return {"count":count,"heterogeneous":mixed,"construction":construction,
            "dataset_array_bytes":dataset.array_nbytes,"unique_axes":dataset.unique_axis_count,
            "operations":results}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--count",type=int)
    parser.add_argument("--mixed",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.count,args.mixed)))
        return
    args.output.mkdir(parents=True,exist_ok=False)
    for mixed in (False,True):
        for count in (128,1000,3600,10000):
            name = f"{'heterogeneous' if mixed else 'homogeneous'}-{count}"
            command = [sys.executable,"-m","benchmarks.s3_analysis","--worker","--count",str(count)]
            if mixed:
                command.append("--mixed")
            output = subprocess.check_output(command,cwd=ROOT,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1",
                         "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},text=True)
            (args.output/f"{name}.json").write_text(json.dumps(json.loads(output),indent=2)+"\n")
            print(name,flush=True)


if __name__ == "__main__":
    main()
