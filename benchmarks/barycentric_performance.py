"""Measure explicit offline worker startup, first use and warm barycentric throughput.

Run against an archived source and the current checkout with the same interpreter.
The driver alternates fresh processes. External affinity and BLAS settings are
inherited. Output includes all wall and CPU samples and Linux RSS high-water marks.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from benchmarks.metrics import measure, process_metrics, reset_peak

WORKLOADS = ("1", "archive", "64", "131", "1000", "10000")


def worker(root, archive, workload):
    from ncu_salsa_rt4 import initialize_astronomy

    start = perf_counter()
    report = initialize_astronomy(ut1_iers_b=root / "IERS_B_bundled")
    initialization = perf_counter() - start
    from astropy.time import Time
    import numpy as np
    from ncu_salsa_rt4 import ScanSet, _barycentric

    if workload == "archive":
        units = 30

        def operation():
            return ScanSet(archive)
    else:
        units = int(workload)
        times = Time(61096. + np.arange(units) / 86400., format="mjd", scale="utc")
        scans = [SimpleNamespace(time_of_observation=t, RA=(i % 131)*24/131, DEC=-90.+180*(i % 131)/130)
                 for i, t in enumerate(times)]

        def operation():
            return _barycentric._observation_barycentric(scans, 53.09546, 18.56406, 133.61)

    def sample(repeats, batch):
        reset = reset_peak()
        result = measure(operation, repeats, batch=batch, units=units)
        result.update(peak_reset=reset, **process_metrics())
        return result

    first = sample(1, 1)
    warm = sample(2 if workload in ("archive", "10000") else 3,
                  {"1": 20, "64": 5, "131": 3}.get(workload, 1))
    print(json.dumps(dict(module=_barycentric.__file__, affinity=sorted(os.sched_getaffinity(0)),
                          units=units, initialization_s=initialization, first=first, warm=warm,
                          kernel=str(report.de430))))


def main():
    from benchmarks.concurrency_cases import prepared_cache

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    args = parser.parse_args()
    sources = [("before", args.control.resolve()), ("after", Path(__file__).resolve().parents[1])]
    with TemporaryDirectory(dir=args.output.parent) as temp, prepared_cache(
            Path(temp), ("frequency_switch",)) as plan, args.output.open("x") as handle:
        archive = plan["raw"]["frequency_switch"][0]
        for i in range(args.rounds):
            for workload in args.workloads:
                for label, src in sources[::-1] if i % 2 else sources:
                    env = dict(os.environ, XDG_CACHE_HOME=f"{temp}/cache", XDG_CONFIG_HOME=f"{temp}/config",
                               PYTHONPATH=str(src))
                    out = subprocess.check_output(
                        [sys.executable, __file__, "--worker", temp, archive, workload],
                        cwd=temp, env=env, text=True)
                    record = json.loads(out)
                    assert Path(record["module"]).is_relative_to(src)
                    record.update(revision=label, workload=workload, round=i)
                    print(json.dumps(record), file=handle, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), *sys.argv[3:])
    else:
        main()
