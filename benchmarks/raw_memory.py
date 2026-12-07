"""Measure live and post-discard RAW memory with natural garbage collection."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings
from time import perf_counter, process_time

from benchmarks.concurrency_cases import weak_graph
from benchmarks.metrics import process_metrics, reset_peak
from benchmarks.workloads import RAW_CASES, observation_input, raw_details
from tests.regression.environment import load_manifest, reference_astronomy


def sample(case, compact_memory):
    import ncu_salsa_rt4
    from ncu_salsa_rt4 import ScanSet

    manifest = load_manifest()
    path, info = observation_input(case, manifest)
    path.read_bytes()
    options = {"compact_memory": True} if compact_memory else {}
    with reference_astronomy(manifest), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        before = process_metrics()
        peak_reset = reset_peak()
        wall, cpu = perf_counter(), process_time()
        observation = ScanSet(str(path), on_off=info["on_off"], **options)
        elapsed = (perf_counter() - wall, process_time() - cpu)
        retained = process_metrics()
        tracked = weak_graph(case, observation)
        details = raw_details(observation)
        assert observation.noOfScans == info["scans"]
        del observation
        after = process_metrics()
        alive = sum(ref() is not None for ref in tracked)
    return {
        "input": info, "compact_memory": compact_memory, "wall_s": elapsed[0], "cpu_s": elapsed[1],
        "before": before, "retained": retained, "after_discard": after, "peak_reset": peak_reset,
        "details": details, "live_weakrefs_after_discard": alive, "source": ncu_salsa_rt4.__file__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--worker", choices=RAW_CASES)
    parser.add_argument("--compact-memory", action="store_true")
    parser.add_argument("--control-source", type=Path, help="Interleave control and compact samples using this source root")
    args = parser.parse_args()
    if args.worker:
        result = sample(args.worker, args.compact_memory)
    else:
        candidate = os.environ.copy()
        modes = {"compact" if args.compact_memory else "default": (args.compact_memory, candidate)}
        if args.control_source:
            control = candidate | {"PYTHONSAFEPATH": "1", "PYTHONPATH": os.pathsep.join((
                str(args.control_source.resolve()), str(Path.cwd()),
            ))}
            modes = {"control": (False, control), "compact": (True, candidate)}
        result = {mode: {case: [] for case in RAW_CASES} for mode in modes}
        for case in RAW_CASES:
            for repetition in range(args.reps):
                order = list(modes) if repetition % 2 == 0 else list(reversed(modes))
                for mode in order:
                    compact, env = modes[mode]
                    extra = ["--compact-memory"] if compact else []
                    result[mode][case].append(json.loads(subprocess.check_output(
                        [sys.executable, "-m", "benchmarks.raw_memory", "--worker", case, *extra],
                        env=env, text=True, timeout=60,
                    )))
        if not args.control_source:
            result = next(iter(result.values()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
