"""Measure archive extraction and full raw reduction with frozen astronomy."""

import argparse
import json
import subprocess
import sys
import warnings
from time import perf_counter, process_time
from unittest.mock import patch

from benchmarks.metrics import process_metrics, reset_peak
from benchmarks.workloads import RAW_CASES
from tests.regression.environment import input_path, load_manifest, reference_astronomy


def sample(case):
    from ncu_salsa_rt4 import ScanSet

    relative, on_off, scans = RAW_CASES[case]
    path = input_path(relative)
    path.read_bytes()  # Warm filesystem pages before sampling.
    unpack = ScanSet._ScanSet__unpack_archive
    result = {}

    def timed_unpack(reader, filename, directory):
        wall, cpu = perf_counter(), process_time()
        paths = unpack(reader, filename, directory)
        result.update(extraction_wall_s=perf_counter() - wall,
                      extraction_cpu_s=process_time() - cpu)
        return paths

    with reference_astronomy(load_manifest()), warnings.catch_warnings(), patch.object(
        ScanSet, "_ScanSet__unpack_archive", timed_unpack
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        result["peak_reset"] = reset_peak()
        wall, cpu = perf_counter(), process_time()
        observation = ScanSet(str(path), on_off=on_off)
        result.update(total_wall_s=perf_counter() - wall, total_cpu_s=process_time() - cpu)
        result["peak_rss_bytes"] = process_metrics()["peak_rss_bytes"]
        assert observation.noOfScans == scans
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--worker", choices=RAW_CASES)
    args = parser.parse_args()
    if args.worker:
        result = sample(args.worker)
    else:
        result = {
            case: [
                json.loads(subprocess.check_output(
                    [sys.executable, "-m", "benchmarks.archive_extraction", "--worker", case],
                    text=True,
                ))
                for _ in range(args.reps)
            ]
            for case in RAW_CASES
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
