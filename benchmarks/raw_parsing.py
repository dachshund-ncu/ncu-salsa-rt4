"""Profile RAW parser and constructor costs in fresh processes with frozen astronomy."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import warnings
from time import perf_counter, process_time
from unittest.mock import patch

from benchmarks.metrics import measure, process_metrics, reset_peak
from benchmarks.workloads import RAW_CASES, observation_input, fingerprint
from tests.regression.environment import load_manifest, reference_astronomy


def malformed_timings(path, repetitions):
    from ncu_salsa_rt4.scan import Scan, ScanLoadError

    with tarfile.open(path, "r|bz2") as archive:
        entry = next(entry for entry in archive if entry.isfile())
        with archive.extractfile(entry) as source:
            lines = source.read().decode().splitlines()[19:]
    scan = Scan.__new__(Scan)
    scan.fname = entry.name
    fixtures = {
        "early_bad_number": ["0 invalid", *lines[1:]],
        "late_bad_number": [*lines[:-1], "16387 invalid"],
        "late_nonfinite": [*lines[:-1], "16387 inf"],
        "truncated": lines[:-1],
    }

    def diagnose(invalid):
        try:
            scan.read_data(invalid)
        except ScanLoadError as exc:
            return exc.field, exc.reason
        raise AssertionError("Malformed scan was accepted")

    return {name: {"error": diagnose(invalid),
                   **measure(lambda: diagnose(invalid), repetitions, batch=25)}
            for name, invalid in fixtures.items()}


def sample(case, malformed_reps):
    from ncu_salsa_rt4 import ScanSet
    from ncu_salsa_rt4.scan import Scan

    scan_module = importlib.import_module("ncu_salsa_rt4.scan")
    manifest = load_manifest()
    path, info = observation_input(case, manifest)
    path.read_bytes()
    spans = defaultdict(lambda: [0., 0.])

    def timed(name, action):
        def measured(*args, **kwargs):
            wall, cpu = perf_counter(), process_time()
            try:
                return action(*args, **kwargs)
            finally:
                spans[name][0] += perf_counter() - wall
                spans[name][1] += process_time() - cpu
        return measured

    real_open = open

    class TimedFile:
        def __init__(self, filename, mode):
            self.file = real_open(filename, mode)

        def __enter__(self):
            self.file.__enter__()
            return self

        def readlines(self):
            return timed("readlines", self.file.readlines)()

        def __exit__(self, *exc):
            return self.file.__exit__(*exc)

    with reference_astronomy(manifest), warnings.catch_warnings(), ExitStack() as stack:
        warnings.simplefilter("ignore", RuntimeWarning)
        stack.enter_context(patch.object(scan_module, "open", TimedFile, create=True))
        for obj, attr, name in [
            (Scan, "read_file_metadata", "header_and_metadata"),
            (Scan, "_read_timestamp", "timestamp"),
            (Scan, "read_data", "acf"),
            (ScanSet, "read_scans_from_filenames", "parser"),
        ]:
            stack.enter_context(patch.object(obj, attr, timed(name, getattr(obj, attr))))
        before = process_metrics()
        peak_reset = reset_peak()
        observation = timed("total", ScanSet)(str(path), on_off=info["on_off"])
        retained = process_metrics()

    assert observation.noOfScans == info["scans"]
    spans["other_header"] = [
        header - timestamp for header, timestamp in zip(spans["header_and_metadata"], spans["timestamp"])
    ]
    return {"input": info, "stages": dict(spans), "rss_before": before["rss_bytes"],
            "rss_retained": retained["rss_bytes"], "peak_rss": retained["peak_rss_bytes"],
            "peak_reset": peak_reset, "fingerprint": fingerprint(observation),
            "malformed": malformed_timings(path, malformed_reps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--worker", choices=RAW_CASES)
    args = parser.parse_args()
    if args.worker:
        result = sample(args.worker, args.reps)
    else:
        result = {
            case: [
                json.loads(subprocess.check_output(
                    [sys.executable, "-m", "benchmarks.raw_parsing", "--worker", case],
                    text=True,
                ))
                for _ in range(args.reps)
            ]
            for case in RAW_CASES
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
