"""Replay Phase 1 and current SALSA workloads with common inputs and astronomy data.

The control root must contain the Phase 1 production package and an extracted
upstream barycorrpy 0.4.4 wheel. The active interpreter supplies all other dependencies.
"""

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

from . import concurrency_cases as cases
from .metrics import process_metrics, reset_peak
from .run import NATIVE_THREADS, block_network
from .workloads import RAW_CASES, fingerprint, fits_worker, raw_details


def raw_sample(plan, case):
    info = plan["raw"][case][1]
    Path(plan["raw"][case][0]).read_bytes()
    before = process_metrics()
    peak_reset = reset_peak()
    wall, cpu = perf_counter(), process_time()
    observation = cases.raw_observation(plan, case)
    elapsed = (perf_counter() - wall, process_time() - cpu)
    live = process_metrics()
    assert observation.noOfScans == info["scans"]
    details = raw_details(observation)
    digest = fingerprint(observation)
    tracked = cases.weak_graph(case, observation)
    del observation
    return {"input": info, "wall_s": elapsed[0], "cpu_s": elapsed[1], "before": before,
            "live": live, "peak_reset": peak_reset, "after_discard": process_metrics(), "details": details,
            "weakrefs_alive": sum(ref() is not None for ref in tracked), "science_sha256": digest}


def worker(plan, kind, value):
    from .fits_resources import measure as fits_resources
    from .profile_raw import profile_observation
    from tests.regression.environment import load_manifest

    sys.addaudithook(block_network)
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"ncu_salsa_rt4\.scan")
    if kind in ("raw", "profile"):
        cases.setup_astronomy(plan)
    if kind == "raw":
        return raw_sample(plan, value)
    if kind == "profile":
        return profile_observation(lambda: cases.raw_observation(plan, value), fingerprint)
    if kind == "fits":
        return fits_worker({"count": int(value), "repetitions": 7}, load_manifest())
    return fits_resources(value, 130)


def run(args):
    from tests.regression.environment import ROOT, load_manifest

    control = args.phase1_source.resolve()
    if not all((control / path).exists() for path in ("ncu_salsa_rt4", "barycorrpy-0.4.4.dist-info")):
        raise ValueError("The control must contain Phase 1 SALSA and the unpacked barycorrpy 0.4.4 wheel")
    environment = {"host": platform.platform(), "python": sys.version, "cpus": sorted(os.sched_getaffinity(0)),
                   "dependencies": {key: version(key) for key in load_manifest()["dependencies"]},
                   "candidate_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   "control_revision": "401ff26360ce2358d5ebc1b7147a6e92bcafdb09", "control_barycorrpy": "0.4.4"}
    base_env = dict(os.environ, PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1")
    base_env.update(dict.fromkeys(NATIVE_THREADS, "1"))
    result = {"environment": environment, "measurements": []}
    with tempfile.TemporaryDirectory(prefix="salsa8-audit-") as temp_dir:
        root = Path(temp_dir)
        with cases.prepared_cache(root / "prepared", RAW_CASES) as plan:
            prepared = Path(plan["root"])
            plan_file = root / "plan.json"

            def launch(module, options, mode, timeout=100):
                plan["compact_memory"] = mode == "compact"
                plan_file.write_text(json.dumps(plan))
                roots = (control, ROOT) if mode == "phase1" else (ROOT,)
                with tempfile.TemporaryDirectory(prefix="worker-", dir=root) as scratch:
                    env = base_env | {"PYTHONPATH": os.pathsep.join(map(str, roots)), "TMPDIR": scratch,
                                      "XDG_CACHE_HOME": str(prepared / "cache"),
                                      "XDG_CONFIG_HOME": str(prepared / "config")}
                    command = [sys.executable, "-m", module, *options]
                    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=env, cwd=ROOT,
                                          start_new_session=True) as process:
                        try:
                            output, _ = process.communicate(timeout=timeout)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.communicate()
                            raise
                        if process.returncode:
                            raise subprocess.CalledProcessError(process.returncode, command, output=output)
                return json.loads(output)

            def record(category, value, reps, modes, operation):
                print(f"{category} {value}", file=sys.stderr, flush=True)
                samples = {mode: [] for mode in modes}
                for i in range(reps):
                    for mode in modes if i % 2 == 0 else reversed(modes):
                        samples[mode].append(operation(mode))
                result["measurements"].append({"category": category, "value": value, "samples": samples})

            default_modes = ("phase1", "current")
            raw_modes = (*default_modes, "compact")
            if args.section in ("single", "fits"):
                raw_jobs = (
                    ("raw", RAW_CASES, 5, raw_modes),
                    ("profile", RAW_CASES, 3, default_modes),
                )
                fits_jobs = (
                    ("fits", (1, 13, 130), 3, default_modes),
                    ("fits_resources", ("path", "bytes", "file_storage"), 3, default_modes),
                )
                jobs = raw_jobs + fits_jobs if args.section == "single" else fits_jobs
                for kind, values, reps, modes in jobs:
                    for value in values:
                        command = ["--worker", str(plan_file), kind, str(value)]
                        record(kind, value, reps, modes, lambda mode: launch("benchmarks.final_audit", command, mode))
                if args.section == "single":
                    for kind in ("package", "fits", "raw"):
                        path = (plan["raw"]["astronomy"][0] if kind == "raw" else next(iter(plan["fits"].values())))
                        command = ["--worker", kind, "--input", path, "--resources", str(prepared)]
                        record("startup", kind, 5, default_modes,
                               lambda mode: launch("benchmarks.import_isolation", command, mode))
            else:
                def concurrent(mode, kind, **settings):
                    spec = {"plan": str(plan_file), "kind": kind, **settings}
                    return launch("benchmarks.concurrency", ["--child", json.dumps(spec)], mode, timeout=300)

                # The existing Phase 5 worker verifies snapshots and computes the fixed work-mix digests.
                fingerprints = {mode: concurrent(mode, "baseline") for mode in raw_modes}
                result["fingerprints"] = fingerprints

                def with_fingerprints(mode, kind, **settings):
                    plan["fingerprints"] = fingerprints[mode]
                    return concurrent(mode, kind, **settings)

                if args.section == "lifecycle":
                    for count in (60, 300):
                        record("lifecycle", count, 1, raw_modes,
                               lambda mode: with_fingerprints(mode, "lifecycle", policy="natural", count=count))
                else:
                    for model, count in (("sequential", 1), ("threads", 4), ("spawn", 4)):
                        record("concurrency", model, 1, raw_modes, lambda mode: with_fingerprints(
                            mode, "scenario", model=model, count=count, waves=3, nested=False))
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--section", choices=("single", "fits", "lifecycle", "concurrent"), default="single")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        plan, kind, value = args.worker
        print(json.dumps(worker(json.loads(Path(plan).read_text()), kind, value)))
    elif args.phase1_source and args.output and not args.output.exists():
        run(args)
    else:
        parser.error("Specify --phase1-source and a new --output path")


if __name__ == "__main__":
    main()
