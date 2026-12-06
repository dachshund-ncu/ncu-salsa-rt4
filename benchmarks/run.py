"""Run offline SALSA performance experiments and write JSON results."""

import argparse
import gzip
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from .metrics import process_metrics, summary
from .workloads import RAW_CASES, fits_worker, raw_worker, reuse_worker

NATIVE_THREADS = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def block_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError(f"An offline benchmark attempted {event}")


def import_worker():
    before = process_metrics()
    started, cpu_started = perf_counter(), process_time()
    import ncu_salsa_rt4  # noqa: F401
    result = {"wall_s": perf_counter() - started, "cpu_s": process_time() - cpu_started,
              "before": before, "after": process_metrics()}

    from astropy.config.paths import get_cache_dir_path
    from astropy.utils import data

    assert not data.conf.allow_internet
    assert get_cache_dir_path() == Path(os.environ["XDG_CACHE_HOME"]) / "astropy"
    return result


def worker(task):
    sys.addaudithook(block_network)
    if task["kind"] == "import":
        return import_worker()

    from astropy.config.paths import set_temp_config
    from tests.regression.environment import load_manifest, reference_astronomy

    manifest = load_manifest()
    # Known warnings are captured by the regression suite. Avoid their stderr cost in timing.
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"ncu_salsa_rt4\.scan")
    with TemporaryDirectory(prefix="salsa-bench-config-") as config, set_temp_config(config):
        setup_started = perf_counter()
        with reference_astronomy(manifest):
            import ncu_salsa_rt4  # noqa: F401

            setup = {"wall_s": perf_counter() - setup_started, "process": process_metrics()}
            if task["kind"] in {"raw", "profile"}:
                results = raw_worker(task, manifest)
            elif task["kind"] == "fits":
                results = fits_worker(task, manifest)
            else:
                results = reuse_worker(task, manifest)
    return {"task": task, "prepared_process_setup": setup, **results}


def prepare_import_cache(root, manifest):
    from astropy.config.paths import set_temp_cache
    from astropy.utils import data
    from tests.regression.environment import REFERENCES, verify_file

    cache = root / "cold-cache"
    config = root / "cold-config"
    (cache / "astropy").mkdir(parents=True)
    (config / "astropy").mkdir(parents=True)
    (config / "astropy/astropy.cfg").write_text("[utils.data]\nallow_internet = False\n")
    resource = manifest["astronomy"]["resources"]["IERS_B"]
    table = root / "iers-b"
    with gzip.open(REFERENCES / "astronomy" / resource["snapshot"], "rb") as source, table.open("wb") as target:
        shutil.copyfileobj(source, target)
    with set_temp_cache(cache):
        data.import_file_to_cache(resource["url"], verify_file(table, resource["sha256"]))
    return {"XDG_CACHE_HOME": str(cache), "XDG_CONFIG_HOME": str(config)}


def describe_environment(manifest, env, root):
    import numpy as np

    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    return {
        "salsa_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "salsa_version": version("ncu_salsa_rt4"),
        "python": sys.version, "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "kernel": platform.release(), "hardware": json.loads(subprocess.check_output(["lscpu", "-J"], text=True)),
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "logical_cpus": os.cpu_count(),
        "cpu_quota": cpu_max.read_text().strip() if cpu_max.is_file() else None,
        "cpu_governor_first_cpu": governor.read_text().strip() if governor.is_file() else None,
        "dependencies": {name: version(name) for name in manifest["dependencies"]},
        "astronomy": manifest["astronomy"], "native_thread_env": {key: env[key] for key in NATIVE_THREADS},
        "numpy_config": np.show_config(mode="dicts"),
        "default_scan_executor_max_workers": min(32, (os.cpu_count() or 1) + 4),
        "temporary_volume": subprocess.check_output(["stat", "-f", "-c", "%T", env["TMPDIR"]], text=True).strip(),
    }


def run(args):
    from tests.regression.environment import ROOT, find_de430, load_manifest

    manifest = load_manifest()
    kernel = find_de430(manifest["astronomy"]["resources"]["DE430"])
    env = dict(os.environ, SALSA_DE430_FILE=str(kernel.resolve()), PYTHONDONTWRITEBYTECODE="1")
    env.update(dict.fromkeys(NATIVE_THREADS, "1"))
    cases = (args.case,) if args.case else tuple(RAW_CASES)
    result = {"schema": 1, "raw": [], "profiles": [], "fits": [], "imports": []}

    def launch(task, extra_env=None):
        print(f"Running {task}", file=sys.stderr, flush=True)
        command = [sys.executable, "-m", "benchmarks.run", "--worker", json.dumps(task)]
        completed = subprocess.run(
            command, cwd=ROOT, env=env | (extra_env or {}), check=True, stdout=subprocess.PIPE, text=True,
        )
        return json.loads(completed.stdout)

    def enabled(section):
        return args.section in ("all", section)

    with TemporaryDirectory(prefix="salsa-phase4-") as directory:
        env["TMPDIR"] = directory
        result["environment"] = describe_environment(manifest, env, ROOT)
        if enabled("import"):
            cold_env = prepare_import_cache(Path(directory), manifest)
            result["imports"] = [launch({"kind": "import"}, cold_env) for _ in range(args.reps)]
            result["import_wall_s"] = summary([row["wall_s"] for row in result["imports"]])
        for case in cases:
            for optimized in (False, True):
                settings = {"case": case, "optimized": optimized}
                if enabled("raw"):
                    raw = [launch({"kind": "raw", "threaded": threaded, "repetitions": args.reps, **settings})
                           for threaded in (False, True)]
                    assert raw[0]["science_sha256"] == raw[1]["science_sha256"], settings
                    result["raw"].extend(raw)
                if enabled("profile"):
                    result["profiles"].append(launch({
                        "kind": "profile", "threaded": False, "repetitions": args.profile_reps, **settings,
                    }))
        if enabled("fits"):
            result["fits"] = [launch({"kind": "fits", "count": count, "repetitions": args.reps})
                              for count in (1, 4, 13, 52, 130)]
        if enabled("reuse"):
            result["reuse"] = {
                name: launch({"kind": "reuse", "rounds": args.reps, "collect": collect})
                for name, collect in (("natural_gc", False), ("explicit_gc", True))
            }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as target:
        json.dump(result, target, indent=2)
        target.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/phase4.json"))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--profile-reps", type=int, default=3)
    parser.add_argument("--section", choices=("all", "raw", "profile", "fits", "reuse", "import"), default="all")
    parser.add_argument("--case", choices=RAW_CASES, help="limit raw timing and profiling to one observation")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker))))
        return
    if args.reps < 1 or args.profile_reps < 1 or args.output.exists():
        parser.error("Use positive repetition counts and a new output file.")
    run(args)


if __name__ == "__main__":
    main()
