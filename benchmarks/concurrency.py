"""Offline execution-model and worker-lifecycle experiments for Phase 5."""

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import platform
import signal
import subprocess
import sys
import tarfile
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, thread_time

from . import concurrency_cases as cases
from .metrics import process_metrics, reset_peak
from .run import NATIVE_THREADS, block_network

MODELS = ("sequential", "threads", "spawn", "fork", "preload")
COUNTS = (1, 2, 4, 8)
MIXED = ("frequency_switch", "fits", "fits", "on_off", "fits", "fits") * 2
_PLAN = None
_GATE = None
_STARTUP = None


def initialize(plan, gate=None, inherited=False):
    global _PLAN, _GATE, _STARTUP
    before = perf_counter()
    _PLAN, _GATE = plan, gate
    if not inherited:
        sys.addaudithook(block_network)
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"ncu_salsa_rt4\.scan")
        cases.setup_astronomy(plan)
    _STARTUP = perf_counter() - before


def request(case, submitted, nested=False):
    start, cpu = perf_counter(), thread_time()
    obj = cases.open_case(_PLAN, case, nested)
    fields = cases.payload(_PLAN, case, obj)
    fingerprint = cases.checksum(fields)
    del fields
    if fingerprint != _PLAN["fingerprints"][case]:
        # A digest difference alone is not a scientific failure.
        cases.verify_golden(case, cases.payload(_PLAN, case, obj))
    paths = cases.temporary_paths(case, obj)
    del obj
    assert not any(Path(path).exists() for path in paths), paths
    finish = perf_counter()
    return {
        "case": case, "pid": os.getpid(), "submitted": submitted, "started": start, "finished": finish,
        "request_thread_cpu_s": thread_time() - cpu, "bitwise_match": fingerprint == _PLAN["fingerprints"][case],
    }


def warm():
    # Occupy each executor slot until every worker has initialized.
    before = perf_counter()
    if _GATE is not None:
        _GATE.wait(timeout=45)
    row = request("astronomy", perf_counter())
    return {"pid": row["pid"], "thread": threading.get_ident(), "initializer_s": _STARTUP,
            "first_load_s": row["finished"] - row["started"], "warm_s": perf_counter() - before,
            "bitwise_match": row["bitwise_match"]}


def proc_read(pid):
    # /proc stat supplies cumulative CPU ticks and resident pages for one process.
    _, _, fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")
    cols = fields.split()
    return {
        "cpu_s": (int(cols[11]) + int(cols[12])) / os.sysconf("SC_CLK_TCK"),
        "rss_bytes": int(cols[21]) * os.sysconf("SC_PAGE_SIZE"),
        "threads": int(cols[17]),
    }


def resident_detail(pid):
    result = proc_read(pid)
    fd_dir = Path(f"/proc/{pid}/fd")
    result["fd_count"] = len(list(fd_dir.iterdir())) - (pid == os.getpid())
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                result["pss_bytes"] = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return result


def latency_summary(values):
    ordered = sorted(values)
    return {"median": median(values), "p95": ordered[math.ceil(0.95 * len(values)) - 1], "max": ordered[-1]}


def summarize_rows(rows, wall, cpu, workers):
    groups = {"all": rows}
    for kind in ("fits", "raw"):
        subset = [row for row in rows if (row["case"] == "fits") == (kind == "fits")]
        if subset:
            groups[kind] = subset
    return {
        "wall_s": wall, "aggregate_cpu_s": cpu, "average_cpu_cores": cpu / wall,
        "requests_per_s": len(rows) / wall, "workers": workers,
        "distribution_s": {
            key: {
                "queue": latency_summary([r["started"] - r["submitted"] for r in results]),
                "service": latency_summary([r["finished"] - r["started"] for r in results]),
                "end_to_end": latency_summary([r["delivered"] - r["submitted"] for r in results]),
            }
            for key, results in groups.items()
        },
    }


def timed_burst(executor, pids, workload, workers, nested):
    stop = threading.Event()
    peak = {}

    def sample():
        while not stop.is_set():
            values = [proc_read(pid) for pid in pids]
            for field in ("rss_bytes", "threads"):
                peak[field] = max(peak.get(field, 0), sum(row[field] for row in values))
            stop.wait(0.025)

    baseline = {pid: resident_detail(pid) for pid in pids}
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    rows = []
    try:
        started = perf_counter()
        if executor is None:
            for case in workload:
                row = request(case, started, nested)
                rows.append({**row, "delivered": perf_counter()})
        else:
            def stamp(future):
                future.delivered = perf_counter()

            work = []
            for case in workload:
                future = executor.submit(request, case, perf_counter(), nested)
                future.add_done_callback(stamp)
                work.append(future)
            wait(work, timeout=100)
            for future in work:
                row = future.result(timeout=0)
                rows.append({**row, "delivered": getattr(future, "delivered", perf_counter())})
        wall = perf_counter() - started
    finally:
        stop.set()
        sampler.join()
    retained = {pid: resident_detail(pid) for pid in pids}
    for field in ("rss_bytes", "threads"):
        peak[field] = max(peak.get(field, 0), sum(row[field] for row in retained.values()))
    cpu = sum(retained[pid]["cpu_s"] - baseline[pid]["cpu_s"] for pid in pids)
    return {**summarize_rows(rows, wall, cpu, workers),
            "peak_aggregate_sampled": peak, "baseline": baseline, "retained": retained, "requests": rows}


def scenario(plan, model, count, waves, nested):
    started = perf_counter()
    if model in {"sequential", "threads", "preload"}:
        initialize(plan, threading.Barrier(count) if model == "threads" else None)
    if model in {"fork", "spawn"}:
        assert "astropy" not in sys.modules

    if model == "sequential":
        rows = [warm()]
        return scenario_bursts(None, rows, model, count, started, waves, nested)
    if model == "threads":
        pool = ThreadPoolExecutor(max_workers=count)
    else:
        # Preload has already imported SALSA and pinned astronomy in a single-threaded master.
        assert threading.active_count() == 1
        method = "fork" if model == "preload" else model
        ctx = mp.get_context(method)
        pool = ProcessPoolExecutor(max_workers=count, mp_context=ctx, initializer=initialize,
                                   initargs=(plan, ctx.Barrier(count), model == "preload"))
    with pool:
        futures = [pool.submit(warm) for _ in range(count)]
        rows = [f.result(timeout=75) for f in futures]
        assert len({(row["pid"], row["thread"]) for row in rows}) == count
        return scenario_bursts(pool, rows, model, count, started, waves, nested)


def scenario_bursts(pool, warmups, model, count, started, waves, nested):
    ready = perf_counter() - started
    pids = sorted({row["pid"] for row in warmups} | {os.getpid()})
    workloads = {"same": ("astronomy",) * 8, "mixed": MIXED}
    return {
        "model": model, "workers": count, "nested": nested, "ready_with_first_load_s": ready,
        "warmups": warmups, "bursts": {
            name: [timed_burst(pool, pids, workload, count, nested) for _ in range(waves)]
            for name, workload in workloads.items()
        },
    }


def baseline(plan):
    initialize(plan)
    out = {}
    for case in (*cases.RAW, "fits"):
        item = cases.open_case(plan, case)
        fields = cases.payload(plan, case, item)
        cases.verify_golden(case, fields)
        out[case] = cases.checksum(fields)
    return out


def lifecycle(plan, policy, count):
    import ctypes

    initialize(plan)
    reset_peak()
    rows, tracked = [], []
    with TemporaryDirectory(prefix="salsa-bad-request-") as directory, cases.explicit_epoch_formats(policy == "epochs"):
        broken = Path(directory) / "incomplete.tar.bz2"
        broken.write_bytes(b"synthetic incomplete archive")
        for i in range(count):
            paths = None
            bitwise_match = None
            start = perf_counter()
            if i % 12 == 5:
                from ncu_salsa_rt4 import ScanSet
                try:
                    ScanSet(str(broken))
                except tarfile.ReadError:
                    case = "expected_ReadError"
                else:
                    raise AssertionError("Corrupt archive unexpectedly loaded")
            else:
                case = ("astronomy", "frequency_switch", "fits")[i % 3]
                item = cases.open_case(plan, case)
                fields = cases.payload(plan, case, item)
                bitwise_match = cases.checksum(fields) == plan["fingerprints"][case]
                if not bitwise_match:
                    cases.verify_golden(case, fields)
                del fields
                paths = cases.temporary_paths(case, item)
                tracked.extend(cases.weak_graph(case, item))
                del item
            if policy == "collect":
                gc.collect()
            assert not any(Path(path).exists() for path in paths or ())
            assert not list(Path(os.environ["TMPDIR"]).glob("ncu_salsa_rt4_*"))
            rows.append({"case": case, "wall_s": perf_counter() - start, "process": process_metrics(),
                         "bitwise_match": bitwise_match,
                         "live_weakrefs": sum(ref() is not None for ref in tracked)})
    gc.collect()
    after_gc = {"process": process_metrics(), "live_weakrefs": sum(ref() is not None for ref in tracked)}
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)
    return {"policy": policy, "samples": rows, "after_gc": after_gc, "after_trim": process_metrics()}


def child(task):
    plan = json.loads(Path(task.pop("plan")).read_text())
    kind = task.pop("kind")
    if kind == "baseline":
        return baseline(plan)
    if kind == "startup":
        sys.addaudithook(block_network)
        return cases.missing_probe(plan, task["missing"])
    if kind == "lifecycle":
        return lifecycle(plan, **task)
    return scenario(plan, **task)


def run(args):
    from tests.regression.environment import ROOT

    result = {"schema": 1, "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "host": platform.platform(), "python": sys.version, "affinity": sorted(os.sched_getaffinity(0)),
              "scenarios": [], "lifecycle": [], "startup": {}}
    with TemporaryDirectory(prefix="salsa-phase5-") as directory:
        root = Path(directory)
        with cases.prepared_cache(root) as plan:
            plan["compact_memory"] = args.compact_memory
            result["compact_memory"] = args.compact_memory
            result["input"] = {"raw": plan["raw"], "fits": list(plan["fits"]), "cache": "shared read-only Phase 2"}
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))

            def launch(kind, *, native=1, **task):
                print(f"{kind} {task}", file=sys.stderr, flush=True)
                cache = f"missing-{task['missing']}" if kind == "startup" else "cache"
                with TemporaryDirectory(prefix="worker-tmp-", dir=root) as scratch:
                    env = dict(os.environ, XDG_CACHE_HOME=str(root / cache), XDG_CONFIG_HOME=str(root / "config"),
                               PYTHONDONTWRITEBYTECODE="1", TMPDIR=scratch)
                    env.update(dict.fromkeys(NATIVE_THREADS, str(native)))
                    spec = {"kind": kind, "plan": str(plan_path), **task}
                    with subprocess.Popen(
                        [sys.executable, "-m", "benchmarks.concurrency", "--child", json.dumps(spec)],
                        cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, start_new_session=True,
                    ) as process:
                        try:
                            stdout, _ = process.communicate(timeout=180)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.communicate()
                            raise
                        if process.returncode:
                            raise RuntimeError(f"{spec} exited with status {process.returncode}")
                    data = json.loads(stdout)
                    if kind == "scenario":
                        data["native_thread_limit"] = native
                    return data

            plan["fingerprints"] = launch("baseline")
            plan_path.write_text(json.dumps(plan))
            if args.section in ("all", "matrix"):
                models = [model for model in MODELS if model not in {"fork", "preload"} or "fork" in mp.get_all_start_methods()]
                for model in models:
                    for count in (1,) if model == "sequential" else args.workers:
                        result["scenarios"].append(launch("scenario", model=model, count=count,
                                                          waves=args.waves, nested=False))
            if args.section in ("all", "extras"):
                model = "preload" if "fork" in mp.get_all_start_methods() else "spawn"
                for count in args.workers:
                    if count > 1:
                        result["scenarios"].append(launch("scenario", model=model, count=count,
                                                          waves=args.waves, nested=True))
                result["scenarios"].append(launch("scenario", model="spawn", count=max(args.workers),
                                                  waves=args.waves, nested=False, native=4))
                for missing in ("IERS_B", "DE430"):
                    result["startup"][missing] = launch("startup", missing=missing)
            if args.section in ("all", "lifecycle"):
                for policy in args.lifecycle_policy or ("natural", "collect", "epochs"):
                    result["lifecycle"].append(launch("lifecycle", policy=policy, count=args.requests))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as target:
        json.dump(result, target, indent=2)
        target.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "matrix", "extras", "lifecycle"), default="all")
    parser.add_argument("--workers", type=int, nargs="+", choices=COUNTS, default=COUNTS)
    parser.add_argument("--waves", type=int, default=1)
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--lifecycle-policy", choices=("natural", "collect", "epochs"), action="append")
    parser.add_argument("--compact-memory", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/phase5.json"))
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
    elif min(args.waves, args.requests) < 1 or args.output.exists():
        parser.error("Use positive sample counts and a new output file.")
    else:
        run(args)


if __name__ == "__main__":
    main()
