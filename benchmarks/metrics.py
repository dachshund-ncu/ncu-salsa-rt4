"""Timing and Linux process measurements used by the benchmark subprocesses."""

import gc
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time


def summary(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def measure(operation, repetitions, *, batch=1, units=1):
    wall, cpu = [], []
    for _ in range(repetitions):
        started = perf_counter()
        cpu_started = process_time()
        if batch == 1:
            result = operation()
        else:
            for _ in range(batch):
                result = operation()
                del result
        cpu.append((process_time() - cpu_started) / batch)
        wall.append((perf_counter() - started) / batch)
        if batch == 1:
            del result
    return {
        "wall_s": summary(wall), "cpu_s": summary(cpu), "wall_samples_s": wall, "cpu_samples_s": cpu,
        "batch_size": batch, "units_per_s": units / median(wall),
    }


def process_metrics():
    fields = {"VmRSS": "rss_bytes", "VmHWM": "peak_rss_bytes", "RssAnon": "anon_rss_bytes",
              "RssFile": "file_rss_bytes", "Threads": "threads"}
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, entry = line.partition(":")
        if name in fields:
            values[fields[name]] = int(entry.split()[0]) * (1 if name == "Threads" else 1024)
    # Listing /proc/self/fd temporarily opens one descriptor itself.
    values["fd_count"] = len(os.listdir("/proc/self/fd")) - 1
    return values


def reset_peak():
    try:
        Path("/proc/self/clear_refs").write_text("5\n")
    except OSError:
        return False
    return True


def measure_resources(operation, describe, *, collect=True):
    if collect:
        gc.collect()
    before = process_metrics()
    reset = reset_peak()
    obj = operation()
    # Capture the operation peak before inspecting its outputs.
    retained = process_metrics()
    details = describe(obj)
    del obj
    if collect:
        gc.collect()
    return {
        "before": before, "retained": retained, "after_discard": process_metrics(),
        "peak_reset": reset, "details": details,
    }
