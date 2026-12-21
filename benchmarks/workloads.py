"""Observed workloads for the timing and resource benchmark workers."""

import hashlib
import sys
import tarfile
from pathlib import Path
from time import perf_counter, process_time

from .metrics import measure, measure_resources, process_metrics, reset_peak
from .profile_raw import profile_observation

RAW_CASES = {
    "astronomy": ("tests/data/archives/g32p74_20260226.tar.bz2", False, 20),
    "frequency_switch": ("tests/data/archives/g30p398_20160517.tar.bz2", False, 30),
    "on_off": ("ssddr/tests/sample_data_k/g111p25_20170318.tar.bz2", True, 40),
    "large": ("tests/data/archives/g22p356_20131204.tar.bz2", False, 60),
}
SCIENCE_FIELDS = {
    "scan_calibrated_mK": "spectr_bbc_final", "scan_baryvel": "baryvel", "scan_lsrvel": "lsrvel",
    "scan_Vdop": "Vdop", "scan_fsky": "fsky", "scan_fr": "fr", "scan_mjd": "mjd", "scan_tsys": "tsys",
}


def observation_input(case, manifest):
    from tests.regression.environment import input_path, sha256

    relative, on_off, scans = RAW_CASES[case]
    path = input_path(relative)
    digest = sha256(path)
    if relative in manifest["input_sha256"] and digest != manifest["input_sha256"][relative]:
        raise ValueError(f"Observation checksum mismatch: {path}")
    return path, {"archive": relative, "on_off": on_off, "scans": scans, "sha256": digest,
                  "compressed_bytes": path.stat().st_size}


def science_arrays(observation):
    import numpy as np

    arrays = {key: np.asarray([getattr(scan, field) for scan in observation.scans])
              for key, field in SCIENCE_FIELDS.items()}
    arrays["pair_spectra_K"] = np.asarray([pair.pols for pair in observation.mergedScans])
    arrays["pair_mjd"] = np.asarray([pair.mjd for pair in observation.mergedScans])
    return arrays


def fingerprint(observation):
    digest = hashlib.sha256()
    for array in science_arrays(observation).values():
        digest.update(array.tobytes())
    return digest.hexdigest()


def historical_rest_options(scan_set):
    """Use Phase 2 REST for golden comparisons, including on pre-policy control revisions."""
    return {"rest_policy": "legacy"} if hasattr(scan_set, "rest_policy") else {}


def verify_observation(observation, case, optimized):
    import numpy as np

    from tests.regression.checks import tolerance
    from tests.regression.environment import REFERENCES

    assert observation.noOfScans == RAW_CASES[case][2]
    if case != "large":
        mode = "optimized" if optimized else "scalar"
        with np.load(REFERENCES / f"{case}_{mode}.npz", allow_pickle=False) as expected:
            for name, actual in science_arrays(observation).items():
                rtol, atol = tolerance(name)
                np.testing.assert_allclose(actual, expected[name], rtol=rtol, atol=atol, err_msg=name)


def retained_arrays(items):
    """Count directly held NumPy storage once, including storage shared by field aliases."""
    import numpy as np

    seen = set()
    result = {}
    for item in items:
        for field, value in vars(item).items():
            if not isinstance(value, np.ndarray):
                continue
            while isinstance(value.base, np.ndarray):
                value = value.base
            if id(value) not in seen:
                result[field] = result.get(field, 0) + value.nbytes
                seen.add(id(value))
    return result


def raw_details(observation):
    scans = observation.scans
    items = [observation, *scans, *observation.mergedScans]
    arrays = retained_arrays(items)
    parsed = [row for scan in scans for slot in range(1, 5)
              if (row := getattr(scan, f"bbc{slot}I", None)) is not None]
    containers = {id(value): value for item in items for value in (vars(item), *vars(item).values())
                  if isinstance(value, (dict, list, tuple))}
    return {
        "array_bytes_by_field": arrays, "array_bytes": sum(arrays.values()),
        "python_container_bytes": sum(map(sys.getsizeof, containers.values())),
        "parsed_acf_list_bytes": sum(sys.getsizeof(row) + sum(map(sys.getsizeof, row)) for row in parsed),
        "remaining_extracted_paths": sum(Path(scan.fname).exists() for scan in scans),
        "distinct_barycentric_inputs": len({(s.isotime, s.RA, s.DEC) for s in scans}),
    }


def raw_worker(task, manifest):
    from ncu_salsa_rt4 import ScanSet

    case = task["case"]
    path, input_row = observation_input(case, manifest)

    def load():
        return ScanSet(str(path), on_off=input_row["on_off"], use_optimized_methods=task["optimized"],
                       use_multithreaded_utils=task["threaded"], **historical_rest_options(ScanSet))

    # First observation in this process initializes time/ephemeris work after package setup.
    before_first = process_metrics()
    peak_reset = reset_peak()
    started, cpu_started = perf_counter(), process_time()
    first = load()
    cold = {"wall_s": perf_counter() - started, "cpu_s": process_time() - cpu_started, "peak_reset": peak_reset}
    cold["process"] = process_metrics()
    verify_observation(first, case, task["optimized"])
    expected_fingerprint = fingerprint(first)
    del first
    result = {"input": input_row, "first": cold, "before_first": before_first,
              "science_sha256": expected_fingerprint}
    if task["kind"] == "profile":
        rows = [profile_observation(load, fingerprint) for _ in range(task["repetitions"])]
        assert all(row["science_sha256"] == expected_fingerprint for row in rows)
        result["profiles"] = rows
    else:
        result["timing"] = measure(load, task["repetitions"], units=input_row["scans"])
        result["resources"] = measure_resources(load, raw_details)
        with tarfile.open(path, "r:bz2") as stream:
            members = [member for member in stream if member.isfile()]
        result["input"]["extracted_logical_bytes"] = sum(member.size for member in members)
    return result


def fits_worker(task, manifest):
    import numpy as np
    from werkzeug.datastructures import FileStorage

    from ncu_salsa_rt4 import FitsCube, FitsSpectrum
    from tests.regression.environment import input_path, verify_file

    names = [name for name in manifest["fits"]["paths"] if name.endswith("_AVR.fits")]
    paths = [verify_file(input_path(name), manifest["input_sha256"][name]) for name in names]
    count = task["count"]
    selected = [paths[index % len(paths)] for index in range(count)]
    payloads = {path: path.read_bytes() for path in set(selected)}
    lower, upper = manifest["fits"]["channel_bounds_exclusive"]
    velocity = manifest["fits"]["light_curve_velocity_km_s"]
    repetitions = task["repetitions"]

    def representation(path, kind):
        from io import BytesIO

        if kind == "path":
            return str(path)
        stream = BytesIO(payloads[path])
        stream.name = path.name
        return FileStorage(stream, filename=path.name) if kind == "file_storage" else stream

    def cube(kind):
        return FitsCube(cat_with_source=str(paths[0].parent),
                        fits_files=[representation(path, kind) for path in selected])

    temp_paths = []

    def details(collection):
        arrays = retained_arrays(collection.spectra)
        temp_paths[:] = [Path(spectrum._tmp_file.name) for spectrum in collection.spectra
                         if hasattr(spectrum, "_tmp_file")]
        files = [path.stat() for path in temp_paths]
        return {"array_bytes_by_field": arrays, "array_bytes": sum(arrays.values()),
                "temporary_files": len(files), "temporary_logical_bytes": sum(info.st_size for info in files),
                "temporary_allocated_bytes": sum(info.st_blocks * 512 for info in files)}

    collection = cube("path")
    for spectrum in collection.spectra:
        np.testing.assert_array_equal(spectrum.velocity_table, collection.get_vel_array())
    spectrum = collection.spectra[0]
    df = spectrum.get_dataframe()
    timings = {}
    for kind in ("path", "bytes", "file_storage"):
        if count == 1:
            timings[f"fits_spectrum_{kind}"] = measure(
                lambda: FitsSpectrum(representation(selected[0], kind)), repetitions, batch=15,
            )
        timings[f"cube_{kind}"] = measure(lambda: cube(kind), repetitions, units=count)

    operations = {
        "metadata_single": spectrum.get_header_data,
        "metadata_all": lambda: [s.get_header_data() for s in collection.spectra],
        "spectral_matrix_I": collection.get2_ddata_array,
        "mean_spectrum_dataframe": collection.get_mean_spectrum,
        "integrated_flux_array": lambda: collection.get_integrated_flux_density(lower, upper),
        "integrated_flux_dataframe": lambda: collection.get_integrated_flux_density(lower, upper, df=True),
        "light_curve_array": lambda: collection.get_light_curve(velocity, df=False),
        "light_curve_dataframe": lambda: collection.get_light_curve(velocity),
        "spectrum_dataframe": spectrum.get_dataframe,
        "dataframe_to_numpy": df.to_numpy,
        "dataframe_to_numpy_copy": lambda: df.to_numpy(copy=True),
    }
    for name, operation in operations.items():
        timings[name] = measure(operation, repetitions, batch=20, units=(
            1 if name in {"metadata_single", "spectrum_dataframe"} or name.startswith("dataframe_to_numpy") else count
        ))
    # Avoid keeping a second benchmark collection alive while measuring resources.
    del operations, operation, collection, spectrum, df
    resources = {}
    for kind in ("path", "bytes", "file_storage"):
        resources[kind] = measure_resources(lambda: cube(kind), details)
        resources[kind]["remaining_temporary_files"] = sum(path.exists() for path in temp_paths)
    return {
        "input": {"count": count, "unique_contained_files": len(payloads), "channels": 2048,
                  "files": [path.name for path in selected], "repeated_compatible_epochs": count > len(paths)},
        "timing": timings, "resources": resources,
    }


def reuse_worker(task, manifest):
    import ctypes
    import gc
    import weakref

    from ncu_salsa_rt4 import ScanSet

    result, objects = [], []

    def track(observation):
        objects[:] = [weakref.ref(item) for item in (observation, *observation.scans, *observation.mergedScans)]
        return raw_details(observation)

    for _ in range(task["rounds"]):
        for case in ("astronomy", "large", "on_off"):
            path, info = observation_input(case, manifest)
            resources = measure_resources(
                lambda: ScanSet(str(path), on_off=info["on_off"]), track, collect=task["collect"],
            )
            result.append({
                "input": info, "resources": resources,
                "live_observation_scan_or_pair_objects_after_discard": sum(item() is not None for item in objects),
            })
    before_collection = process_metrics()
    gc.collect()
    after_collection = process_metrics()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    cleanup = None
    if trim is not None:
        # Optional diagnostic after all samples. It does not participate in timings.
        trim.argtypes = [ctypes.c_size_t]
        before = process_metrics()
        released = trim(0)
        cleanup = {"before_trim": before, "after_trim": process_metrics(), "malloc_trim_result": released}
    return {
        "series": result, "cleanup": cleanup,
        "before_final_collection": before_collection, "after_final_collection": after_collection,
    }
