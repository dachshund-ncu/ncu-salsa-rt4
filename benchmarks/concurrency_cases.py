"""Offline resources and scientific request workloads for the concurrency audit."""

import gzip
import hashlib
import os
import re
import shutil
import weakref
from contextlib import contextmanager, ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from .workloads import historical_rest_options, observation_input, science_arrays

RAW = ("astronomy", "frequency_switch", "on_off")


def input_plan(manifest, raw_cases=RAW):
    from tests.regression.environment import verify_file, input_path

    fits = {}
    for path in manifest["fits"]["paths"]:
        if path.endswith("_AVR.fits"):
            file = verify_file(input_path(path), manifest["input_sha256"][path])
            fits[file.name] = str(file)
    return {
        "fits": fits, "fits_options": manifest["fits"],
        "raw": {case: [str(path), info] for case in raw_cases for path, info in (observation_input(case, manifest),)},
    }


@contextmanager
def prepared_cache(root, raw_cases=RAW):
    """Build one immutable cache before launching clean scenario subprocesses."""
    from astropy.config.paths import set_temp_cache
    from astropy.utils import data
    from tests.regression.environment import REFERENCES, find_de430, load_manifest, verify_file

    manifest = load_manifest()
    resources = manifest["astronomy"]["resources"]
    kernel = find_de430(resources["DE430"])
    cache, config = root / "cache", root / "config"
    (cache / "astropy").mkdir(parents=True)
    (config / "astropy").mkdir(parents=True)
    (config / "astropy/astropy.cfg").write_text("[utils.data]\nallow_internet = False\n")
    urls = {}
    with set_temp_cache(cache):
        for key, entry in resources.items():
            path = kernel
            if "snapshot" in entry:
                path = root / key
                with gzip.open(REFERENCES / "astronomy" / entry["snapshot"], "rb") as src, path.open("wb") as out:
                    shutil.copyfileobj(src, out)
                verify_file(path, entry["sha256"])
            if "url" in entry:
                data.import_file_to_cache(entry["url"], path)
                urls[key] = entry["url"]
    plan = {"root": str(root), "urls": urls, **input_plan(manifest, raw_cases)}

    # Missing-resource startup probes get their own incomplete, immutable cache.
    for missing in ("IERS_B", "DE430"):
        variant = root / f"missing-{missing}"
        absent = data._url_to_dirname(urls[missing])
        shutil.copytree(cache, variant, copy_function=os.link,
                        ignore=lambda _path, names: {absent}.intersection(names))
    cache_paths = [cache, root / "missing-IERS_B", root / "missing-DE430"]
    mode_changes = {path: path.stat().st_mode & 0o777 for tree in cache_paths for path in (tree, *tree.rglob("*"))}
    try:
        for path in mode_changes:
            path.chmod(0o555 if path.is_dir() else 0o444)
        if os.geteuid() != 0:
            assert all(not os.access(path, os.W_OK) for path in mode_changes)
        yield plan
    finally:
        for path, mode in mode_changes.items():
            path.chmod(mode)


def setup_astronomy(plan, missing=None):
    """Initialize process-owned astronomy state from the Phase 2 recipe."""
    import erfa
    from astropy.config.paths import get_cache_dir_path
    from astropy.utils import data, iers

    root = Path(plan["root"])
    expected_cache = root / (f"missing-{missing}" if missing else "cache") / "astropy"
    assert get_cache_dir_path() == expected_cache
    assert not data.conf.allow_internet
    from barycorrpy import PINT_erfautils
    import ncu_salsa_rt4  # noqa: F401

    load_iers_b = getattr(PINT_erfautils, "get_iers_tab", None)
    if load_iers_b is not None:
        load_iers_b()
    if not data.is_url_in_cache(plan["urls"]["DE430"]):
        raise FileNotFoundError("DE430 is absent from the prepared cache")
    iers.conf.auto_download = False
    iers.conf.iers_degraded_accuracy = "error"
    with patch.object(iers.IERS_B, "iers_table", iers.IERS_B.read(root / "IERS_B_bundled")):
        iers.earth_orientation_table.set(iers.IERS_Auto.read(file=root / "IERS_A"))
    erfa.leap_seconds.set(iers.LeapSeconds.open(str(root / "leap_seconds")))
    if load_iers_b is None:
        # Keep the original setup for replays with barycorrpy 0.4.4.
        PINT_erfautils.iers_tab = iers.IERS_B.read(root / "IERS_B")


@contextmanager
def explicit_epoch_formats(enabled):
    if not enabled:
        yield
        return
    from astropy.coordinates.attributes import TimeAttribute
    from astropy.time import Time

    original = TimeAttribute.convert_input

    def convert(attribute, value):
        if isinstance(value, str) and re.fullmatch(r"[BJ]\d+(?:\.\d+)?", value):
            epoch = "byear_str" if value[0] == "B" else "jyear_str"
            value = Time(value, format=epoch)
        return original(attribute, value)

    with patch.object(TimeAttribute, "convert_input", convert):
        yield


def raw_observation(plan, case, nested=False):
    from ncu_salsa_rt4 import ScanSet

    path, info = plan["raw"][case]
    options = {"compact_memory": True} if plan.get("compact_memory") else {}
    return ScanSet(path, on_off=info["on_off"], use_multithreaded_utils=nested,
                   **historical_rest_options(ScanSet), **options)


def fits_collection(plan):
    from ncu_salsa_rt4 import FitsCube
    from werkzeug.datastructures import FileStorage

    # Give each request its own upload streams and an explicit, private flag catalog.
    with ExitStack() as stack:
        scratch = stack.enter_context(TemporaryDirectory(prefix="salsa-fits-request-"))
        uploads = []
        for name, path in plan["fits"].items():
            upload = FileStorage(BytesIO(Path(path).read_bytes()), filename=name)
            stack.callback(upload.close)
            uploads.append(upload)
        return FitsCube(cat_with_source=scratch, fits_files=uploads)


def payload(plan, case, item):
    import numpy as np

    if case == "fits":
        settings = plan["fits_options"]
        velocity = item.get_vel_array()
        # Refuse to benchmark the known mixed-grid behavior.
        for spectrum in item.spectra:
            np.testing.assert_array_equal(spectrum.velocity_table, velocity)
        curve = item.get_light_curve(settings["light_curve_velocity_km_s"], df=False)
        flux = item.get_integrated_flux_density(*settings["channel_bounds_exclusive"], df=False)
        mean = item.get_mean_spectrum().to_numpy()
        fields = {
            "cube_velocity_km_s": velocity, "cube_mjd": item.get_mjd_array(),
            "cube_names": np.asarray([spectrum.fits_original_fname for spectrum in item.spectra]),
            "cube_matrix_I": item.get2_ddata_array("I"),
            "cube_light_curve": curve[:, 1:], "cube_light_curve_mjd": curve[:, 0],
            "cube_integrated": flux[:, 1:], "cube_integrated_mjd": flux[:, 0],
            "cube_mean": mean[:, 1:], "cube_mean_velocity_km_s": mean[:, 0],
        }
    else:
        fields = science_arrays(item)
        fields.update({
            "scan_members": np.asarray([Path(scan.fname).name for scan in item.scans]),
            "scan_rest": np.asarray([scan.rest for scan in item.scans]),
            "scan_bbcnr": np.asarray([scan.bbcnr for scan in item.scans]),
            "scan_polnames": np.asarray([scan.polnames for scan in item.scans]),
            "scan_isotime": np.asarray([scan.isotime for scan in item.scans]),
            "mjd": np.asarray(item.mjd),
        })
    return fields


def checksum(fields):
    digest = hashlib.sha256()
    for name in sorted(fields):
        array = fields[name]
        digest.update(f"{name}:{array.shape}:{array.dtype}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def verify_golden(case, fields):
    import numpy as np
    from tests.regression.checks import EXACT_FLOAT_FIELDS, rt4_reference, tolerance
    from tests.regression.environment import REFERENCES

    name = "fits" if case == "fits" else f"{case}_optimized"
    with np.load(REFERENCES / f"{name}.npz", allow_pickle=False) as expected:
        if case == "fits":
            expected = rt4_reference(expected)
        for key, value in fields.items():
            reference = expected[key]
            assert value.shape == reference.shape and value.dtype == reference.dtype, key
            if value.dtype.kind != "f" or key in EXACT_FLOAT_FIELDS:
                np.testing.assert_array_equal(value, reference, err_msg=key)
            else:
                np.testing.assert_array_equal(np.isfinite(value), np.isfinite(reference), err_msg=key)
                rtol, atol = tolerance(key)
                np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol, err_msg=key)


def open_case(plan, case, nested=False):
    return fits_collection(plan) if case == "fits" else raw_observation(plan, case, nested)


def temporary_paths(case, item):
    if case == "fits":
        return [spectrum.fits_input for spectrum in item.spectra]
    return list({str(parent) for scan in item.scans for parent in Path(scan.fname).parents
                 if parent.name.startswith("ncu_salsa_rt4_")})


def weak_graph(case, item):
    children = item.spectra if case == "fits" else [*item.scans, *item.mergedScans]
    return [weakref.ref(obj) for obj in [item, *children]]


def missing_probe(plan, missing):
    try:
        setup_astronomy(plan, missing)
    except (URLError, FileNotFoundError) as error:
        return {"error": type(error).__name__, "message": str(error)}
    raise AssertionError(f"Unexpected readiness without {missing}")
