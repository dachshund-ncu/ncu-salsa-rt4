"""Phase 3 diagnostics. Run each lifecycle case in a fresh Python process."""

import argparse
import gzip
import importlib
import json
import os
import shutil
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from urllib.error import URLError


@contextmanager
def read_only_cache(root):
    entries = [*root.rglob("*"), root]
    original = [(path, path.stat().st_mode & 0o777) for path in entries]
    try:
        for path, _ in original:
            path.chmod(0o555 if path.is_dir() else 0o444)
        yield all(not os.access(path, os.W_OK) for path in entries)
    finally:
        for path, mode in reversed(original):
            path.chmod(mode)


def lifecycle(case):
    started = perf_counter()
    import astropy
    astropy_seconds = perf_counter() - started

    import erfa
    from astropy.config.paths import get_cache_dir_path, set_temp_cache, set_temp_config
    from astropy.coordinates import solar_system_ephemeris
    from astropy.utils import data, iers

    from tests.regression.environment import FIXTURES, REFERENCES, find_de430, load_manifest, verify_file

    manifest = load_manifest()
    resources = manifest["astronomy"]["resources"]
    cold_cases = {"cold", "cold-network-probe", "cold-online", "recovery"}
    prepared_cases = {"prepared", "packaged", "missing-auxiliary"}
    kernel = find_de430(resources["DE430"]) if case in prepared_cases | {"recovery"} else None
    archive = FIXTURES / "archives/g32p74_20260226.tar.bz2"
    fits = FIXTURES / "fits_files/g30p398_57525988.fits"
    misses, opens, network = [], [], []

    def reject_network(event, args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            network.append(event)
            if case != "cold-online":
                raise OSError("Phase 3 probe blocked socket access")
        if event == "open" and isinstance(args[0], str):
            path = Path(args[0])
            if path.name == "contents" and path.parent.parent == cache_url_dir:
                opens.append(cache_keys.get(path.parent.name, "unknown cache entry"))
            if "astropy_iers_data" in path.parts and path.name in bundled_names:
                opens.append(f"bundled:{path.name}")

    original_download = data._download_file_from_source

    def record_miss(source_url, *args, **kwargs):
        misses.append(source_url)
        return original_download(source_url, *args, **kwargs)

    def state():
        return {
            "auto_download": iers.conf.auto_download,
            "auto_max_age": iers.conf.auto_max_age,
            "allow_internet": data.conf.allow_internet,
            "iers_base_loaded": iers.IERS.iers_table is not None,
            "iers_b_loaded": iers.IERS_B.iers_table is not None,
            "iers_auto_source": None if iers.IERS_Auto.iers_table is None else (
                iers.IERS_Auto.iers_table.meta.get("data_url", "bundled")
            ),
            "erfa_last_leap": list(map(int, erfa.leap_seconds.get()[-1].tolist()[:2])),
            "ephemeris": solar_system_ephemeris.get(),
            "resident_spk": solar_system_ephemeris._kernel is not None,
            "salsa_imported": "ncu_salsa_rt4" in sys.modules,
            "barycorrpy_imported": "barycorrpy" in sys.modules,
        }

    def step(label, action):
        before = state()
        misses.clear()
        opens.clear()
        network.clear()
        with warnings.catch_warnings(record=True) as caught:
            started = perf_counter()
            try:
                result, error = action(), None
            except (URLError, OSError, ValueError) as exc:
                result, error = None, {"type": type(exc).__name__, "message": str(exc)}
            elapsed = perf_counter() - started
        steps.append({
            "step": label, "seconds": elapsed, "error": error, "result": result,
            "cache_misses": misses.copy(), "opens": {name: opens.count(name) for name in sorted(set(opens))},
            "socket_events": network.copy(), "warnings": sorted({str(item.message) for item in caught}),
            "before": before, "after": state(),
        })

    def package_import():
        return importlib.import_module("ncu_salsa_rt4").__name__

    def read_fits():
        from ncu_salsa_rt4 import FitsSpectrum

        return FitsSpectrum(str(fits)).mjd

    def load_archive():
        from ncu_salsa_rt4 import ScanSet

        return ScanSet(str(archive)).noOfScans

    def seed(keys):
        for key in keys:
            resource = resources[key]
            local = kernel
            if key != "DE430":
                local = Path(directory) / key
                with gzip.open(REFERENCES / "astronomy" / resource["snapshot"], "rb") as source:
                    with local.open("wb") as target:
                        shutil.copyfileobj(source, target)
                verify_file(local, resource["sha256"])
            data.import_file_to_cache(resource["url"], local)

    steps = []
    cache_write_denied = None
    with (
        TemporaryDirectory(prefix="salsa-phase3-cache-") as directory,
        set_temp_cache(directory),
        set_temp_config(directory),
        data.conf.set_temp("allow_internet", case in {"cold-online", "cold-network-probe"}),
        iers.conf.set_temp("auto_download", case != "packaged"),
    ):
        cache_root = get_cache_dir_path()
        cache_url_dir = cache_root / "download" / "url"
        cache_keys = {data._url_to_dirname(row["url"]): key for key, row in resources.items() if "url" in row}
        bundled_names = {"eopc04.1962-now", "finals2000A.all", "Leap_Second.dat"}
        sys.addaudithook(reject_network)
        with patch.object(data, "_download_file_from_source", record_miss):
            if case in cold_cases:
                step("cold import", package_import)
                step("cold FITS", read_fits)
            if case in {"cold", "cold-network-probe", "recovery"}:
                step("cold raw", load_archive)
            if case == "recovery":
                seed(("IERS_B", "IERS_A", "leap_seconds"))
                step("retry import", package_import)
                step("FITS without DE430", read_fits)
                step("raw without DE430", load_archive)
                seed(("DE430",))
                step("retry raw", load_archive)
            if case in prepared_cases:
                seed(tuple(cache_keys.values()) if case == "prepared" else ("IERS_B", "DE430"))
                with read_only_cache(cache_root) as cache_write_denied:
                    step("prepared import", package_import)
                    step("prepared FITS", read_fits)
                    step("first raw", load_archive)
                    step("repeated raw", load_archive)
    return {
        "case": case, "astropy": astropy.__version__, "astropy_import_seconds": astropy_seconds,
        "cache_write_denied": cache_write_denied, "steps": steps,
    }


def compare_iers(table_path):
    import numpy as np
    from astropy.utils import iers

    from tests.regression.capture import load_raw
    from tests.regression.checks import assert_snapshot
    from tests.regression.environment import FIXTURES, load_manifest, reference_astronomy, sha256, use_pint_polar_motion

    manifest = load_manifest()
    # Each run retains the same leapseconds, DE430, observation and numerical implementation.
    with reference_astronomy(manifest) as old_polar, warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        from ncu_salsa_rt4 import ScanSet

        baseline, snapshot = load_raw(manifest, "astronomy", "optimized")
        assert_snapshot("astronomy_optimized", snapshot)
        updated = iers.IERS_B.read(table_path)
        old_ut1 = iers.earth_orientation_table.get()
        output = {"sha256": sha256(table_path), "coverage_mjd": updated["MJD"].value[[0, -1]].tolist(),
                  "old_polar_end_mjd": old_polar["MJD"].value[-1], "observations": {}}
        fields = {"baryvel": 1000, "lsrvel": 1000, "Vdop": 1000, "fsky": 1e6, "fvideo": 1e6,
                  "fc": 1, "fr": 1, "kanalf": 1, "kanalv": 1, "spectr_bbc_final": 1}

        def summarize(delta):
            return {"min": float(np.min(delta)), "max": float(np.max(delta)),
                    "max_abs": float(np.max(np.abs(delta))), "rms": float(np.sqrt(np.mean(delta**2)))}

        for date in (25, 26):
            archive = FIXTURES / f"archives/g32p74_202602{date}.tar.bz2"
            base = baseline if date == 26 else ScanSet(str(archive), rest_policy="legacy")
            mjd = [scan.mjd for scan in base.scans]
            assert updated["MJD"].value[0] <= min(mjd) <= max(mjd) <= updated["MJD"].value[-1]
            spacing_hz = base.scans[0].bw * 1e6 / base.scans[0].NNch
            spacing_m_s = 299792458 * spacing_hz / (1e6 * base.scans[0].rest)
            delta_ut1 = [
                scan.time_of_observation.get_delta_ut1_utc(iers_table=updated).to_value("s")
                - scan.time_of_observation.get_delta_ut1_utc(iers_table=old_ut1).to_value("s")
                for scan in base.scans
            ]
            report = {
                "input_sha256": sha256(archive), "mjd": [min(mjd), max(mjd)],
                "channel_hz": spacing_hz.tolist(), "channel_m_s": spacing_m_s.tolist(),
                "delta_ut1_s": summarize(np.asarray(delta_ut1)),
            }
            for name, polar, ut1 in (
                ("polar_only", updated, old_ut1),
                ("ut1_only", old_polar, updated),
                ("both", updated, updated),
            ):
                with use_pint_polar_motion(polar), iers.earth_orientation_table.set(ut1):
                    run = ScanSet(str(archive), rest_policy="legacy")
                changes = {field: summarize(np.asarray([
                    getattr(new, field) - getattr(old, field)
                    for old, new in zip(base.scans, run.scans, strict=True)
                ]) * factor) for field, factor in fields.items()}
                changes["merged_K"] = summarize(np.asarray([
                    new.pols - old.pols for old, new in zip(base.mergedScans, run.mergedScans, strict=True)
                ]))
                report[name] = changes
            output["observations"][str(date)] = report
        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    life = subparsers.add_parser("lifecycle")
    life.add_argument("case", choices=(
        "cold", "cold-network-probe", "cold-online", "recovery", "prepared", "packaged", "missing-auxiliary",
    ))
    comparison = subparsers.add_parser("compare")
    comparison.add_argument("table", type=Path)
    args = parser.parse_args()
    result = lifecycle(args.case) if args.command == "lifecycle" else compare_iers(args.table)
    print(json.dumps(result, indent=2))
