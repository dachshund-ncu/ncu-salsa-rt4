"""Inputs and astronomy configuration shared by capture and comparison."""

import gzip
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import erfa
from astropy.config.paths import set_temp_cache
from astropy.time import Time
from astropy.utils import data, iers

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/data"
REFERENCES = FIXTURES / "regression"
SSDDR = Path(os.environ.get("SALSA_SSDDR_ROOT", ROOT.parent / "simpleSingleDishDataReductor"))


def load_manifest():
    return json.loads((REFERENCES / "manifest.json").read_text())


def input_path(relative_path):
    if relative_path.startswith("ssddr/"):
        return SSDDR / relative_path.removeprefix("ssddr/")
    return ROOT / relative_path


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_file(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")
    return path


def find_de430(resource):
    override = os.environ.get("SALSA_DE430_FILE")
    if override:
        return verify_file(Path(override), resource["sha256"])
    if not data.is_url_in_cache(resource["url"]):
        raise FileNotFoundError(
            "DE430 is unavailable. See the Phase 2 astronomy instructions in AGENTS.md "
            "and set SALSA_DE430_FILE to the checksum-verified kernel."
        )
    with data.conf.set_temp("allow_internet", False):
        return verify_file(Path(data.download_file(resource["url"], cache=True)), resource["sha256"])


def use_pint_polar_motion(table):
    """Supply the reference polar-motion table in science tests and replay tools."""
    from barycorrpy import PINT_erfautils

    if hasattr(PINT_erfautils, "get_iers_tab"):
        return patch.object(PINT_erfautils, "get_iers_tab", lambda: table)
    return patch.object(PINT_erfautils, "iers_tab", table)


@contextmanager
def reference_astronomy(manifest):
    resources = manifest["astronomy"]["resources"]
    kernel = find_de430(resources["DE430"])
    with TemporaryDirectory(prefix="salsa-phase2-") as directory, set_temp_cache(directory):
        paths = {"DE430": kernel}
        for key in ("IERS_A", "IERS_B", "IERS_B_bundled", "leap_seconds"):
            resource = resources[key]
            local = Path(directory) / resource["snapshot"].removesuffix(".gz")
            with gzip.open(REFERENCES / "astronomy" / resource["snapshot"], "rb") as source:
                with local.open("wb") as target:
                    shutil.copyfileobj(source, target)
            paths[key] = verify_file(local, resource["sha256"])
        for key, path in paths.items():
            if "url" in resources[key]:
                data.import_file_to_cache(resources[key]["url"], path)

        with data.conf.set_temp("allow_internet", False), iers.conf.set_temp("auto_download", False):
            polar_motion = iers.IERS_B.read(paths["IERS_B"])
            # Preserve the warm-cache IERS_Auto merge of A with the packaged B table.
            bundled_b = iers.IERS_B.read(paths["IERS_B_bundled"])
            with patch.object(iers.IERS_B, "iers_table", bundled_b):
                ut1 = iers.IERS_Auto.read(file=paths["IERS_A"])
            snapshot_time = Time(ut1.meta["predictive_mjd"], format="mjd", scale="utc")
            leap_seconds = iers.LeapSeconds.open(str(paths["leap_seconds"]))
            original_leap_seconds = erfa.leap_seconds.get().copy()
            try:
                # Finish Astropy's one-time UTC initialization offline before
                # installing the frozen leap seconds, as in the worker setup.
                _ = snapshot_time.tai
                # Preserve Phase 2's exact Bulletin C installation. The worker
                # also retains earlier ERFA entries. Test its early epochs
                # separately (see docs/barycentric-reproducibility-st2-2.md).
                erfa.leap_seconds.set(leap_seconds)
                with (
                    # Astropy 7 delegates to Time.now and 8 calls it directly.
                    # Give each age check a fresh Time without changing observation UTC.
                    patch.object(Time, "now", snapshot_time.copy),
                    iers.earth_orientation_table.set(ut1),
                    iers.conf.set_temp("iers_degraded_accuracy", "error"),
                    # PINT also sets this on first import. Restore the caller's setting.
                    iers.conf.set_temp("auto_max_age", 15),
                    use_pint_polar_motion(polar_motion),
                ):
                    yield polar_motion
            finally:
                erfa.leap_seconds.set(original_leap_seconds)
