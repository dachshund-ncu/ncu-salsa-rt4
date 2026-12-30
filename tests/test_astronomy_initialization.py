"""Fresh-process tests for explicit RAW astronomy readiness."""

import os

import pytest

from benchmarks.concurrency_cases import prepared_cache
from .regression.environment import FIXTURES, find_de430, load_manifest
from .test_import_isolation import run_python


@pytest.fixture
def prepared(tmp_path):
    with prepared_cache(tmp_path / "prepared", ("astronomy",)) as plan:
        yield plan


def run_prepared(plan, code, *args, cache=None):
    root = plan["root"]
    run_python(code, root, plan["raw"]["astronomy"][0], *args,
               XDG_CACHE_HOME=cache if cache is not None else f"{root}/cache",
               XDG_CONFIG_HOME=f"{root}/config")


OFFLINE = """
import sys
import warnings
from pathlib import Path

def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(f"Network operation in offline worker: {event}")

sys.addaudithook(block_network)
warnings.filterwarnings("ignore", category=RuntimeWarning)
root, archive = Path(sys.argv[1]), sys.argv[2]
"""


def test_initializer_import_keeps_cold_fits_independent(tmp_path):
    run_python("""
import sys
from pathlib import Path
from ncu_salsa_rt4 import initialize_astronomy

assert not {"barycorrpy", "astropy", "ncu_salsa_rt4.scan"} & sys.modules.keys()

def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(event)

sys.addaudithook(block_network)
from ncu_salsa_rt4 import FitsSpectrum
assert FitsSpectrum(sys.argv[1]).mjd > 0
assert not {"barycorrpy", "ncu_salsa_rt4.scan"} & sys.modules.keys()
assert not any(item.is_file() for item in Path(sys.argv[2]).rglob("*"))
""", FIXTURES / "fits_files/cepa_58341422_AVR.fits", tmp_path,
        XDG_CACHE_HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path))


@pytest.mark.parametrize("mode", ["cache", "paths"])
def test_prepared_offline_initialization_is_idempotent(prepared, tmp_path, mode):
    kernel = find_de430(load_manifest()["astronomy"]["resources"]["DE430"])
    empty = tmp_path / "empty-cache"
    empty.mkdir()
    run_prepared(prepared, OFFLINE + """
import os
from astropy.coordinates import solar_system_ephemeris
from astropy.utils import data, iers
from ncu_salsa_rt4 import AstronomyInitializationError, ScanSet, initialize_astronomy

paths = {}
if sys.argv[3] == "paths":
    paths = dict(iers_a=root / "IERS_A", iers_b=root / "IERS_B",
                 leap_seconds=root / "leap_seconds", ut1_iers_b=root / "IERS_B_bundled",
                 de430=Path(sys.argv[4]))
elif os.geteuid() != 0:
    assert not os.access(Path(os.environ["XDG_CACHE_HOME"]), os.W_OK)

report = initialize_astronomy(**paths)
assert report.initialized_pid == os.getpid()
assert report is initialize_astronomy(**paths)
assert not data.conf.allow_internet and not iers.conf.auto_download
assert not solar_system_ephemeris._kernel
assert report.ut1_mjd[0] < 61097 < report.ut1_mjd[1]
assert report.polar_motion_mjd[1] == 61031.0
assert report.de430_tdb_jd[0] < 2461097 < report.de430_tdb_jd[1]
assert report.leap_seconds_expires
assert report.ut1_iers_b == (paths["ut1_iers_b"] if paths else report.iers_b)

if paths:
    from benchmarks.concurrency_cases import science_arrays, verify_golden
    verify_golden("astronomy", science_arrays(ScanSet(archive, rest_policy="legacy")))
else:
    assert ScanSet(archive).noOfScans == 20
assert initialize_astronomy(**paths) is report

try:
    initialize_astronomy(iers_a=root / "another-A")
except AstronomyInitializationError as exc:
    assert exc.resource == "configuration"
else:
    raise AssertionError("Reconfiguration was accepted")
""", mode, kernel, cache=str(empty) if mode == "paths" else None)


@pytest.mark.parametrize("interrupt", [False, True])
def test_reference_astronomy_restores_state(interrupt):
    from contextlib import nullcontext

    import erfa
    import numpy as np
    from astropy.time import Time
    from astropy.utils import data, iers

    from .regression.environment import reference_astronomy

    clock = Time.now
    leaps = erfa.leap_seconds.get().copy()
    settings = data.conf.allow_internet, iers.conf.auto_download, iers.conf.auto_max_age
    original = iers.IERS_B.read()
    with iers.earth_orientation_table.set(original):
        outcome = pytest.raises(RuntimeError, match="interrupt replay") if interrupt else nullcontext()
        with outcome, reference_astronomy(load_manifest()):
            table = iers.earth_orientation_table.get()
            assert Time.now().utc.mjd == table.meta["predictive_mjd"]
            assert iers.conf.auto_max_age == 15
            if interrupt:
                raise RuntimeError("interrupt replay")
        assert iers.earth_orientation_table.get() is original
    assert Time.now == clock
    assert (data.conf.allow_internet, iers.conf.auto_download, iers.conf.auto_max_age) == settings
    np.testing.assert_array_equal(erfa.leap_seconds.get(), leaps)


def test_offline_worker_enforces_predictive_age(prepared):
    run_prepared(prepared, OFFLINE + """
from math import isfinite
from types import SimpleNamespace
from unittest.mock import patch

from astropy.time import Time
from astropy.utils import data, iers
import pytest
from ncu_salsa_rt4 import initialize_astronomy
from ncu_salsa_rt4._barycentric import _observation_barycentric

report = initialize_astronomy(ut1_iers_b=root / "IERS_B_bundled")
table = iers.earth_orientation_table.get()
assert not data.conf.allow_internet and not iers.conf.auto_download
assert report.iers_auto_max_age_days == iers.conf.auto_max_age == 15
start = table.meta["predictive_mjd"]
assert start == report.ut1_predictive_start_mjd
observed, forecast = start - 2, report.ut1_mjd[1] - 1
assert report.ut1_mjd[0] < observed < start < forecast

def correction(mjd):
    # A fresh Time avoids reusing a cached UT1 conversion.
    scan = SimpleNamespace(time_of_observation=Time(mjd, format="mjd", scale="utc"),
                           RA=12., DEC=30.)
    return _observation_barycentric([scan], 53.09546, 18.56406, 133.61)[0]

# Control Astropy's public clock in this worker, including on Astropy 8.
clock = Time.now
with patch.object(Time, "now", side_effect=lambda: Time(start + 15, format="mjd", scale="utc")):
    measured = correction(observed)
    assert isfinite(measured) and isfinite(correction(forecast))
with patch.object(Time, "now", side_effect=lambda: Time(start + 16, format="mjd", scale="utc")):
    assert correction(observed) == measured
    with pytest.raises(ValueError, match="predictive values"):
        correction(forecast)
assert Time.now == clock
""")


def test_offline_worker_conjunctions_with_full_erfa_history(prepared):
    run_prepared(prepared, OFFLINE + """
from astropy.time import Time
from ncu_salsa_rt4 import initialize_astronomy
from tests.regression.test_barycentric import assert_shapiro_conjunctions

report = initialize_astronomy(ut1_iers_b=root / "IERS_B_bundled")
# Bulletin C 72's 1973 offset with the worker's pre-1972 entries intact.
assert Time("1973-07-01", scale="utc").tai.isot == "1973-07-01T00:00:12.000"
assert_shapiro_conjunctions(report)
""")


def test_cache_worker_matches_automatic_reduction_with_same_resources(prepared, tmp_path):
    for mode in ("automatic", "initialized"):
        output = tmp_path / mode
        run_prepared(prepared, OFFLINE + """
from ncu_salsa_rt4 import ScanSet, initialize_astronomy
from benchmarks.workloads import fingerprint

if sys.argv[3] == "initialized":
    initialize_astronomy()
Path(sys.argv[4]).write_text(fingerprint(ScanSet(archive)))
""", mode, output)
    assert (tmp_path / "automatic").read_text() == (tmp_path / "initialized").read_text()


def test_missing_resources_and_bad_de430_can_recover(prepared, tmp_path):
    cache = tmp_path / "recovery"
    cache.mkdir()
    run_prepared(prepared, OFFLINE + """
from astropy.config.paths import set_temp_cache
from astropy.utils import data, iers
from ncu_salsa_rt4 import AstronomyInitializationError, ScanSet, initialize_astronomy

recovery = Path(sys.argv[3])
resources = ((iers.conf.iers_auto_url, "IERS A"),
             (iers.IERS_B_URL, "IERS B"),
             (iers.conf.iers_leap_second_auto_url, "leap seconds"),
             ("https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de430.bsp", "DE430"))
cached = data.cache_contents()
original_offline = data.conf.allow_internet

def assert_failed(label, **settings):
    try:
        initialize_astronomy(**settings)
    except AstronomyInitializationError as exc:
        assert exc.resource == label, str(exc)
    else:
        raise AssertionError(f"Missing failure for {label}")
    assert data.conf.allow_internet == original_offline
    assert "barycorrpy" not in sys.modules

with set_temp_cache(recovery):
    for url, label in resources:
        assert_failed(label)
        data.import_file_to_cache(url, cached[url])
    corrupt = recovery / "bad.bsp"
    corrupt.write_bytes(b"not DE430")
    assert_failed("DE430", de430=corrupt)
    assert_failed("IERS B", iers_b=recovery / "missing.dat")
    assert initialize_astronomy().de430.is_file()
    assert ScanSet(archive).noOfScans == 20
""", cache)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX preload")
def test_preloaded_fork_worker_inherits_resources_without_live_kernel(prepared):
    run_prepared(prepared, OFFLINE + """
import os
from astropy.coordinates import solar_system_ephemeris
from ncu_salsa_rt4 import ScanSet, initialize_astronomy

report = initialize_astronomy()
assert report.initialized_pid == os.getpid()
assert not solar_system_ephemeris._kernel
pid = os.fork()
if pid == 0:
    try:
        assert initialize_astronomy() is report and os.getpid() != report.initialized_pid
        assert ScanSet(archive).noOfScans == 20
        assert not solar_system_ephemeris._kernel
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
assert os.waitpid(pid, 0) == (pid, 0)
""")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX preload")
def test_resident_de430_fork_close_and_concurrent_requests(prepared):
    run_prepared(prepared, OFFLINE + """
from concurrent.futures import ThreadPoolExecutor
import os
from astropy.coordinates import solar_system_ephemeris
from ncu_salsa_rt4 import ScanSet, initialize_astronomy
from ncu_salsa_rt4.astronomy import close_astronomy_kernel
from benchmarks.workloads import fingerprint
from ncu_salsa_rt4._de430 import _owner

report = initialize_astronomy(iers_a=root / "IERS_A", iers_b=root / "IERS_B",
                 leap_seconds=root / "leap_seconds", ut1_iers_b=root / "IERS_B_bundled")
def counts():
    return len(list(Path("/proc/self/fd").iterdir())), sum(
        str(report.de430) in line for line in Path("/proc/self/maps").read_text().splitlines())

baseline = counts()
def load():
    return fingerprint(ScanSet(archive, compact_memory=True))
expected = load()
active = counts()
assert active[0] == baseline[0] + 2 and active[1] == baseline[1] + 1, (baseline, active)
assert _owner._kernel is not None
with ThreadPoolExecutor(max_workers=4) as executor:
    assert list(executor.map(lambda _: load(), range(8))) == [expected] * 8
assert counts() == active
assert solar_system_ephemeris._kernel is None
# A retained coverage exception must not keep a coefficient mapping alive
# after closure or cause inheritance through an otherwise safe fork.
from astropy.time import Time
from jplephem.exceptions import OutOfRangeError
try:
    _owner.states(report.de430, Time([1.], format="jd", scale="tdb"))
except OutOfRangeError as exc:
    held_error = exc
else:
    raise AssertionError("Out-of-coverage DE430 evaluation succeeded")
assert held_error.__traceback__ is not None
close_astronomy_kernel()
assert counts() == baseline
assert load() == expected and counts() == active
# A master that has already used a kernel must close it before forking.
pid = os.fork()
if pid == 0:
    try:
        assert _owner._kernel is None
        assert counts() == baseline
        assert load() == expected
        assert counts() == active
        close_astronomy_kernel()
        assert counts() == baseline
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
assert _owner._kernel is None and counts() == baseline
assert load() == expected and counts() == active
close_astronomy_kernel()
close_astronomy_kernel()
assert counts() == baseline
assert load() == expected
close_astronomy_kernel()
assert counts() == baseline
""")


def test_automatic_raw_does_not_keep_resident_kernel(prepared):
    run_prepared(prepared, OFFLINE + """
from ncu_salsa_rt4 import ScanSet
from ncu_salsa_rt4.astronomy import close_astronomy_kernel
assert ScanSet(archive, compact_memory=True).noOfScans == 20
assert "ncu_salsa_rt4._de430" not in sys.modules
close_astronomy_kernel()
assert "ncu_salsa_rt4._de430" not in sys.modules
""")
