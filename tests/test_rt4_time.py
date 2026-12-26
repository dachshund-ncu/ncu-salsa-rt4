"""RT4-016. Calendar truth independent of time_t and of the Astropy conversion."""
from datetime import datetime, timedelta

import pytest
from astropy.time import Time

from ncu_salsa_rt4 import FitsLoadError, FitsSpectrum
from ncu_salsa_rt4.scan import Scan, ScanLoadError
from .test_native_dataset import fixture


def raw(seconds, *, year="2038", day="19", posix=2147483648):
    scan = Scan.__new__(Scan)
    scan._read_timestamp([""] * 4 + [f"UTST 03 14 {seconds} 1 2 3",
                                      f"DATE {posix} {day} Tue Jan 19 03:14:08 {year}"])
    return scan


@pytest.mark.parametrize("fraction", ["", ".001", ".123456", ".500", ".999999"])
def test_scan_boundary(fraction):
    for i in range(5):
        epoch = 2147483646 + i
        scan = raw(f"{6+i}{fraction}", posix=epoch)
        expected = datetime(1970, 1, 1) + timedelta(seconds=epoch, microseconds=int(fraction[1:].ljust(6, "0")))
        assert scan.isotime == expected.isoformat()
        assert scan.lsec == epoch
        assert abs(scan.mjd - (40587 + epoch / 86400 + expected.microsecond / 86400e6)) <= 1.5e-11


@pytest.mark.parametrize("fields", [{"year": "38"}, {"day": "18"}, {"day": "19.5"}])
def test_ambiguous_raw(fields):
    with pytest.raises(ScanLoadError, match="DATE"):
        raw("08", **fields)


@pytest.mark.parametrize("stamp", ["2100-02-29T00:00:00", "2038-01-19T03:14:60", "2016-12-30T23:59:60"])
def test_invalid_utc(tmp_path, stamp):
    with pytest.raises(FitsLoadError, match="DATE-OBS"):
        FitsSpectrum(str(fixture(tmp_path / "bad.fits", date=stamp)))


def test_leap_second(tmp_path):
    times = [FitsSpectrum(str(fixture(tmp_path / f"{i}.fits", date=stamp))) for i, stamp in enumerate(
        ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"])]
    assert times[1].mjd == 57753 + 86400 / 86401
    assert (Time(times[2].isotime, scale="utc") - Time(times[0].isotime, scale="utc")).sec == pytest.approx(2)


def test_raw_coverage_checks_every_scan(monkeypatch):
    from types import SimpleNamespace
    from ncu_salsa_rt4 import astronomy, scan_set

    coverage = SimpleNamespace(ut1_mjd=(41684, 61770), polar_motion_mjd=(37665, 61370))
    monkeypatch.setattr(astronomy, "configured_astronomy", lambda: coverage)
    scans = [SimpleNamespace(mjd=61000), SimpleNamespace(mjd=65442)]
    with pytest.raises(ArithmeticError, match="IERS.*65442"):
        scan_set._observation_barycentric(scans, 53., 18., 133.)


def test_polar_motion_endpoint_is_visible(monkeypatch):
    from types import SimpleNamespace
    from ncu_salsa_rt4 import astronomy, scan_set

    coverage = SimpleNamespace(ut1_mjd=(41684, 61770), polar_motion_mjd=(37665, 61370))
    monkeypatch.setattr(astronomy, "configured_astronomy", lambda: coverage)
    monkeypatch.setattr(scan_set._barycentric, "_observation_barycentric", lambda *args: [0.])
    with pytest.warns(RuntimeWarning, match="IERS B polar motion"):
        scan_set._observation_barycentric([SimpleNamespace(mjd=61371)], 53., 18., 133.)


def test_standalone_scan_coverage(monkeypatch):
    from types import SimpleNamespace
    from ncu_salsa_rt4 import astronomy

    coverage = SimpleNamespace(ut1_mjd=(41684, 61770), polar_motion_mjd=(37665, 61370))
    monkeypatch.setattr(astronomy, "configured_astronomy", lambda: coverage)
    with pytest.raises(ArithmeticError, match="IERS.*65442"):
        raw("08").doppset(0, 0, 53., 18., 133.)
