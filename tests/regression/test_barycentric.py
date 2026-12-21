"""S.5C numerical preservation against the independent scalar dependency."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import EarthLocation, get_body_barycentric, get_body_barycentric_posvel
from astropy.time import Time

from ncu_salsa_rt4 import ScanSet
from ncu_salsa_rt4 import _barycentric as candidate
from ncu_salsa_rt4.scan import Scan
from .environment import find_de430
from .test_solar_lsr import ARCHIVES

SITE = (53.09546, 18.56406, 133.61)


def historical(time, ra, dec):
    import barycorrpy

    return barycorrpy.get_BC_vel(
        time.reshape(1), ra=ra, dec=dec, lat=SITE[0], longi=SITE[1],
        alt=SITE[2], epoch=2000,
    )[0][0] / 1000.


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("archive", ARCHIVES, ids=lambda p: p.name)
def test_barycentric_observations(archive):
    if not archive.is_file():
        pytest.skip("On-off archive requires pinned historical SSDDR fixture")
    obs = ScanSet(str(archive), on_off=archive == ARCHIVES[-1], compact_memory=True)
    reference = [historical(s.time_of_observation, s.RA*15, s.DEC) for s in obs.scans]
    actual = np.array([s.baryvel for s in obs.scans])
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-9)
    # Stronger gate than the historical tolerance on the verified environment:
    # identical correction implies identical downstream branch and rounding.
    np.testing.assert_array_equal(actual, reference)
    assert all(isinstance(s.baryvel, np.float64) for s in obs.scans)


@pytest.mark.usefixtures("astronomy")
def test_frozen_ut1_prediction_and_leap_second():
    from astropy.utils import data, iers

    table = iers.earth_orientation_table.get()
    assert not data.conf.allow_internet and not iers.conf.auto_download
    assert table.time_now.mjd == table.meta["predictive_mjd"] == 61371
    epochs = Time([61097, 61369, 61741], format="mjd", scale="utc")
    _, status = table.ut1_utc(epochs, return_status=True)
    np.testing.assert_array_equal(status, [iers.FROM_IERS_B, iers.FROM_IERS_A,
                                           iers.FROM_IERS_A_PREDICTION])
    # A status query alone bypasses Astropy's age check. Exercise UT1 too.
    assert np.isfinite(epochs.ut1.jd).all()
    leap = Time(["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"],
                scale="utc")
    np.testing.assert_array_equal(leap.tai.isot, ["2017-01-01T00:00:35.000",
                                                  "2017-01-01T00:00:36.000",
                                                  "2017-01-01T00:00:37.000"])


@pytest.mark.usefixtures("astronomy")
def test_batched_time_station_planets_and_occurrences(astronomy):
    from barycorrpy import PINT_erfautils
    from astropy.utils import iers

    # Time-scale boundary cases; duplicate UTC with different source directions.
    calendar = Time(["1999-12-31T23:59:59.999999", "2000-01-01T00:00:00",
                     "2016-12-31T23:59:59.999999", "2016-12-31T23:59:60",
                     "2017-01-01T00:00:00", "2026-02-26T00:00:00.000001",
                     "2026-02-26T00:00:00.000001", "2026-02-26T00:00:00.000002"],
                    format="isot", scale="utc")
    b = PINT_erfautils.get_iers_tab()["MJD"].value
    a = iers.earth_orientation_table.get()["MJD"].value
    boundary = Time([max(b[0]-0.25, a[0]), b[0], b[-1], b[-1]+0.25, a[-1]-1],
                    format="mjd", scale="utc")
    t = Time(np.r_[calendar.jd1, boundary.jd1], np.r_[calendar.jd2, boundary.jd2],
             format="jd", scale="utc")
    ra = np.linspace(0., 360., len(t))
    dec = np.linspace(-90., 90., len(t))
    loc = EarthLocation.from_geodetic(SITE[1], SITE[0], height=SITE[2])
    for scale in ("utc", "tt", "tdb", "ut1"):
        # Build a new scalar Time from the original two parts (no batched
        # Time cache can leak into the independent scalar reference).
        scalar = [getattr(Time(x, y, format="jd", scale="utc"), scale)
                  for x, y in zip(t.jd1, t.jd2, strict=True)]
        batched = getattr(t, scale)
        for part in ("jd1", "jd2"):
            np.testing.assert_array_equal(getattr(batched, part), [getattr(s, part) for s in scalar])
    station = PINT_erfautils.gcrs_posvel_from_itrf(loc, t, t.tt)
    scalar_station = [PINT_erfautils.gcrs_posvel_from_itrf(loc, q, q.tt) for q in t]
    for index in (0, 1):
        np.testing.assert_array_equal(station[index], np.concatenate([s[index] for s in scalar_station]))
    planet = candidate._planet_states(t.tdb, None)
    reference = []
    for q in t.tdb:
        p, v = get_body_barycentric_posvel("earth", q, ephemeris="de430")
        reference.append([p.xyz.value, v.xyz.value, *[
            get_body_barycentric(body, q, ephemeris="de430").xyz.value
            for body in ("sun", "jupiter", "saturn")]])
    np.testing.assert_array_equal(planet, reference)
    result = candidate._batch(t, ra, dec, loc, None)
    expected = [historical(q, r, d) for q, r, d in zip(t, ra, dec, strict=True)]
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(result, expected)
    assert result[5] != result[6]  # same time, different pointing


@pytest.mark.usefixtures("astronomy")
def test_multiple_blocks_preserve_occurrences(monkeypatch):
    # 131 occurrences cross both batch boundaries. All times identical;
    # directions vary, including poles and signed zero.
    time = Time("2026-02-26T00:00:00.123456", format="isot", scale="utc")
    rows = [SimpleNamespace(time_of_observation=time, RA=i*24/131, DEC=-90.+180*i/130)
            for i in range(131)]
    seen = []
    batch = candidate._batch

    def observed(utc, ra, dec, location, diagnostics):
        seen.append((len(utc), id(location)))
        return batch(utc, ra, dec, location, diagnostics)

    monkeypatch.setattr(candidate, "_batch", observed)
    actual = candidate._observation_barycentric(rows, *SITE)
    expected = [historical(s.time_of_observation, s.RA*15, s.DEC) for s in rows]
    np.testing.assert_array_equal(actual, expected)
    assert [n for n, _ in seen] == [64, 64, 2]
    assert len({loc for _, loc in seen}) == 1
    assert all(s.time_of_observation is time for s in rows)


@pytest.mark.usefixtures("astronomy")
def test_projection_independent_of_batch_position(monkeypatch):
    # Put the rounding-sensitive direction first (scalar initialization),
    # inside a block, at a boundary and in a one-element tail.
    t = Time("2026-02-26T00:00:00.123456", scale="utc")
    rows = [SimpleNamespace(time_of_observation=t, RA=i*24/131, DEC=-90.+180*i/130)
            for i in (124, 0, 65, 130)]
    expected = np.array([historical(t, s.RA*15, s.DEC) for s in rows])
    indices = [0, 1, 0, 0, 2, 3, 0, 0]
    monkeypatch.setattr(candidate, "_BATCH_SIZE", 3)
    actual = candidate._observation_barycentric([rows[i] for i in indices], *SITE)
    np.testing.assert_array_equal(actual, expected[indices])


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("target", [-1., 0., 1.])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_barycentric_tuning_thresholds(target, offset):
    """Use actual independent corrections at the Doppler branch thresholds."""
    t = Time("2026-02-26T00:00:00.123456", format="isot", scale="utc")
    ra, dec = 123.456, -12.34
    bary = historical(t, ra, dec)
    loc = EarthLocation.from_geodetic(SITE[1], SITE[0], height=SITE[2])
    actual = candidate._batch(t.reshape(1), np.array([ra]), np.array([dec]), loc, None)[0]
    assert actual == bary
    lsr, rest, bw, c, vlsr = 1.25, 6668.519, 4., 299792.458, 20.
    sky = rest - rest * (-(bary+lsr)+vlsr)/c
    lo = sky - 100. + bw/4
    bbcfr = 100. - target
    if offset:
        bbcfr = np.nextafter(bbcfr, np.inf if offset > 0 else -np.inf)

    def reduced(velocity):
        scan = Scan.__new__(Scan)
        scan.NN, scan.c = 8192, c
        scan.RA, scan.DEC = ra/15, dec
        scan.time_of_observation = t
        scan.template_restfreqs = [rest]
        scan.lo = np.array([lo])
        scan.bbcfr = np.full(4, bbcfr)
        scan.rest = np.full(4, rest)
        scan.vlsr = np.full(4, vlsr)
        scan.bw = np.full(4, bw)
        scan.auto = np.zeros((4, 4097))
        scan.auto[:, 1:3] = [1., .5]
        scan._doppset_with_lsr(lsr, *SITE, barycentric_velocity=velocity)
        scan.perform_fourier_transform()
        return scan

    a, b = reduced(bary), reduced(actual)
    if target == 0:
        assert np.sign(a.fvideo[0]) == -offset
    for field in ("baryvel", "Vdop", "fsky", "fvideo", "kanalf", "kanalv", "fr",
                  "auto_prepared_to_fft", "spectr_bbc", "spectr_bbc_final"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.usefixtures("astronomy")
def test_direct_kernel_states_and_recovery(tmp_path, manifest):
    from ncu_salsa_rt4._de430 import _KernelOwner
    from jplephem.exceptions import OutOfRangeError

    kernel = find_de430(manifest["astronomy"]["resources"]["DE430"])
    path = tmp_path / "ephemeris.bsp"
    owner = _KernelOwner()
    time = Time([2451545., 2461097.], [0.123456789, -0.23456789], format="jd", scale="tdb")
    try:
        with pytest.raises(FileNotFoundError):
            owner.states(path, time)
        path.write_bytes(b"not DE430")
        with pytest.raises(ValueError, match="SHA-256"):
            owner.states(path, time)
        path.unlink()
        path.symlink_to(kernel)
        expected = candidate._planet_states(time, None)
        np.testing.assert_array_equal(owner.states(path, time), expected)
        with pytest.raises(OutOfRangeError):
            owner.states(path, Time([1.], format="jd", scale="tdb"))
        np.testing.assert_array_equal(owner.states(path, time), expected)
        path.unlink()
        with pytest.raises(FileNotFoundError):
            owner.states(path, time)
        assert owner._kernel is None
        path.symlink_to(kernel)
        np.testing.assert_array_equal(owner.states(path, time), expected)
    finally:
        owner.close()
    assert owner._kernel is None


@pytest.mark.usefixtures("astronomy")
def test_shapiro_conjunctions_preserve_singular_masks():
    assert_shapiro_conjunctions(None)


def assert_shapiro_conjunctions(diagnostics):
    """Compare within one time context, using either DE430 access path."""
    from barycorrpy import PINT_erfautils

    dates = Time(["1973-07-01", "1999-12-31", "2016-12-31", "2026-02-26"],
                 format="iso", scale="utc")
    loc = EarthLocation.from_geodetic(SITE[1], SITE[0], height=SITE[2])
    station = PINT_erfautils.gcrs_posvel_from_itrf(loc, dates, dates.tt)
    planets = candidate._planet_states(dates.tdb, None)
    observer = station[0] + planets[:, 0] * 1000.
    rows = []
    for i, time in enumerate(dates):
        for body in (2, 0, 3, 4):
            relative = planets[i, body] * 1000. - observer[i]
            ra = np.degrees(np.arctan2(relative[1], relative[0])) % 360
            dec = np.degrees(np.arctan2(relative[2], np.hypot(*relative[:2])))
            for offset in (0., 1e-10, -1e-10, 1e-8, -1e-8, 1e-6, -1e-6, 1e-4, -1e-4, .01, -.01):
                rows.append((time.jd1, time.jd2, ra+offset, dec+offset))
    rows = np.asarray(rows)
    utc = Time(rows[:, 0], rows[:, 1], format="jd", scale="utc")
    # Deliberately evaluate conjunctions, where the historical formula
    # can produce a nonfinite result. Preserve the existing masks.
    with np.errstate(divide="ignore", invalid="ignore"):
        reference = np.array([historical(t, ra, dec) for t, ra, dec in
                              zip(utc, rows[:, 2], rows[:, 3], strict=True)])
        actual = candidate._batch(utc, rows[:, 2], rows[:, 3], loc, diagnostics)
    for mask in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(mask(actual), mask(reference))
    finite = np.isfinite(reference)
    np.testing.assert_array_equal(actual[finite], reference[finite])
