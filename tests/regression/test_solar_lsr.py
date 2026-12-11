"""S.5B: invariant LSR, independent reference, geometry and branch checks."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import astropy.units as u
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time
import numpy as np
import pytest

from ncu_salsa_rt4 import ScanSet, _solar_lsr
from ncu_salsa_rt4.scan import Scan
from .environment import FIXTURES, input_path
from .lsr_reference import historical_lsr, historical_solar_projection

TOLERANCE = 1e-9
EPOCHS = (1900., 1950., 1980., 2000., 2013.5, 2026.15, 2050., 2100.)


def source(ra, dec):
    return SkyCoord(ra*u.deg, dec*u.deg, frame=FK5(equinox=Time("J2000", format="jyear_str")))


def directions():
    # Reproduce the S.5A directions exactly, using an independently transformed
    # apex for the focused cardinal and near-zero cases.
    apex = SkyCoord(18*np.pi/12*u.rad, 30*np.pi/180*u.rad, frame=FK5,
                    equinox=Time("B1900", format="byear_str")).transform_to(
                        FK5(equinox=Time("J2000", format="jyear_str")))
    ra, dec = np.meshgrid(np.linspace(0, 360, 73), np.linspace(-90, 90, 37))
    ras = np.r_[ra.ravel(), apex.ra.deg, apex.ra.deg+180, apex.ra.deg+90,
                apex.ra.deg+90+1e-9, 1e-12, 360-1e-12]
    decs = np.r_[dec.ravel(), apex.dec.deg, -apex.dec.deg, 0, 0, 0, 0]
    return source(ras, decs)


@pytest.mark.parametrize("epoch", EPOCHS)
def test_dense_synthetic_grid(epoch):
    src = directions()
    # Scalar production helper for every direction; independent reference uses
    # exactly the historical solar projection for each precessed direction.
    candidate = np.array([_solar_lsr._project_solar_lsr(row) for row in src])
    now = src.transform_to(FK5(equinox=Time(f"J{epoch}", format="jyear_str")))
    reference = np.array([historical_solar_projection(ra, dec, epoch)
                          for ra, dec in zip(now.ra.deg, now.dec.deg, strict=True)])
    np.testing.assert_allclose(candidate, reference, rtol=0, atol=TOLERANCE)


ARCHIVES = [*sorted((FIXTURES/"archives").glob("*.tar.bz2")),
            input_path("ssddr/tests/sample_data_k/g111p25_20170318.tar.bz2")]


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("archive", ARCHIVES, ids=lambda p: p.name)
def test_historical_archive_lsr(archive):
    if not archive.is_file():
        pytest.skip("On-off archive requires pinned historical SSDDR fixture")
    obs = ScanSet(str(archive), on_off=archive == ARCHIVES[-1], compact_memory=True)
    actual = np.array([s.lsrvel for s in obs.scans])
    expected = [historical_lsr(obs.source_J2000, s.decimalyear) for s in obs.scans]
    np.testing.assert_allclose(actual, expected, atol=TOLERANCE, rtol=0)
    assert np.ptp(actual) == 0
    for scan in obs.scans:
        assert isinstance(scan.lsrvel, np.float64)
        assert scan.Vdop == scan.baryvel + scan.lsrvel
    # Historical first-epoch public coordinate objects remain unchanged.
    first = obs.scans[0]
    expected_jnow = obs.source_J2000.transform_to(FK5(
        equinox=Time(f"J{first.decimalyear}", format="jyear_str")))
    np.testing.assert_array_equal([obs.source_JNOW.ra.deg, obs.source_JNOW.dec.deg],
                                  [expected_jnow.ra.deg, expected_jnow.dec.deg])
    assert obs.source_L == expected_jnow.galactic.l.degree
    assert obs.source_B == expected_jnow.galactic.b.degree


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.usefixtures("astronomy")
def test_first_pointing_and_own_barycentric_arguments(monkeypatch, manifest, threaded):
    import barycorrpy
    from ncu_salsa_rt4 import scan_set, _barycentric

    init = Scan.__init__
    seen = []
    calls = []
    projections = []
    project = scan_set._project_solar_lsr

    def vary(scan, *args, **kwargs):
        init(scan, *args, **kwargs)
        i = len(seen)
        scan.RA = 0.0 if i == 0 else (23.0 + i/100)
        scan.DEC = -0.0 if i == 0 else 30.0 + i/100
        seen.append((scan.time_of_observation.jd1, scan.time_of_observation.jd2,
                     scan.RA * 15, scan.DEC))

    def bary(time, **kwargs):
        assert time.shape == (1,) and time.scale == "utc"
        key = (time.jd1[0], time.jd2[0], kwargs["ra"], kwargs["dec"])
        assert key in seen
        assert kwargs["epoch"] == 2000
        assert (kwargs["lat"], kwargs["longi"], kwargs["alt"]) == (53.09546, 18.56406, 133.61)
        calls.append(key)
        return np.array([1000.0 + kwargs["ra"]]), [], 0

    def batch(time, ra, dec, location, diagnostics):
        assert time.scale == "utc"
        assert location.lat.degree == pytest.approx(53.09546)
        assert location.lon.degree == pytest.approx(18.56406)
        assert location.height.value == pytest.approx(133.61)
        for key in zip(time.jd1, time.jd2, ra, dec, strict=True):
            assert key in seen
            calls.append(key)
        return (1000.0 + ra) / 1000.

    def counted(src):
        projections.append(src)
        return project(src)

    monkeypatch.setattr(Scan, "__init__", vary)
    monkeypatch.setattr(barycorrpy, "get_BC_vel", bary)
    monkeypatch.setattr(_barycentric, "_batch", batch)
    monkeypatch.setattr(scan_set, "_project_solar_lsr", counted)
    obs = ScanSet(str(input_path(manifest["raw_cases"]["astronomy"]["archive"])),
                  compact_memory=True, use_multithreaded_utils=threaded)
    assert len(projections) == 1 and projections[0] is obs.source_J2000
    assert len(calls) == len(obs.scans)
    assert Counter(calls) == Counter(seen)
    assert np.signbit(obs.scans[0].DEC)
    assert len(set(s.baryvel for s in obs.scans)) == len(obs.scans)
    expected = historical_lsr(source(0, -0.0), obs.scans[0].decimalyear)
    np.testing.assert_allclose([s.lsrvel for s in obs.scans], expected, rtol=0, atol=TOLERANCE)
    assert np.ptp([s.lsrvel for s in obs.scans]) == 0


def test_lazy_constant_thread_safety(monkeypatch):
    from threading import Barrier
    monkeypatch.setattr(_solar_lsr, "_solar_velocity", None)
    original = _solar_lsr.SkyCoord
    count = []
    barrier = Barrier(8)

    def counted(*args, **kwargs):
        count.append(1)
        return original(*args, **kwargs)

    sources = [source(i*45, -0.0 if i == 0 else i*10-30) for i in range(8)]
    monkeypatch.setattr(_solar_lsr, "SkyCoord", counted)
    def run(src):
        barrier.wait(timeout=10)
        return _solar_lsr._project_solar_lsr(src)
    with ThreadPoolExecutor(max_workers=8) as pool:
        values = list(pool.map(run, sources))
    assert len(count) == 1
    assert isinstance(_solar_lsr._solar_velocity, tuple)
    np.testing.assert_allclose(values, [historical_lsr(s, 2026.15) for s in sources],
                               atol=TOLERANCE, rtol=0)


@pytest.mark.parametrize("epoch", [1900., 2026.15, 2100.])
def test_standalone_legacy_projection(epoch):
    src = source(359.999999999, -0.0)
    now = src.transform_to(FK5(equinox=Time(f"J{epoch}", format="jyear_str")))
    actual = Scan._Scan__lsr_motion(None, now.ra.deg, now.dec.deg, epoch)
    assert actual == historical_lsr(src, epoch)


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("target_video", [-1., 0., 1.])
def test_tuning_thresholds(offset, target_video, monkeypatch):
    """ULP neighbors of zero and positive/negative integer channel estimates."""
    epoch = 2026.15
    src = source(180., -0.0)
    old = historical_lsr(src, epoch)
    new = _solar_lsr._project_solar_lsr(src)
    rest, bw, c = 6668.519, 4., 299792.458
    bary, vlsr = 18.5, 20.0
    sky = rest - rest * (-(bary+old)+vlsr)/c
    # Choose the IF/BBC subtraction to hit an actual threshold and its
    # immediately representable neighbors, without altering reduction math.
    lo = sky - 100. + bw/4
    bbcfr = 100. - target_video
    if offset:
        bbcfr = np.nextafter(bbcfr, np.inf if offset > 0 else -np.inf)
    import barycorrpy
    monkeypatch.setattr(barycorrpy, "get_BC_vel",
                        lambda *a, **kw: (np.array([bary*1000]), [], 0))
    now = src.transform_to(FK5(equinox=Time(f"J{epoch}", format="jyear_str")))
    def reduced(legacy):
        scan = Scan.__new__(Scan)
        scan.NN = 8192
        scan.c = c
        scan.RA, scan.DEC = 12., -0.
        scan.time_of_observation = Time("2026-02-26T00:00:00", format="isot", scale="utc")
        scan.decimalyear = epoch
        scan.template_restfreqs = [rest]
        scan.lo = np.array([lo])
        scan.bbcfr = np.full(4, bbcfr)
        scan.rest = np.full(4, rest)
        scan.vlsr = np.full(4, vlsr)
        scan.bw = np.full(4, bw)
        scan.auto = np.zeros((4, 4097))
        scan.auto[:, 1:3] = [1., .5]
        if legacy:
            scan.doppset(now.ra.deg, now.dec.deg, 53.09546, 18.56406, 133.61)
            assert scan.lsrvel == old
        else:
            scan._doppset_with_lsr(new, 53.09546, 18.56406, 133.61)
            assert scan.lsrvel == new
        scan.perform_fourier_transform()
        return scan
    a,b = reduced(True),reduced(False)
    if target_video == 0:
        assert np.sign(a.fvideo[0]) == -offset
    np.testing.assert_array_equal(np.sign(a.fvideo), np.sign(b.fvideo))
    np.testing.assert_array_equal(a.kanalf, b.kanalf)
    np.testing.assert_array_equal(a.kanalv, b.kanalv)
    np.testing.assert_array_equal(a.spectr_bbc_final, b.spectr_bbc_final)
