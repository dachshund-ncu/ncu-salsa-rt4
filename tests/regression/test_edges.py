from collections import Counter

import numpy as np
import pytest

from .capture import van_vleck_edges
from .checks import assert_snapshot
from .environment import input_path


pytestmark = pytest.mark.usefixtures("astronomy")


def test_fk5_equinoxes_bypass_astropy_format_detection(manifest, monkeypatch):
    from astropy.time import Time

    from ncu_salsa_rt4 import ScanSet
    from ncu_salsa_rt4 import _solar_lsr

    # Count the first-use fixed vector independently of test execution order.
    monkeypatch.setattr(_solar_lsr, "_solar_velocity", None)
    original_init = Time.__init__
    epochs = Counter()

    def record_epoch(time, val, val2=None, format=None, **kwargs):
        original_init(time, val, val2, format=format, **kwargs)
        if isinstance(val, str) and val.startswith(("B", "J")):
            epochs[val, format, time.scale] += 1

    monkeypatch.setattr(Time, "__init__", record_epoch)
    archive = input_path(manifest["raw_cases"]["astronomy"]["archive"])
    observation = ScanSet(str(archive), use_optimized_methods=False)
    first_epoch = (f"J{observation.scans[0].decimalyear}", "jyear_str", "tt")
    expected = Counter({
        ("J2000", "jyear_str", "tt"): 2,  # source and fixed solar destination
        ("B1900", "byear_str", "tt"): 1,
        first_epoch: 1,                 # public observation coordinates
    })
    assert epochs == expected
    epochs.clear()
    ScanSet(str(archive), use_optimized_methods=False)
    assert epochs == Counter({("J2000", "jyear_str", "tt"): 1, first_epoch: 1})


def test_barycentric_correction_receives_a_one_element_utc_time(monkeypatch):
    import barycorrpy
    from astropy.time import Time

    from ncu_salsa_rt4.scan import Scan

    observed = Time("2026-02-26T05:42:39.123456", format="isot", scale="utc")
    scan = Scan.__new__(Scan)
    scan.time_of_observation = observed
    scan.decimalyear = observed.decimalyear
    scan.RA = 18.0
    scan.DEC = 30.0

    def get_velocity(jdutc, **kwargs):
        assert jdutc.shape == (1,)
        assert jdutc.scale == observed.scale
        assert jdutc.format == observed.format
        np.testing.assert_array_equal(jdutc.jd1, [observed.jd1])
        np.testing.assert_array_equal(jdutc.jd2, [observed.jd2])
        return np.array([1000.0]), [], 0

    monkeypatch.setattr(barycorrpy, "get_BC_vel", get_velocity)
    scan._Scan__calculate_velocities(270.0, 30.0, 53.09546, 18.56406, 133.61)
    assert scan.baryvel == 1.0
    assert scan.time_of_observation is observed
    assert observed.isscalar


def test_characterize_van_vleck_thresholds_and_nonfinite_values():
    edges = van_vleck_edges()
    assert_snapshot("van_vleck_edges", edges)
    sample = np.flatnonzero(edges["samples"] == 0.5).item()
    for boundary in (0.3, 0.9):
        row = np.flatnonzero(edges["r0"] == boundary).item()
        assert not edges["scalar_defined"][row, sample]
        assert edges["optimized"][row, sample] > 0
    assert edges["scalar"][-1, sample] != edges["optimized"][-1, sample]
    assert np.isnan(edges["scalar"][-1, -1])
    assert edges["optimized"][-1, -1] == 0


def test_characterize_nonfinite_acf_tail_during_preprocessing():
    from ncu_salsa_rt4.scan import Scan

    raw = np.full((4, 4097), 1000.0)
    raw[:, :2] = [10_000.0, 1500.0]
    raw[0, -1] = np.nan
    scalar = Scan.__new__(Scan)
    scalar.auto = raw.copy()
    with pytest.raises(ValueError):
        scalar.correct_auto()

    optimized = Scan.__new__(Scan)
    optimized.auto = raw.copy()
    with np.errstate(invalid="ignore"):
        optimized.correct_auto_optimized()
    assert np.isnan(optimized.average[0])
    np.testing.assert_array_equal(optimized.auto[0], 0)
    assert np.isfinite(optimized.auto[1:]).all()
    assert np.any(optimized.auto[1:] != 0)


def test_doppler_and_fft_half_for_each_video_frequency_sign():
    from ncu_salsa_rt4.scan import Scan

    scan = Scan.__new__(Scan)
    scan.NN = 8192
    scan.c = 299792.458
    scan.Vdop = 0.0
    scan.lo = np.asarray([95.0])
    scan.bbcfr = np.asarray([5.0, 7.0, 6.0, 6.0])
    scan.rest = np.full(4, 100.0)
    scan.vlsr = np.zeros(4)
    scan.bw = np.full(4, 4.0)
    scan.auto = np.zeros((4, 4097))
    scan.auto[:, 1:3] = [1.0, 0.5]
    scan._Scan__correct_doppler_shift()
    scan.perform_fourier_transform()

    np.testing.assert_array_equal(scan.fvideo, [1.0, -1.0, 0.0, 0.0])
    np.testing.assert_array_equal(scan.kanalf, [1025, 3072, 1, 1])
    np.testing.assert_array_equal(scan.kanalv, [3072, 1025, 4096, 4096])
    np.testing.assert_array_equal(scan.fc, [2047, 0, 3071, 3071])
    np.testing.assert_array_equal(scan.auto_prepared_to_fft[:, 4096], 0)

    # This two-lag ACF has a closed-form real Fourier transform after rotation.
    for row, start in enumerate((4096, 0, 0, 0)):
        bins = np.arange(start, start + 4096)
        expected = 1 + np.cos(scan.fr[row] - 2 * np.pi * bins / scan.NN)
        np.testing.assert_allclose(scan.spectr_bbc_final[row], expected, rtol=0, atol=4e-15)
        np.testing.assert_array_equal(scan.spectr_bbc_final[row], scan.spectr_bbc[row, bins])


def test_characterize_zero_negative_and_nonfinite_system_temperature():
    from ncu_salsa_rt4.scan import Scan

    scan = Scan.__new__(Scan)
    scan.auto = np.zeros((4, 1))
    scan.spectr_bbc_final = np.ones((4, 3))
    scan.tsys = np.asarray([21.5, 0, -2, np.nan])
    scan.scale_tsys_to_mK()
    scan.calibrate_in_tsys()
    np.testing.assert_array_equal(scan.tsys, [21_500.0, 0.0, 1_000_000.0, np.nan])
    np.testing.assert_array_equal(scan.spectr_bbc_final, np.repeat(scan.tsys[:, None], 3, axis=1))


def test_signed_zero_declination(manifest):
    import tarfile

    from ncu_salsa_rt4.scan import Scan

    path = input_path(manifest["raw_cases"]["astronomy"]["archive"])
    with tarfile.open(path, "r:bz2") as stream:
        member = next(member for member in stream if member.isfile())
        with stream.extractfile(member) as source:
            header = [source.readline().decode() for _ in range(19)]
    assert header[1].split()[4] == "-0"
    scan = Scan.__new__(Scan)
    scan.read_file_metadata(header)
    assert scan.decd == 0 and scan.DEC < 0
    expected = -(scan.decm / 60 + scan.decs / 3600)
    assert scan.DEC == pytest.approx(expected, abs=1e-15, rel=0)

    tokens = header[1].split()
    tokens[5:7] = ["0", "0"]
    header[1] = " ".join(tokens)
    scan.read_file_metadata(header)
    assert scan.DEC == 0 and np.signbit(scan.DEC)
