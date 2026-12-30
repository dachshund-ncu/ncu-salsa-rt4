"""Exercise the actual modulation, FFT, adjacent pairing and folding on known lags."""

import numpy as np
import pytest

from ncu_salsa_rt4.scan import Scan
from ncu_salsa_rt4.scan_merged import MergedScan
from ncu_salsa_rt4.reduction import fold_frequency_switch
from tests.rt4_tone import acf, phases, reference


def transform(rows, bandwidth, detune=0., first_if=700.):
    k = rows.shape[1]
    scan = Scan.__new__(Scan)
    scan.NN = 2 * k
    scan.c = 299792.458
    scan.Vdop = 0.
    scan.mjd = 0.
    scan.tsys = np.full(4, 1000.)
    scan.rest = np.full(4, 6600.)
    scan.lo = np.array([6600. - first_if])
    scan.vlsr = np.zeros(4)
    scan.bw = np.full(4, bandwidth)
    scan.bbcfr = abs(first_if - bandwidth * (np.array([.5, -.5] * 2) + detune / k))
    scan.auto = np.column_stack([np.zeros(4), rows])
    scan.hanning_smooth()
    scan._Scan__correct_doppler_shift()
    scan.perform_fourier_transform()
    scan.calibrate_in_tsys()
    return scan


def measure(k=4096, bw=4., offset=0., on_off=False, detune=0., first_if=700., **options):
    a, b = [transform(rows, bw, detune, first_if) for rows in
            phases(k, bw, offset, on_off=on_off, detune=detune, **options)]
    pair = MergedScan(a, b).pols
    result = pair if on_off else np.array([fold_frequency_switch(row) for row in pair])
    return a, b, result


@pytest.mark.parametrize("on_off", [False, True])
@pytest.mark.parametrize("offset", [-160, -1, -.375, 0, .25, 1, 160])
@pytest.mark.parametrize("k,bw,first_if", [(2048, 2., -700.), (4096, 4., 700.), (4096, 8., -700.)])
def test_tone(k, bw, first_if, offset, on_off):
    a, b, result = measure(k, bw, offset, on_off, .125, first_if, seed=15, blend=True)
    target = round(reference(k, offset, on_off))
    np.testing.assert_array_equal(a.spectr_bbc_final.argmax(axis=1), target)
    if not on_off:
        np.testing.assert_array_equal(b.spectr_bbc_final.argmax(axis=1), k // 2 + target)
    np.testing.assert_array_equal(result.argmax(axis=1), target)


@pytest.mark.parametrize("detune", [-5.5, -1, 0, 1, 7.25])
def test_fs_reference(detune):
    for offset in (-160, -1, 0, 1, 160):
        _, _, rows = measure(offset=offset, detune=detune)
        np.testing.assert_array_equal(1 + rows.argmax(axis=1), 1025 - offset)


@pytest.mark.parametrize("bins", [-2., -.125, 0., .125, 2.])
def test_near_dc(bins):
    # At DC the two conjugate images coincide. No physical orientation can be recovered.
    rows = np.tile(acf(4096, 4., bins / 1024, [(0, 1.)]), (4, 1))
    scan = transform(rows, 4., bins - 3072)
    assert scan.fvideo[0] == bins / 1024
    power = scan.spectr_bbc_final[0]
    assert power[1024] == pytest.approx(power.max(), rel=1e-12)
    if abs(bins) == 2:
        assert power[1024 + int(2 * bins)] == pytest.approx(power.max(), rel=1e-12)


@pytest.mark.parametrize("on_off,switch", [(True, False), (False, False), (False, True)])
def test_raw_to_disk(tmp_path, monkeypatch, on_off, switch):
    from dataclasses import replace
    from astropy.io import fits
    from ncu_salsa_rt4 import NativeSpectrum, ScanSet, programmatic, scan_set
    from ncu_salsa_rt4.reduced_fits import write_reduced_fits
    from .rt4_tone import raw_archive
    from .test_rest_policy import plan

    path = tmp_path / "synthetic.tar.bz2"
    raw_archive(path, on_off=on_off, switch=switch)
    monkeypatch.setattr(scan_set, "_project_solar_lsr", lambda _: 0.)
    monkeypatch.setattr(scan_set, "_observation_barycentric", lambda scans, *_: np.zeros(len(scans)))
    raw = ScanSet(path, on_off=on_off, compact_memory=True)
    settings = plan(2)
    settings = replace(settings, rhc=replace(settings.rhc, accepted=(1,)))
    product = programmatic.reduce_observation(raw, settings).product
    output = tmp_path / "test.fits"
    write_reduced_fits(product, output, producer_release="test")
    spectrum = NativeSpectrum.from_fits(output)
    ref = 2048 if on_off else 1024
    for hand in ("LHC", "RHC"):
        assert spectrum.samples(hand).argmax() == ref
    with fits.open(output) as hdus:
        h = hdus[1].header
        assert h["ROTVER"] == raw.reduction_provenance.rotation_convention == "rt4-rotation-v2"
        assert h["RT4REF"] == ref and h["TUNREF1"] == 1 and h["TUNREF2"] == 3
        assert h["SIDE1"] == ("MIXED" if switch else "USB")
        assert h["SIDE2"] == ("USB" if switch else "LSB")
        assert h["TUNVAR1"] is switch
        data = hdus["RT4TUNE"].data
        assert data["SCAN"].tolist() == [1, 2, 3, 4, 3, 4]
        for row in data:
            scan = raw.scans[row["SCAN"] - 1]
            slot = int(row["SLOT"]) - 1
            assert row["BBCID"] == scan.bbcnr[slot]
            assert row["LO1RAW"] == 5900e6 and row["LO1EFF"] == scan.lo[0] * 1e6
            assert row["FVIDEO"] == scan.fvideo[slot] * 1e6
            assert row["BBCFR"] == scan.bbcfr[slot] * 1e6
        del h["RT4AXIS"], h["RT4REF"]
        hdus.writeto(tmp_path / "optional.fits")
    np.testing.assert_array_equal(spectrum.velocity, NativeSpectrum.from_fits(tmp_path / "optional.fits").velocity)


def test_zero_and_unknown_mixer_provenance(tmp_path, monkeypatch):
    from dataclasses import replace
    from ncu_salsa_rt4 import ScanSet, programmatic, scan_set
    from ncu_salsa_rt4.reduced_fits import build_reduced_fits
    from ncu_salsa_rt4.reduced_product import ReducedProduct
    from .rt4_tone import raw_archive
    from .test_rest_policy import plan

    path = tmp_path / "zero.tar.bz2"
    raw_archive(path, on_off=False, dc=True)
    monkeypatch.setattr(scan_set, "_project_solar_lsr", lambda _: 0.)
    monkeypatch.setattr(scan_set, "_observation_barycentric", lambda scans, *_: np.zeros(len(scans)))
    raw = ScanSet(path)
    product = programmatic.reduce_observation(raw, plan(2)).product
    with build_reduced_fits(product, producer_release=None) as hdus:
        assert hdus[1].header["SIDE1"] == "ZERO"
        assert hdus[1].header["FVIDEO1"] == 0.
        assert set(hdus[2].data["SIDE"]) == {"LSB", "ZERO"}
    # A legacy source does not have the immutable per-scan capture.
    obs = product.observation
    legacy = ReducedProduct(replace(obs, raw_provenance=replace(obs.raw_provenance, mixer_settings=())),
                            product.lhc, product.rhc)
    with build_reduced_fits(legacy, producer_release=None) as hdus:
        assert len(hdus) == 2 and "SIDE1" not in hdus[1].header


@pytest.mark.parametrize("on_off", [False, True])
@pytest.mark.parametrize("offset", [-160, -1, -.375, 0, .25, 1, 160])
def test_negative_first_if_counters(tmp_path, monkeypatch, on_off, offset):
    """Position after quantized counters, both phases, real fits and disk conversion."""
    from astropy.io import fits
    from ncu_salsa_rt4 import NativeSpectrum, ScanSet, programmatic, scan_set
    from ncu_salsa_rt4.reduced_fits import write_reduced_fits
    from tests.regression.switching import plan
    from tests.rt4_tone import raw_archive

    path = tmp_path / "counters.tar.bz2"
    raw_archive(path, on_off=on_off, rest=6668.518, offset=offset, bandwidth=8.,
                first_if=-700., detune=.125, seed=15)
    monkeypatch.setattr(scan_set, "_project_solar_lsr", lambda _: 0.)
    monkeypatch.setattr(scan_set, "_observation_barycentric", lambda scans, *_: np.zeros(len(scans)))
    raw = ScanSet(path, on_off=on_off)
    obs = programmatic.prepare_observation(raw)
    target = round(reference(4096, offset, on_off))
    for i, scan in enumerate(raw.scans):
        assert np.all(scan.fsky < scan.lo[0])
        assert scan.fvideo[0] > 0 > scan.fvideo[1]
        if not (on_off and i % 2):
            np.testing.assert_array_equal(scan.spectr_bbc_final[:2].argmax(axis=1), target + 2048*(i % 2))
    result = programmatic.reduce_observation(obs, plan(obs, ((0, 1),)*4), retain_intermediates=True)
    dest = tmp_path / "tones.fits"
    write_reduced_fits(result.product, dest, producer_release=None)
    reopened = NativeSpectrum.from_fits(dest)
    with fits.open(dest) as hdus:
        for i, hand in enumerate((result.product.lhc, result.product.rhc)):
            for scan in result.traces[i].scans:
                assert scan.contribution.samples.argmax() == target
            y = hand.spectrum.samples
            disk = hdus[1].data.field(i)[::-1]
            np.testing.assert_array_equal(disk, y.astype(np.float32))
            assert y.argmax() == disk.argmax() == (reopened.lhc, reopened.rhc)[i].argmax() == target
            assert hdus[1].header[f"SIDE{i+1}"] == ("USB", "LSB")[i]
