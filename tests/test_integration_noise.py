from dataclasses import replace
from math import sqrt

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import NativeSpectrum, SpectralDataset
from ncu_salsa_rt4 import spectral_analysis as analysis
from ncu_salsa_rt4.integration_noise import IntegrationModel as Model, Taper, noise_factors, select_model
from ncu_salsa_rt4.scientific_exports import serialize_result
from .test_spectral_analysis import HISTORICAL, record


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 20, 50, 160, 2048])
def test_exact(n):
    f = noise_factors(np.ones(n-1))
    ratio2 = {2: 5/3, 3: 35/18}.get(n, (16*n-31)/(6*n-9))
    assert f.hanning / f.independent == pytest.approx(sqrt(ratio2), rel=2e-15)


def test_native_lags():
    widths = np.array([3., 1., 4., 7.])
    w = np.convolve(widths, [.5, .5])
    lag = abs(np.subtract.outer(np.arange(5), np.arange(5)))
    cov = np.choose(np.minimum(lag, 3), [1., 2/3, 1/6, 0.])
    mask = np.array([False, True, False, False, True])
    f = noise_factors(widths, deterministic=mask)
    assert f.independent == pytest.approx(np.linalg.norm(w))
    w[mask] = 0
    assert f.hanning == pytest.approx(sqrt(w @ cov @ w))
    assert noise_factors(widths, first=20, count=100, zeroed_edges=24).hanning == 3.5
    assert noise_factors(widths, first=77, count=100, zeroed_edges=24).hanning == 0


@pytest.mark.parametrize("values,taper", [([], Taper.UNKNOWN), (['HANN1FULL'], Taper.HANNING),
    (['DECIM'], Taper.UNSUPPORTED), (['DECIM', 'HANN1FULL'], Taper.CONFLICT)])
def test_card_policy(tmp_path, values, taper):
    path = tmp_path / "test.fits"
    with fits.open(HISTORICAL) as hdus:
        hdus[1].header["TELESCOP"] = "Other"
        for value in values:
            hdus[1].header.append(("RT4SMTH", value))
        hdus.writeto(path)
    r = NativeSpectrum.from_fits(path)
    assert r.metadata.taper_provenance == taper
    assert r.zeroed_edges == 24
    ds = SpectralDataset((r,))
    auto, legacy, forced = [analysis.integrated_flux_density(ds, analysis.ChannelInterval(1, 24),
                              model=m).rows[0] for m in Model]
    assert auto.flux == forced.flux == legacy.flux
    assert auto.model_choice.effective == (Model.HANNING_SINGLE_PASS if taper == Taper.HANNING else Model.INDEPENDENT)
    assert legacy.integration_uncertainty == auto.independent_uncertainty
    if taper in (Taper.UNKNOWN, Taper.HANNING):
        assert forced.integration_uncertainty.i == 0
    else:
        assert forced.model_choice.reason == 'fallback_' + taper
        assert np.isnan(auto.hanning_uncertainty.i)


def test_scalar_block():
    r = record(NativeSpectrum.from_fits(HISTORICAL), [9, 8, 2, 1], None,
               pols=[[1, 0, 0, 1], [-1]*4, [1, np.nan, 2, 3], [1]*4], rms=(1, 2, 3, 0))
    ds = SpectralDataset((r, replace(r, identity=r.identity.create("second"), metadata=replace(r.metadata, taper_provenance=Taper.HANNING))))
    for fn in (analysis.integrated_flux_density, analysis._scalar_integrated_flux_density):
        result = fn(ds, analysis.FullNative())
        assert result.uncertainty_model == "mixed_per_observation"
        a, b = result.rows
        assert a.model_choice.reason == "fallback_unknown"
        assert a.flux.v == b.flux.v == -8
        assert b.integration_uncertainty.v > a.integration_uncertainty.v > 0
        assert np.isnan(b.integration_uncertainty.lhc)
        assert b.integration_uncertainty.rhc == 0
        assert "fallback_unknown" in serialize_result(result)
        declared = fn(ds, analysis.VelocityInterval(1, 9), declared=True)
        assert declared.rows[0].model_choice.reason == "dataset_declaration"
        assert declared.rows[0].integration_uncertainty.v == b.integration_uncertainty.v
    assert select_model('independent_channel_trapezoid_weights').effective == Model.INDEPENDENT
    for rms in [-1, np.nan, np.inf]:
        assert np.isnan(noise_factors([1]).errors(rms, 1, select_model())).all()


@pytest.mark.parametrize("hdu,key,value,expected", [
    (1, "TELESCOP", "RT4", Taper.RT4_PI), (1, "TELESCOP", "Other", Taper.UNKNOWN),
    (0, "TELESCOP", "Other", Taper.CONFLICT), (1, "INSTRUME", "Other", Taper.UNKNOWN),
    (1, "HANNING", False, Taper.UNSUPPORTED), (0, "DECIM", 2, Taper.UNSUPPORTED),
    (1, "DECIMATE", 1, Taper.RT4_PI), (1, "RESAMPLE", False, Taper.RT4_PI),
    (1, "REGRID", True, Taper.UNSUPPORTED), (0, "NSMOOTH", 2, Taper.UNSUPPORTED),
    (1, "SMOOTH", "Gaussian", Taper.UNSUPPORTED), (1, "HISTORY", "Resampled", Taper.UNSUPPORTED),
    (0, "RT4SMTH", "HANN1FULL", Taper.UNSUPPORTED),
])
def test_pi_history(tmp_path, hdu, key, value, expected):
    path = tmp_path / "arbitrary.fits"
    with fits.open(HISTORICAL) as hdus:
        hdus[hdu].header[key] = value
        hdus.writeto(path)
    original = path.read_bytes()
    ds = SpectralDataset.from_fits([path])
    rows = analysis.integrated_flux_density(ds, analysis.ChannelInterval(80, 120))
    row = rows.rows[0]
    assert row.model_choice.provenance == expected
    assert row.model_choice.effective == (Model.HANNING_SINGLE_PASS if expected == Taper.RT4_PI else Model.INDEPENDENT)
    if expected == Taper.RT4_PI:
        assert row.integration_uncertainty.i > row.independent_uncertainty.i
        assert "pi_confirmed_rt4_history" in serialize_result(rows)
        assert "rt4_native_pi_hanning_v1" in serialize_result(rows)
    assert path.read_bytes() == original


def test_historical_geometry_and_processing_precedence():
    from ncu_salsa_rt4.integration_noise import fits_taper

    def cards(**items):
        return [dict(name=k, value=v) for k, v in items.items()]

    table = dict(XTENSION="BINTABLE", TTYPE1="Pol 1", TTYPE2="Pol 2", NAXIS2=2048)
    assert fits_taper(cards(**table)) == Taper.UNKNOWN
    table["TELESCOP"] = "RT4"
    assert fits_taper(cards(**table)) == Taper.RT4_PI
    assert fits_taper(cards(**table, RT4AXIS="rt4-explicit-v1")) == Taper.UNKNOWN
    assert fits_taper(cards(**table, RT4SMTH="HANN1FULL"), cards(RESAMPLE=True)) == Taper.UNSUPPORTED
    assert fits_taper(cards(**table, RT4SMTH="HANN1FULL"), cards(RT4SMTH="HANN1FULL")) == Taper.CONFLICT
    assert fits_taper(cards(**table, RT4SMTH="HANN1FULL", REBIN=2)) == Taper.UNSUPPORTED
    table["NAXIS2"] = 2044
    assert fits_taper(cards(**table, ORIGFMT="AVR")) == Taper.UNKNOWN
