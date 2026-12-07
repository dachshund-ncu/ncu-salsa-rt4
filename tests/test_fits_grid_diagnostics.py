"""Reduced FITS validation and channel-wise compatibility checks."""

import warnings

import numpy as np
import pytest
from astropy.io import fits

from ncu_salsa_rt4 import FitsCube, FitsLoadError, FitsSpectrum, SpectralGridError, SpectralGridWarning
from .test_input_validation import HISTORICAL, make_fits


@pytest.mark.parametrize(("key", "value"), [
    ("FRQ_RANG", 0), ("FREQ", -1), ("VSYS", 299792.458),
    ("EQUINOX", True), ("SRC_RA", None), ("OBJECT", ""), ("TSYS1", "unknown"),
])
def test_invalid_header_values_report_the_card(tmp_path, key, value):
    path = make_fits(tmp_path / "header.fits", edit=lambda header: header.__setitem__(key, value))
    with pytest.raises(FitsLoadError, match=rf"header.fits.*{key}"):
        FitsSpectrum(str(path))


@pytest.mark.parametrize(("length", "format", "field"), [(0, "E", "NAXIS2"),
                                                         (50, "E", "NAXIS2"),
                                                         (80, "1A", "Pol 1.*scalar")])
def test_fits_requires_usable_real_channels(tmp_path, length, format, field):
    values = np.full(length, "x") if format == "1A" else np.zeros(length, dtype=np.float32)
    columns = [fits.Column(name=f"Pol {n}", format=format, array=values) for n in (1, 2)]
    path = make_fits(tmp_path / "channels.fits", columns=columns)
    with pytest.raises(FitsLoadError, match=rf"channels.fits.*{field}"):
        FitsSpectrum(str(path))


def test_legacy_temperature_fallback_with_one_defined_polarization(tmp_path):
    def edit(header):
        header["TSYS1"] = None
        header["TSYS"] = 31.0

    path = make_fits(tmp_path / "fallback.fits", edit=edit)
    assert FitsSpectrum(str(path)).tsys == 31.0


def test_strict_mode_accepts_historical_rest_card_rounding(tmp_path):
    newer = HISTORICAL.with_name("cepa_59618067.fits")
    cube = FitsCube(str(tmp_path), list(map(str, (HISTORICAL, newer))), strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SpectralGridWarning)
        assert cube.get2_ddata_array().shape == (2048, 2)
        assert cube.get_mean_spectrum().shape == (2048, 5)
        assert cube.get_light_curve(-3).shape == (2, 9)


def test_unknown_units_allow_a_known_scale_but_cannot_hide_conflicts(tmp_path):
    def in_kelvin(header):
        header["BUNIT"] = "K"

    def in_jansky(header):
        header["TUNIT1"] = "Jy"
        header["TUNIT2"] = "Jy"

    kelvin = make_fits(tmp_path / "kelvin.fits", edit=in_kelvin)
    jansky = make_fits(tmp_path / "jansky.fits", edit=in_jansky)
    compatible = FitsCube(str(tmp_path), [str(HISTORICAL), str(kelvin)], strict=True)
    assert compatible.get2_ddata_array().shape == (2048, 2)
    cube = FitsCube(str(tmp_path), [str(HISTORICAL), str(kelvin), str(jansky)])
    with pytest.warns(SpectralGridWarning, match=r"amplitude units.*K.*kelvin.fits.*Jy.*jansky.fits"):
        cube.get2_ddata_array()


def test_explicit_rest_conflict_is_detected_with_a_legacy_first_epoch(tmp_path):
    def modern(header, offset):
        rest = header["FREQ"] + offset
        for key in ("FREQ", "FREQ1", "FREQ2"):
            header[key] = rest

    first = make_fits(tmp_path / "first.fits", edit=lambda header: modern(header, 10.0))
    second = make_fits(tmp_path / "second.fits", edit=lambda header: modern(header, 50.0))
    cube = FitsCube(str(tmp_path), list(map(str, (HISTORICAL, first, second))), strict=True)
    with pytest.raises(SpectralGridError, match="rest frequencies.*second.fits.*first.fits"):
        cube.get_mean_spectrum()


def test_diagnostics_are_aggregated_and_follow_live_velocity_arrays(tmp_path):
    cube = FitsCube(str(tmp_path), [str(HISTORICAL)] * 25)
    for spectrum in cube.spectra[1:]:
        spectrum.velocity_table += 0.02
    with pytest.warns(SpectralGridWarning, match="velocity grids for 24 spectra") as diagnostics:
        assert cube.get_mean_spectrum().shape == (2048, 5)
    assert len(diagnostics) == 1
    cube.strict = True
    with pytest.raises(SpectralGridError, match="velocity grids for 24 spectra"):
        cube.get_mean_spectrum()
