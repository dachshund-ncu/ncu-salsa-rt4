"""Public compatibility projection against independently captured SSDDR FITS bytes."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import FitsLoadError, FitsSpectrum, NativeVelocityAxis
from ncu_salsa_rt4.calibration import (
    CalibratedSpectrum, ImportedCalibration, InvalidCalibrationError, UnscaledSpectrum,
    apply_calibration, manual_calibration, unscale_supplied_calibrated_row,
)
from ncu_salsa_rt4.reduced_fits import FitsSerializationProfile, build_reduced_fits, write_reduced_fits
from ncu_salsa_rt4.reduced_product import (
    ProductObservation, ProductPolarization, ReducedProduct, SuppliedPolarization, SuppliedSpectralProduct,
)
from ncu_salsa_rt4.reduction import ReductionGrid
from tests.reference.ssddr.supplied_compatibility import BBCS, FITS_CASES, INVERSE_CASES, POLS, fits_case
from tests.reference.ssddr.test_calibration_products import sample_product


REFERENCE = json.loads(Path(__file__).with_name("supplied_compatibility.json").read_text())
OPTIONS = dict(producer_release=REFERENCE["producer_release"], profile=FitsSerializationProfile.SSDDR_SUPPLIED,
               label_policy="legacy", historical_layout=True)


def project_session(obs, spectra, bbcs, frequency, velocity, factors, provenance, bindings=None):
    """Test-only SSDDR metadata projection from the existing direct export arguments."""
    first = obs.scans[0]
    metadata = ProductObservation(
        first.sourcename, obs.mjd, first.isotime, (first.rah, first.ram, first.ras),
        (first.decd, first.decm, first.decs), first.AZ, first.EL,
        lsr_kms=getattr(first, "lsrvel", None), barycentric_kms=first.baryvel,
    )
    rows = []
    for pol, slot, samples in zip(POLS, bbcs, spectra, strict=True):
        i = slot - 1
        factor = factors[pol]
        flat = provenance.get(pol)
        original = dict((bindings or {}).get(pol, {}))
        verified = getattr(flat, "scientific", None)
        if verified is not None and verified.table is not None:
            original.update(rest_mhz=verified.table.rest_mhz, polarization=verified.table.polarization)
        declaration = ImportedCalibration(
            factor, "NONE" if factor is None else getattr(flat, "method", "MANUAL"),
            table_identity=getattr(flat, "table", None), table_checksum=getattr(flat, "checksum", None),
            generation=getattr(flat, "generation", None), observation_mjd=getattr(flat, "observation_mjd", None),
            epochs=getattr(flat, "epochs", None), coverage_mjd=getattr(flat, "coverage", None), **original,
        )
        rows.append(SuppliedPolarization(
            samples, frequency[i], velocity[i], rest_mhz=first.rest[i], systemic_kms=first.vlsr[i],
            amplitude_unit="K" if factor is None else "Jy", bbc_slot=slot,
            hardware_id=first.bbcnr[i] if i < len(first.bbcnr) else None,
            first_tsys_mk=first.tsys[i], calibration=declaration,
        ))
    return SuppliedSpectralProduct(metadata, *rows)


def supplied_product(case):
    obs, spectra, frequency, velocity, factors, provenance = fits_case(case)
    bindings = None
    if case == "flattened-and-replaced":
        bindings = {"LHC": dict(rest_mhz=6035.092, polarization="LHC", bbc_slot=3, hardware_id=92)}
    return project_session(obs, spectra, BBCS, frequency, velocity, factors,
                           {pol: SimpleNamespace(**fields) for pol, fields in provenance.items()}, bindings)


@pytest.mark.parametrize("case", FITS_CASES)
def test_independent_serialization(case, tmp_path):
    product = supplied_product(case)
    target = tmp_path / "supplied.fits"
    write_reduced_fits(product, target, **OPTIONS)
    assert sha256(target.read_bytes()).hexdigest() == REFERENCE["fits_sha256"][case]
    with fits.open(target, memmap=False) as hdus:
        assert len(hdus) == 2 and hdus[0].data is None
        assert hdus[1].columns.names == ["Pol 1", "Pol 2"]
        assert hdus[1].columns.formats == ["E", "E"]
        for number, row in enumerate((product.lhc, product.rhc), 1):
            actual = hdus[1].data[f"Pol {number}"]
            assert actual.tobytes() == row.samples[::-1].astype(">f4").tobytes()
        cards = hdus[1].header
        assert cards["SRC_DEC"] == "-00d02m09s"
        assert cards["BBCID1"] is None and cards["BBCID2"] == 77
        assert cards["TSYS1"] == 12.345600000000001 and "TSYS2" not in cards
        f, v = product.lhc.frequency_mhz, product.lhc.velocity_kms
        endpoints = tuple(cards[key] for key in ("FRQ_BEG", "FRQ_END", "VEL_BEG", "VEL_END"))
        if case == "axis-input-dtype":
            # The historical cards serialize NumPy Float32 endpoints in their short decimal form.
            assert endpoints == (6667.0005, 6670.938, 3.87519, -3.99981)
        else:
            assert endpoints == (f[0], f[-1], v[-1], v[0])
        assert cards["FRQ_MIN1"] == float(f.min()) and cards["FRQ_MAX1"] == float(f.max())
        assert cards["VEL_MIN1"] == float(v.min()) and cards["VEL_MAX1"] == float(v.max())
        if case == "unknown-table-fields":
            assert cards["CALTAB1"] == r"CALTAB \u017ar\xf3d\u0142o"
            assert cards["CALTAB2"] == cards["CALSHA1"] == cards["CALGEN2"] == "UNKNOWN"
            assert cards["CALOBS1"] is None
        if case == "manual-unity":
            assert cards["CALCOEF1"] == 1.0 and cards["CALMETH1"] == "MANUAL"
            assert cards["TUNIT1"] == "Jy" and "CALTAB1" not in cards
        if case == "flattened-and-replaced":
            assert cards["CALOBS1"] == 51500. and cards["CALCOEF1"] == 2.
            assert cards["CALMJD1A"] == 51000. and cards["CALMJD1B"] == 52000.
            assert product.lhc.calibration.rest_mhz == 6035.092
            assert product.lhc.rest_mhz == 6668.518
            assert product.lhc.calibration.bbc_slot == 3 and product.lhc.bbc_slot == 2


@pytest.mark.parametrize("case,problem", [
    ("one", "NAXIS2"), ("edge-limit", "NAXIS2"), ("non-increasing", "FRQ_RANG"),
    ("above-edge-limit", None), ("axis-input-dtype", None),
])
def test_reader_admission_is_separate(case, problem, tmp_path):
    product = supplied_product(case)
    target = tmp_path / "reader.fits"
    write_reduced_fits(product, target, **OPTIONS)
    if problem:
        with pytest.raises(FitsLoadError, match=problem):
            FitsSpectrum(str(target))
    else:
        loaded = FitsSpectrum(str(target))
        expected = product.lhc.samples.astype(np.float32)
        expected[:25] = expected[-25:] = 0.
        np.testing.assert_array_equal(loaded.lhc_tab, expected)
        if case == "axis-input-dtype":
            assert not np.array_equal(loaded.velocity_table, product.lhc.velocity_kms)


@pytest.mark.parametrize("case", INVERSE_CASES)
def test_independent_inverse(case):
    samples, factor = INVERSE_CASES[case]
    original = samples.tobytes()
    with np.errstate(over="ignore"):
        result = unscale_supplied_calibrated_row(samples, factor)
    assert result.dtype == np.dtype(np.float64) and result.flags.writeable
    assert result.astype("<f8").tobytes().hex() == REFERENCE["inverse_float64_le_hex"][case]
    assert samples.tobytes() == original and not np.shares_memory(result, samples)
    if case == "float64-rounding":
        assert np.any(result != samples * (1 / factor))


@pytest.mark.parametrize("factor", [None, np.nan, np.inf, -1., 0.])
def test_inverse_rejects_factors_rejected_by_public_session(factor):
    with pytest.raises(InvalidCalibrationError) as error:
        unscale_supplied_calibrated_row(np.ones(3), factor)
    assert str(error.value) == REFERENCE["invalid_factors"][str(factor)]


def test_inverse_requires_a_coercible_row():
    with pytest.raises(ValueError, match="one-dimensional"):
        unscale_supplied_calibrated_row(np.ones((1, 3)), 2.0)
    with pytest.raises(ValueError, match="could not convert"):
        unscale_supplied_calibrated_row(["bad"], 2.0)


def test_supplied_ownership_and_unknown_provenance():
    samples = np.array([4.0, 2.0, np.pi])
    immutable = np.frombuffer(samples.tobytes(), dtype=samples.dtype)
    axis = np.arange(3.)
    declaration = ImportedCalibration(None, None, epochs=[None, 52000.], coverage_mjd=[51000., None])
    row = SuppliedPolarization(samples, immutable, axis, rest_mhz=1., bbc_slot=2, systemic_kms=0.,
                               amplitude_unit="Jy", calibration=declaration)
    samples[:] = axis[:] = 0.
    assert row.samples.tobytes() == immutable.tobytes()
    assert row.velocity_kms.tolist() == [0., 1., 2.]
    assert np.shares_memory(row.frequency_mhz, immutable)
    with pytest.raises(ValueError):
        row.samples.setflags(write=True)
    view = row.frequency_mhz
    view.shape = (1, 3)
    assert row.frequency_mhz.shape == (3,)
    assert row.calibration.epochs == (None, 52000.)
    assert row.calibration.coverage_mjd == (51000., None)
    product = SuppliedSpectralProduct(supplied_product("one").observation, row, row)
    assert product.observation.observation_id is None and product.observation.integration_seconds is None
    assert not hasattr(product, "stokes") and not hasattr(product, "raw_provenance")
    assert not hasattr(row, "unscaled")
    with build_reduced_fits(product, **OPTIONS) as hdus:
        assert hdus[1].header["CALCOEF1"] is hdus[1].header["CALMETH1"] is None
        assert hdus[1].header["CALMJD1A"] is None
        assert hdus[1].header["CALMJD1B"] == 52000.


@pytest.mark.parametrize("samples, axis", [
    ([], []), ([0., 1.], [1.]), ([np.nan], [1.]), ([1.], [np.inf]),
    ([[1.]], [1.]), ([1j], [1.]), (np.ma.array([1.], mask=[True]), [1.]),
])
def test_supplied_row_structural_errors(samples, axis):
    with pytest.raises(ValueError):
        SuppliedPolarization(samples, axis, axis, rest_mhz=1., bbc_slot=1, systemic_kms=0., amplitude_unit=None)


def test_profiles_and_strict_validation(tmp_path):
    product = supplied_product("one")
    with pytest.raises(TypeError, match="strict"):
        write_reduced_fits(product, tmp_path / "implicit.fits", producer_release=None)
    with pytest.raises(ValueError, match="FitsSerializationProfile"):
        build_reduced_fits(product, producer_release=None, profile="ssddr_supplied")
    short = sample_product(channels=50)
    with pytest.raises(ValueError, match="zeroed edges"):
        build_reduced_fits(short, producer_release=None)
    with pytest.raises(TypeError, match="SuppliedSpectralProduct"):
        build_reduced_fits(short, **OPTIONS)
    with pytest.raises(TypeError, match="ProductPolarization"):
        ReducedProduct(product.observation, product.lhc, product.rhc)
    with pytest.raises(TypeError, match="CalibratedSpectrum"):
        ProductPolarization(product.lhc, short.lhc.grid, bbc_slot=1, systemic_kms=0.)
    with pytest.raises(ValueError, match="at least two"):
        ProductPolarization(apply_calibration(UnscaledSpectrum(np.ones(1), amplitude_unit="K"),
                                             manual_calibration(1.0)),
                            short.lhc.grid, bbc_slot=1, systemic_kms=0.)
    with pytest.raises(ValueError, match="increasing"):
        NativeVelocityAxis.from_values(np.array([1., 0.]))
    invalid_axis = short.lhc.grid.velocity_kms[::-1]
    with pytest.raises(ValueError, match="increasing"):
        ProductPolarization(short.lhc.spectrum, ReductionGrid(short.lhc.grid.rest_mhz, invalid_axis, invalid_axis),
                            bbc_slot=1, systemic_kms=0.)
    with pytest.raises(ValueError, match="match the spectrum"):
        ProductPolarization(short.lhc.spectrum, ReductionGrid(6668.518, np.arange(2.), np.arange(2.)),
                            bbc_slot=1, systemic_kms=0.)
    with pytest.raises(ValueError, match="same channel count"):
        SuppliedSpectralProduct(product.observation, product.lhc, supplied_product("two").rhc)
    declared = ImportedCalibration(1.0, "MANUAL")
    unscaled = short.lhc.spectrum.unscaled
    with pytest.raises(TypeError, match="Calibration decision"):
        apply_calibration(unscaled, declared)
    with pytest.raises(TypeError, match="Calibration decision"):
        CalibratedSpectrum(unscaled, declared, short.lhc.spectrum._samples)
    assert not list(tmp_path.iterdir())


def test_amplitude_units_are_informational_and_write_is_exclusive(tmp_path):
    rows = tuple(SuppliedPolarization(np.ones(1), np.ones(1), np.zeros(1), rest_mhz=6668.518,
                                      bbc_slot=slot, systemic_kms=0., amplitude_unit=unit, calibration=declared)
                 for slot, unit, declared in [(1, "Jy", ImportedCalibration(1., "MANUAL")), (2, "K", None)])
    product = SuppliedSpectralProduct(supplied_product("one").observation, *rows)
    dest = tmp_path / "explicit.fits"
    write_reduced_fits(product, dest, **OPTIONS)
    previous = dest.read_bytes()
    with fits.open(dest) as hdus:
        assert hdus[1].columns.units == ["Jy", "K"]
    with pytest.raises(FileExistsError):
        write_reduced_fits(product, dest, **OPTIONS)
    assert dest.read_bytes() == previous
