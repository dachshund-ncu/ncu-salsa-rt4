"""S.6C checks consuming only the already frozen independent SSDDR artifacts."""

import gzip
import json
from pathlib import Path
import re
import warnings

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import FitsSpectrum, NativeSpectrum, SpectralDataset
from ncu_salsa_rt4.calibration import (
    CalibrationBand,
    CalibrationDomainError,
    CalibrationUnavailableError,
    InvalidCalibrationError,
    UnscaledSpectrum,
    apply_calibration,
    manual_calibration,
    no_calibration,
    parse_calibration_snapshot,
    table_calibration,
)
from ncu_salsa_rt4.reduced_fits import build_reduced_fits, write_reduced_fits
from ncu_salsa_rt4.reduced_product import ProductObservation, ProductPolarization, ReducedProduct
from ncu_salsa_rt4.reduction import ReductionGrid

HERE = Path(__file__).parent
CASES = json.loads((HERE / "cases.json").read_text())
POLS = ("LHC", "RHC")
SYNTHETIC_LHC = "102 3\n100 1\n100 2 # last wins\n"
SYNTHETIC_RHC = "101 4\n103 8\n"


def supplied_snapshot():
    directory = HERE / "calibration"
    snapshot = json.loads((directory / "manifest.json").read_text())
    for band in snapshot["bands"]:
        for member in band["tables"]:
            member["text"] = gzip.decompress((directory / member["snapshot"]).read_bytes()).decode("utf-8")
    return snapshot


@pytest.fixture(scope="module")
def bands():
    return parse_calibration_snapshot(supplied_snapshot())


def synthetic_band():
    return CalibrationBand("synthetic", (5.9, 7.0), lhc=SYNTHETIC_LHC, rhc=SYNTHETIC_RHC,
                           generation="synthetic-test")


def exact(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_calibration_tables_and_boundary_factors(bands):
    assert [band.label for band in bands] == ["CALTAB_M", "CALTAB_X"]
    with np.load(HERE / "products/boundaries.npz") as reference:
        for index, band in enumerate((*bands, synthetic_band())):
            for pol, curve in zip(POLS, (band.lhc, band.rhc), strict=True):
                prefix = f"{index}.{pol}"
                epochs, factors = curve.samples
                exact(epochs, reference[f"{prefix}.mjd"])
                exact(factors, reference[f"{prefix}.factors"])
                with pytest.raises(ValueError):
                    epochs.flags.writeable = True
                dates = reference[f"{prefix}.queries"]
                expected_methods = ["ENDPOINT", "EXACT", "INTERP", "EXACT", "ENDPOINT"]
                computed = []
                for mjd, method in zip(dates, expected_methods, strict=True):
                    args = dict(rest_mhz=1000 * sum(band.bounds_ghz) / 2, observation_mjd=mjd, polarization=pol)
                    result = table_calibration((band,), **args, use_nearest=method == "ENDPOINT")
                    assert result.method == method
                    assert result.table.curve is curve
                    assert result.table.observation_mjd == mjd
                    computed.append(result.factor)
                    if method == "ENDPOINT":
                        with pytest.raises(CalibrationDomainError, match="outside calibration coverage"):
                            table_calibration((band,), **args)
                exact(computed, reference[f"{prefix}.evaluated"])


def test_invalid_calibration_matches_independent_failures(bands):
    band = synthetic_band()
    table_args = dict(rest_mhz=6668.518, polarization="LHC")
    large = UnscaledSpectrum(np.array([1e308]), amplitude_unit="K")
    malformed = {
        "nonpositive_factor": ("100 0", "coefficients must be finite and positive"),
        "nonfinite_factor": ("100 inf", "coefficients must be finite and positive"),
        "invalid_epoch_row": ("nan 1", "epochs must be finite"),
        "empty_calibration": ("# no data", "Empty calibration table"),
        "bad_calibration_token": ("100 wrong", "Calibration parsing failed"),
    }
    rejected = {
        "missing_epoch": (CalibrationDomainError, "outside calibration coverage",
                          lambda: table_calibration((band,), rest_mhz=6668.518, polarization="RHC",
                                                    observation_mjd=50100.)),
        "missing_band": (CalibrationUnavailableError, "No calibration table covers",
                         lambda: table_calibration(bands, rest_mhz=22235.080, polarization="LHC",
                                                   observation_mjd=59000.)),
        "strict_epoch_endpoint_disabled": (CalibrationDomainError, "outside calibration coverage",
                                           lambda: table_calibration(bands, observation_mjd=57000., **table_args)),
        "nonfinite_epoch": (InvalidCalibrationError, "observation MJD must be finite",
                            lambda: table_calibration((band,), observation_mjd=np.nan, **table_args)),
        "invalid_manual_factor": (InvalidCalibrationError, "coefficients must be finite and positive",
                                  lambda: manual_calibration(0)),
        "factor_scaling_overflow": (InvalidCalibrationError, "Calibration gives nonfinite spectrum values",
                                    lambda: apply_calibration(large, manual_calibration(10.))),
    }
    historical = json.loads((HERE / "decisions/boundaries.json").read_text())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for key, (text, message) in malformed.items():
            assert historical[key]["exception"] == "ValueError"
            assert message in historical[key]["message"]
            with pytest.raises(InvalidCalibrationError, match=message):
                CalibrationBand("test", (5.9, 7.0), lhc=text, rhc=SYNTHETIC_RHC)
        for key, (error, message, operation) in rejected.items():
            assert historical[key]["exception"] == "ValueError"
            assert message.lower() in historical[key]["message"].lower()
            with pytest.raises(error, match=re.compile(message, re.I)):
                operation()
    assert not caught
    exact(apply_calibration(large, no_calibration()).samples, large.samples)
    assert table_calibration((band,), observation_mjd=50100., **table_args).factor == 2


def independent_final_noise(samples):
    if len(samples) < 1024:
        return np.nan
    regions = (samples[20:400], samples[-400:-20])
    centered_squares = sum(np.var(region, ddof=1, dtype=np.longdouble) * (len(region) - 1)
                           for region in regions)
    return float(np.sqrt(centered_squares / (sum(map(len, regions)) - 2)))


def frozen_product(case, bands, replay=None):
    """Assemble from independent final rows and metadata, using the frozen capture by default."""
    decisions = HERE / "decisions" if replay is None else replay
    data = HERE / "products" if replay is None else replay
    historical = json.loads((decisions / f"{case}.json").read_text())
    header = {key: value for key, value, _ in historical["fits_headers"][1] if key != "HISTORY"}
    release = next(value for key, value, _ in historical["fits_headers"][0] if key == "VERSION")
    observation = ProductObservation(
        historical["source"], historical["observation_mjd"], historical["raw_first_iso"],
        tuple(re.split("[hms]", header["SRC_RA"])[:-1]),
        tuple(re.split("[dms]", header["SRC_DEC"])[:-1]),
        header["AZ"], 90.0 - header["Z"], header["DOPP_VSU"], header["DOPP_VOB"],
    )
    with np.load(data / f"{case}.npz") as arrays:
        rows = []
        for number, pol in enumerate(POLS, 1):
            effective = historical["effective"][pol]
            bbc = effective["bbc"]
            column = bbc - 1
            rest = arrays["input.raw_rest_mhz"][0, column]
            grid = ReductionGrid(rest, arrays["observation.freqTab"][column], arrays["observation.velTab"][column])
            factor = effective["final"]["coefficient"]
            provenance = effective["calibration"]
            if factor is None:
                calibration = no_calibration()
            elif provenance["method"] == "MANUAL":
                calibration = manual_calibration(factor)
            else:
                calibration = table_calibration(bands, rest_mhz=rest, observation_mjd=observation.observation_mjd,
                                                polarization=pol, use_nearest=provenance["method"] == "ENDPOINT")
                table = calibration.table
                actual = dict(table=table.curve.identity, checksum=table.curve.checksum,
                              generation=table.band.generation, epochs=list(table.epochs),
                              observation_mjd=table.observation_mjd, coverage=list(table.curve.coverage_mjd),
                              method=calibration.method)
                assert actual == provenance
            assert calibration.factor == factor
            unscaled = UnscaledSpectrum(arrays[f"{pol}.final.unscaled"], amplitude_unit="K")
            applied = apply_calibration(unscaled, calibration)
            exact(applied.samples, arrays[f"{pol}.final.calibrated_or_original"])
            row = ProductPolarization(applied, grid, bbc_slot=bbc, systemic_kms=arrays["input.raw_systemic_kms"][0, column],
                                      hardware_id=arrays["input.raw_bbc_ids"][0, column],
                                      first_tsys_mk=arrays["observation.tsysTab"][column, 0] * 1000)
            exact(row.legacy_rms, arrays[f"{pol}.final.rms"])
            exact(row.legacy_snr, arrays[f"{pol}.final.snr"])
            expected_noise = independent_final_noise(applied.samples)
            expected_snr = applied.samples.max() / expected_noise if expected_noise > 0 else np.nan
            np.testing.assert_allclose(row.noise_std, expected_noise, rtol=3e-15, atol=0)
            np.testing.assert_allclose(row.snr, expected_snr, rtol=3e-15, atol=0)
            exact(row.rms, row.noise_std)
            rows.append(row)
        product = ReducedProduct(observation, *rows, allow_grid_mismatch=historical["grid_differences"] is not None)
        exact(product.stokes.i, arrays["final.stokes_i"])
        exact(product.stokes.v, arrays["final.stokes_v_writer_convention"] / 2.0)
    return product, release


def compare_records(actual, expected):
    for pol in ("I", "V", *POLS):
        exact(actual.samples(pol), expected.samples(pol))
    exact(actual.velocity, expected.velocity)
    actual_metadata, expected_metadata = actual.metadata, expected.metadata
    assert actual_metadata.header_cards == expected_metadata.header_cards
    for name in ("source_name", "iso_time", "mjd", "rest_frequency_hz", "lhc_unit", "rhc_unit",
                 "declared_range_mhz", "systemic_velocity_kms", "doppler_total_kms",
                 "polarization_grid_mismatches"):
        assert getattr(actual_metadata, name) == getattr(expected_metadata, name)
    for name in ("system_temperature_k", "tsys_lhc_k", "tsys_rhc_k"):
        exact(getattr(actual_metadata, name), getattr(expected_metadata, name))
    for pol in ("i", "v", "lhc", "rhc"):
        exact(getattr(actual.rms, pol), getattr(expected.rms, pol))
    assert not actual.lhc.flags.writeable


def compare_fits_and_readers(case, bands, output, replay=None):
    product, release = frozen_product(case, bands, replay)
    reference = (HERE / "products" if replay is None else replay) / f"{case}.fits"
    generated = output / reference.name
    write_reduced_fits(product, generated, producer_release=release, label_policy="legacy", historical_layout=True)
    with fits.open(reference, memmap=False) as expected, fits.open(generated, memmap=False) as actual:
        assert len(actual) == len(expected) == 2
        actual.verify("exception")
        for hdu, golden in zip(actual, expected, strict=True):
            assert type(hdu) is type(golden)
            assert [(k, type(v), v, c) for k, v, c in hdu.header.cards] == [
                (k, type(v), v, c) for k, v, c in golden.header.cards]
        assert actual[1].columns.names == ["Pol 1", "Pol 2"]
        assert actual[1].columns.formats == ["E", "E"]
        for number, pol in enumerate((product.lhc, product.rhc), 1):
            samples = actual[1].data[f"Pol {number}"]
            exact(samples, expected[1].data[f"Pol {number}"])
            exact(samples, pol.spectrum.samples[::-1].astype(">f4"))
            assert np.isfinite(samples).all()
    assert generated.read_bytes() == reference.read_bytes()

    expected_native = NativeSpectrum.from_fits(reference)
    compare_records(NativeSpectrum.from_fits(generated), expected_native)
    compare_records(FitsSpectrum(str(generated)).to_record(), FitsSpectrum(str(reference)).to_record())
    dataset = SpectralDataset.from_fits([generated])
    compare_records(dataset[0], SpectralDataset.from_fits([reference])[0])
    compare_records(dataset[0].to_fits_spectrum().to_record(), expected_native)
    compare_records(dataset.to_fits_cube().spectra[0].to_record(), expected_native)
    for row, pol in zip((product.lhc, product.rhc), POLS, strict=True):
        expected = row.spectrum.samples.astype(">f4")
        expected[:25] = expected[-25:] = 0
        exact(dataset[0].samples(pol), expected)
    old = product.lhc.grid.velocity_kms
    n = len(old)
    expected = (old[0] + old[-1]) / 2 + (np.arange(n) - n // 2) * (old[-1] - old[0]) / n
    np.testing.assert_allclose(dataset[0].velocity, expected, rtol=0, atol=2e-10)


@pytest.mark.parametrize("case", CASES)
def test_frozen_fits_bytes_and_readers(case, bands, tmp_path):
    compare_fits_and_readers(case, bands, tmp_path)


def test_snapshot_validation_and_local_input(tmp_path):
    snapshot = supplied_snapshot()
    left, right = snapshot["bands"][0]["tables"]
    original = parse_calibration_snapshot(snapshot)[0]
    filenames = [tmp_path / member["name"] for member in (left, right)]
    for member, path in zip((left, right), filenames, strict=True):
        path.write_bytes(member["text"].encode())
    local = CalibrationBand.from_files(original.label, original.bounds_ghz, lhc=filenames[0], rhc=filenames[1])
    assert local.generation is None
    assert local.lhc.checksum == original.lhc.checksum
    exact(local.lhc.samples, original.lhc.samples)
    with pytest.raises(FileNotFoundError):
        CalibrationBand.from_files("test", (5.9, 7.), lhc=filenames[0], rhc=tmp_path / "missing")
    for field, value, message in (("sha256", "", "checksum mismatch"),
                                  ("coverage_mjd", [0, 1], "incorrect coverage"),
                                  ("name", "CALTAB_R1", "incomplete or unordered"),
                                  ("text", b"100 2", "member text")):
        snapshot = supplied_snapshot()
        snapshot["bands"][0]["tables"][0][field] = value
        with pytest.raises(InvalidCalibrationError, match=message):
            parse_calibration_snapshot(snapshot)
    snapshot = supplied_snapshot()
    snapshot["bands"][1]["bounds_ghz"] = [6.9, 14.]
    with pytest.raises(InvalidCalibrationError, match="bands overlap"):
        parse_calibration_snapshot(snapshot)
    snapshot["bands"][1]["bounds_ghz"] = [7., 14.]
    assert len(parse_calibration_snapshot(snapshot)) == 2


@pytest.mark.parametrize("factor", [None, -1, 0, np.inf, np.nan, 10**400])
def test_bad_manual_factors(factor):
    with pytest.raises(InvalidCalibrationError, match="finite and positive"):
        manual_calibration(factor)


@pytest.mark.parametrize("rest", [5900., 7000., 8000., 14000., 22235.080])
def test_band_bounds_are_open_and_endpoint_policy_is_epoch_only(bands, rest):
    with pytest.raises(CalibrationUnavailableError):
        table_calibration(bands, rest_mhz=rest, observation_mjd=59140., polarization="LHC", use_nearest=True)


def test_missing_or_ambiguous_table(bands):
    args = dict(rest_mhz=6668.518, observation_mjd=59140., polarization="LHC")
    with pytest.raises(CalibrationUnavailableError):
        table_calibration((), **args)
    with pytest.raises(InvalidCalibrationError, match="Multiple calibration tables"):
        table_calibration((*bands, synthetic_band()), **args)
    with pytest.raises(InvalidCalibrationError, match="complete UTF-8 table"):
        CalibrationBand("incomplete", (5.9, 7.), lhc=SYNTHETIC_LHC, rhc=None)


def test_recalibration_uses_original_and_preserves_signed_zero():
    source = np.array([-.0, 2., -4.], dtype=np.float32)
    original = UnscaledSpectrum(source, amplitude_unit="K")
    first = apply_calibration(original, manual_calibration(2, source="Independent measurement"))
    again = apply_calibration(first.unscaled, manual_calibration(3))
    exact(first.samples, source * np.float32(2))
    exact(again.samples, source * np.float32(3))
    assert first.calibration.manual_source == "Independent measurement"
    assert first.amplitude_unit == "Jy"
    exact(apply_calibration(again.unscaled, no_calibration()).samples, source)
    source[:] = 0
    assert original.samples[1] == 2
    with pytest.raises(TypeError, match="original UnscaledSpectrum"):
        apply_calibration(first, manual_calibration(3))
    with pytest.raises(ValueError):
        first.samples.flags.writeable = True
    nonfinite = UnscaledSpectrum(np.array([np.nan, np.inf]), amplitude_unit=None)
    exact(apply_calibration(nonfinite, no_calibration()).samples, nonfinite.samples)
    with pytest.raises(InvalidCalibrationError, match="nonfinite spectrum"):
        apply_calibration(nonfinite, manual_calibration(1))


def test_22ghz_uncalibrated_product_with_optional_metadata(bands, tmp_path):
    product, _ = frozen_product("onoff-manual", bands)
    rows = []
    for row in (product.lhc, product.rhc):
        unscaled = row.spectrum.unscaled
        with pytest.raises(CalibrationUnavailableError):
            table_calibration(bands, rest_mhz=row.grid.rest_mhz, observation_mjd=product.observation.observation_mjd,
                              polarization="LHC")
        result = apply_calibration(unscaled, no_calibration(reason="resource unavailable"))
        assert result.calibration.reason == "resource unavailable"
        assert result.calibration.factor is None
        assert result.calibration.table is None
        exact(result.samples, unscaled.samples)
        rows.append(ProductPolarization(result, row.grid, bbc_slot=row.bbc_slot, systemic_kms=row.systemic_kms))
    uncalibrated = ReducedProduct(product.observation, *rows)
    path = tmp_path / "uncalibrated.fits"
    write_reduced_fits(uncalibrated, path, producer_release=None)
    with fits.open(path) as hdus:
        assert hdus[0].header["VERSION"] is None
        header = hdus[1].header
        assert header["MOLECULE"] == "H2O 22235"
        assert header["FREQ"] == product.lhc.grid.rest_mhz * 1e6
        assert header["DATE-OBS"] == product.observation.first_utc
        for pol in (1, 2):
            assert header[f"CALMETH{pol}"] == "NONE"
            assert header[f"CALCOEF{pol}"] is None
            assert header[f"BBCID{pol}"] is None
            assert header[f"TUNIT{pol}"] == "K"
            assert f"CALTAB{pol}" not in header and f"TSYS{pol}" not in header
    record = NativeSpectrum.from_fits(path)
    assert record.metadata.source_name == product.observation.source
    assert record.metadata.lhc_unit.effective == "K"
    assert np.isnan(record.metadata.system_temperature_k)


def sample_product(*, channels=64, left=2., right=10., unit=None):
    from ncu_salsa_rt4.reduction import reduction_grid

    grid = reduction_grid(6668.518, 4., 0., channels, on_off=True)
    metadata = ProductObservation("TEST", 60000., "2023-02-25T00:00:00", (1, 2, 3), ("-0", 5, 6), 0., 0.,
                                  integration_seconds=30., observation_id="test-observation")
    rows = [ProductPolarization(apply_calibration(UnscaledSpectrum(np.full(channels, value), amplitude_unit=unit),
                                                 no_calibration()),
                                grid, bbc_slot=slot, systemic_kms=0.)
            for slot, value in enumerate((left, right), 1)]
    return ReducedProduct(metadata, *rows)


@pytest.mark.parametrize("left,right,unit", [(2., 10., None), (10., 2., "σ"), (3., 3., "relative")])
def test_analytical_write_read_polarization(tmp_path, left, right, unit):
    product = sample_product(left=left, right=right, unit=unit)
    expected_v = (right - left) / 2
    exact(product.stokes.v, np.full(64, expected_v))
    assert product.stokes.convention == "ssddr_working_stokes_v2"
    assert product.observation.integration_seconds == 30
    path = tmp_path / "constant.fits"
    write_reduced_fits(product, path, producer_release=None)
    record = NativeSpectrum.from_fits(path)
    expected = np.zeros(64, dtype=np.float32)
    expected[25:-25] = expected_v
    exact(record.stokes_v, expected)
    assert record.metadata.lhc_unit.effective == (unit if unit == "relative" else None)


def test_bad_product_inputs_and_recovery(bands, tmp_path):
    from dataclasses import replace
    from ncu_salsa_rt4.reduction import reduction_grid

    product = sample_product()
    obs, left, right = product.observation, product.lhc, product.rhc
    for changes in (dict(source=""), dict(first_utc="2023-02-30T00:00:00"),
                    dict(ra=(1, 2, "nan")), dict(az_deg=np.inf), dict(observation_mjd=np.nan)):
        with pytest.raises(ValueError):
            replace(obs, **changes)
    for shape in ((64, 1), (0,)):
        with pytest.raises(ValueError, match="one-dimensional"):
            UnscaledSpectrum(np.ones(shape), amplitude_unit="K")
    with pytest.raises(ValueError, match="match the spectrum"):
        ProductPolarization(left.spectrum, reduction_grid(6668.518, 4., 0., 128, on_off=True),
                            bbc_slot=1, systemic_kms=0.)
    with pytest.raises(ValueError, match="same channel count"):
        ReducedProduct(obs, left, sample_product(channels=128).rhc)
    with pytest.raises(ValueError, match="index-wise pairing"):
        ReducedProduct(obs, left, ProductPolarization(right.spectrum,
                       reduction_grid(6030.747, 4., 0., 64, on_off=True), bbc_slot=2, systemic_kms=0.))
    applied = apply_calibration(left.spectrum.unscaled, manual_calibration(2))
    with pytest.raises(ValueError, match="both polarizations calibrated or both uncalibrated"):
        ReducedProduct(obs, ProductPolarization(applied, left.grid, bbc_slot=1, systemic_kms=0.), right)
    wrong = table_calibration(bands, rest_mhz=left.grid.rest_mhz, observation_mjd=obs.observation_mjd,
                              polarization="RHC")
    wrong_row = ProductPolarization(apply_calibration(left.spectrum.unscaled, wrong), left.grid,
                                    bbc_slot=1, systemic_kms=0.)
    with pytest.raises(ValueError, match="table calibration coordinates"):
        ReducedProduct(obs, wrong_row, wrong_row)
    dest = tmp_path / "bad.fits"
    with pytest.raises(ValueError, match="inside the zeroed edges"):
        write_reduced_fits(sample_product(channels=50), dest, producer_release=None)
    with pytest.raises(ValueError, match="finite FITS column range"):
        write_reduced_fits(sample_product(left=1e40), dest, producer_release=None)
    assert not dest.exists()
    write_reduced_fits(product, dest, producer_release=None)


def test_serialization_failure_cleanup_and_refusal_to_overwrite(tmp_path, monkeypatch):
    from io import BytesIO

    product = sample_product()
    path = tmp_path / "output.fits"

    def broken_write(self, stream):
        stream.write(b"partial")
        raise OSError("injected write failure")

    for _ in range(2):
        with monkeypatch.context() as patched:
            patched.setattr(fits.HDUList, "writeto", broken_write)
            with pytest.raises(OSError, match="injected write failure"):
                write_reduced_fits(product, path, producer_release=None)
        assert not path.exists()
        write_reduced_fits(product, path, producer_release=None)
        saved = path.read_bytes()
        with pytest.raises(FileExistsError):
            write_reduced_fits(product, path, producer_release=None)
        assert path.read_bytes() == saved
        path.unlink()

    with BytesIO() as stream:
        with build_reduced_fits(product, producer_release=None) as hdus:
            hdus.writeto(stream)
        assert not stream.closed
        assert stream.getvalue() == saved
