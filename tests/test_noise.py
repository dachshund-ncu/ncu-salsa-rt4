import csv
from pathlib import Path

import numpy as np
import pytest

from ncu_salsa_rt4.noise import (
    POOLED_NOISE, LEGACY_SALSA_FITS_RMS, LEGACY_REDUCTION_EDGE_RMS,
    fits_noise, pooled_noise, reduction_noise,
)

FIXTURE = Path(__file__).parent / "reference/noise/pooled_within_region_std_v1.tsv"


def read_cases():
    with FIXTURE.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


@pytest.mark.parametrize("case", read_cases(), ids=lambda row: row["case"])
def test_reference(case):
    dtype = np.float32 if case["dtype"] == "f32" else np.float64
    samples = np.array(case["samples"].split(","), dtype=dtype)
    regions = [] if case["regions"] == "-" else [
        tuple(map(int, region.split(":"))) for region in case["regions"].split(",")]
    expected = float(case["noise_std"])
    # Exercise native non-contiguous views as well as native dtypes.
    backing = np.empty(samples.size * 2, dtype=dtype)
    backing[::2] = samples
    result = pooled_noise(backing[::2], regions, diagnostics=True)
    assert result.estimator == POOLED_NOISE
    if np.isnan(expected):
        assert np.isnan(result.noise_std)
    else:
        assert result.noise_std == pytest.approx(expected, rel=3e-15, abs=0)
        assert result.count == sum(r.count for r in result.regions)
        assert result.degrees_of_freedom == result.count - len(regions)
        assert pooled_noise(samples, regions) == result.noise_std


def test_reduction_and_fits_legacy_selections():
    offset = np.full(1024, 3, dtype=np.float32)
    assert reduction_noise(offset) == 0
    assert reduction_noise(offset, estimator=LEGACY_REDUCTION_EDGE_RMS) == 3
    assert np.isnan(reduction_noise(offset[:1023]))
    assert reduction_noise(offset[:1023], estimator=LEGACY_REDUCTION_EDGE_RMS) == -1
    assert fits_noise(offset) == 0
    assert fits_noise(offset, estimator=LEGACY_SALSA_FITS_RMS) == np.sqrt(np.float32(4950) / 549)
    assert np.isnan(fits_noise(offset[:599]))


def test_short_fits_admits_valid_spectra_with_unavailable_pooled_noise(tmp_path):
    from astropy.io import fits
    from ncu_salsa_rt4 import SpectralDataset
    from tests.test_input_validation import make_fits

    columns = [fits.Column(name=f"Pol {number}", format="E", array=np.arange(128, dtype=np.float32))
               for number in (1, 2)]
    source = make_fits(tmp_path / "short.fits", columns=columns)
    canonical = SpectralDataset.from_fits([source])[0]
    historical = SpectralDataset.from_fits([source], noise_estimator=LEGACY_SALSA_FITS_RMS)[0]
    assert np.isnan(canonical.rms.i)
    assert np.isfinite(historical.rms.i)
    np.testing.assert_array_equal(canonical.stokes_i, historical.stokes_i)


def test_clipped_shared_reference():
    from ncu_salsa_rt4.noise import CLIPPED_NOISE, clipped_noise
    with FIXTURE.with_name("clipped.tsv").open() as stream:
        for case in csv.DictReader(stream, delimiter="\t"):
            x, y = [np.fromstring(case[k], sep=",") for k in ("left", "right")]
            data = np.r_[x, y]
            saved = data.copy()
            est = clipped_noise(data, [(0, len(x)), (len(x), len(data))], diagnostics=True)
            assert est.estimator == CLIPPED_NOISE
            assert [r.retained for r in est.regions] == list(map(int, case["kept"].split(",")))
            assert [r.iterations for r in est.regions] == list(map(int, case["passes"].split(",")))
            assert all(r.retained + r.rejected == r.initial for r in est.regions)
            np.testing.assert_allclose(est.noise_std, float(case["rms"]), rtol=3e-15, atol=0)
            np.testing.assert_equal(saved, data)
    assert np.isnan(clipped_noise(np.ones(5), [(0, 3), (2, 5)]))


@pytest.mark.parametrize("n", [49, 599, 600, 1024, 2048, 4096])
def test_native_mask_and_closed_intervals(tmp_path, n):
    from .test_native_dataset import fixture
    from ncu_salsa_rt4 import FitsSpectrum, SpectralDataset
    path = fixture(tmp_path / "row.fits", n=n)
    direct = FitsSpectrum(str(path))
    dataset = SpectralDataset.from_fits([path, fixture(tmp_path / "other.fits", n=601)])
    record = next(row for row in dataset if row.identity.filename == path.name)
    assert record.scientific_profile.edge_zero_channels == 24
    assert record.scientific_profile.integration_bounds.value == "inclusive_one_based_or_native_centers"
    assert bool(direct.noise_diagnostics[0].regions) == (n >= 600)
    np.testing.assert_equal(record.rms.i, direct.rmsIhc)
    for x, y in zip((direct.i_tab, direct.v_tab, direct.lhc_tab, direct.rhc_tab),
                    (record.stokes_i, record.stokes_v, record.lhc, record.rhc)):
        np.testing.assert_array_equal(x, y)
        assert not x[:24].any() and not x[-24:].any() and x[24:-24].all()
    if n == 2048:
        for step in (1, -1):
            direct.velocity_table = np.arange(n, dtype=float)[::step]
            direct.i_tab[:] = 0
            direct.i_tab[1204:1252] = 1
            assert direct.get_integrated_flux_density(1205, 1252)[1] == 47
            assert np.isnan(direct.get_integrated_flux_density(25, 25)[1:]).all()
            assert direct.get_integrated_flux_density(25, 26)[1] == 0


def test_clipped_block_preserves_native_masks_and_diagnostics():
    from ncu_salsa_rt4.noise import _clip_masks, _clipped_batch, clipped_noise

    rng = np.random.default_rng(65)
    data = rng.standard_normal((256, 550))
    data[:2] = 0.
    data[2, :275] = np.nan
    data[3] *= 1e250
    data[4] *= 1e-250
    data[5, 5:8] = [np.inf, -np.inf, np.nan]
    data[6:10, 0] = 1e200
    data[10:, ::47] *= 20
    saved = data.copy()
    regions = ((0, 275), (275, 550))
    mask, _, passes = _clip_masks(data.reshape(-1, 275))
    for j, row in enumerate(data.reshape(-1, 275)):
        valid = np.isfinite(row)
        for k in range(5):
            if not valid.any():
                break
            center = np.median(row[valid])
            scale = np.median(abs(row[valid] - center)) * 1.482602218505602
            retained = valid & (abs(row-center) <= 3 * scale)
            if np.array_equal(valid, retained):
                assert passes[j] == k+1
                break
            valid = retained
        np.testing.assert_array_equal(mask[j], valid)
    for row, actual in zip(data, _clipped_batch(data, regions), strict=True):
        expected = clipped_noise(row, regions, diagnostics=True)
        assert actual.regions == expected.regions
        np.testing.assert_allclose(actual.noise_std, expected.noise_std, rtol=3e-15, atol=0)
    np.testing.assert_array_equal(data, saved)
