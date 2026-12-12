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
