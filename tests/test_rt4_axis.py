"""Decimal vectors shared with the independent RT4SV++ implementation."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from ncu_salsa_rt4 import (
    FitsIngestionPool,
    FitsSpectrum,
    FitsSpectrumBatch,
    NativeVelocityAxis,
    SpectralAxis,
    SpectralDataset,
)
from ncu_salsa_rt4.spectral_analysis import VelocityInterval, select_channels
from .test_native_dataset import fixture


@pytest.mark.parametrize("line", (Path(__file__).parent / "data/rt4_014.txt").read_text().splitlines())
def test_complete_axes(line, tmp_path):
    size, rest, bw, vs, dop, ref, v, step = map(float, line.split())
    n = int(size)
    model = SpectralAxis.full_band(n, rest, bw, vs + dop)
    expected = v + (np.arange(n) - ref) * step
    assert model.reference_index == ref
    np.testing.assert_allclose(model.centres(), expected, rtol=0, atol=2e-10)
    np.testing.assert_array_equal(model.reversed().centres()[::-1], model.centres())
    path = fixture(tmp_path / "vector.fits", n)
    with fits.open(path, mode="update") as hdus:
        hdus[1].header.update(FREQ=rest, FRQ_RANG=bw, VSYS=vs, DOPP_VTO=dop)
    s = FitsSpectrum(str(path))
    x = s.velocity_table
    np.testing.assert_array_equal(x, model.centres())
    np.testing.assert_array_equal(s.make_slice(slice(1, -2)).velocity_table, x[1:-2])
    axis = NativeVelocityAxis.from_values(x)
    for lo, hi, indices in [
        (x[1], x[3], [1, 2, 3]),
        (x[1], (x[2] + x[3]) / 2, [1, 2]),
        (x[0] - 1, x[0], [0]),
        (x[-1] + 1, x[-1] + 2, []),
    ]:
        selected = select_channels(axis, VelocityInterval(lo, hi))
        assert np.arange(n)[selected.slice].tolist() == indices
    if n == 2048:
        for lo, hi, a, b in [(-4.25, -3.9, 997, 1004), (-2.7, -2.25, 1032, 1042), (-8, 3, 912, 1161)]:
            selected = select_channels(axis, VelocityInterval(lo, hi))
            assert (selected.slice.start + 1, selected.slice.stop) == (a, b)


def test_calibrated_rows_and_pool(tmp_path):
    p, q = (fixture(tmp_path / name, 1024) for name in ("a.fits", "b.fits"))
    with fits.open(p, mode="update") as hdus:
        h = hdus[1].header
        f = h["FREQ"] / 1e6
        # A supplied subband displaced from the full-band tuning.
        low, high = 299792.458 * (1 - np.array([f + 3, f + 1]) / f)
        h.update(
            FRQ_BEG=f + 1,
            FRQ_END=f + 3,
            FRQ_MID=f + 2,
            FRQ_RANG=2.0,
            VEL_BEG=high,
            VEL_END=low,
            FREQ1=h["FREQ"],
            FRQ_MIN1=f + 1,
            FRQ_MAX1=f + 3,
            VEL_MIN1=low,
            VEL_MAX1=high,
        )
        h["HIERARCH GRIDMATCH"] = True
    paths = [p, q, p]
    batch = FitsSpectrumBatch()
    for path in paths:
        batch.add(str(path))
    spectra = batch.finish()
    np.testing.assert_allclose(spectra[0].velocity_table, np.linspace(low, high, 1024), rtol=0, atol=2e-10)
    assert spectra[0].input_axis.reference_index == 511.5
    with FitsIngestionPool(2, chunk_size=1, scratch_dir=tmp_path) as pool:
        parallel = SpectralDataset.from_fits(paths, process_pool=pool)
    for dataset in (parallel, SpectralDataset.from_fits(paths), SpectralDataset.from_fits(paths, max_workers=2)):
        assert dataset.unique_axis_count == 2
        for record, s in zip(dataset, spectra, strict=True):
            assert record.metadata.input_axis == s.input_axis
            assert record.metadata.coordinate_policy == s.input_axis.convention
            np.testing.assert_array_equal(record.velocity, s.velocity_table)
    with fits.open(p, mode="update") as hdus:
        hdus[1].header["VEL_END"] += 1
    assert FitsSpectrum(str(p)).axis_warning
