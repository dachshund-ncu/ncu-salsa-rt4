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
            RT4AXIS="rt4-row-centres-v1",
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
    with pytest.raises(ValueError, match="Conflicting LHC"):
        FitsSpectrum(str(p))


@pytest.mark.parametrize("match", [True, False])
def test_derived_cards_do_not_calibrate_a_full_band(tmp_path, match):
    path = fixture(tmp_path / "old.fits", 1024)
    reference = FitsSpectrum(str(path)).velocity_table.copy()
    with fits.open(path, mode="update") as hdus:
        h = hdus[1].header
        rest = h["FREQ"] / 1e6
        span = h["FRQ_RANG"]
        mid = rest * (1 - reference[512] / 299792.458)
        first, last = mid - span / 2, mid + span / 2
        high, low = 299792.458 * (1 - np.array([first, last]) / rest)
        h.update(FRQ_BEG=first, FRQ_END=last, FRQ_MID=mid, VEL_BEG=high, VEL_END=low,
                 FREQ1=h["FREQ"], FRQ_MIN1=first, FRQ_MAX1=last, VEL_MIN1=low, VEL_MAX1=high)
        h["HIERARCH GRIDMATCH"] = match
    for declaration in (False, True):
        if declaration:
            with fits.open(path, mode="update") as hdus:
                hdus[1].header.update(RT4AXIS="rt4-full-band-v2", RT4REF=512)
        current = FitsSpectrum(str(path))
        assert current.input_axis.convention == "rt4-full-band-v2"
        np.testing.assert_array_equal(current.velocity_table, reference)
    with fits.open(path, mode="update") as hdus:
        hdus[1].header["RT4REF"] = 513
    with pytest.raises(ValueError, match="RT4REF"):
        FitsSpectrum(str(path))


def test_supplied_axis_is_not_recentred(tmp_path):
    from ncu_salsa_rt4.reduced_product import SuppliedPolarization, SuppliedSpectralProduct
    from ncu_salsa_rt4.reduced_fits import write_reduced_fits
    from .test_transitions import product_at

    product, profile = product_at(6668.518, 6668.518, True)
    row = product.lhc
    velocity = row.velocity_kms.copy()
    velocity[30] += 0.1
    frequency = row.rest_mhz * (1 - velocity[::-1] / 299792.458)
    changed = SuppliedPolarization(row.samples, frequency, velocity, rest_mhz=row.rest_mhz,
                                    bbc_slot=1, systemic_kms=0., amplitude_unit="K")
    product = SuppliedSpectralProduct(product.observation, changed, product.rhc)
    assert product.fits_profile == "rt4-explicit-v1"
    path = tmp_path / "independent.fits"
    write_reduced_fits(product, path, producer_release=None, profile=profile)
    with fits.open(path, mode="update") as hdus:
        h = hdus[1].header
        assert h["RT4AXIS"] == "rt4-explicit-v1" and not h["GRIDMATCH"]
        np.testing.assert_array_equal(hdus[1].data["RT4VEL2"][::-1], product.rhc.velocity_kms)
        np.testing.assert_array_equal(hdus[1].data["RT4FRQ1"], frequency)
    loaded = FitsSpectrum(str(path))
    np.testing.assert_array_equal(loaded.velocity_table, velocity)
    np.testing.assert_array_equal(loaded.make_slice(slice(27, 35)).velocity_table, velocity[27:35])
    with fits.open(path, mode="update") as hdus:
        hdus[1].header["TUNIT3"] = "m/s"
    with pytest.raises(ValueError, match="RT4VEL1"):
        FitsSpectrum(str(path))
