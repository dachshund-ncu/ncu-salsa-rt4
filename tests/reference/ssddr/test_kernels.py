"""Operation-level S.6B regression against independent SSDDR evidence."""

import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from ncu_salsa_rt4 import reduction as kernels
from verify_kernels import CASES, REFERENCE, compare_boundaries


STOKES_EXPECTATIONS = json.loads((REFERENCE / "stokes-v2.json").read_text())


def test_compact_reference_kernels_in_pinned_dispatch():
    # The complete native comparison has its own independent SSDDR replay.
    # Exact comparisons against stored LAPACK outputs use the pin's dispatch.
    if not np._core._multiarray_umath.__cpu_features__.get("X86_V3", False):
        pytest.skip("The frozen SSDDR LAPACK fingerprint gate requires the x86-64 reference CPU features.")
    if np.__version__ != "2.4.2":
        pytest.skip("The frozen SSDDR LAPACK fingerprint gate requires the pinned NumPy 2.4.2.")
    root = REFERENCE.parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_CORETYPE": "Haswell",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL",
    }
    output = subprocess.run([sys.executable, "-B", str(REFERENCE / "verify_kernels.py")],
                            cwd=root, env=env, check=True, capture_output=True, text=True)
    records = json.loads(output.stdout)
    assert set(records) == {*CASES, "boundaries"}
    assert all(record["exact"] > 0 for record in records.values())
    assert all(records[name]["corrected_polarization"]["convention"] == kernels.Stokes.convention for name in CASES)


def test_frozen_kernel_boundary_errors_and_masks():
    arrays, errors = compare_boundaries()
    assert len(arrays) == 5
    assert len(errors) == 7


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("example", STOKES_EXPECTATIONS["examples"], ids=lambda item: item["name"])
def test_corrected_stokes_analytical_results(example, dtype):
    lhc = np.array(example["lhc"], dtype=dtype)
    rhc = np.array(example["rhc"], dtype=dtype)
    lhs, rhs = lhc.tobytes(), rhc.tobytes()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        products = kernels.stokes_from_circular(lhc, rhc)
    assert products.convention == STOKES_EXPECTATIONS["convention"]
    for field in ("i", "v"):
        actual = getattr(products, field)
        expected = np.array(example[field], dtype=dtype)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        zero = expected == 0
        np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(expected[zero]))
        assert not actual.flags.writeable
    assert [str(event.message) for event in caught] == example.get("warnings", [])
    assert all(event.category is RuntimeWarning for event in caught)
    assert lhc.tobytes() == lhs and rhc.tobytes() == rhs


def test_stokes_i_retains_split_halves_and_diagnostics_use_corrected_v():
    dtype = np.float64
    extreme = np.finfo(dtype).max
    value = np.array([extreme], dtype=dtype)
    assert kernels.stokes_from_circular(value, value).i[0] == extreme
    corrected = kernels.stokes_from_circular(np.ones(1024), np.full(1024, 5.)).v
    assert kernels.edge_rms(corrected) == 2.
    assert kernels.fit_rms(corrected) == 2.
    assert kernels.peak_snr(corrected) == 1.


def test_stokes_requires_both_floating_rows():
    with pytest.raises(ValueError, match="nonempty"):
        kernels.stokes_from_circular(np.ones(2), np.empty(0))
    with pytest.raises(ValueError, match="floating-point"):
        kernels.stokes_from_circular(np.array([1], dtype=np.uint8), np.array([0], dtype=np.uint8))


def test_channel_ranges_keep_exact_scan_and_final_bounds():
    scan = kernels.channel_mask(6, [(5, 2), (3, 5), (1, 1)], offset=1)
    final = kernels.channel_mask(6, [(5, 2), (3, 5), (1, 1)], inclusive=False)
    np.testing.assert_array_equal(scan, [True, True, True, True, True, False])
    np.testing.assert_array_equal(final, [False, False, True, True, True, False])
    assert not kernels.channel_mask(6, ()).any()


@pytest.mark.parametrize("axis, expected", (
    ([0., 1., 3., 6., 11.], [(1, 2), (4, 4)]),
    ([11., 6., 3., 1., 0.], [(2, 3), (0, 0)]),
))
def test_velocity_intervals_map_centers_in_array_order(axis, expected):
    assert kernels.velocity_intervals(np.array(axis), [(3., .5), (11., 13.), (20., 21.)]) == expected


@pytest.mark.parametrize("axis", ([1., 1.], [1., np.nan], [1., 3., 2.], []))
def test_invalid_velocity_axes_raise(axis):
    with pytest.raises(ValueError, match="strictly monotonic"):
        kernels.velocity_intervals(np.array(axis), [(1., 2.)])


def test_interpolation_is_index_based_and_preserves_owned_dtype():
    original = np.array([100., 1., np.nan, -50., 7., 100.], dtype=">f4")
    mask = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
    original.setflags(write=False)
    result = kernels.interpolate_channels(original, mask)
    np.testing.assert_array_equal(result, [1., 1., 3., 5., 7., 7.])
    assert result.dtype == original.dtype
    assert not np.shares_memory(result, original)
    with pytest.raises(ValueError, match="finite channel"):
        kernels.interpolate_channels(original, np.ones(len(original), dtype=bool))
    no_edit = kernels.interpolate_channels(original, np.zeros(len(original), dtype=bool))
    assert no_edit.tobytes() == original.tobytes() and not np.shares_memory(no_edit, original)


def test_fit_failure_leaves_readonly_inputs_available_for_repeat():
    axis = np.arange(10.)
    data = axis * 2. + 1.
    data[4] = np.nan
    mask = np.ones(10, dtype=bool)
    for array in (axis, data, mask):
        array.setflags(write=False)
    with pytest.raises(kernels.BaselineSupportError, match="distinct finite"):
        kernels.fit_baseline(axis, data, mask, 8)
    with pytest.raises(ValueError, match="nonnegative"):
        kernels.fit_baseline(axis, data, mask, -1)
    fit = kernels.fit_baseline(axis, data, mask, 1)
    repeated = kernels.fit_baseline(axis, data, mask, 1)
    np.testing.assert_array_equal(fit.mask, [False, True, True, True, False, True, True, True, True, False])
    assert np.isnan(fit.residual[4])
    assert fit.residual.tobytes() == repeated.residual.tobytes()
    assert mask.all() and not fit.coefficients.flags.writeable and not fit.residual.flags.writeable


def test_fold_and_on_off_keep_orientation_and_shape_rules():
    difference = kernels.fold_frequency_switch(np.array([5., 0., -3., 8.], dtype=np.float32))
    assert difference.dtype == np.float32
    np.testing.assert_array_equal(difference, [4., -4.])
    with pytest.raises(ValueError, match="equal division"):
        kernels.fold_frequency_switch(np.ones(5))
    data = np.array([3., 1., 5., -4., 7.])
    on_off = kernels.fit_scan_residual(data, [(1, 5)], 1, on_off=True)
    assert on_off.contribution is on_off.fit.residual
    assert on_off.contribution.size == 5
    with pytest.raises(ValueError, match="equal division"):
        kernels.fit_scan_residual(data, [(1, 5)], 1, on_off=False)


def test_stack_retains_order_and_input_ownership():
    rows = [np.array([x]) for x in (1e16, -1e16, 1.)]
    assert kernels.stack_mean(rows, channel_count=1)[0] == 1. / 3.
    assert kernels.stack_mean(rows[::-1], channel_count=1)[0] == 0.
    single = kernels.stack_mean(rows[:1], channel_count=1)
    assert single[0] == rows[0][0] and not np.shares_memory(single, rows[0])
    assert kernels.stack_mean([], channel_count=1).size == 0
    with pytest.raises(ValueError, match="selected BBC grid"):
        kernels.stack_mean(rows, channel_count=2)
    with pytest.raises(ValueError, match="nonfinite residuals"):
        kernels.stack_mean([np.array([np.inf])], channel_count=1)


def test_finalize_works_with_uncalibrated_and_reversed_native_grid():
    velocity = np.arange(12.0)[::-1]
    row = 1. + velocity * 2.
    row[3] = 100.
    with pytest.raises(ValueError, match="nonempty stack"):
        kernels.finalize_spectrum(velocity, np.empty(0))
    with pytest.raises(ValueError, match="match the spectrum"):
        kernels.finalize_spectrum(velocity[:-1], row)
    result = kernels.finalize_spectrum(velocity, row, rfi_ranges=((3, 3),))
    assert result.spectrum[3] == 17. and result.fit is None
    assert row[3] == 100. and not result.spectrum.flags.writeable
    fitted = kernels.finalize_spectrum(velocity, row, rfi_ranges=((3, 3),),
                                       baseline=kernels.FinalBaseline(1, ((0, 12),)))
    assert fitted.spectrum is fitted.fit.residual
    edited = 1. + 2. * velocity
    coefficients, *_ = np.polyfit(velocity[1:-1], edited[1:-1], 1, full=True)
    expected = edited - np.polyval(coefficients, velocity)
    np.testing.assert_array_equal(fitted.spectrum, expected)


def test_grid_dimensions_and_rms_boundaries():
    grid = kernels.reduction_grid(6668.518, 4., 3., 4096, on_off=False)
    assert grid.frequency_mhz.size == 2048 and grid.velocity_kms.size == 2048
    assert kernels.grid_differences(grid, grid) is None
    with pytest.raises(ValueError, match="equal channel counts"):
        kernels.grid_differences(grid, kernels.reduction_grid(6668.518, 4., 3., 4096, on_off=True))
    with pytest.raises(ValueError, match="usable channel count"):
        kernels.reduction_grid(6668.518, 4., 3., 127, on_off=False)
    assert kernels.edge_rms(np.ones(1023)) == -1
    assert np.isnan(kernels.peak_snr(np.zeros(1024)))
    assert kernels.peak_snr(np.empty(0)) == 0
    with pytest.raises(ZeroDivisionError):
        kernels.fit_rms(np.empty(0))


@pytest.mark.parametrize(("dtype", "exponent", "forward", "reverse"), [
    (np.float32, 12, "0x1.5555560000000p+10", "0x1.55555a0000000p+10"),
    (np.float64, 27, "0x1.5555555555555p+25", "0x1.5555555555557p+25"),
])
def test_fit_rms_preserves_supplied_window_precision_and_order(dtype, exponent, forward, reverse):
    # Pre-E.4.1 f68ea4c fit_rms on the exact same forward and reversed views.
    samples = np.array([-(2**20), 2**exponent, *([1] * 8), 2**20], dtype=dtype)
    for window, expected in ((samples[1:-1], forward), (samples[-2:0:-1], reverse)):
        rms = kernels.fit_rms(window)
        assert rms.dtype == samples.dtype
        assert float(rms).hex() == expected
