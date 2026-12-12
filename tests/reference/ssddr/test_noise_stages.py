"""Verify stage policy using frozen historical scan diagnostics and independent final noise."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from ncu_salsa_rt4 import programmatic as api, reduction
from ncu_salsa_rt4.calibration import UnscaledSpectrum
from ncu_salsa_rt4.observation import _ArrayStorage
from tests.reference.ssddr.capture import read_json, synthetic_observation
from tests.reference.ssddr.test_calibration_products import exact, independent_final_noise
from tests.reference.ssddr.verify_observation_reduction import frozen_plan


HERE = Path(__file__).parent
REFERENCE = json.loads((HERE / "scan-snr-pre-e4.json").read_text())


@pytest.mark.parametrize("name, reference", REFERENCE["cases"].items())
def test_historical_scan_and_running_stack_diagnostics(name, reference):
    source = HERE / "products" / f"{name}.npz"
    assert sha256(source.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(source) as arrays:
        for pol in ("LHC", "RHC"):
            contract = reference[pol]
            np.testing.assert_array_equal(arrays[f"{pol}.stack.accepted"], contract["accepted"])
            for index, row, snr in zip(contract["accepted"], arrays[f"{pol}.stack.residuals"],
                                       contract["contribution_snr_hex"], strict=True):
                exact(reduction.scan_residual_rms(row), arrays[f"{pol}.scan.{index}.residual_rms"])
                assert float(reduction.scan_peak_snr(row)).hex() == snr
                unfolded = f"{pol}.scan.{index}.unfolded_residual"
                if unfolded in arrays:
                    exact(reduction.scan_residual_rms(arrays[unfolded]),
                          arrays[f"{pol}.scan.{index}.preview_fit_rms"])
            stack = arrays[f"{pol}.stack.mean"]
            exact(reduction.scan_edge_rms(stack), arrays[f"{pol}.stack.edge_rms"])
            assert float(reduction.stack_peak_snr(stack)).hex() == contract["stack_snr_hex"]


def test_same_row_uses_explicit_scan_and_final_policies():
    # The window means differ, but each window has the same two residuals.
    samples = np.zeros(1024, dtype=np.float32)
    samples[20:400] = np.tile([7., 9.], 190)
    samples[-400:-20] = np.tile([-21., -19.], 190)
    samples[512] = 100.
    estimate = reduction.final_spectrum_noise(samples, diagnostics=True)
    assert estimate.estimator == "pooled_within_region_std_v1"
    assert estimate.count == 760 and estimate.degrees_of_freedom == 758
    assert estimate.noise_std == pytest.approx(np.sqrt(760 / 758), rel=3e-15)
    assert reduction.final_spectrum_noise(samples) == estimate.noise_std
    assert reduction.final_spectrum_snr(samples) == pytest.approx(100 / np.sqrt(760 / 758))
    # Use the exact historical square-sum arithmetic on the two explicit windows.
    expected_rms = np.sqrt((1. / 760.) * (np.sum(samples[20:400] ** 2) +
                                         np.sum(samples[-400:-20] ** 2)))
    exact(reduction.scan_edge_rms(samples), expected_rms)
    exact(reduction.scan_peak_snr(samples), samples.max() / expected_rms)

    assert reduction.scan_edge_rms(samples[:1023]) == -1
    assert np.isnan(reduction.scan_peak_snr(samples[:1023]))
    assert reduction.stack_peak_snr(samples[:0]) == 0
    assert np.isnan(reduction.final_spectrum_noise(samples[:1023]))
    assert np.isnan(reduction.scan_peak_snr(np.zeros_like(samples)))
    samples[512] = np.nan
    exact(reduction.scan_edge_rms(samples), expected_rms)
    assert np.isnan(reduction.scan_peak_snr(samples))
    assert reduction.final_spectrum_noise(samples) == estimate.noise_std
    samples[200] = np.nan
    assert np.isnan(reduction.scan_edge_rms(samples))
    assert np.isnan(reduction.scan_residual_rms(samples))
    assert np.isnan(reduction.scan_peak_snr(samples))
    assert np.isnan(reduction.final_spectrum_noise(samples))


def test_programmatic_scan_and_final_defaults():
    raw = synthetic_observation()
    raw.isOnOff = False
    plan = frozen_plan("synthetic-short", read_json(HERE / "decisions/synthetic-short.json"), ())
    reduced = api.reduce_observation(raw, plan, retain_intermediates=True)
    trace = reduced.traces[0]
    scan = next(row for row in trace.scans if row.contribution is not None)
    with np.load(HERE / "products/fs-automatic.npz") as reference:
        samples = reference["LHC.final.unscaled"]
        contribution_samples = reference["LHC.stack.residuals"][0]
    # The actual programmatic types select by stage, even when both hold full-width rows.
    contribution = replace(scan.contribution, _samples=_ArrayStorage.capture(contribution_samples))
    assert float(replace(scan, contribution=contribution).contribution_snr).hex() == (
        REFERENCE["cases"]["fs-automatic"]["LHC"]["contribution_snr_hex"][0]
    )
    final = replace(trace.final, unscaled=UnscaledSpectrum(samples, amplitude_unit="K"))
    expected = independent_final_noise(samples)
    assert final.noise_std == final.rms
    assert final.rms == pytest.approx(expected, rel=3e-15)
    assert final.snr == pytest.approx(samples.max() / expected, rel=3e-15)
    assert final.legacy_rms == reduction.edge_rms(samples)
    assert final.legacy_snr == reduction.peak_snr(samples)
