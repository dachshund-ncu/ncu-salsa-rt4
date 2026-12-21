"""Public S.6D API composition, equivalence and failure/lifetime checks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import runpy
import weakref
from unittest.mock import patch

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import SpectralDataset, programmatic as api, reduction
from ncu_salsa_rt4.calibration import (
    CalibrationUnavailableError, InvalidCalibrationError, manual_calibration, no_calibration,
    parse_calibration_snapshot,
)
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
from ncu_salsa_rt4.reduced_product import ReducedProduct
from tests.reference.ssddr.capture import HERE, read_json, synthetic_observation
from tests.reference.ssddr.test_calibration_products import compare_records, exact, supplied_snapshot
from tests.reference.ssddr.verify_observation_reduction import frozen_plan


@pytest.fixture
def case():
    raw = synthetic_observation()
    raw.isOnOff = False
    prepared = api.prepare_observation(raw)
    plan = frozen_plan("synthetic-short", read_json(HERE / "decisions/synthetic-short.json"), ())
    return raw, prepared, plan


def assemble(prepared, plan, finals):
    left, right = (api.calibrate_final(final, pol, settings.calibration)
                   for final, pol, settings in zip(finals, ("LHC", "RHC"), (plan.lhc, plan.rhc), strict=True))
    return ReducedProduct(prepared.metadata, left, right, allow_grid_mismatch=plan.allow_grid_mismatch)


def assert_products(actual, expected):
    for pol in ("lhc", "rhc"):
        a, b = getattr(actual, pol), getattr(expected, pol)
        exact(a.spectrum.samples, b.spectrum.samples)
        exact(a.spectrum.unscaled.samples, b.spectrum.unscaled.samples)
        exact(a.rms, b.rms)
        exact(a.snr, b.snr)
        assert a.spectrum.calibration == b.spectrum.calibration
        assert a.spectrum.amplitude_unit == b.spectrum.amplitude_unit
        exact(a.grid.frequency_mhz, b.grid.frequency_mhz)
        exact(a.grid.velocity_kms, b.grid.velocity_kms)
    exact(actual.stokes.i, expected.stokes.i)
    exact(actual.stokes.v, expected.stokes.v)
    assert actual.grid_differences == expected.grid_differences
    assert actual.observation.source == expected.observation.source
    assert actual.observation.first_utc == expected.observation.first_utc


def test_prepared_view_and_complete_sequential_equivalence(case, tmp_path):
    raw, prepared, plan = case
    raw.scans[0].INT = 31.
    with patch.object(api, "prepare_observation", wraps=api.prepare_observation) as prepare:
        direct = api.reduce_observation(raw, plan).product
        prepare.assert_called_once_with(raw)
    new_view = api.prepare_observation(raw, integration_seconds=45.)
    assert new_view.scans[0].int_header == 31.
    assert new_view.metadata.integration_seconds == 45.
    assert new_view.identity != prepared.identity
    pair = prepared.pair(0)
    original = raw.mergedScans[0].pols[0]
    assert np.shares_memory(pair.row(1), original)
    with pytest.raises(ValueError):
        pair.row(1).flags.writeable = True
    assert [member.index for member in pair.members] == [0, 1]

    finals = []
    with patch.object(api, "prepare_observation", side_effect=AssertionError("RAW prepared again")):
        traced = api.reduce_observation(prepared, plan, retain_intermediates=True)
        for settings in (plan.lhc, plan.rhc):
            fitted = [api.reduce_scan(prepared, settings.bbc_slot, settings.scans[i]).contribution
                      for i in settings.accepted]
            stack = api.stack_scans(prepared, settings.bbc_slot, fitted)
            assert stack.accepted == settings.accepted
            finals.append(api.finish_stack(stack, settings.final))
    assert_products(assemble(prepared, plan, finals), traced.product)
    assert_products(traced.product, direct)
    target = tmp_path / "synthetic.fits"
    write_reduced_fits(traced.product, target, producer_release="1.30", label_policy="legacy")
    assert target.read_bytes() == (HERE / "products/synthetic-short.fits").read_bytes()
    compare_records(SpectralDataset.from_fits([target])[0], SpectralDataset.from_fits(
        [HERE / "products/synthetic-short.fits"],
    )[0])


def test_refit_one_scan_and_change_membership(case):
    _, prepared, plan = case
    initial = api.reduce_observation(prepared, plan, retain_intermediates=True)
    left, right = initial.traces
    ordinal = plan.lhc.accepted[0]
    assert ordinal != 0
    existing = {scan.pair.index: scan.contribution for scan in left.scans}
    decision = plan.lhc.scans[ordinal]
    changed = replace(decision, baseline=replace(decision.baseline, order=0))
    with (patch.object(api, "prepare_observation", side_effect=AssertionError("unexpected RAW work")),
          patch.object(reduction, "fit_scan_residual", wraps=reduction.fit_scan_residual) as fit):
        existing[ordinal] = api.reduce_scan(prepared, plan.lhc.bbc_slot, changed).contribution
        fit.assert_called_once()
        stack = api.stack_scans(prepared, plan.lhc.bbc_slot, (existing[i] for i in plan.lhc.accepted))
        updated = assemble(prepared, plan, (api.finish_stack(stack, plan.lhc.final), right.final))
        assert fit.call_count == 1
        members = tuple(reversed(plan.lhc.accepted[1:]))
        restack = api.stack_scans(prepared, plan.lhc.bbc_slot, (existing[i] for i in members))
        assert restack.accepted == members
        restacked = assemble(prepared, plan, (api.finish_stack(restack, plan.lhc.final), right.final))
        assert fit.call_count == 1
    scans = tuple(changed if scan.pair_index == ordinal else scan for scan in plan.lhc.scans)
    new_left = replace(plan.lhc, scans=scans)
    assert_products(updated, api.reduce_observation(prepared, replace(plan, lhc=new_left)).product)
    assert_products(restacked, api.reduce_observation(prepared, replace(plan, lhc=replace(new_left, accepted=members))).product)


def test_refit_existing_stack_recalibrate_and_serialize(case, tmp_path):
    _, prepared, plan = case
    result = api.reduce_observation(prepared, plan, retain_intermediates=True)
    left, right = result.traces
    new_final = replace(plan.lhc.final, baseline=reduction.FinalBaseline(1, ((5, 58),), .015))
    change_baseline = replace(plan, lhc=replace(plan.lhc, final=new_final))
    manual = replace(change_baseline, lhc=replace(change_baseline.lhc, calibration=manual_calibration(2)),
                     rhc=replace(change_baseline.rhc, calibration=manual_calibration(3)))
    with (patch.object(api, "reduce_scan", side_effect=AssertionError("unexpected scan fit")),
          patch.object(api, "stack_scans", side_effect=AssertionError("unexpected stack"))):
        final = api.finish_stack(left.stack, new_final)
        revised = assemble(prepared, change_baseline, (final, right.final))
    assert_products(revised, api.reduce_observation(prepared, change_baseline).product)

    finals = final, right.final
    change_factor = replace(manual, lhc=replace(manual.lhc, calibration=manual_calibration(4)))
    with patch.object(reduction, "finalize_spectrum", side_effect=AssertionError("unexpected final fit")):
        calibrated = assemble(prepared, manual, finals)
        recalibrated = assemble(prepared, change_factor, finals)
        reset = assemble(prepared, change_baseline, finals)
        paths = tuple(tmp_path / name for name in ("first.fits", "second.fits"))
        for path in paths:
            write_reduced_fits(calibrated, path, producer_release="1.30")
        assert paths[0].read_bytes() == paths[1].read_bytes()
        assert calibrated.lhc.spectrum.unscaled is final.unscaled
        assert recalibrated.lhc.spectrum.unscaled is calibrated.lhc.spectrum.unscaled
    assert_products(calibrated, api.reduce_observation(prepared, manual).product)
    assert_products(recalibrated, api.reduce_observation(prepared, change_factor).product)
    assert_products(reset, api.reduce_observation(prepared, change_baseline).product)
    exact(reset.lhc.spectrum.samples, final.unscaled.samples)


def test_empty_single_incompatible_and_duplicate_selections(case):
    raw, prepared, plan = case
    left = plan.lhc
    with pytest.raises(ValueError, match="nonempty stack"):
        api.reduce_observation(prepared, replace(plan, lhc=replace(left, accepted=())))
    contribution = api.reduce_scan(prepared, left.bbc_slot, left.scans[left.accepted[0]]).contribution
    with pytest.raises(ValueError, match="nonempty stack"):
        api.finish_stack(api.stack_scans(prepared, left.bbc_slot, []), left.final)
    with pytest.raises(ValueError, match="duplicate"):
        api.stack_scans(prepared, left.bbc_slot, [contribution, contribution])
    with pytest.raises(ValueError, match="different observation or BBC"):
        api.stack_scans(api.prepare_observation(raw), left.bbc_slot, [contribution])
    with pytest.raises(ValueError, match="different observation or BBC"):
        api.stack_scans(prepared, plan.rhc.bbc_slot, [contribution])
    with pytest.raises(ValueError, match="outside"):
        api.reduce_scan(prepared, 1, api.ScanDecision(-1, None))
    with pytest.raises(ValueError, match="duplicate"):
        api.reduce_observation(prepared, replace(plan, lhc=replace(left, accepted=(left.accepted[0],) * 2)))
    with pytest.raises(ValueError, match="exactly one"):
        api.reduce_observation(prepared, replace(plan, lhc=replace(left, scans=left.scans[:-1] + left.scans[:1])))
    with pytest.raises(ValueError, match="baseline settings"):
        api.reduce_observation(prepared, replace(plan, lhc=replace(left, accepted=(0,))))
    with pytest.raises(ValueError, match="grids differ"):
        api.reduce_observation(prepared, replace(plan, allow_grid_mismatch=False))
    single = api.stack_scans(prepared, left.bbc_slot, [contribution])
    exact(single.mean, contribution.samples)
    assert not np.shares_memory(single.mean, contribution.samples)
    single.mean.shape = (1, single.mean.size)
    assert single.mean.ndim == 1
    one = replace(plan, lhc=replace(left, accepted=(contribution.pair_index,)))
    original = api.reduce_observation(prepared, one, retain_intermediates=True)
    exact(original.traces[0].stack.mean, single.mean)


def test_bad_baseline_calibration_and_recovery(case, tmp_path, monkeypatch):
    raw, prepared, plan = case
    initial = api.reduce_observation(prepared, plan, retain_intermediates=True)
    saved = raw.mergedScans[1].pols.copy()
    left = initial.traces[0]
    decision = plan.lhc.scans[1]
    with pytest.raises(ValueError, match="nonnegative"):
        api.ScanBaseline(-1, ((1, 128),), 0.01)
    with pytest.raises(reduction.BaselineSupportError):
        api.reduce_scan(prepared, plan.lhc.bbc_slot, replace(decision, baseline=api.ScanBaseline(1, ((1, 1),), .015)))
    with pytest.raises(ValueError, match="outside"):
        api.reduce_scan(prepared, plan.lhc.bbc_slot, replace(decision, rfi_ranges=((130, 130),)))
    with pytest.raises(reduction.BaselineSupportError):
        api.finish_stack(left.stack, api.FinalDecision(reduction.FinalBaseline(3, ((30, 31),), .015)))
    with pytest.raises(CalibrationUnavailableError):
        api.calibrate_final(left.final, "LHC", api.TableCalibration((), use_nearest=True))
    with pytest.raises(InvalidCalibrationError):
        manual_calibration(np.inf)
    with pytest.raises(TypeError, match="explicit Calibration"):
        api.calibrate_final(left.final, "LHC", None)
    destination = tmp_path / "recovery.fits"

    def broken_write(_, stream):
        stream.write(b"partial")
        raise OSError("injected write failure")

    with monkeypatch.context() as patched:
        patched.setattr(fits.HDUList, "writeto", broken_write)
        with pytest.raises(OSError, match="injected write failure"):
            write_reduced_fits(initial.product, destination, producer_release=None)
    assert not destination.exists()
    assert_products(initial.product, api.reduce_observation(prepared, plan).product)
    exact(raw.mergedScans[1].pols, saved)
    write_reduced_fits(initial.product, destination, producer_release=None)
    assert destination.exists()

    raw_22ghz = synthetic_observation()
    raw_22ghz.scans[0].rest[:] = 22235.080
    raw_22ghz.isOnOff = True
    uncalibrated = api.reduce_observation(raw_22ghz, plan).product
    assert uncalibrated.lhc.grid.rest_mhz == 22235.080
    assert uncalibrated.lhc.spectrum.calibration.factor is None
    assert uncalibrated.lhc.spectrum.amplitude_unit == "K"


@pytest.mark.parametrize("stage", ["prepare", "scan", "stack", "final", "calibrate", "product"])
def test_cancellation_between_operations(case, stage):
    raw, prepared, plan = case
    expected = api.reduce_observation(prepared, plan).product
    events = []

    class Cancelled(RuntimeError):
        pass

    def progress(event):
        events.append(event.stage)
        if event.stage == stage:
            raise Cancelled(stage)

    with pytest.raises(Cancelled, match=stage):
        api.reduce_observation(raw, plan, progress=progress)
    assert events[-1] == stage
    assert events.count(stage) == 1

    def checkpoint():
        raise Cancelled("checkpoint")

    with pytest.raises(Cancelled, match="checkpoint"):
        api.reduce_observation(prepared, plan, checkpoint=checkpoint)
    assert_products(expected, api.reduce_observation(prepared, plan).product)


def test_simultaneous_reduction_and_result_lifetime(case):
    raw, prepared, plan = case
    compact = api.reduce_observation(prepared, plan)
    assert compact.traces is None
    another_raw = synthetic_observation()
    another_raw.isOnOff = False
    prepared_again = api.prepare_observation(another_raw)
    pair_buffer = weakref.ref(another_raw.mergedScans[0].pols)
    saved = tuple(pair.pols.copy() for pair in raw.mergedScans)
    with ThreadPoolExecutor(2) as pool:
        running = [pool.submit(api.reduce_observation, view, plan, retain_intermediates=True)
                   for view in (prepared, prepared_again)]
        first, second = [job.result() for job in running]
    assert first.product.observation.observation_id != second.product.observation.observation_id
    assert_products(first.product, second.product)
    for pair, before in zip(raw.mergedScans, saved, strict=True):
        exact(pair.pols, before)

    trace = first.traces[0]
    temporary = weakref.ref(trace.scans[1].fit.fit.baseline)
    retained = first.product
    del running, first, trace, prepared_again, another_raw, second
    assert temporary() is None
    assert pair_buffer() is None
    assert_products(retained, compact.product)


def test_documented_example(case, tmp_path):
    raw, prepared, plan = case
    example = Path(__file__).resolve().parents[3] / "docs/ssddr-migration/examples/programmatic_reduction.py"
    workflow = runpy.run_path(str(example))
    path = tmp_path / "example.fits"
    result = workflow["reduce_and_read"](raw, plan, path, producer_release="1.30", label_policy="legacy")
    assert path.read_bytes() == (HERE / "products/synthetic-short.fits").read_bytes()
    assert len(result) == 1
    ordinal = plan.lhc.accepted[0]
    edited = replace(plan.lhc.scans[ordinal], baseline=api.ScanBaseline(1, ((1, 128),), 0.015))
    final = reduction.FinalBaseline(1, ((5, 58),), 0.015)
    bands = parse_calibration_snapshot(supplied_snapshot())
    calibrated, original = workflow["interactive_edit"](raw, plan, ordinal, edited.baseline, final, bands)
    assert calibrated.lhc.spectrum.calibration.method == "INTERP"
    assert original.lhc.spectrum.unscaled is calibrated.lhc.spectrum.unscaled
    rebuilt = workflow["make_polarization"](raw, 1, iter((ordinal,)), edited.baseline, final, no_calibration())
    assert rebuilt.accepted == (ordinal,) and len(rebuilt.scans) == len(prepared.pairs)
    scans = tuple(edited if decision.pair_index == ordinal else decision for decision in plan.lhc.scans)
    no_cal = replace(plan, lhc=replace(plan.lhc, scans=scans, final=replace(plan.lhc.final, baseline=final)))
    assert_products(original, api.reduce_observation(prepared, no_cal).product)
    expected_cal = replace(no_cal, lhc=replace(no_cal.lhc, calibration=api.TableCalibration(bands, use_nearest=True)),
                           rhc=replace(no_cal.rhc, calibration=manual_calibration(1.35, source="Supplied factor")))
    assert_products(calibrated, api.reduce_observation(prepared, expected_cal).product)
