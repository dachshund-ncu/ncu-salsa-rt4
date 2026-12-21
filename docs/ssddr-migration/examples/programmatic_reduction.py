"""Application-free examples using explicit decisions and existing destinations."""

from dataclasses import replace

from ncu_salsa_rt4 import SpectralDataset, TransitionLabelPolicy
from ncu_salsa_rt4.calibration import manual_calibration, no_calibration
from ncu_salsa_rt4.programmatic import (
    FinalDecision, PolarizationPlan, ScanDecision, TableCalibration,
    calibrate_final, finish_stack, prepare_observation, reduce_observation, reduce_scan, stack_scans,
)
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
from ncu_salsa_rt4.reduced_product import ReducedProduct


def make_polarization(raw, slot, accepted, baseline, final, calibration):
    """The caller supplies continuum regions and accepted zero-based pair indices."""
    count = len(raw.mergedScans)
    accepted = tuple(accepted)
    selected = set(accepted)
    decisions = tuple(ScanDecision(i, baseline if i in selected else None) for i in range(count))
    return PolarizationPlan(slot, decisions, accepted, final, calibration)


def reduce_and_read(raw, plan, destination, *, producer_release, label_policy=TransitionLabelPolicy.REGISTRY):
    """raw is a loaded ScanSet constructed with the caller's requested RAW mode."""
    result = reduce_observation(raw, plan)
    write_reduced_fits(result.product, destination, producer_release=producer_release, label_policy=label_policy)
    return SpectralDataset.from_fits([destination])


def interactive_edit(raw, plan, changed_pair, scan_baseline, final_baseline, bands):
    """Change one accepted LHC scan, edit its final fit, and reuse both originals for calibration."""
    prepared = prepare_observation(raw)
    first = reduce_observation(prepared, plan, retain_intermediates=True)
    left, right = first.traces
    scans = {scan.pair.index: scan for scan in left.scans}
    original = scans[changed_pair].decision
    scans[changed_pair] = reduce_scan(prepared, plan.lhc.bbc_slot, replace(original, baseline=scan_baseline))
    stacked = stack_scans(prepared, plan.lhc.bbc_slot,
                          (scans[i].contribution for i in plan.lhc.accepted))
    final = finish_stack(stacked, FinalDecision(final_baseline, plan.lhc.final.rfi_ranges))

    left_table = calibrate_final(final, "LHC", TableCalibration(tuple(bands), use_nearest=True))
    right_manual = calibrate_final(right.final, "RHC", manual_calibration(1.35, source="Supplied factor"))
    calibrated = ReducedProduct(prepared.metadata, left_table, right_manual,
                                allow_grid_mismatch=plan.allow_grid_mismatch)

    # Removing calibration reuses the saved final unscaled rows.
    uncalibrated = ReducedProduct(prepared.metadata, calibrate_final(final, "LHC", no_calibration()),
                                  calibrate_final(right.final, "RHC", no_calibration()),
                                  allow_grid_mismatch=plan.allow_grid_mismatch)
    return calibrated, uncalibrated
