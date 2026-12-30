"""Compose explicit SSDDR-style reductions without application state."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from operator import index
from typing import TYPE_CHECKING, Literal
import warnings

import numpy as np

from . import reduction
from ._prepared_observation import (
    ObservationDiagnostics,
    PreparedBBC,
    PreparedObservation,
    PreparedPair,
    RawScanMetadata,
    _borrow,
    observation_diagnostics,
    prepare_observation,
)
from .calibration import (
    Calibration,
    CalibrationBand,
    CircularPolarization,
    UnscaledSpectrum,
    apply_calibration,
    table_calibration,
)
from .observation import _ArrayStorage
from .reduced_product import (
    ProductObservation, ProductPolarization, ReducedProduct, SelectionProvenance, TuningDifference,
)
from .reduction import BaselineFit, FinalBaseline, ScanFit
from .scientific_contracts import RawReductionProvenance, RestFrequencyPolicy
from .transitions import TransitionRegistry
from .tsys import maximum_override

if TYPE_CHECKING:
    from .scan_set import ScanSet

__all__ = [
    "TuningDifference", "TuningWarning", "SelectionProvenance",
    "ObservationDiagnostics", "PreparedBBC", "PreparedObservation", "PreparedPair", "RawScanMetadata",
    "prepare_observation", "observation_diagnostics",
    "ScanBaseline", "ScanDecision", "FinalDecision", "TableCalibration", "PolarizationPlan", "ReductionPlan",
    "ScanContribution", "ScanReduction", "StackedSpectrum", "FinalReduction", "PolarizationTrace",
    "ReductionProgress", "ObservationReduction",
    "reduce_scan", "stack_scans", "finish_stack", "calibrate_final", "reduce_observation",
]

Ranges = tuple[tuple[int, int], ...]


def _ranges(ranges: Iterable[tuple[int, int]]) -> Ranges:
    return tuple((index(first), index(last)) for first, last in ranges)


@dataclass(frozen=True, slots=True)
class ScanBaseline:
    """One-based inclusive channel regions for an unfolded scan fit."""

    order: int
    ranges: Ranges
    edge_fraction: float

    def __post_init__(self):
        order = index(self.order)
        if order < 0:
            raise ValueError("The baseline fit order must be nonnegative.")
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "ranges", _ranges(self.ranges))


@dataclass(frozen=True, slots=True)
class ScanDecision:
    """Explicit merged-pair ordinal and one-based inclusive RFI/fit decisions."""

    pair_index: int
    baseline: ScanBaseline | None
    rfi_ranges: Ranges = ()

    def __post_init__(self):
        object.__setattr__(self, "pair_index", index(self.pair_index))
        object.__setattr__(self, "rfi_ranges", _ranges(self.rfi_ranges))


@dataclass(frozen=True, slots=True)
class FinalDecision:
    """Zero-based inclusive RFI regions and optional half-open final baseline ranges."""

    baseline: FinalBaseline | None
    rfi_ranges: Ranges = ()

    def __post_init__(self):
        object.__setattr__(self, "rfi_ranges", _ranges(self.rfi_ranges))
        if self.baseline is not None:
            object.__setattr__(self, "baseline", replace(
                self.baseline, order=index(self.baseline.order), ranges=_ranges(self.baseline.ranges),
            ))


@dataclass(frozen=True, slots=True)
class TableCalibration:
    """Select and evaluate a supplied band at the final row's rest frequency and epoch."""

    bands: tuple[CalibrationBand, ...]
    use_nearest: bool

    def __post_init__(self):
        object.__setattr__(self, "bands", tuple(self.bands))


CalibrationDecision = Calibration | TableCalibration


@dataclass(frozen=True, slots=True)
class PolarizationPlan:
    bbc_slot: int
    scans: tuple[ScanDecision, ...]
    accepted: tuple[int, ...]
    final: FinalDecision
    calibration: CalibrationDecision
    max_tsys_k: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "max_tsys_k", maximum_override(self.max_tsys_k))
        object.__setattr__(self, "bbc_slot", index(self.bbc_slot))
        object.__setattr__(self, "scans", tuple(self.scans))
        object.__setattr__(self, "accepted", tuple(index(pair) for pair in self.accepted))


@dataclass(frozen=True, slots=True)
class ReductionPlan:
    """Optional REST policy and registry assert how the input was already tuned."""
    lhc: PolarizationPlan
    rhc: PolarizationPlan
    allow_grid_mismatch: bool = False
    rest_policy: RestFrequencyPolicy | None = field(default=None, kw_only=True)
    registry: TransitionRegistry | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        if self.rest_policy is not None:
            object.__setattr__(self, "rest_policy", RestFrequencyPolicy(self.rest_policy))
        if self.registry is not None and not isinstance(self.registry, TransitionRegistry):
            raise TypeError("Supply a validated TransitionRegistry.")


class TuningWarning(UserWarning):
    """Selected scans differ from the first-scan settings. Arithmetic is unchanged."""


@dataclass(frozen=True, slots=True, eq=False)
class ScanContribution:
    observation_id: str
    bbc_slot: int
    pair_index: int
    _samples: _ArrayStorage = field(repr=False)

    @property
    def samples(self) -> np.ndarray:
        return self._samples.values


@dataclass(frozen=True, slots=True, eq=False)
class ScanReduction:
    pair: PreparedPair
    bbc: PreparedBBC
    decision: ScanDecision
    edit_mask: np.ndarray = field(repr=False)
    interpolated: np.ndarray = field(repr=False)
    fit: ScanFit | None
    contribution: ScanContribution | None

    @property
    def original(self) -> np.ndarray:
        return self.pair.row(self.bbc.slot)

    @property
    def preview_rms(self) -> float | None:
        return reduction.scan_residual_rms(self.fit.fit.residual) if self.fit is not None else None

    @property
    def contribution_rms(self) -> float | None:
        return reduction.scan_residual_rms(self.contribution.samples) if self.contribution is not None else None

    @property
    def contribution_noise_std(self) -> float | None:
        """Explicit pooled comparison for callers requesting a standard deviation."""
        return reduction.reduction_noise(self.contribution.samples) if self.contribution is not None else None

    @property
    def contribution_snr(self) -> float | None:
        return reduction.scan_peak_snr(self.contribution.samples) if self.contribution is not None else None


@dataclass(frozen=True, slots=True, eq=False)
class StackedSpectrum:
    observation: ProductObservation
    bbc: PreparedBBC
    accepted: tuple[int, ...]
    _mean: _ArrayStorage = field(repr=False)
    selection: SelectionProvenance

    @property
    def mean(self) -> np.ndarray:
        return self._mean.values

    @property
    def rms(self) -> float:
        return reduction.scan_edge_rms(self.mean)

    @property
    def snr(self) -> float:
        return reduction.stack_peak_snr(self.mean)

    @property
    def noise_std(self) -> float:
        """Explicit pooled comparison for the pre-final running stack."""
        return reduction.reduction_noise(self.mean)


@dataclass(frozen=True, slots=True, eq=False)
class FinalReduction:
    observation: ProductObservation
    bbc: PreparedBBC
    accepted: tuple[int, ...]
    decision: FinalDecision
    unscaled: UnscaledSpectrum
    selection: SelectionProvenance
    baseline_fit: BaselineFit | None
    edit_mask: np.ndarray | None = field(repr=False)
    interpolated: np.ndarray | None = field(repr=False)

    @property
    def rms(self) -> float:
        """Compatibility field name for the default final-spectrum noise."""
        return self.noise_std

    @property
    def noise_std(self) -> float:
        return reduction.final_spectrum_noise(self.unscaled.samples)

    @property
    def snr(self) -> float:
        return reduction.final_spectrum_snr(self.unscaled.samples)

    @property
    def legacy_rms(self) -> float:
        return reduction.edge_rms(self.unscaled.samples)

    @property
    def legacy_snr(self) -> float:
        return reduction.peak_snr(self.unscaled.samples)


@dataclass(frozen=True, slots=True, eq=False)
class PolarizationTrace:
    scans: tuple[ScanReduction, ...]
    stack: StackedSpectrum
    final: FinalReduction


@dataclass(frozen=True, slots=True)
class ObservationReduction:
    product: ReducedProduct
    traces: tuple[PolarizationTrace, PolarizationTrace] | None = None
    raw_provenance: RawReductionProvenance | None = None


@dataclass(frozen=True, slots=True)
class ReductionProgress:
    stage: Literal["prepare", "scan", "stack", "final", "calibrate", "product"]
    polarization: CircularPolarization | None = None
    pair_index: int | None = None


def reduce_scan(
    prepared: PreparedObservation, bbc_slot: int, decision: ScanDecision, *, fit: bool = True,
) -> ScanReduction:
    """Interpolate one pair row and optionally fit/fold it. Input rows stay untouched."""
    pair = prepared.pair(decision.pair_index)
    bbc = prepared.bbc(bbc_slot)
    original = pair.row(bbc.slot)
    mask = reduction.channel_mask(original.size, decision.rfi_ranges, offset=1)
    baseline = decision.baseline
    edited = _borrow(reduction.interpolate_channels(original, mask)) if mask.any() else original
    result = contribution = None
    if baseline is not None:
        if fit:
            result = reduction.fit_scan_residual(edited, baseline.ranges, baseline.order,
                                                 on_off=prepared.on_off, edge_fraction=baseline.edge_fraction)
            contribution = ScanContribution(pair.observation_id, bbc.slot, pair.index,
                                            _ArrayStorage.capture(result.contribution))
            samples = contribution.samples
            baseline_fit = replace(result.fit, residual=samples) if prepared.on_off else result.fit
            result = replace(result, fit=baseline_fit, contribution=samples)
        else:
            reduction.channel_mask(original.size, baseline.ranges, offset=1)
    return ScanReduction(pair, bbc, decision, _borrow(mask), edited, result, contribution)


def stack_scans(
    prepared: PreparedObservation, bbc_slot: int, accepted: Iterable[ScanContribution], *,
    max_tsys_k: float | None = None,
) -> StackedSpectrum:
    """Stack explicit contributions for one observation and BBC, in supplied order."""
    bbc = prepared.bbc(bbc_slot)
    rows = []
    selected = {}
    for contribution in accepted:
        if not isinstance(contribution, ScanContribution):
            raise ValueError("An accepted scan needs a fitted contribution.")
        if contribution.observation_id != prepared.identity.observation_id or contribution.bbc_slot != bbc.slot:
            raise ValueError("An accepted contribution belongs to a different observation or BBC.")
        pair_index = prepared.pair(contribution.pair_index).index
        if pair_index in selected:
            raise ValueError("Accepted scan membership contains a duplicate pair.")
        prepared.require_tsys(pair_index, bbc.slot, max_tsys_k=max_tsys_k)
        selected[pair_index] = None
        rows.append(contribution.samples)
    differences = prepared.tuning_diagnostics(bbc.slot, selected)
    selection = SelectionProvenance(prepared.identity.observation_id, bbc.slot,
                                    prepared.rest_policy, tuple(selected), differences,
                                    prepared.registry.digest if prepared.registry else None)
    if prepared.rest_policy in (RestFrequencyPolicy.NATIVE, RestFrequencyPolicy.LEGACY_BOUNDED) and any(
        not change.possible_switch_phase for change in differences
    ):
        warnings.warn(f"BBC {bbc.slot} has differing scan settings. Stacking by index on the first "
                      "grid. Inspect selection.differences.", TuningWarning, stacklevel=2)
    mean = reduction.stack_mean(rows, channel_count=bbc.grid.velocity_kms.size)
    return StackedSpectrum(prepared.metadata, bbc, selection.accepted, _ArrayStorage.capture(mean), selection)


def finish_stack(
    stack: StackedSpectrum, decision: FinalDecision, *, retain_trace: bool = True,
) -> FinalReduction:
    """Reprocess final edits from the authoritative ordered stack mean."""
    result = reduction.finalize_spectrum(
        stack.bbc.fit_velocity_kms, stack.mean, rfi_ranges=decision.rfi_ranges,
        baseline=decision.baseline, retain_interpolation=retain_trace,
    )
    unscaled = UnscaledSpectrum(result.spectrum, amplitude_unit="K")
    fit = result.fit
    if fit is not None and retain_trace:
        fit = replace(fit, residual=unscaled.samples)
    else:
        fit = None
    interpolated = unscaled.samples if result.interpolated is result.spectrum else result.interpolated
    return FinalReduction(stack.observation, stack.bbc, stack.accepted, decision, unscaled,
                          stack.selection, fit, result.edit_mask, interpolated)


def calibrate_final(
    final: FinalReduction, polarization: CircularPolarization, decision: CalibrationDecision,
) -> ProductPolarization:
    """Apply a calibration decision to the saved unscaled final row."""
    if polarization not in ("LHC", "RHC"):
        raise ValueError("Select LHC or RHC for final calibration.")
    bbc = final.bbc
    if isinstance(decision, TableCalibration):
        decision = table_calibration(
            decision.bands, rest_mhz=bbc.rest_mhz, observation_mjd=final.observation.observation_mjd,
            polarization=polarization, use_nearest=decision.use_nearest,
        )
    if isinstance(decision, Calibration) and decision.table is not None:
        source = decision.table
        if (source.polarization != polarization or source.rest_mhz != bbc.rest_mhz
                or source.observation_mjd != final.observation.observation_mjd):
            raise ValueError(f"{polarization} table calibration coordinates differ from the final row.")
    scaled = apply_calibration(final.unscaled, decision)
    return ProductPolarization(scaled, bbc.grid, bbc_slot=bbc.slot, systemic_kms=bbc.systemic_kms,
                               hardware_id=bbc.hardware_id, first_tsys_mk=bbc.first_tsys_mk,
                               selection=final.selection)


def _check_plan(prepared: PreparedObservation, plan: PolarizationPlan) -> None:
    decisions = {decision.pair_index: decision for decision in plan.scans}
    if len(decisions) != len(plan.scans) or decisions.keys() != set(range(len(prepared.pairs))):
        raise ValueError("Supply exactly one decision for each merged-pair index.")
    if len(set(plan.accepted)) != len(plan.accepted):
        raise ValueError("Accepted scan membership contains a duplicate pair.")
    if not plan.accepted:
        raise ValueError("A finite, nonempty stack is required to finish a polarization.")
    for ordinal in plan.accepted:
        if ordinal not in decisions or decisions[ordinal].baseline is None:
            raise ValueError("Each accepted pair needs its own scan decision with baseline settings.")
        prepared.require_tsys(ordinal, plan.bbc_slot, max_tsys_k=plan.max_tsys_k)


def reduce_observation(
    raw: ScanSet | PreparedObservation, plan: ReductionPlan, *,
    retain_intermediates: bool = False,
    checkpoint: Callable[[], None] | None = None,
    progress: Callable[[ReductionProgress], None] | None = None,
) -> ObservationReduction:
    """Execute explicit per-pol science. Callbacks run between synchronous operations."""
    def boundary(stage, pol=None, pair_index=None):
        if checkpoint is not None:
            checkpoint()
        if progress is not None:
            progress(ReductionProgress(stage, pol, pair_index))

    if not isinstance(raw, PreparedObservation):
        boundary("prepare")
        prepared = prepare_observation(raw)
    else:
        prepared = raw
    if plan.rest_policy is not None and (prepared.rest_policy is None or
                                         prepared.rest_policy.canonical != plan.rest_policy.canonical):
        raise ValueError("REST policy differs from the plan. Load the archive again with the requested policy.")
    if plan.registry is not None and (prepared.registry is None or prepared.registry.digest != plan.registry.digest):
        raise ValueError("Registry differs from the plan. Reload RAW to change the registry.")
    left = prepared.bbc(plan.lhc.bbc_slot).grid
    right = prepared.bbc(plan.rhc.bbc_slot).grid
    if reduction.grid_differences(left, right) is not None and not plan.allow_grid_mismatch:
        raise ValueError("The BBC grids differ. Explicitly allow index-wise pairing.")
    for settings in (plan.lhc, plan.rhc):
        _check_plan(prepared, settings)

    products = []
    traces = []
    for pol, settings in (("LHC", plan.lhc), ("RHC", plan.rhc)):
        accepted = set(settings.accepted)
        contributions = {}
        scans = []
        for decision in settings.scans:
            ordinal = decision.pair_index
            boundary("scan", pol, ordinal)
            scan = reduce_scan(prepared, settings.bbc_slot, decision, fit=ordinal in accepted)
            if scan.contribution is not None:
                contributions[ordinal] = scan.contribution
            if retain_intermediates:
                scans.append(scan)
        boundary("stack", pol)
        stack = stack_scans(prepared, settings.bbc_slot, (contributions[i] for i in settings.accepted),
                            max_tsys_k=settings.max_tsys_k)
        contributions.clear()
        boundary("final", pol)
        final = finish_stack(stack, settings.final, retain_trace=retain_intermediates)
        boundary("calibrate", pol)
        products.append(calibrate_final(final, pol, settings.calibration))
        if retain_intermediates:
            traces.append(PolarizationTrace(tuple(scans), stack, final))
    boundary("product")
    product = ReducedProduct(prepared.metadata, *products, allow_grid_mismatch=plan.allow_grid_mismatch)
    return ObservationReduction(product, tuple(traces) if retain_intermediates else None, prepared.raw_provenance)
