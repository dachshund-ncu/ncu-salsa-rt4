"""Additive Desktop 2.10 analytical conventions on immutable SALSA inputs.

This module uses stored samples, axes and RMS, never Desktop decoding,
resampling or a legacy mutable cube. Arithmetic is Float64. Channel
requests are one-based inclusive; selected slices are zero-based half-open.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag, StrEnum
from math import isfinite, sqrt, hypot
from numbers import Integral
from operator import index
from struct import Struct
from typing import NamedTuple, TypeAlias

import numpy as np

from .dataset import SpectralDataset
from .integration_noise import IntegrationModel, ModelChoice, noise_factors, select_model
from .observation import (
    AmplitudeUnitDiagnostics, NativeSpectrum, NativeVelocityAxis,
    ObservationIdentity, ObservationMetadata, Polarization, PolarizationRms,
    _ArrayStorage,
)
from .scientific_contracts import ProfileId

__all__ = [
    "POLARIZATIONS", "Coverage", "ChannelInterval", "VelocityInterval",
    "NearestVelocity", "ReferenceChannels", "FullNative", "Selection",
    "SelectedChannels", "ResolvedSelection", "ObservationInfo", "PolarValues",
    "PolarizationSeries", "CurveKind", "CurveRow", "CurveResult",
    "TimeAverageResult", "VariabilityFlag", "VariabilityResult",
    "IncompatibleGridError", "select_channels", "compatible_velocity_grids",
    "average_over_velocity", "light_curve_at_velocity", "average_over_time",
    "integrated_flux_density", "peak_light_curve", "variability",
]

POLARIZATIONS: tuple[Polarization, ...] = ("I", "V", "LHC", "RHC")
NAN = float("nan")


class Coverage(StrEnum):
    UNAVAILABLE = "unavailable"
    PARTIAL = "partial"
    COMPLETE = "covered"
    FULL_NATIVE = "full_native"


def _channel(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("Channel bounds must be integers")
    return index(value)


@dataclass(frozen=True, slots=True)
class ChannelInterval:
    first: int
    last: int

    def __post_init__(self):
        a, b = _channel(self.first), _channel(self.last)
        if a < 1 or b < a:
            raise ValueError("Require one-based inclusive channels 1 <= first <= last")
        object.__setattr__(self, "first", a)
        object.__setattr__(self, "last", b)

    def validate(self, count: int):
        if self.last > count:
            raise ValueError("Channel range exceeds available spectral channels")


@dataclass(frozen=True, slots=True)
class VelocityInterval:
    lower: float
    upper: float

    def __post_init__(self):
        if not (isfinite(self.lower) and isfinite(self.upper) and self.lower <= self.upper):
            raise ValueError("Velocity bounds must be finite and ordered")


@dataclass(frozen=True, slots=True)
class NearestVelocity:
    velocity: float

    def __post_init__(self):
        if not isfinite(self.velocity):
            raise ValueError("Requested velocity must be finite")


@dataclass(frozen=True, slots=True)
class ReferenceChannels:
    observation_id: str
    first: int
    last: int

    def __post_init__(self):
        interval = ChannelInterval(self.first, self.last)
        object.__setattr__(self, "first", interval.first)
        object.__setattr__(self, "last", interval.last)


@dataclass(frozen=True, slots=True)
class FullNative:
    """Select every stored center independently, including masked edge zeros."""


Selection: TypeAlias = ChannelInterval | VelocityInterval | NearestVelocity | ReferenceChannels | FullNative
_LocalSelection: TypeAlias = ChannelInterval | VelocityInterval | NearestVelocity | FullNative


@dataclass(frozen=True, slots=True)
class SelectedChannels:
    start: int
    stop: int
    minimum: float
    maximum: float
    mean: float
    coverage: Coverage

    @property
    def count(self) -> int:
        return self.stop - self.start

    @property
    def first(self) -> int | None:
        return self.start + 1 if self.count else None

    @property
    def last(self) -> int | None:
        return self.stop if self.count else None

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True, slots=True)
class ObservationInfo:
    """Identity and metadata only; does not retain spectral payload."""
    ordinal: int
    identity: ObservationIdentity
    metadata: ObservationMetadata
    noise_estimator: str | None = None
    noise_region_policy: str | None = None

    @property
    def mjd(self) -> float:
        return self.metadata.mjd

    @property
    def iso_time(self) -> str:
        return self.metadata.iso_time

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return self.metadata.unit_diagnostics


@dataclass(frozen=True, slots=True)
class ResolvedSelection:
    request: Selection
    local: _LocalSelection
    reference: ObservationInfo | None = None
    reference_channels: ChannelInterval | None = None
    physical_bounds: tuple[float, float] | None = None


class PolarValues(NamedTuple):
    i: float
    v: float
    lhc: float
    rhc: float


_MISSING = PolarValues(NAN, NAN, NAN, NAN)


@dataclass(frozen=True, slots=True)
class PolarizationSeries:
    """Four immutable rows; views cannot enable writes or change storage shape."""
    _rows: tuple[_ArrayStorage, _ArrayStorage, _ArrayStorage, _ArrayStorage]

    @classmethod
    def from_rows(cls, rows) -> PolarizationSeries:
        values = tuple(_ArrayStorage.capture(np.asarray(row)) for row in rows)
        if len(values) != 4 or len({v.size for v in values}) != 1:
            raise ValueError("Four equally sized one-dimensional rows required")
        return cls(values)

    def samples(self, polarization: Polarization = "I") -> np.ndarray:
        return self._rows[POLARIZATIONS.index(polarization)].values

    @property
    def i(self) -> np.ndarray:
        return self.samples("I")

    @property
    def v(self) -> np.ndarray:
        return self.samples("V")

    @property
    def lhc(self) -> np.ndarray:
        return self.samples("LHC")

    @property
    def rhc(self) -> np.ndarray:
        return self.samples("RHC")

    @property
    def nbytes(self) -> int:
        return sum(len(row.data) for row in self._rows)


class CurveKind(StrEnum):
    AOV = "average_over_velocity"
    INTEGRATED = "integrated_flux_density"
    PEAK = "peak_light_curve"


@dataclass(frozen=True, slots=True)
class CurveRow:
    observation: ObservationInfo
    selected: SelectedChannels
    flux: PolarValues
    channel_rms: PolarizationRms
    integration_uncertainty: PolarValues | None = None
    peak_channels: tuple[int, ...] = ()
    peak_velocity: float | None = None
    independent_uncertainty: PolarValues | None = None
    hanning_uncertainty: PolarValues | None = None
    model_choice: ModelChoice | None = None

    @property
    def invalid_flux(self) -> tuple[bool, bool, bool, bool]:
        return tuple(not isfinite(value) for value in self.flux)

    @property
    def invalid_uncertainty(self) -> tuple[bool, bool, bool, bool]:
        values = self.integration_uncertainty
        if values is None:
            rms = self.channel_rms
            values = (rms.i, rms.v, rms.lhc, rms.rhc)
        return tuple(not isfinite(v) or v < 0. for v in values)

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return self.observation.unit_diagnostics


@dataclass(frozen=True, slots=True)
class CurveResult:
    kind: CurveKind
    selection: ResolvedSelection
    rows: tuple[CurveRow, ...]
    unit_diagnostics: AmplitudeUnitDiagnostics
    algorithm_profile: ProfileId = ProfileId.DESKTOP

    @property
    def uncertainty_model(self) -> str:
        if self.kind == CurveKind.INTEGRATED:
            models = {r.model_choice.effective for r in self.rows if r.model_choice}
            if len(models) > 1:
                return "mixed_per_observation"
            if IntegrationModel.HANNING_SINGLE_PASS in models:
                return IntegrationModel.HANNING_SINGLE_PASS.value
        return ("independent_channel_trapezoid_weights" if self.kind == CurveKind.INTEGRATED
                else "original_channel_rms_not_mean_uncertainty")


@dataclass(frozen=True, slots=True)
class TimeAverageResult:
    observations: tuple[ObservationInfo, ...]
    axis: NativeVelocityAxis
    flux: PolarizationSeries
    rms: PolarValues
    unit_diagnostics: AmplitudeUnitDiagnostics
    algorithm_profile: ProfileId = ProfileId.DESKTOP
    uncertainty_model: str = "independent_epoch_rms"

    def invalid_flux(self, polarization: Polarization = "I") -> np.ndarray:
        """Fresh diagnostic mask; nonfinite arithmetic is retained, not excluded."""
        return ~np.isfinite(self.flux.samples(polarization))

    @property
    def invalid_rms(self) -> tuple[bool, bool, bool, bool]:
        return tuple(not isfinite(v) or v < 0. for v in self.rms)


class VariabilityFlag(IntFlag):
    """Independent flags; numerical zero is not necessarily a measurement."""
    INSUFFICIENT_EPOCHS = 1
    INVALID_INPUT = 2
    ZERO_ERROR = 4
    VI_SIGNIFICANCE_CUT = 8
    FI_SIGNIFICANCE_CUT = 16
    NONFINITE_RESULT = 32
    INVALID_WEIGHT = 64


@dataclass(frozen=True, slots=True)
class VariabilityResult:
    observations: tuple[ObservationInfo, ...]
    axis: NativeVelocityAxis
    vi: PolarizationSeries
    fi: PolarizationSeries
    reduced_chi_squared: PolarizationSeries
    flags: PolarizationSeries
    relative_error: float
    unit_diagnostics: AmplitudeUnitDiagnostics
    algorithm_profile: ProfileId = ProfileId.DESKTOP


class IncompatibleGridError(ValueError):
    """The requested common-grid operation cannot use these native axes."""


def _ordered_sum(values: np.ndarray) -> float:
    """Left-to-right Float64 accumulation, like tagged std::accumulate."""
    if not values.size:
        return 0.
    # Explicit +0 preserves the reference's initial accumulator (including -0).
    work = np.empty(values.size + 1, dtype=np.float64)
    work[0], work[1:] = 0., values
    np.add.accumulate(work, out=work)
    return float(work[-1])


def _mean(values: np.ndarray) -> float:
    if values.size == 1:
        return float(values[0])
    return _ordered_sum(values) / values.size


def _nearest(axis: np.ndarray, velocity: float) -> int:
    """Desktop midpoint bins, including both exterior edges (singleton ±0.5)."""
    n = len(axis)
    if not n:
        return -1
    if n == 1:
        center = float(axis[0])
        return 0 if center - .5 <= velocity <= center + .5 else -1
    if axis[0] > axis[-1]:
        reverse = _nearest(axis[::-1], velocity)
        return n - 1 - reverse if reverse >= 0 else -1
    first, second, last, penultimate = map(float, (axis[0], axis[1], axis[-1], axis[-2]))
    lower = first - (second - first) / 2
    upper = last + (last - penultimate) / 2
    if not (isfinite(lower) and isfinite(upper)):
        raise ValueError("Nonfinite native midpoint-bin endpoints")
    if not lower <= velocity <= upper:
        return -1
    lo, hi = 0, n
    while lo + 1 < hi:
        mid = lo + (hi - lo) // 2
        left, right = float(axis[mid - 1]), float(axis[mid])
        edge = left + (right - left) / 2
        if not isfinite(edge):
            raise ValueError("Nonfinite native midpoint-bin edge")
        if velocity < edge:
            hi = mid
        else:
            lo = mid
    return lo


def select_channels(axis: NativeVelocityAxis, selection: _LocalSelection) -> SelectedChannels:
    """Select actual centers, never interpolate. Resolve reference requests at dataset level."""
    values = axis.values
    n = axis.size
    coverage = Coverage.COMPLETE
    if isinstance(selection, ChannelInterval):
        selection.validate(n)
        start, stop = selection.first - 1, selection.last
    elif isinstance(selection, FullNative):
        start, stop, coverage = 0, n, Coverage.FULL_NATIVE
    elif isinstance(selection, NearestVelocity):
        channel = _nearest(values, selection.velocity)
        start, stop = (0, 0) if channel < 0 else (channel, channel + 1)
    elif isinstance(selection, VelocityInterval):
        reverse = n > 1 and values[0] > values[-1]
        ordered = values[::-1] if reverse else values
        start = int(np.searchsorted(ordered, selection.lower, side="left"))
        stop = int(np.searchsorted(ordered, selection.upper, side="right"))
        if reverse:
            start, stop = n - stop, n - start
        if n and (selection.lower < ordered[0] or selection.upper > ordered[-1]):
            coverage = Coverage.PARTIAL
    else:
        raise TypeError("Use a local selection or resolve ReferenceChannels with a dataset")
    if start == stop:
        return SelectedChannels(0, 0, NAN, NAN, NAN, Coverage.UNAVAILABLE)
    low, high = sorted((float(values[start]), float(values[stop - 1])))
    return SelectedChannels(start, stop, low, high,
                            _mean(values[start:stop]), coverage)


def _infos(dataset: SpectralDataset) -> tuple[ObservationInfo, ...]:
    if not isinstance(dataset, SpectralDataset):
        raise TypeError("Analysis requires a SpectralDataset")
    if not len(dataset):
        raise ValueError("Analysis requires at least one observation")
    return tuple(ObservationInfo(i, r.identity, r.metadata, r.rms.estimator, r.rms.region_policy)
                 for i, r in enumerate(dataset, 1))


def _resolve(dataset: SpectralDataset, infos: tuple[ObservationInfo, ...],
             selection: Selection) -> ResolvedSelection:
    if isinstance(selection, ReferenceChannels):
        for record, info in zip(dataset, infos):
            if info.identity.observation_id == selection.observation_id:
                channels = ChannelInterval(selection.first, selection.last)
                chosen = select_channels(record.axis, channels)
                bounds = (chosen.minimum, chosen.maximum)
                return ResolvedSelection(selection, VelocityInterval(*bounds), info, channels, bounds)
        raise ValueError("Reference observation ID is not in the selected dataset")
    if isinstance(selection, ChannelInterval):
        selection.validate(min(r.channel_count for r in dataset))
        chosen = select_channels(dataset[0].axis, selection)
        return ResolvedSelection(selection, selection, infos[0], selection,
                                 (chosen.minimum, chosen.maximum))
    if isinstance(selection, VelocityInterval):
        return ResolvedSelection(selection, selection, physical_bounds=(selection.lower, selection.upper))
    if isinstance(selection, NearestVelocity):
        return ResolvedSelection(selection, selection, physical_bounds=(selection.velocity, selection.velocity))
    if isinstance(selection, FullNative):
        return ResolvedSelection(selection, selection)
    raise TypeError("Unknown selection")


def compatible_velocity_grids(reference: NativeVelocityAxis, candidate: NativeVelocityAxis) -> bool:
    """Tagged Desktop count and reference-local spacing tolerance (not regridding)."""
    if reference.size < 2 or reference.size != candidate.size:
        return False
    if reference is candidate:
        return True
    a, b = reference.values, candidate.values
    if np.array_equal(a, b):
        return True
    spacing = np.abs(np.diff(a.astype(np.float64, copy=False)))
    tolerance = np.minimum(1e-6, .001 * spacing)
    return bool(np.all(np.abs(a.astype(np.float64, copy=False) - b.astype(np.float64, copy=False)) <=
                       np.concatenate((tolerance[:1], tolerance))))


def _common_grid(dataset: SpectralDataset) -> NativeVelocityAxis:
    reference = dataset[0].axis
    size = reference.size
    if not size:
        raise IncompatibleGridError("Empty native axis in a common-grid operation")
    checked = set()
    ref_values = ref64 = tolerance = None
    cache_safe = None
    for index in range(1, len(dataset)):
        candidate = dataset.records[index]
        axis = candidate.axis
        if size >= 2 and axis is reference:
            continue
        key = id(axis)
        if key in checked:
            continue
        if cache_safe is None:
            # Do not change warning behavior for extreme spacing or a
            # caller's non-default underflow policy. Only cache reference
            # terms for the ordinary, finite-spacing case.
            ref_values = reference.values
            cache_safe = (size >= 2 and ref_values.dtype.itemsize <= 8
                          and np.geterr()["under"] == "ignore"
                          and abs(float(ref_values[0])) < np.finfo(np.float64).max / 2
                          and abs(float(ref_values[-1])) < np.finfo(np.float64).max / 2)
        if cache_safe and axis.size == size:
            values = axis.values
            if np.array_equal(ref_values, values):
                compatible = True
            else:
                if tolerance is None:
                    ref64 = ref_values.astype(np.float64, copy=False)
                    spacing = np.abs(np.diff(ref64))
                    local = np.minimum(1e-6, .001 * spacing)
                    tolerance = np.concatenate((local[:1], local))
                compatible = bool(np.all(np.abs(ref64 - values.astype(np.float64, copy=False)) <= tolerance))
        else:
            compatible = compatible_velocity_grids(reference, axis)
        if not compatible:
            raise IncompatibleGridError(
                f"Incompatible velocity grids: {dataset[0].identity.filename} and {candidate.identity.filename}")
        checked.add(key)
    return reference


def _selected(record: NativeSpectrum, selection: _LocalSelection,
              cache: dict[int, SelectedChannels]) -> SelectedChannels:
    key = id(record.axis)
    if key not in cache:
        cache[key] = select_channels(record.axis, selection)
    return cache[key]


def _rms(record: NativeSpectrum) -> PolarValues:
    r = record.rms
    return PolarValues(float(r.i), float(r.v), float(r.lhc), float(r.rhc))


def _scalar_average_over_velocity(dataset: SpectralDataset, selection: Selection) -> CurveResult:
    """Equal-sample AOV, including nearest and reference-mapped intervals.

    Unavailable coverage has NaN flux but retains original channel RMS.
    """
    infos = _infos(dataset)
    resolved = _resolve(dataset, infos, selection)
    cache = {}
    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for record, info in zip(dataset, infos):
            chosen = _selected(record, resolved.local, cache)
            flux = (PolarValues(*(_mean(record.samples(pol)[chosen.slice]) for pol in POLARIZATIONS))
                    if chosen.count else _MISSING)
            rows.append(CurveRow(info, chosen, flux, record.rms))
    return CurveResult(CurveKind.AOV, resolved, tuple(rows), dataset.unit_diagnostics)


def light_curve_at_velocity(dataset: SpectralDataset, velocity: float) -> CurveResult:
    return average_over_velocity(dataset, NearestVelocity(velocity))


def _widths(axis: NativeVelocityAxis, selected: SelectedChannels) -> np.ndarray:
    return np.abs(np.diff(axis.values[selected.slice].astype(np.float64, copy=False)))


def _noise_factor(widths: np.ndarray) -> float:
    return noise_factors(widths).independent


def _geometry(record, selected, widths, cache):
    # Both models share one immutable pair. The operation owns the cache.
    key = (id(record.axis), selected.start, selected.stop, record.zeroed_edges)
    if key not in cache:
        cache[key] = noise_factors(widths, first=selected.start, count=record.channel_count,
                                   zeroed_edges=record.zeroed_edges)
    return cache[key]


def _integrated_row(record, info, selected, flux, factors, model, declared):
    choice = select_model(model, record.metadata.taper_provenance, declared=declared)
    if selected.count < 2:
        old = corrected = effective = _MISSING
    else:
        errors = []
        for pol, area, rms in zip(POLARIZATIONS, flux, _rms(record)):
            enough = isfinite(area) or np.isfinite(record.samples(pol)[selected.slice]).sum() >= 2
            errors.append(factors.errors(rms, area, choice, enough=enough))
        old, corrected, effective = (PolarValues(*column) for column in zip(*errors))
    return CurveRow(info, selected, flux, record.rms, effective,
                    independent_uncertainty=old, hanning_uncertainty=corrected, model_choice=choice)


def _scalar_integrated_flux_density(dataset: SpectralDataset,
                            selection: ChannelInterval | VelocityInterval | FullNative, *,
                            model=IntegrationModel.AUTO, declared=False) -> CurveResult:
    infos = _infos(dataset)
    if not isinstance(selection, (ChannelInterval, VelocityInterval, FullNative)):
        raise TypeError("Integration requires ChannelInterval, VelocityInterval or FullNative")
    if isinstance(selection, ChannelInterval):
        _common_grid(dataset)
    resolved = _resolve(dataset, infos, selection)
    cache = {}
    geometry = {}
    last_axis, widths = None, None
    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for record, info in zip(dataset, infos):
            chosen = _selected(record, resolved.local, cache)
            if chosen.count < 2:
                flux = _MISSING
            else:
                if last_axis is not record.axis:
                    widths = _widths(record.axis, chosen)
                    last_axis = record.axis
                def integral(pol):
                    values = record.samples(pol)[chosen.slice].astype(np.float64, copy=False)
                    return _ordered_sum(widths * (values[:-1] + values[1:]) / 2.)
                flux = PolarValues(*(integral(pol) for pol in POLARIZATIONS))
            factors = _geometry(record, chosen, widths, geometry) if chosen.count >= 2 else None
            rows.append(_integrated_row(record, info, chosen, flux, factors, model, declared))
    return CurveResult(CurveKind.INTEGRATED, resolved, tuple(rows), dataset.unit_diagnostics)


def _scalar_average_over_time(dataset: SpectralDataset) -> TimeAverageResult:
    """Equal observation weights, sequential accumulation, stored RMS propagation."""
    infos = _infos(dataset)
    axis = _common_grid(dataset)
    n = len(dataset)
    rows, errors = [], []
    with np.errstate(over="ignore", invalid="ignore"):
        for pol_index, pol in enumerate(POLARIZATIONS):
            flux = np.zeros(axis.size, dtype=np.float64)
            sum_squares = 0.
            for record in dataset:
                flux += record.samples(pol)
                rms = _rms(record)[pol_index]
                sum_squares += rms * rms
            flux /= n
            if n == 1:
                error = _rms(dataset[0])[pol_index]
            elif isfinite(sum_squares):
                error = sqrt(sum_squares) / n
            else:
                error = 0.
                for record in dataset:
                    error = hypot(error, _rms(record)[pol_index] / n)
            rows.append(flux)
            errors.append(error)
    return TimeAverageResult(infos, axis, PolarizationSeries.from_rows(rows),
                             PolarValues(*errors), dataset.unit_diagnostics)


def _require_complete(record: NativeSpectrum, operation: str):
    if any(not np.isfinite(record.samples(pol)).all() for pol in POLARIZATIONS):
        raise ValueError(f"{operation} requires complete samples: {record.identity.filename}")


def _peak_indices(intensity: np.ndarray) -> tuple[int, ...]:
    """Exact tagged strict-swap tie behavior. Unique top values need no tie sort."""
    intensity = intensity.astype(np.float64, copy=False)
    n = intensity.size
    k = min(3, n)
    if not k:
        return ()
    top = np.argpartition(intensity, n-k)[n-k:]
    values = intensity[top]
    if len(np.unique(values)) == k and np.count_nonzero(intensity >= values.min()) == k:
        return tuple(int(i) for i in top[np.argsort(values)[::-1]])
    if np.all(intensity == intensity[0]):
        return tuple(range(n-1, n-k-1, -1))
    # The strict nested exchange sort is not stable. Each inner scan exchanges
    # exactly at successive strict record lows in the original suffix.
    order = np.arange(n)
    for left in range(n-1):
        suffix = intensity[order[left:]]
        minima = np.minimum.accumulate(suffix)
        swaps = np.flatnonzero(minima[1:] < minima[:-1]) + left + 1
        for right in swaps:
            order[left], order[right] = order[right], order[left]
    return tuple(int(i) for i in order[-k:][::-1])


def _scalar_peak_light_curve(dataset: SpectralDataset, selection: ChannelInterval) -> CurveResult:
    """Mean of up to three brightest I samples, all polarizations at those indices."""
    infos = _infos(dataset)
    if not isinstance(selection, ChannelInterval):
        raise TypeError("Peak extraction requires an inclusive ChannelInterval")
    _common_grid(dataset)
    resolved = _resolve(dataset, infos, selection)
    cache = {}
    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for record, info in zip(dataset, infos):
            _require_complete(record, "Peak extraction")
            chosen = _selected(record, resolved.local, cache)
            indices = tuple(chosen.start + i for i in _peak_indices(record.stokes_i[chosen.slice]))
            ids = np.array(indices)
            flux = PolarValues(*(_ordered_sum(record.samples(pol)[ids]) / len(ids) for pol in POLARIZATIONS))
            velocity = _ordered_sum(record.velocity[ids]) / len(ids)
            rows.append(CurveRow(info, chosen, flux, record.rms,
                                 peak_channels=tuple(i+1 for i in indices), peak_velocity=velocity))
    return CurveResult(CurveKind.PEAK, resolved, tuple(rows), dataset.unit_diagnostics)




def _variability_reuse(dataset, pol_index, pol, mean, relative_error, state):
    """Reuse three native-row Float64 buffers; preserve epoch order.

    Exceptional nonfinite/extended-dtype cases retain the original loop.
    The caller resets the partial state before its scalar fallback.
    """
    width=len(mean)
    if type(relative_error) not in (float,int,np.float64) or width*48 > _BLOCK_BYTES or not np.isfinite(mean).all():
        return False
    min_flux,max_flux,min_error,max_error,weights,moment,emission,invalid,zero_error,invalid_weight,chi = state
    error,delta,term = (np.empty(width) for _ in range(3))
    for record in dataset:
        raw=record.samples(pol)
        if raw.dtype.itemsize>8:return False
        flux=raw.astype(np.float64,copy=False)
        np.multiply(relative_error,flux,out=error)
        np.hypot(_rms(record)[pol_index],error,out=error)
        if not np.isfinite(error).all():return False
        nonnegative=flux>=0.
        lower=nonnegative & (~emission | (flux<min_flux))
        upper=nonnegative & (~emission | (flux>max_flux))
        np.copyto(min_flux,flux,where=lower)
        np.copyto(min_error,error,where=lower)
        np.copyto(max_flux,flux,where=upper)
        np.copyto(max_error,error,where=upper)
        emission |= nonnegative
        nonzero=error!=0.
        zero_error |= ~nonzero
        np.subtract(flux,mean,out=delta)
        term.fill(0.)
        np.divide(delta,error,out=term,where=nonzero)
        np.multiply(term,term,out=term)
        chi += term
        np.multiply(error,error,out=error)
        np.divide(1.,error,out=error,where=nonzero)
        invalid_weight |= nonzero & (~np.isfinite(error) | (error<=0.))
        weights += error
        np.multiply(flux,delta,out=delta)
        np.multiply(delta,error,out=delta)
        moment += delta
    return bool(np.isfinite(chi).all() and np.isfinite(weights).all() and np.isfinite(moment).all())


def variability(dataset: SpectralDataset, *, relative_error: float = 0.) -> VariabilityResult:
    """Tagged historical VI, FI and reduced chi-square, without estimator changes.

    Samples must be complete (Desktop wrapper rule). Invalid RMS/error paths
    retain the historical numerical results, with separate per-channel flags.
    """
    infos = _infos(dataset)
    axis = _common_grid(dataset)
    if not isfinite(relative_error) or relative_error < 0.:
        raise ValueError("Relative calibration error must be finite and nonnegative")
    for record in dataset:
        _require_complete(record, "Variability")
    n, width = len(dataset), axis.size
    all_vi, all_fi, all_chi, all_flags = [], [], [], []
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for pol_index, pol in enumerate(POLARIZATIONS):
            vi, fi, chi = (np.zeros(width) for _ in range(3))
            flags = np.zeros(width, dtype=np.uint8)
            if n < 2:
                flags[:] = VariabilityFlag.INSUFFICIENT_EPOCHS
            else:
                mean = np.zeros(width)
                mean_rms = 0.
                for record in dataset:
                    mean += record.samples(pol)
                    mean_rms += _rms(record)[pol_index]
                mean /= n
                mean_rms /= n
                min_flux, max_flux, min_error, max_error, weights, moment = (
                    np.zeros(width) for _ in range(6))
                emission, invalid, zero_error, invalid_weight = (
                    np.zeros(width, dtype=bool) for _ in range(4))
                state = (min_flux,max_flux,min_error,max_error,weights,moment,
                         emission,invalid,zero_error,invalid_weight,chi)
                if not _variability_reuse(dataset, pol_index, pol, mean, relative_error, state):
                    for array in state:
                        array.fill(0)
                    for record in dataset:
                        flux = record.samples(pol).astype(np.float64, copy=False)
                        error = np.hypot(_rms(record)[pol_index], relative_error * flux)
                        invalid |= ~np.isfinite(flux) | ~np.isfinite(error)
                        nonnegative = flux >= 0.
                        lower = nonnegative & (~emission | (flux < min_flux))
                        upper = nonnegative & (~emission | (flux > max_flux))
                        min_flux[lower], min_error[lower] = flux[lower], error[lower]
                        max_flux[upper], max_error[upper] = flux[upper], error[upper]
                        emission |= nonnegative
                        nonzero = error != 0.
                        zero_error |= ~nonzero
                        residual = np.zeros(width)
                        np.divide(flux - mean, error, out=residual, where=nonzero)
                        chi += residual * residual
                        weight = np.zeros(width)
                        np.divide(1., error * error, out=weight, where=nonzero)
                        invalid_weight |= nonzero & (~np.isfinite(weight) | (weight <= 0.))
                        weights += weight
                        moment += flux * (flux - mean) * weight
                upper, lower = max_flux - max_error, min_flux + min_error
                vi_admitted = (max_flux > 3. * max_error) & (upper - lower > .1) & ~invalid
                np.divide(upper - lower, upper + lower, out=vi, where=vi_admitted)
                weighted = ~zero_error & ~invalid
                chi /= n-1
                chi[~weighted] = 0.
                excess = (moment / (n-1) - 1.) * n / weights
                fi_admitted = weighted & (mean > 0.) & (mean >= 3.*mean_rms) & (weights > 0.) & (excess > 0.)
                np.divide(np.sqrt(np.where(fi_admitted, excess, 0.)), mean, out=fi, where=fi_admitted)
                flags[invalid] |= int(VariabilityFlag.INVALID_INPUT)
                flags[zero_error] |= int(VariabilityFlag.ZERO_ERROR)
                flags[~vi_admitted] |= int(VariabilityFlag.VI_SIGNIFICANCE_CUT)
                flags[~fi_admitted] |= int(VariabilityFlag.FI_SIGNIFICANCE_CUT)
                flags[invalid_weight] |= int(VariabilityFlag.INVALID_WEIGHT)
                flags[~np.isfinite(vi) | ~np.isfinite(fi) | ~np.isfinite(chi) |
                      ~np.isfinite(mean)] |= int(VariabilityFlag.NONFINITE_RESULT)
            all_vi.append(vi)
            all_fi.append(fi)
            all_chi.append(chi)
            all_flags.append(flags)
    return VariabilityResult(infos, axis, PolarizationSeries.from_rows(all_vi),
                             PolarizationSeries.from_rows(all_fi), PolarizationSeries.from_rows(all_chi),
                             PolarizationSeries.from_rows(all_flags), relative_error, _unit_diagnostics(dataset))


# Bound additional numerical scratch per operation, not the existing
# one-native-row fallback/state and output payload. Wider selections keep
# observation-local ordered arithmetic. No persistent cache/executor.
_BLOCK_BYTES = 256 * 1024
_WIDTH_BYTES = 512 * 1024
_WINDOW = 128
_BLOCK_CHANNELS = 512


def _unit_diagnostics(dataset):
    """Count original declarations exactly, memoize bounded identity pairs."""
    cache = {}
    known = set()
    missing = malformed = fallback = 0
    def add(diagnostics, count):
        nonlocal missing, malformed, fallback
        known.update(diagnostics.declared)
        missing += diagnostics.undeclared_count * count
        malformed += diagnostics.malformed_count * count
        fallback += diagnostics.conflicting_fallback_count * count
    for record in dataset:
        lhc, rhc = record.metadata.lhc_unit, record.metadata.rhc_unit
        key = (id(lhc), id(rhc))
        entry = cache.get(key)
        if entry is not None:
            entry[1] += 1
        elif len(cache) < 128:
            cache[key] = [AmplitudeUnitDiagnostics.from_declarations((lhc, rhc)), 1]
        else:
            add(AmplitudeUnitDiagnostics.from_declarations((lhc, rhc)), 1)
    for diagnostics, count in cache.values():
        add(diagnostics, count)
    return AmplitudeUnitDiagnostics(tuple(sorted(known)), missing, malformed, fallback)


class _Scratch:
    def __init__(self):
        self.data = None
    def matrix(self, rows, columns):
        count = rows * columns
        assert count * 8 <= _BLOCK_BYTES
        if self.data is None or self.data.size < count:
            self.data = None
            self.data = np.empty(count, dtype=np.float64)
        return self.data[:count].reshape(rows, columns)


class _Widths:
    """Bounded exact-axis width cache; scalar noise factors stay local."""
    def __init__(self):
        self.cache = {}
        self.remaining = _WIDTH_BYTES
        self.last_axis = None
        self.last = None
        self.seen = set()
    def get(self, axis, chosen, shared=False):
        if axis is self.last_axis:
            return self.last
        values = self.cache.get(id(axis))
        if values is None:
            self.last = None
            values = _widths(axis, chosen)
            key=id(axis)
            if (shared or key in self.seen) and values.nbytes <= self.remaining:
                self.cache[key] = values
                self.remaining -= values.nbytes
            if len(self.seen)<256:
                self.seen.add(key)
        self.last_axis, self.last = axis, values
        return values


def _row_arrays(record):
    return (record.stokes_i, record.stokes_v, record.lhc, record.rhc)


# Fixed dtype readers, independent of any observation/dataset. Read a
# single stored scalar from immutable bytes, not an array or FITS decoder.
_SCALAR_READERS = {
    np.dtype(end + kind + str(size)): Struct(end + code)
    for end in ("<", ">")
    for kind, size, code in (("f", 4, "f"), ("f", 8, "d"),
                             ("i", 2, "h"), ("u", 2, "H"),
                             ("i", 4, "i"), ("u", 4, "I"),
                             ("i", 8, "q"), ("u", 8, "Q"))
}
_SCALAR_READERS[np.dtype("i1")] = Struct("b")
_SCALAR_READERS[np.dtype("u1")] = Struct("B")


def _sample_float(storage, channel):
    reader = _SCALAR_READERS.get(storage.dtype)
    if reader is None:
        # Extended/other real native dtypes retain NumPy scalar conversion.
        return float(storage.values[channel])
    return float(reader.unpack_from(storage.data, channel * reader.size)[0])


def _nearest_flux(record, selected):
    if not selected.count:
        return _MISSING
    channel = selected.start
    return PolarValues(_sample_float(record._i, channel), _sample_float(record._v, channel),
                       _sample_float(record._lhc, channel), _sample_float(record._rhc, channel))


def _scalar_aov(record, selected):
    if selected.count <= 1:
        return _nearest_flux(record, selected)
    sl = selected.slice
    return PolarValues(*(_mean(row[sl]) for row in _row_arrays(record)))


def _scalar_integral(record, selected, widths):
    sl = selected.slice
    def integral(row):
        values = row[sl].astype(np.float64, copy=False)
        terms = widths * (values[:-1] + values[1:]) / 2.
        # Preserve the original initial +0 and accumulate the fresh
        # terms in place, avoiding a second full row of scratch.
        terms[0] = 0. + terms[0]
        np.add.accumulate(terms, out=terms)
        total = float(terms[-1])
        if isfinite(total):
            return total
        # Nonfinite propagation (including payload/sign) uses the
        # unchanged ordered path, rather than assuming bit equivalence.
        return _ordered_sum(widths * (values[:-1] + values[1:]) / 2.)
    return PolarValues(*(integral(row) for row in _row_arrays(record)))


def _numeric_block(records, selected, storage, widths=None):
    """Same explicit +0 and left-to-right addition per polarization row."""
    width = selected.count
    columns = width + 1 if widths is None else width
    count = 4 * len(records)
    if widths is not None:
        both = storage.matrix(2 * count, columns)
        work, source = both[:count], both[count:]
    else:
        work = storage.matrix(count, columns)
        source = None
    work[:, 0] = 0.
    offset = 0
    sl = selected.slice
    for record in records:
        for row in _row_arrays(record):
            values = row[sl]
            if widths is None:
                work[offset, 1:] = values
            else:
                source[offset] = values
            offset += 1
    if widths is not None:
        np.add(source[:, :-1], source[:, 1:], out=work[:, 1:])
        np.multiply(widths, work[:, 1:], out=work[:, 1:])
        np.divide(work[:, 1:], 2., out=work[:, 1:])
    np.add.accumulate(work, axis=1, out=work)
    sums = work[:, -1]
    finite = np.isfinite(sums).all()
    output = []
    for j, record in enumerate(records):
        values = sums[4*j:4*j+4]
        if not finite and not np.isfinite(values).all():
            # Keep precisely the original NaN payload/overflow path, not
            # just its nonfinite mask, when a vectorized loop differs.
            output.append(_scalar_aov(record, selected) if widths is None else
                          _scalar_integral(record, selected, widths))
        elif widths is None:
            output.append(PolarValues(*(float(x) / width for x in values)))
        else:
            output.append(PolarValues(*(float(x) for x in values)))
    return output


def _blocked_curves(dataset, infos, resolved, integrate, model=IntegrationModel.AUTO, declared=False):
    cache = {}
    geometry = {}
    width_cache = _Widths()
    storage = _Scratch()
    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(dataset), _WINDOW):
            records = dataset.records[start:start+_WINDOW]
            chosen = [_selected(record, resolved.local, cache) for record in records]
            # Group only within this bounded window; shared immutable axis
            # identity, never common-grid-tolerant or approximate matching.
            groups = {}
            factors = [None] * len(records) if integrate else None
            output = [None] * len(records)
            for j, (record, selected) in enumerate(zip(records, chosen)):
                if selected.count <= 1:
                    if integrate:
                        output[j] = _MISSING
                    else:
                        output[j] = _nearest_flux(record, selected)
                else:
                    groups.setdefault(id(record.axis), []).append(j)
            for key, indices in groups.items():
                selected = chosen[indices[0]]
                axis = records[indices[0]].axis
                widths = None
                widths = width_cache.get(axis, selected, len(indices)>1) if integrate else None
                if integrate:
                    for j in indices:
                        factors[j] = _geometry(records[j], selected, widths, geometry)
                columns = selected.count + (not integrate)
                multiplier = 2 if integrate else 1
                block = (min(len(indices), _BLOCK_BYTES // (4 * 8 * columns * multiplier))
                         if selected.count <= _BLOCK_CHANNELS and len(indices) > 1 else 0)
                for begin in range(0, len(indices), max(1, block)):
                    ids = indices[begin:begin+max(1,block)]
                    batch = [records[j] for j in ids]
                    if block and all(all(row.dtype.itemsize <= 8 for row in (r._i,r._v,r._lhc,r._rhc)) for r in batch):
                        values = _numeric_block(batch, selected, storage, widths)
                    else:
                        values = [(_scalar_integral(r, selected, widths) if integrate else _scalar_aov(r, selected)) for r in batch]
                    for j, flux in zip(ids, values):
                        output[j] = flux
            for j, (record, selected, flux) in enumerate(zip(records, chosen, output)):
                info = infos[start+j]
                if integrate:
                    rows.append(_integrated_row(record, info, selected, flux, factors[j], model, declared))
                else:
                    rows.append(CurveRow(info, selected, flux, record.rms))
    return tuple(rows)


def average_over_velocity(dataset: SpectralDataset, selection: Selection) -> CurveResult:
    """Equal-sample native AOV, preserving per-observation RMS/provenance."""
    if np.geterr()["under"] != "ignore":
        return _scalar_average_over_velocity(dataset, selection)
    infos = _infos(dataset)
    resolved = _resolve(dataset, infos, selection)
    if isinstance(resolved.local, NearestVelocity):
        cache = {}
        rows = []
        with np.errstate(over="ignore", invalid="ignore"):
            for record, info in zip(dataset, infos):
                selected = _selected(record, resolved.local, cache)
                rows.append(CurveRow(info, selected, _nearest_flux(record, selected), record.rms))
        rows = tuple(rows)
    else:
        rows = _blocked_curves(dataset, infos, resolved, False)
    return CurveResult(CurveKind.AOV, resolved, rows, _unit_diagnostics(dataset))


def integrated_flux_density(dataset: SpectralDataset,
                            selection: ChannelInterval | VelocityInterval | FullNative, *,
                            model=IntegrationModel.AUTO, declared=False) -> CurveResult:
    """Native trapezoids. declared=True confirms single-pass full-rate history for missing cards."""
    model = IntegrationModel(model)
    if type(declared) is not bool:
        raise TypeError("declared must be a boolean")
    if np.geterr()["under"] != "ignore":
        return _scalar_integrated_flux_density(dataset, selection, model=model, declared=declared)
    infos = _infos(dataset)
    if not isinstance(selection, (ChannelInterval, VelocityInterval, FullNative)):
        raise TypeError("Integration requires ChannelInterval, VelocityInterval or FullNative")
    if isinstance(selection, ChannelInterval):
        _common_grid(dataset)
    resolved = _resolve(dataset, infos, selection)
    rows = _blocked_curves(dataset, infos, resolved, True, model, declared)
    return CurveResult(CurveKind.INTEGRATED, resolved, rows, _unit_diagnostics(dataset))


def average_over_time(dataset: SpectralDataset) -> TimeAverageResult:
    """Independent Float64 accumulators, each updated in original epoch order."""
    if np.geterr()["under"] != "ignore":
        return _scalar_average_over_time(dataset)
    infos = _infos(dataset)
    axis = _common_grid(dataset)
    n = len(dataset)
    rows = [np.zeros(axis.size, dtype=np.float64) for _ in POLARIZATIONS]
    squares = [0.] * 4
    with np.errstate(over="ignore", invalid="ignore"):
        for record in dataset:
            for i, (total, values, rms) in enumerate(zip(rows, _row_arrays(record), _rms(record))):
                total += values
                squares[i] += rms * rms
        for row in rows:
            row /= n
        errors = []
        for i, square in enumerate(squares):
            if n == 1:
                error = _rms(dataset[0])[i]
            elif isfinite(square):
                error = sqrt(square) / n
            else:
                error = 0.
                for record in dataset:
                    error = hypot(error, _rms(record)[i] / n)
            errors.append(error)
    return TimeAverageResult(infos, axis, PolarizationSeries.from_rows(rows),
                             PolarValues(*errors), _unit_diagnostics(dataset))


def _peak_candidates(intensities, selected, storage):
    """Bounded unique-top candidate selection; strict-swap ties unchanged."""
    n = selected.count
    k = min(3, n)
    # Matrix plus a conservative per-record allocation allowance for
    # max/indices/value/boolean vectors, not just observation count.
    per = 8 * n + 256
    if per > _BLOCK_BYTES:
        return [_peak_indices(row[selected.slice]) for row in intensities]
    capacity = min(len(intensities), max(1, _BLOCK_BYTES // per))
    result = []
    for begin in range(0, len(intensities), capacity):
        block = intensities[begin:begin+capacity]
        if any(row.dtype.itemsize > 8 for row in block):
            result.extend(_peak_indices(row[selected.slice]) for row in block)
            continue
        size = len(block)
        work = storage.matrix(size, n)
        for j, values in enumerate(block):
            work[j] = values[selected.slice]
        rows = np.arange(size)
        ids = np.empty((size, k), dtype=np.intp)
        values = np.empty((size, k))
        for i in range(k):
            index = np.argmax(work, axis=1)
            ids[:, i] = index
            values[:, i] = work[rows, index]
            work[rows, index] = -np.inf
        unique = np.all(values[:, 1:] != values[:, :-1], axis=1)
        if n > k:
            unique &= np.max(work, axis=1) < values[:, -1]
        for j, row in enumerate(block):
            result.append(tuple(map(int, ids[j])) if unique[j] else _peak_indices(row[selected.slice]))
        del work, rows, ids, values, unique, index
    return result


def _small_mean(values, indices):
    # Explicit sequential +0, not built-in sum (Python version dependent)
    # or mean. Nonfinite/extended dtype uses original ordered path.
    if values.dtype.itemsize <= 8:
        total = 0.
        for index in indices:
            total += float(values[index])
        if isfinite(total):
            return total / len(indices)
    return _ordered_sum(values[np.asarray(indices)]) / len(indices)


def peak_light_curve(dataset: SpectralDataset, selection: ChannelInterval) -> CurveResult:
    """Exact strict top-three tie behavior and companion rows."""
    if np.geterr()["under"] != "ignore":
        return _scalar_peak_light_curve(dataset,selection)
    infos = _infos(dataset)
    if not isinstance(selection, ChannelInterval):
        raise TypeError("Peak extraction requires an inclusive ChannelInterval")
    _common_grid(dataset)
    resolved = _resolve(dataset,infos,selection)
    cache = {}
    storage = _Scratch()
    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(dataset), _WINDOW):
            records = dataset.records[start:start+_WINDOW]
            chosen = []
            native_rows = []
            for record in records:
                values = _row_arrays(record)
                if any(not np.isfinite(row).all() for row in values):
                    raise ValueError(f"Peak extraction requires complete samples: {record.identity.filename}")
                native_rows.append(values)
                chosen.append(_selected(record, resolved.local, cache))
            # All selected channel intervals are index-identical; actual
            # velocity provenance still comes from each record's native axis.
            peaks = _peak_candidates([values[0] for values in native_rows], chosen[0], storage)
            for j, (record, selected, local, values) in enumerate(zip(records, chosen, peaks, native_rows)):
                indices = tuple(selected.start+i for i in local)
                flux = PolarValues(*(_small_mean(row, indices) for row in values))
                velocity=_small_mean(record.velocity,indices)
                rows.append(CurveRow(infos[start+j],selected,flux,record.rms,
                                     peak_channels=tuple(i+1 for i in indices),peak_velocity=velocity))
    return CurveResult(CurveKind.PEAK,resolved,tuple(rows),_unit_diagnostics(dataset))
