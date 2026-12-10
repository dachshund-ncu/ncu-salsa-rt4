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
from typing import NamedTuple, TypeAlias

import numpy as np

from .dataset import SpectralDataset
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
        start = int(np.searchsorted(values, selection.lower, side="left"))
        stop = int(np.searchsorted(values, selection.upper, side="right"))
        if n and (selection.lower < values[0] or selection.upper > values[-1]):
            coverage = Coverage.PARTIAL
    else:
        raise TypeError("Use a local selection or resolve ReferenceChannels with a dataset")
    if start == stop:
        return SelectedChannels(0, 0, NAN, NAN, NAN, Coverage.UNAVAILABLE)
    return SelectedChannels(start, stop, float(values[start]), float(values[stop - 1]),
                            _mean(values[start:stop]), coverage)


def _infos(dataset: SpectralDataset) -> tuple[ObservationInfo, ...]:
    if not isinstance(dataset, SpectralDataset):
        raise TypeError("Analysis requires a SpectralDataset")
    if not len(dataset):
        raise ValueError("Analysis requires at least one observation")
    return tuple(ObservationInfo(i, r.identity, r.metadata) for i, r in enumerate(dataset, 1))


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
    spacing = np.diff(a.astype(np.float64, copy=False))
    tolerance = np.minimum(1e-6, .001 * spacing)
    return bool(np.all(np.abs(a.astype(np.float64, copy=False) - b.astype(np.float64, copy=False)) <=
                       np.concatenate((tolerance[:1], tolerance))))


def _common_grid(dataset: SpectralDataset) -> NativeVelocityAxis:
    reference = dataset[0].axis
    if not reference.size:
        raise IncompatibleGridError("Empty native axis in a common-grid operation")
    checked = set()
    for candidate in dataset.records[1:]:
        key = id(candidate.axis)
        if key not in checked:
            if not compatible_velocity_grids(reference, candidate.axis):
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


def average_over_velocity(dataset: SpectralDataset, selection: Selection) -> CurveResult:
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
    if not widths.size:
        return 0.
    half = widths / 2.
    weights = np.empty(half.size + 1)
    weights[0], weights[-1] = half[0], half[-1]
    weights[1:-1] = half[:-1] + half[1:]
    return sqrt(_ordered_sum(weights * weights))


def integrated_flux_density(dataset: SpectralDataset,
                            selection: ChannelInterval | VelocityInterval | FullNative) -> CurveResult:
    """Desktop inclusive integration on native centers; independent-channel noise."""
    infos = _infos(dataset)
    if not isinstance(selection, (ChannelInterval, VelocityInterval, FullNative)):
        raise TypeError("Integration requires ChannelInterval, VelocityInterval or FullNative")
    if isinstance(selection, ChannelInterval):
        _common_grid(dataset)
    resolved = _resolve(dataset, infos, selection)
    cache = {}
    noise_factors = {}
    last_axis, widths = None, None
    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for record, info in zip(dataset, infos):
            chosen = _selected(record, resolved.local, cache)
            if not chosen.count:
                flux = uncertainty = _MISSING
            elif chosen.count == 1:
                flux = uncertainty = PolarValues(0., 0., 0., 0.)
            else:
                if last_axis is not record.axis:
                    widths = _widths(record.axis, chosen)
                    last_axis = record.axis
                key = id(record.axis)
                if key not in noise_factors:
                    noise_factors[key] = _noise_factor(widths)
                def integral(pol):
                    values = record.samples(pol)[chosen.slice].astype(np.float64, copy=False)
                    return _ordered_sum(widths * (values[:-1] + values[1:]) / 2.)
                flux = PolarValues(*(integral(pol) for pol in POLARIZATIONS))
                uncertainty = PolarValues(*(rms * noise_factors[key] for rms in _rms(record)))
            rows.append(CurveRow(info, chosen, flux, record.rms, uncertainty))
    return CurveResult(CurveKind.INTEGRATED, resolved, tuple(rows), dataset.unit_diagnostics)


def average_over_time(dataset: SpectralDataset) -> TimeAverageResult:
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


def peak_light_curve(dataset: SpectralDataset, selection: ChannelInterval) -> CurveResult:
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
                             PolarizationSeries.from_rows(all_flags), relative_error, dataset.unit_diagnostics)
