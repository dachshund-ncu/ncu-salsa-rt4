"""Desktop 2.10-compatible floating-mean time-series science.

The source contains only scalar observations, never spectral sample buffers.
All prepared and result arrays have immutable byte backing. Scans use bounded
frequency blocks and Float64 arithmetic; no Astropy automatic grid or fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from math import atan2, ceil, exp, hypot, isfinite, lgamma, pi, sqrt
from numbers import Integral
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .observation import AmplitudeUnitDiagnostics, ObservationIdentity, Polarization, UnitDeclaration, _ArrayStorage
from .scientific_contracts import ProfileId
from .spectral_analysis import CurveKind, CurveResult, POLARIZATIONS, ResolvedSelection, SelectedChannels

__all__ = [
    "TimeSeries", "TimeSeriesObservation", "TimeSeriesSelection", "PreparationStatistics",
    "RejectionReason", "RejectedObservation", "PreparedTimeSeries", "FrequencyGrid",
    "TrialStatus", "PeriodicModel", "SpectralWindowResult", "PeriodogramPeak",
    "SignificanceLevel", "PeriodogramResult", "FoldedTimeSeries",
    "prepare_time_series", "suggested_periods", "make_frequency_grid",
    "generalized_lomb_scargle", "spectral_window", "false_alarm_probability",
    "false_alarm_level", "rank_periodogram_peaks", "fit_periodic_model",
    "evaluate_periodic_model", "phase_fold",
]

MAX_FREQUENCIES = 200_001
MAX_WORK = 250_000_000
MAX_CYCLES = 1e12
DEFAULT_PROBABILITIES = (.1, .01, .001)
NAN = float("nan")
# Three Float64 matrices (768 KiB target together), bounded independently
# of the number of trials. One-dimensional observation/trial vectors and
# required result arrays are additional. If even one trial exceeds this
# budget, use one O(N) row, as before.
_BLOCK_SCRATCH_BYTES = 768 * 1024
_BLOCK_CELLS = _BLOCK_SCRATCH_BYTES // (3 * np.dtype(np.float64).itemsize)


def _storage(values, dtype=np.float64) -> _ArrayStorage:
    return _ArrayStorage.capture(np.asarray(values, dtype=dtype))


def _declared(unit: str | None) -> UnitDeclaration:
    if unit is not None and not isinstance(unit, str):
        raise TypeError("Explicit amplitude units must be strings or None")
    return UnitDeclaration("explicit", unit is not None, unit, False, None)


@dataclass(frozen=True, slots=True)
class TimeSeriesObservation:
    """Optional scalar provenance for one source occurrence."""
    identity: ObservationIdentity | None = None
    ordinal: int | None = None
    iso_time: str | None = None
    source_name: str | None = None
    selected: SelectedChannels | None = None
    peak_channels: tuple[int, ...] = ()
    peak_velocity: float | None = None
    declarations: tuple[UnitDeclaration, ...] = ()
    lhc_unit: UnitDeclaration | None = None
    rhc_unit: UnitDeclaration | None = None
    coordinate_policy: str | None = None
    time_scale: str | None = None
    channel_rms: float | None = None  # original channel noise, separate from integration error
    noise_estimator: str | None = None
    noise_region_policy: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "peak_channels", tuple(self.peak_channels))
        object.__setattr__(self, "declarations", tuple(self.declarations))

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return AmplitudeUnitDiagnostics.from_declarations(self.declarations or (_declared(None),))


@dataclass(frozen=True, slots=True)
class TimeSeries:
    """Original scalar source in encounter order; invalid observations are retained."""
    _times: _ArrayStorage = field(repr=False)
    _amplitudes: _ArrayStorage = field(repr=False)
    _uncertainties: _ArrayStorage = field(repr=False)
    observations: tuple[TimeSeriesObservation, ...]
    polarization: Polarization = "I"
    source_type: str = "explicit_arrays"
    label: str = ""
    uncertainty_model: str = "caller_supplied_uncertainty"
    spectral_selection: ResolvedSelection | None = None

    def __post_init__(self):
        size = self._times.size
        if self._amplitudes.size != size or self._uncertainties.size != size or len(self.observations) != size:
            raise ValueError("Time, amplitude, uncertainty and provenance lengths must match")
        if self.polarization not in POLARIZATIONS:
            raise ValueError("Unknown polarization")
        object.__setattr__(self, "observations", tuple(self.observations))

    @classmethod
    def from_arrays(cls, times: ArrayLike, amplitudes: ArrayLike, uncertainties: ArrayLike | None = None, *,
                    polarization: Polarization = "I", unit: str | None = None,
                    units: Sequence[str | None] | None = None,
                    observations: Iterable[TimeSeriesObservation] | None = None,
                    label: str = "", uncertainty_model: str = "caller_supplied_uncertainty") -> TimeSeries:
        """Explicit MJD, amplitude and uncertainty arrays, with no sort/dedup/inference.

        Missing uncertainties are NaN. Supply either an explicit common unit,
        per-occurrence units, or original provenance containing declarations.
        """
        t, y = _storage(times), _storage(amplitudes)
        r = _storage(np.full(t.size, NAN) if uncertainties is None else uncertainties)
        if sum(x is not None for x in (unit, units, observations)) > 1:
            raise ValueError("Specify units or observation provenance, not both")
        if isinstance(units, str):
            raise TypeError("Per-observation units must be a sequence, not a string")
        if observations is None:
            if units is None:
                declaration = (_declared(unit),)
                info = tuple(TimeSeriesObservation(ordinal=i+1, declarations=declaration) for i in range(t.size))
            else:
                info = tuple(TimeSeriesObservation(ordinal=i+1, declarations=(_declared(u),))
                             for i, u in enumerate(units))
        else:
            info = tuple(observations)
            if any(not isinstance(row, TimeSeriesObservation) for row in info):
                raise TypeError("Expected TimeSeriesObservation provenance")
        return cls(t, y, r, info, polarization, label=label, uncertainty_model=uncertainty_model)

    @classmethod
    def from_curve(cls, curve: CurveResult, polarization: Polarization = "I", *, label: str = "") -> TimeSeries:
        """Copy scalar S.3 outputs, using integration errors only for integrated flux."""
        if polarization not in POLARIZATIONS:
            raise ValueError("Unknown polarization")
        index = POLARIZATIONS.index(polarization)
        attribute = polarization.lower()
        times, amplitudes, uncertainties, observations = [], [], [], []
        integrated = curve.kind == CurveKind.INTEGRATED
        for row in curve.rows:
            info, m = row.observation, row.observation.metadata
            times.append(info.mjd)
            amplitudes.append(row.flux[index])
            uncertainties.append(row.integration_uncertainty[index] if integrated else getattr(row.channel_rms, attribute))
            declarations = ((m.lhc_unit,) if polarization == "LHC" else
                            (m.rhc_unit,) if polarization == "RHC" else (m.lhc_unit, m.rhc_unit))
            observations.append(TimeSeriesObservation(
                info.identity, info.ordinal, info.iso_time, m.source_name, row.selected,
                row.peak_channels, row.peak_velocity, declarations, m.lhc_unit, m.rhc_unit,
                m.coordinate_policy, m.time_scale, float(getattr(row.channel_rms, attribute)),
                info.noise_estimator, info.noise_region_policy))
        # ResolvedSelection is scalar metadata (may reference ObservationInfo,
        # which has metadata but no sample or velocity buffers).
        return cls(_storage(times), _storage(amplitudes), _storage(uncertainties),
                   tuple(observations), polarization, curve.kind.value, label,
                   curve.uncertainty_model, curve.selection)

    def __len__(self) -> int:
        return self._times.size

    @property
    def times(self) -> np.ndarray:
        return self._times.values

    @property
    def amplitudes(self) -> np.ndarray:
        return self._amplitudes.values

    @property
    def uncertainties(self) -> np.ndarray:
        return self._uncertainties.values

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return _unit_diagnostics(self.observations)

    @property
    def array_nbytes(self) -> int:
        return sum(len(x.data) for x in (self._times, self._amplitudes, self._uncertainties))


def _unit_diagnostics(observations) -> AmplitudeUnitDiagnostics:
    return AmplitudeUnitDiagnostics.from_declarations(
        d for row in observations for d in (row.declarations or (_declared(None),)))


@dataclass(frozen=True, slots=True)
class TimeSeriesSelection:
    lower_mjd: float
    upper_mjd: float
    weighted: bool = True
    calibration: bool = False
    calibration_fraction: float = .1

    def __post_init__(self):
        if not (isfinite(self.lower_mjd) and isfinite(self.upper_mjd)
                and self.lower_mjd <= self.upper_mjd
                and isfinite(self.calibration_fraction) and self.calibration_fraction >= 0):
            raise ValueError("Invalid epoch bounds or calibration uncertainty")


class RejectionReason(StrEnum):
    INVALID_TIMESTAMP = "invalid_timestamp"
    OUTSIDE_INTERVAL = "outside_interval"
    INVALID_AMPLITUDE = "invalid_amplitude"
    INVALID_UNCERTAINTY = "invalid_uncertainty"
    DUPLICATE_MJD = "duplicate_mjd"


@dataclass(frozen=True, slots=True)
class RejectedObservation:
    source_index: int
    reason: RejectionReason
    duplicate_of: int | None = None  # prepared index of first valid occurrence


@dataclass(frozen=True, slots=True)
class PreparationStatistics:
    source: int
    interval: int
    invalid: int
    invalid_time: int
    duplicates: int
    unique: int
    baseline: float

    @property
    def valid(self) -> int:
        """Valid selected occurrences before exact-MJD deduplication."""
        return self.unique + self.duplicates


@dataclass(frozen=True, slots=True)
class PreparedTimeSeries:
    source: TimeSeries
    selection: TimeSeriesSelection
    statistics: PreparationStatistics
    rejected: tuple[RejectedObservation, ...]
    _indices: _ArrayStorage = field(repr=False)
    _mapping: _ArrayStorage = field(repr=False)
    _effective: _ArrayStorage = field(repr=False)
    _weights: _ArrayStorage = field(repr=False)
    origin: float
    variance_time: float
    unit_diagnostics: AmplitudeUnitDiagnostics
    algorithm_profile: ProfileId = ProfileId.DESKTOP

    def __len__(self) -> int:
        return self.statistics.unique

    @property
    def source_indices(self) -> np.ndarray:
        return self._indices.values

    @property
    def original_to_prepared(self) -> np.ndarray:
        """Zero-based prepared index; -1 for excluded occurrences (including duplicates)."""
        return self._mapping.values

    @property
    def effective_uncertainties(self) -> np.ndarray:
        return self._effective.values

    @property
    def weights(self) -> np.ndarray:
        return self._weights.values

    def _gather(self, values: np.ndarray) -> np.ndarray:
        # Fresh immutable projection; no second persistent copy of source columns.
        return _storage(values[self.source_indices]).values

    @property
    def times(self) -> np.ndarray:
        return self._gather(self.source.times)

    @property
    def amplitudes(self) -> np.ndarray:
        return self._gather(self.source.amplitudes)

    @property
    def input_uncertainties(self) -> np.ndarray:
        return self._gather(self.source.uncertainties)

    @property
    def array_nbytes(self) -> int:
        return self.source.array_nbytes + sum(len(x.data) for x in
                                               (self._indices, self._mapping, self._effective, self._weights))


def prepare_time_series(source: TimeSeries, selection: TimeSeriesSelection) -> PreparedTimeSeries:
    """Tagged validity-before-deduplication, stable first-valid exact MJD policy."""
    if not isinstance(source, TimeSeries) or not isinstance(selection, TimeSeriesSelection):
        raise TypeError("Use TimeSeries and TimeSeriesSelection")
    admitted, effective, rejected = [], [], []
    mapping = np.full(len(source), -1, dtype=np.int64)
    seen = {}
    interval = invalid = invalid_time = duplicates = 0
    low, high, minimum_error = float("inf"), -float("inf"), float("inf")
    t, y, r = source.times, source.amplitudes, source.uncertainties
    for i, (time, amplitude, rms) in enumerate(zip(t, y, r)):
        time, amplitude, rms = float(time), float(amplitude), float(rms)
        if not isfinite(time):
            invalid += 1
            invalid_time += 1
            rejected.append(RejectedObservation(i, RejectionReason.INVALID_TIMESTAMP))
            continue
        if not selection.lower_mjd <= time <= selection.upper_mjd:
            rejected.append(RejectedObservation(i, RejectionReason.OUTSIDE_INTERVAL))
            continue
        interval += 1
        if not isfinite(amplitude):
            invalid += 1
            rejected.append(RejectedObservation(i, RejectionReason.INVALID_AMPLITUDE))
            continue
        error = (hypot(rms, selection.calibration_fraction * amplitude if selection.calibration else 0.)
                 if isfinite(rms) and rms >= 0. else NAN)
        if selection.weighted and (not isfinite(error) or error <= 0.):
            invalid += 1
            rejected.append(RejectedObservation(i, RejectionReason.INVALID_UNCERTAINTY))
            continue
        if time in seen:
            duplicates += 1
            rejected.append(RejectedObservation(i, RejectionReason.DUPLICATE_MJD, seen[time]))
            continue
        mapping[i] = seen[time] = len(admitted)
        admitted.append(i)
        effective.append(error)
        minimum_error = min(minimum_error, error)
        low, high = min(low, time), max(high, time)
    weights = []
    origin = float(t[admitted[0]]) if admitted else 0.
    variance = baseline = 0.
    if admitted:
        baseline = high - low
        total = center = 0.
        for i, error in zip(admitted, effective):
            ratio = minimum_error / error if selection.weighted else 1.
            weight = ratio * ratio
            if not weight > 0.:
                raise ValueError("Uncertainty dynamic range exceeds representable weight ratios")
            weights.append(weight)
            total += weight
            center += weight * (float(t[i]) - origin)
        center /= total
        for j, i in enumerate(admitted):
            weights[j] /= total
            dt = (float(t[i]) - origin) - center
            variance += weights[j] * dt * dt
    return PreparedTimeSeries(
        source, selection, PreparationStatistics(len(source), interval, invalid, invalid_time,
                                                  duplicates, len(admitted), baseline), tuple(rejected),
        _storage(admitted, np.int64), _storage(mapping, np.int64), _storage(effective),
        _storage(weights), origin, variance,
        _unit_diagnostics(source.observations[i] for i in admitted))


def _require_input(p: PreparedTimeSeries):
    if len(p) < 4 or not isfinite(p.statistics.baseline) or p.statistics.baseline <= 0:
        raise ValueError("At least four unique valid MJDs and a finite positive time baseline are required")


def _validate_frequency(p: PreparedTimeSeries, f: float):
    if not isfinite(f) or f < 0 or f * p.statistics.baseline > MAX_CYCLES:
        raise ValueError("Frequency must be finite, nonnegative, and span at most 1e12 cycles")


@dataclass(frozen=True, slots=True)
class FrequencyGrid:
    """Actual positive, strictly increasing trial frequencies in cycles/day."""
    _frequencies: _ArrayStorage = field(repr=False)
    step: float | None = None  # only set for a bounds-generated grid

    def __post_init__(self):
        f = self.values
        if (not 2 <= f.size <= MAX_FREQUENCIES or not np.isfinite(f).all()
                or f[0] <= 0. or not (np.diff(f) > 0.).all()):
            raise ValueError("Require 2..200001 finite, positive, strictly increasing trial frequencies")

    @classmethod
    def from_bounds(cls, minimum: float, maximum: float, count: int) -> FrequencyGrid:
        if (not isinstance(count, Integral) or isinstance(count, (bool, np.bool_))
                or not 2 <= count <= MAX_FREQUENCIES or not 0 < minimum < maximum
                or not isfinite(maximum)):
            raise ValueError("Invalid frequency bounds or count")
        step = (maximum - minimum) / (count - 1)
        if not step > 0 or not minimum + step > minimum or not maximum - step < maximum:
            raise ValueError("Frequency grid cannot be distinguished in double precision")
        f = minimum + np.arange(count, dtype=np.float64) * step
        f[-1] = maximum
        return cls(_storage(f), float(step))

    @classmethod
    def from_frequencies(cls, frequencies: ArrayLike) -> FrequencyGrid:
        """Explicit ordered trial array; no implicit regularization or grid change."""
        return cls(_storage(frequencies))

    @property
    def values(self) -> np.ndarray:
        return self._frequencies.values

    @property
    def count(self) -> int:
        return self._frequencies.size

    @property
    def minimum(self) -> float:
        return float(self.values[0])

    @property
    def maximum(self) -> float:
        return float(self.values[-1])


def suggested_periods(p: PreparedTimeSeries) -> tuple[float, float]:
    """Tagged suggestion: twice the upper-median positive gap and full baseline."""
    _require_input(p)
    gaps = np.sort(np.diff(np.sort(p.times)))
    high = p.statistics.baseline
    low = 2 * float(gaps[len(gaps)//2])
    return (low if low < high else high/2), high


def make_frequency_grid(p: PreparedTimeSeries, minimum_period: float, maximum_period: float,
                        samples_per_peak: float) -> FrequencyGrid:
    _require_input(p)
    if not (0 < minimum_period < maximum_period and samples_per_peak > 0
            and all(map(isfinite, (minimum_period, maximum_period, samples_per_peak)))):
        raise ValueError("Require finite 0 < minimum period < maximum period and positive samples per peak")
    low, high = 1/maximum_period, 1/minimum_period
    _validate_frequency(p, high)
    intervals = (high-low) * p.statistics.baseline * samples_per_peak
    if not isfinite(intervals) or intervals > MAX_FREQUENCIES-1:
        raise ValueError("Frequency grid exceeds 200001 trials")
    count = max(1, ceil(intervals)) + 1
    if count > MAX_WORK // len(p):
        raise ValueError("Scan exceeds 250 million sample-frequency evaluations")
    return FrequencyGrid.from_bounds(low, high, count)


class TrialStatus(IntEnum):
    VALID = 0
    ZERO_FREQUENCY = 1
    UNDEFINED_VARIANCE = 2
    SINGULAR = 3
    INVALID_POWER = 4
    INVALID_MODEL = 5


@dataclass(frozen=True, slots=True)
class PeriodicModel:
    prepared: PreparedTimeSeries
    frequency: float
    origin: float
    offset: float
    cosine: float
    sine: float
    power: float
    status: TrialStatus
    algorithm_profile: ProfileId = ProfileId.DESKTOP

    @property
    def amplitude(self) -> float:
        return hypot(self.cosine, self.sine)

    @property
    def phase_radians(self) -> float:
        """A cos(2πf(t-origin) - phase), not a fitted additional parameter."""
        return atan2(self.sine, self.cosine)

    @property
    def period(self) -> float:
        return 1/self.frequency if self.frequency > 0. else NAN


@dataclass(frozen=True, slots=True)
class SpectralWindowResult:
    prepared: PreparedTimeSeries
    _frequencies: _ArrayStorage = field(repr=False)
    _ordinary: _ArrayStorage = field(repr=False)
    _weighted: _ArrayStorage = field(repr=False)

    @property
    def frequencies(self) -> np.ndarray:
        return self._frequencies.values

    @property
    def ordinary(self) -> np.ndarray:
        return self._ordinary.values

    @property
    def weighted(self) -> np.ndarray:
        return self._weighted.values


@dataclass(frozen=True, slots=True)
class PeriodogramPeak:
    index: int
    frequency: float
    period: float
    power: float
    fap: float


@dataclass(frozen=True, slots=True)
class SignificanceLevel:
    probability: float
    power: float


@dataclass(frozen=True, slots=True)
class PeriodogramResult:
    prepared: PreparedTimeSeries
    grid: FrequencyGrid
    _power: _ArrayStorage = field(repr=False)
    _fap: _ArrayStorage = field(repr=False)
    _status: _ArrayStorage = field(repr=False)
    window: SpectralWindowResult | None
    peaks: tuple[PeriodogramPeak, ...]
    significance_levels: tuple[SignificanceLevel, ...]
    best_model: PeriodicModel
    algorithm_profile: ProfileId = ProfileId.DESKTOP
    normalization: str = "standard_floating_mean_one_harmonic"
    fap_method: str = "Baluev_alias_free_search_0_to_max_frequency"

    @property
    def frequencies(self) -> np.ndarray:
        return self.grid.values

    @property
    def power(self) -> np.ndarray:
        return self._power.values

    @property
    def fap(self) -> np.ndarray:
        return self._fap.values

    @property
    def status(self) -> np.ndarray:
        return self._status.values

    @property
    def array_nbytes(self) -> int:
        size = self.prepared.array_nbytes + sum(len(x.data) for x in
                                                (self.grid._frequencies, self._power, self._fap, self._status))
        if self.window is not None:
            size += len(self.window._ordinary.data) + len(self.window._weighted.data)
        return size


@dataclass(frozen=True, slots=True)
class FoldedTimeSeries:
    prepared: PreparedTimeSeries
    period: float
    reference_mjd: float
    _phases: _ArrayStorage = field(repr=False)
    model: PeriodicModel | None = None
    _model_values: _ArrayStorage | None = field(default=None, repr=False)

    @property
    def phases(self) -> np.ndarray:
        return self._phases.values

    @property
    def source_indices(self) -> np.ndarray:
        return self.prepared.source_indices

    @property
    def model_values(self) -> np.ndarray | None:
        return self._model_values.values if self._model_values is not None else None


def _ordered_sum(values: np.ndarray) -> np.ndarray:
    """Sequential Float64 reduction along the sample axis on owned scratch."""
    np.add.accumulate(values, axis=-1, out=values)
    return values[..., -1].copy()


class _Sums:
    def __init__(self, p: PreparedTimeSeries, *, signal: bool):
        self.time = p.times - p.origin
        self.weights = p.weights
        self.weight_sum = float(_ordered_sum(self.weights.copy()))
        self.mean = self.variance = self.scale = 0.
        self.weighted_signal = None
        if signal:
            y = p.amplitudes
            self.scale = float(np.max(np.abs(y))) or 1.
            scaled = y / self.scale
            self.mean = float(_ordered_sum(self.weights * scaled / self.weight_sum))
            centered = scaled - self.mean
            # Same multiplication order used by the variance and all trials.
            self.weighted_signal = self.weights * centered
            self.variance = float(_ordered_sum(self.weighted_signal * centered))
            if np.all(y == y[0]):
                self.variance = 0.


def _angles(cycles: np.ndarray) -> np.ndarray:
    # IEEE remainder modulo 1 (nearest integer, ties to even); avoids large
    # trigonometric arguments and preserves the tagged negative-offset rule.
    return (cycles - np.rint(cycles)) * (2*pi)


class _TrialScratch:
    """Operation-owned workspaces; never attached to prepared inputs/results."""

    def __init__(self, trials: int, observations: int):
        shape = (trials, observations)
        self.work = np.empty(shape, dtype=np.float64)
        self.cosine = np.empty(shape, dtype=np.float64)
        self.sine = np.empty(shape, dtype=np.float64)

    def rows(self, trials: int):
        return self.work[:trials], self.cosine[:trials], self.sine[:trials]


def _product_sum(work, first, second, third=None):
    np.multiply(first, second, out=work)
    if third is not None:
        np.multiply(work, third, out=work)
    return _ordered_sum(work)


def _evaluate(sums: _Sums, frequencies: np.ndarray, *, fit: bool, window: bool,
              scratch: _TrialScratch | None = None):
    if scratch is None:
        scratch = _TrialScratch(frequencies.size, sums.time.size)
    work, cs, sn = scratch.rows(frequencies.size)
    # Preserve the original Float64 frequency*time, IEEE nearest-even
    # remainder and angle multiplication; use the cosine buffer for rint.
    np.multiply(frequencies[:, None], sums.time, out=work)
    np.rint(work, out=cs)
    np.subtract(work, cs, out=work)
    np.multiply(work, 2*pi, out=work)
    np.cos(work, out=cs)
    np.sin(work, out=sn)
    w = sums.weights
    c = _product_sum(work, cs, w)/sums.weight_sum
    s = _product_sum(work, sn, w)/sums.weight_sum
    ordinary = weighted = None
    if window:
        n = sums.time.size
        np.copyto(work, cs)
        uc = _ordered_sum(work)/n
        np.copyto(work, sn)
        us = _ordered_sum(work)/n
        ordinary = uc*uc + us*us
        weighted = c*c + s*s
    if not fit:
        return ordinary, weighted
    # Both windows have consumed the uncentered trig values. Center in
    # place, then reuse the phase buffer for each ordered moment.
    np.subtract(cs, c[:, None], out=cs)
    np.subtract(sn, s[:, None], out=sn)
    cc = _product_sum(work, w, cs, cs)
    ss = _product_sum(work, w, sn, sn)
    sc = _product_sum(work, w, cs, sn)
    # Reference arithmetic order: weight * centered scaled signal * trig.
    yc = _product_sum(work, sums.weighted_signal, cs)
    ys = _product_sum(work, sums.weighted_signal, sn)
    high = (cc+ss+np.hypot(cc-ss, 2*sc))/2
    det = cc*ss-sc*sc
    status = np.full(frequencies.size, TrialStatus.VALID, dtype=np.uint8)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        singular = ~((high>0)&(det>0)&(det/(high*high)>1e-12))
        a = (ss*yc-sc*ys)/det
        b = (cc*ys-sc*yc)/det
        power = (a*yc+b*ys)/sums.variance
        status[singular] = TrialStatus.SINGULAR
        bad = ~np.isfinite(power)|(power< -1e-10)|(power>1+1e-10)
        status[(status==0)&bad] = TrialStatus.INVALID_POWER
        cosine, sine = a*sums.scale, b*sums.scale
        offset = (sums.mean-a*c-b*s)*sums.scale
        bad_model = ~(np.isfinite(offset)&np.isfinite(cosine)&np.isfinite(sine))
        status[(status==0)&bad_model] = TrialStatus.INVALID_MODEL
        if not sums.variance>0 or not isfinite(sums.variance):
            status[:] = TrialStatus.UNDEFINED_VARIANCE
        status[frequencies==0.] = TrialStatus.ZERO_FREQUENCY
        power = np.clip(power,0.,1.)
        for row in (power, offset, cosine, sine):
            row[status!=0] = NAN
    return power, status, offset, cosine, sine, ordinary, weighted


def _block_size(count: int) -> int:
    return max(1, min(64, _BLOCK_CELLS//max(count,1)))


def _blocks(f: np.ndarray, count: int):
    block = _block_size(count)
    for start in range(0, f.size, block):
        yield slice(start,min(start+block,f.size))


def _validate_work(p, f):
    if f.size > MAX_FREQUENCIES or f.size*len(p)>MAX_WORK:
        raise ValueError("Grid exceeds reference trial or 250 million evaluation limit")
    if f.size:
        _validate_frequency(p, float(f.max()))


def fit_periodic_model(p: PreparedTimeSeries, frequency: float) -> PeriodicModel:
    _require_input(p)
    _validate_frequency(p, frequency)
    values = _evaluate(_Sums(p, signal=True), np.asarray([frequency], dtype=float), fit=True, window=False)
    power,status,offset,cosine,sine = (v[0] for v in values[:5])
    return PeriodicModel(p,float(frequency),p.origin,float(offset),float(cosine),float(sine),
                         float(power),TrialStatus(int(status)))


def spectral_window(p: PreparedTimeSeries, frequencies: FrequencyGrid | Sequence[float] | float) -> SpectralWindowResult:
    """Ordinary and effective-fit-weight window; valid for constant or singleton series."""
    if not len(p):
        raise ValueError("Window requires samples")
    storage = (frequencies._frequencies if isinstance(frequencies, FrequencyGrid)
               else _storage(np.atleast_1d(frequencies)))
    f = storage.values
    if not f.size or not np.isfinite(f).all() or (f<0.).any():
        raise ValueError("Window frequencies must be finite and nonnegative")
    _validate_work(p,f)
    sums = _Sums(p, signal=False)
    ordinary, weighted = np.empty(f.size),np.empty(f.size)
    scratch = _TrialScratch(min(f.size, _block_size(len(p))), len(p))
    for sl in _blocks(f,len(p)):
        ordinary[sl],weighted[sl] = _evaluate(sums,f[sl],fit=False,window=True,scratch=scratch)
    return SpectralWindowResult(p,storage,_storage(ordinary),_storage(weighted))


def _significance_factor(p: PreparedTimeSeries, maximum_frequency: float) -> tuple[float, float, float]:
    nh, nk = float(len(p))-1., float(len(p))-3.
    if nk<=1 or not p.variance_time>0 or not maximum_frequency>0:
        return nh,nk,NAN
    factor = sqrt(2/nh)*exp(lgamma(nh/2)-lgamma((nh-1)/2))*maximum_frequency*sqrt(4*pi*p.variance_time)
    return nh,nk,factor


def _probabilities(power, factor):
    nh,nk,sig = factor
    p = np.asarray(power,dtype=np.float64)
    result = np.full(p.shape,NAN)
    if isfinite(sig):
        valid = (p>0.)&(p<1.)
        with np.errstate(over="ignore",invalid="ignore",under="ignore"):
            log = np.log1p(-p[valid])
            single = np.exp(.5*nk*log)
            tau = sig*np.exp(.5*(nk-1)*log)*np.sqrt(.5*nh*p[valid])
            result[valid] = -np.expm1(-tau)+single*np.exp(-tau)
        result[p==0.] = 1.
        result[p==1.] = 0.
    return float(result) if result.ndim==0 else result


def false_alarm_probability(p: PreparedTimeSeries, power: ArrayLike, maximum_frequency: float) -> float | np.ndarray:
    """Approximate Baluev search-wide FAP for 0..fmax, unavailable for N<5.

    Not a probability that a physical periodic signal exists. Invalid powers
    or unavailable significance yield NaN, following tagged behavior.
    """
    return _probabilities(power,_significance_factor(p,maximum_frequency))


def false_alarm_level(p: PreparedTimeSeries, probability: float, maximum_frequency: float) -> float:
    return _level_from_factor(probability, _significance_factor(p,maximum_frequency))


def _level_from_factor(probability: float, factor: tuple[float, float, float]) -> float:
    if not 0.<probability<1. or not isfinite(factor[-1]):
        return NAN
    lo,hi=0.,1.
    for _ in range(64):
        mid=(lo+hi)/2
        if _probabilities(mid,factor)>probability:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def rank_periodogram_peaks(frequencies: ArrayLike, powers: ArrayLike, fap: ArrayLike | None = None, *, max_count: int | None = None) -> tuple[PeriodogramPeak, ...]:
    """First bin of each strict local maximum plateau, endpoints and NaN gaps included."""
    f,p = np.asarray(frequencies,dtype=float),np.asarray(powers,dtype=float)
    probabilities = np.full(p.shape,NAN) if fap is None else np.asarray(fap,dtype=float)
    if (p.ndim!=1 or f.shape!=p.shape or probabilities.shape!=p.shape
            or not np.isfinite(f).all() or (f<=0.).any() or not (np.diff(f)>0.).all()):
        raise ValueError("Invalid peak frequency, power or FAP arrays")
    if max_count is not None and (not isinstance(max_count,Integral) or isinstance(max_count,(bool,np.bool_)) or max_count<0):
        raise ValueError("max_count must be a nonnegative integer or None")
    if not p.size or max_count == 0:
        return ()
    # Exact equal-power runs (including +/-0). Nonfinite runs cannot be
    # peaks and break comparisons on either side. Use the first bin of
    # each run, then stable descending-power order, just like Python sort.
    changes = np.empty(p.size+1, dtype=bool)
    changes[0] = changes[-1] = True
    np.not_equal(p[1:], p[:-1], out=changes[1:-1])
    boundaries = np.flatnonzero(changes)
    starts, ends = boundaries[:-1], boundaries[1:]
    finite = np.isfinite(p)
    left = np.empty(p.size, dtype=bool)
    left[0] = True
    left[1:] = ~finite[:-1] | (p[1:] > p[:-1])
    # Index the right-hand comparisons by the exclusive plateau end.
    right = np.empty(p.size+1, dtype=bool)
    right[-1] = True
    right[1:-1] = ~finite[1:] | (p[:-1] > p[1:])
    peaks = starts[finite[starts] & left[starts] & right[ends]]
    # The run-detection buffers are no longer needed. In particular, do
    # not keep them alive while allocating potentially many result records.
    del changes, boundaries, starts, ends, finite, left, right
    order = np.argsort(-p[peaks], kind="stable")[:max_count]
    ranked = peaks[order]
    del order, peaks
    return tuple(PeriodogramPeak(int(j),float(f[j]),float(1/f[j]),float(p[j]),float(probabilities[j]))
                 for j in ranked)


def _scan_trials(p: PreparedTimeSeries, f: np.ndarray, include_window: bool):
    sums = _Sums(p,signal=True)
    if not sums.variance>0 or not isfinite(sums.variance):
        raise ValueError("Constant or numerically undefined signal variance; GLS normalization unavailable")
    power,status=np.empty(f.size),np.empty(f.size,dtype=np.uint8)
    ordinary,weighted=(np.empty(f.size),np.empty(f.size)) if include_window else (None,None)
    scratch = _TrialScratch(min(f.size, _block_size(len(p))), len(p))
    for sl in _blocks(f,len(p)):
        a,b,_,_,_,c,d = _evaluate(sums,f[sl],fit=True,window=include_window,scratch=scratch)
        power[sl],status[sl]=a,b
        if include_window:
            ordinary[sl],weighted[sl]=c,d
    return power,status,ordinary,weighted


def generalized_lomb_scargle(p: PreparedTimeSeries, grid: FrequencyGrid, *,
                             include_window: bool = True,
                             probabilities: Iterable[float] = DEFAULT_PROBABILITIES,
                             max_peaks: int | None = None) -> PeriodogramResult:
    """Tagged one-harmonic floating-mean GLS, standard normalization."""
    _require_input(p)
    if not isinstance(grid,FrequencyGrid):
        raise TypeError("Use FrequencyGrid.from_bounds/from_frequencies or make_frequency_grid")
    f = grid.values
    _validate_work(p,f)
    power,status,ordinary,weighted = _scan_trials(p,f,include_window)
    factor = _significance_factor(p,grid.maximum)
    faps=_probabilities(power,factor)
    levels=tuple(SignificanceLevel(float(q),_level_from_factor(float(q),factor)) for q in probabilities)
    ranked=rank_periodogram_peaks(f,power,faps,max_count=max_peaks)
    if not np.isfinite(power).any():
        raise ValueError("All trial fits are singular or undefined")
    best=fit_periodic_model(p,float(f[np.nanargmax(power)]))
    window=SpectralWindowResult(p,grid._frequencies,_storage(ordinary),_storage(weighted)) if include_window else None
    return PeriodogramResult(p,grid,_storage(power),_storage(faps),_storage(status,np.uint8),
                             window,ranked,levels,best)


def evaluate_periodic_model(model: PeriodicModel, *, times: ArrayLike | None = None,
                            phases: ArrayLike | None = None, reference_mjd: float | None = None) -> float | np.ndarray:
    """Evaluate at timestamps or caller phases with explicit reference MJD."""
    if (times is None)==(phases is None):
        raise ValueError("Specify timestamps or phases, not both")
    if times is not None:
        if reference_mjd is not None:
            raise ValueError("Reference MJD applies only to phase evaluation")
        cycles=(np.asarray(times,dtype=float)-model.origin)*model.frequency
    else:
        if reference_mjd is None or not isfinite(reference_mjd):
            raise ValueError("Phase model evaluation requires finite reference MJD")
        cycles=np.asarray(phases,dtype=float)+(reference_mjd-model.origin)*model.frequency
    if not np.isfinite(cycles).all():
        raise ValueError("Nonfinite model coordinates")
    a=_angles(cycles)
    result=model.offset+model.cosine*np.cos(a)+model.sine*np.sin(a)
    return float(result) if np.ndim(result)==0 else result


def phase_fold(p: PreparedTimeSeries, period: float, reference_mjd: float, *, fit_model: bool = False) -> FoldedTimeSeries:
    """Fold prepared membership in stable source order; optional tagged model fit."""
    if not isfinite(period) or period<=0 or not isfinite(reference_mjd):
        raise ValueError("Invalid period or reference MJD")
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        cycles=(p.times-reference_mjd)/period
    if not np.isfinite(cycles).all() or (np.abs(cycles)>MAX_CYCLES).any():
        raise ValueError("Phase offset exceeds supported precision (1e12 cycles)")
    phases=cycles-np.floor(cycles)
    phases[phases>=1.]=0.
    model=fit_periodic_model(p,1/period) if fit_model else None
    model_values=(_storage(evaluate_periodic_model(model,phases=phases,reference_mjd=reference_mjd))
                  if model is not None else None)
    return FoldedTimeSeries(p,float(period),float(reference_mjd),_storage(phases),model,model_values)
