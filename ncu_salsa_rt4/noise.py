"""Named RT4 noise estimators and explicit native channel selections."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from operator import index

import numpy as np

CLIPPED_NOISE = "mad3x5_pooled_within_region_std_v1"
POOLED_NOISE = "pooled_within_region_std_v1"
LEGACY_SALSA_FITS_RMS = "salsa_fits_about_zero_nominal_n_minus_1_v1"
LEGACY_DESKTOP_RMS = "desktop_about_zero_n_minus_1_v1"
LEGACY_REDUCTION_EDGE_RMS = "ssddr_edge_about_zero_n_v1"
RESIDUAL_RMS = "ssddr_residual_about_zero_n_v1"

SALSA_FITS_POLICY = "salsa_fits_edges_25_300_v1"
SSDDR_EDGE_POLICY = "ssddr_reduction_edges_20_400_min_1024_v1"
DESKTOP_WINDOW_POLICY = "rt4svpp_native_noise_windows_v1"

_UNAVAILABLE = float("nan")
_TINY = np.finfo(np.float64).tiny


@dataclass(frozen=True, slots=True)
class RegionalMoments:
    count: int
    mean: float
    centered_sum_squares: float

    @property
    def variance(self) -> float:
        return self.centered_sum_squares / (self.count - 1) if self.count > 1 else _UNAVAILABLE


@dataclass(frozen=True, slots=True)
class NoiseEstimate:
    noise_std: float
    count: int
    degrees_of_freedom: int
    regions: tuple[RegionalMoments, ...]
    estimator: str = POOLED_NOISE


def _normalized_regions(regions, count):
    try:
        # Keep caller order for deterministic accumulation and diagnostics.
        regions = tuple((index(start), index(stop)) for start, stop in regions)
    except (TypeError, ValueError):
        return ()
    if not regions or any(not 0 <= start < stop <= count for start, stop in regions):
        return ()
    ordered = sorted(regions)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        return ()
    return regions


def _center(window):
    # Shift before taking the mean to retain fluctuations near a large baseline.
    offsets = window - window[0]
    offset_mean = offsets.mean(dtype=np.float64)
    offsets -= offset_mean
    return offsets, float(window[0] + offset_mean)


def pooled_noise(samples, regions, *, diagnostics=False) -> float | NoiseEstimate:
    """Estimate pooled noise in zero-based half-open regions on one native row.

    An invalid selection, selected nonfinite value, or nonrepresentable new
    standard deviation yields NaN. Zero is a valid result. Diagnostic mode
    returns selected counts and per-region moments where they are defined.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or samples.dtype.kind not in "iuf":
        raise TypeError("Noise estimation requires one row of real scalar samples.")
    windows = _normalized_regions(regions, samples.size)
    count = sum(stop - start for start, stop in windows)
    degrees = count - len(windows)
    if not windows:
        return NoiseEstimate(_UNAVAILABLE, count, degrees, ()) if diagnostics else _UNAVAILABLE

    squared = 0.
    moments = [] if diagnostics else None
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for start, stop in windows:
            window = np.asarray(samples[start:stop], dtype=np.float64)
            centered, mean = _center(window)
            ss = float(np.dot(centered, centered))
            squared += ss
            if diagnostics:
                moments.append(RegionalMoments(stop - start, mean, ss))

        if degrees <= 0:
            value = _UNAVAILABLE
        elif squared >= _TINY and isfinite(squared):
            value = sqrt(squared) / sqrt(degrees)
        else:
            # Slow path for floating-point extremes. Scale each region by a
            # binary exponent, then merge norms with hypot across regions.
            # Normalize by sqrt(df) before rescaling to avoid overflowing SS.
            value = 0.
            divisor = sqrt(degrees)
            for i, (start, stop) in enumerate(windows):
                window = np.asarray(samples[start:stop], dtype=np.float64)
                magnitude = float(np.max(np.abs(window)))
                if not isfinite(magnitude):
                    value = _UNAVAILABLE
                    if diagnostics:
                        moments[i] = RegionalMoments(stop - start, _UNAVAILABLE, _UNAVAILABLE)
                    continue
                _, exponent = np.frexp(magnitude)
                centered, mean = _center(np.ldexp(window, -exponent))
                norm = sqrt(float(np.dot(centered, centered)))
                contribution = float(np.ldexp(norm / divisor, exponent))
                if not np.isnan(value):
                    value = hypot(value, contribution)
                if diagnostics:
                    moments[i] = RegionalMoments(stop - start, float(np.ldexp(mean, exponent)),
                                                 float(np.ldexp(norm * norm, 2 * exponent)))
    if not isfinite(value):
        value = _UNAVAILABLE
    return NoiseEstimate(value, count, degrees, tuple(moments)) if diagnostics else value


def salsa_fits_regions(count):
    """Existing Python [25:300] and [-300:-25] slices, resolved to indices."""
    return ((25, min(count, 300)), (max(0, count - 300), count - 25))


def reduced_regions(count):
    """Both ordered FITS slices must fit in full without overlap."""
    return salsa_fits_regions(count) if count >= 600 else ()


def ssddr_edge_regions(count):
    """Reduction uses [20:400] and [-400:-20] from 1,024 channels onward."""
    return ((20, 400), (count - 400, count - 20)) if count >= 1024 else ()


def desktop_default_regions(count):
    """Default or scaled Desktop windows as zero-based half-open indices."""
    if count < 2:
        return ()
    if count >= 1948:
        return ((99, 400), (1647, 1948))
    first = max(1, count * 100 // 2048)
    last = min(count // 2, max(first, count * 400 // 2048))
    return ((first - 1, last), (count - last, count + 1 - first))


def validate_fits_estimator(estimator):
    if estimator not in (CLIPPED_NOISE, POOLED_NOISE, LEGACY_SALSA_FITS_RMS):
        raise ValueError(f"Unknown SALSA FITS noise estimator: {estimator!r}")


def fits_noise(samples, *, estimator=CLIPPED_NOISE):
    """Estimate on the decoded, masked SALSA FITS sample row."""
    if estimator == CLIPPED_NOISE:
        return clipped_noise(samples, reduced_regions(len(samples)))
    if estimator == POOLED_NOISE:
        return pooled_noise(samples, salsa_fits_regions(len(samples)))
    validate_fits_estimator(estimator)
    # Native-dtype square/reduction and nominal denominator are historical.
    first, second = samples[25:300], samples[-300:-25]
    total = 0.0
    total += np.sum(first * first)
    total += np.sum(second * second)
    return np.sqrt(total / 549.0)


def desktop_noise(samples, count=None, *, estimator=POOLED_NOISE):
    """Desktop region policy applied to a caller's decoded sample row."""
    count = len(samples) if count is None else count
    regions = desktop_default_regions(count)
    if estimator == POOLED_NOISE:
        return pooled_noise(samples, regions) if count <= len(samples) else _UNAVAILABLE
    if estimator != LEGACY_DESKTOP_RMS:
        raise ValueError(f"Unknown Desktop noise estimator: {estimator!r}")
    if not regions:
        return _UNAVAILABLE
    values = [float(value) for start, stop in regions for value in samples[start:stop]]
    if not all(map(isfinite, values)):
        return _UNAVAILABLE
    denominator = len(values) - 1
    total = sum(value * value for value in values)
    if isfinite(total):
        return sqrt(total / denominator)
    divisor = sqrt(denominator)
    return hypot(*(value / divisor for value in values))


def reduction_noise(samples, *, estimator=POOLED_NOISE, diagnostics=False):
    """Estimate reduction edge noise with the established SSDDR region policy."""
    samples = np.asarray(samples)
    regions = ssddr_edge_regions(len(samples))
    if estimator == POOLED_NOISE:
        return pooled_noise(samples, regions, diagnostics=diagnostics)
    if estimator != LEGACY_REDUCTION_EDGE_RMS or diagnostics:
        raise ValueError(f"Unsupported reduction noise contract: {estimator!r}")
    if not regions:
        return -1
    squared_sum = 0.0
    count = 0.0
    for start, stop in regions:
        window = samples[start:stop]
        squared_sum += np.sum(window * window)
        count += stop - start
    return np.sqrt((1.0 / count) * squared_sum)


@dataclass(frozen=True, slots=True)
class ClipRegion:
    start: int
    stop: int
    initial: int
    nonfinite: int
    retained: int
    rejected: int
    iterations: int


@dataclass(frozen=True, slots=True)
class ClippedEstimate:
    noise_std: float
    regions: tuple[ClipRegion, ...]
    degrees_of_freedom: int
    estimator: str = CLIPPED_NOISE
    threshold: float = 3.0
    max_iterations: int = 5


def clipped_noise(samples, regions, *, diagnostics=False):
    """Clip each disjoint native window independently, then pool residuals.

    Indices are zero-based, stop exclusive. Nonfinite samples count towards
    rejections. An empty region or no residual degrees of freedom gives NaN.
    At zero MAD only values equal to the current median survive.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or samples.dtype.kind not in "iuf":
        raise TypeError("Noise estimation requires one row of real scalar samples.")
    windows = _normalized_regions(regions, len(samples))
    stats, retained, packed = [], [], []
    count = 0
    with np.errstate(under="ignore", over="ignore"):
        for start, stop in windows:
            row = np.asarray(samples[start:stop], dtype=np.float64)
            accepted = row[np.isfinite(row)]
            missing = row.size - accepted.size
            iterations = 0
            while accepted.size and iterations < 5:
                iterations += 1
                # A binary scale protects even the median of two near-maxima.
                exponent = int(np.frexp(np.max(np.abs(accepted)))[1])
                scaled = np.ldexp(accepted, -exponent)
                deviations = np.abs(scaled - _finite_median(scaled))
                limit = 3.0 * (1.482602218505602 * _finite_median(deviations))
                keep = deviations <= limit
                if keep.all():
                    break
                accepted = accepted[keep]
            stats.append(ClipRegion(start, stop, row.size, missing, accepted.size,
                                    row.size - accepted.size, iterations))
            retained.append(accepted)
            packed.append((count, count + accepted.size))
            count += accepted.size
    value = pooled_noise(np.concatenate(retained), packed) if windows else _UNAVAILABLE
    if diagnostics:
        return ClippedEstimate(value, tuple(stats), count - len(windows))
    return value


def _finite_median(row):
    """Finite, nonempty float64 row. Keep the order used for pooling."""
    mid = row.size // 2
    if row.size % 2:
        return np.partition(row, mid)[mid]
    part = np.partition(row, (mid-1, mid))
    return (part[mid-1] + part[mid]) * .5


def _clip_masks(rows):
    """Clip a bounded block of equal-width regions, keeping native indices."""
    keep = np.isfinite(rows)
    passes = np.zeros(len(rows), dtype=int)
    missing = rows.shape[1] - keep.sum(axis=1)
    active = np.flatnonzero(missing < rows.shape[1])
    for _ in range(5):
        if not active.size:
            break
        passes[active] += 1
        mask = keep[active]
        x = rows[active]
        x[~mask] = 0.
        exponents = np.frexp(np.abs(x).max(axis=1))[1]
        np.ldexp(x, -exponents[:, None], out=x)
        x[~mask] = np.inf
        # Rejected samples sort to the right. Central ranks depend on the
        # current count in each window, even within a single FITS batch.
        count = mask.sum(axis=1)
        idx = np.arange(len(count))
        lower, upper = (count-1)//2, count//2

        def median(values):
            ordered = np.sort(values, axis=1)
            return ((ordered[idx, lower] + ordered[idx, upper]) * .5)[:, None]

        distance = np.abs(x - median(x))
        accepted = distance <= 3. * (1.482602218505602 * median(distance))
        keep[active] = accepted
        active = active[np.any(mask != accepted, axis=1) & np.any(accepted, axis=1)]
    return keep, missing, passes


def _clipped_batch(samples, windows):
    """Private FITS block with two validated, equal-length native windows."""
    n = len(samples)
    width = windows[0][1] - windows[0][0]
    rows = np.empty((n * 2, width), dtype=np.float64)
    for k, (start, stop) in enumerate(windows):
        rows[k::2] = [row[start:stop] for row in samples]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        keep, missing, passes = _clip_masks(rows)
        counts = keep.sum(axis=1)
        # Group by retained length for exactly the scalar reduction order.
        # Compact in input order, never in the order of the medians.
        squares = np.zeros(n*2)
        for size in np.unique(counts):
            if not size:
                continue
            indices = np.flatnonzero(counts == size)
            values = rows[indices][keep[indices]].reshape(len(indices), size)
            values -= values[:, :1]
            values -= values.mean(axis=1, keepdims=True)
            squares[indices] = np.vecdot(values, values)
        pooled = squares[::2] + squares[1::2]
    result = []
    for i, ss in enumerate(pooled):
        left, right = 2*i, 2*i+1
        df = int(counts[left] + counts[right]) - 2
        if not counts[left] or not counts[right] or df <= 0 or ss < _TINY or not isfinite(ss):
            result.append(clipped_noise(samples[i], windows, diagnostics=True))
            continue
        regions = tuple(ClipRegion(a, b, width, int(missing[j]), int(counts[j]),
                                   width-int(counts[j]), int(passes[j]))
                        for j, (a, b) in enumerate(windows, left))
        result.append(ClippedEstimate(sqrt(ss)/sqrt(df), regions, df))
    return result
