"""Native, unresampled profile measurements shared with uncertainty replicas."""

from math import nan
from typing import NamedTuple

import numpy as np

EMISSION_THRESHOLD_SIGMA = 5


class Profile(NamedTuple):
    centroid: float
    fwhm: float
    peak_velocity: float
    peak_flux: float
    peak_channel: int | None
    status: str


class ProfileBatch(NamedTuple):
    centroid: np.ndarray
    fwhm: np.ndarray
    peak_velocity: np.ndarray
    peak_flux: np.ndarray
    peak_channel: np.ndarray
    status: np.ndarray


def _native(values):
    if type(values) is np.ndarray or (
        isinstance(values, (tuple, list)) and all(type(v) is np.ndarray for v in values)
    ):
        return np.asarray(values, float)
    return np.ma.asarray(values, dtype=float).filled(nan)


def measure_profiles(axis, rows, rms, polarization, *, first_channel=1):
    """Measure rows on a shared axis or individual native velocity axes (km/s).

    Supply one post-processing RMS per row or a scalar, in the sample unit.
    Keep missing samples in place. Peak channels are one-based in the input
    spectrum given the first channel of the slice, or -1 on rejection.
    Unavailable values are NaN. Peak flux remains available on rejection.
    """
    x = _native(axis)
    y = _native(rows)
    if y.ndim != 2 or x.shape not in (y.shape, y.shape[1:]):
        raise ValueError("Expected native axes matching (row, channel) samples")
    d = np.diff(x)
    if not np.isfinite(x).all() or not np.all(
        (d > 0).all(axis=-1) | (d < 0).all(axis=-1)
    ):
        raise ValueError("Expected a finite monotone native axis")
    if polarization not in ("I", "V", "LHC", "RHC"):
        raise ValueError("Unknown polarization")
    if type(first_channel) is not int or first_channel < 1:
        raise ValueError("Expected a one-based first channel")
    noise = np.broadcast_to(_native(rms), (len(y),))
    if not x.size:
        return ProfileBatch(
            *(np.full(len(y), nan) for _ in range(4)),
            np.full(len(y), -1),
            np.full(len(y), "unavailable"),
        )
    return _measure(
        x, y, noise, polarization == "V", report=True, first_channel=first_channel
    )


def measure_profile(axis, samples, rms, polarization, *, first_channel=1):
    """As measure_profiles for one spectrum. A rejected peak channel is None."""
    batch = measure_profiles(
        axis,
        _native(samples)[None, :],
        rms,
        polarization,
        first_channel=first_channel,
    )
    channel = int(batch.peak_channel[0])
    return Profile(
        *(float(v[0]) for v in batch[:4]),
        channel if channel >= 0 else None,
        str(batch.status[0]),
    )


def feature_diagnostics(axis, samples):
    """Ungated Desktop diagnostics for comparison, including zero and negative peaks."""
    x = _native(axis)
    y = _native(samples)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Expected a native spectrum")
    if not len(x):
        return nan, nan, nan
    c, w, k, *_ = _measure(x, y[None, :], 0.0, True, raw=True)
    return c[0], w[0], x[k[0]] if k[0] >= 0 else nan


def _measure(x, y, rms, signed, *, report=False, first_channel=1, raw=False):
    """Shared kernel. Replicas skip text and reuse their validated axis."""
    n, m = y.shape
    valid = np.isfinite(y)
    safe = np.where(valid, y, -np.inf)
    descending = x[..., 0] > x[..., -1]
    if x.ndim == 1:
        k = m - 1 - safe[:, ::-1].argmax(1) if descending else safe.argmax(1)
    else:
        k = np.where(descending, m - 1 - safe[:, ::-1].argmax(1), safe.argmax(1))
    i = np.arange(n)
    height = safe[i, k]
    available = np.isfinite(height)
    good_rms = np.isfinite(rms) & (rms >= 0)
    if signed:
        below = False
        # Preserve RT4-069's signed test even for a nonphysical -inf.
        zero = (height == 0) & ~(y < 0).any(1)
    else:
        below = height < EMISSION_THRESHOLD_SIGMA * rms
        zero = height == 0
    detect = available if raw else available & good_rms & ~(below | zero)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        d = abs(np.diff(x))

        def total(a):
            if m == 1:
                return np.full(n, nan)
            return np.add.accumulate(d * (a[:, :-1] + a[:, 1:]) / 2, axis=1)[:, -1]

        area = total(y)
        c = total(y * x) / area
        c[~(detect & np.isfinite(c) & np.isfinite(area))] = nan
        positions = np.arange(m)
        stop = (y <= height[:, None] / 2) | ~valid

        def crossing(step):
            if step > 0:
                outside = stop & (positions > k[:, None])
                j = outside.argmax(1)
            else:
                outside = stop & (positions < k[:, None])
                j = m - 1 - outside[:, ::-1].argmax(1)
            h = np.clip(j - step, 0, m - 1)
            low = y[i, j]
            high = y[i, h]
            inner, outer = (x[h], x[j]) if x.ndim == 1 else (x[i, h], x[i, j])
            value = inner + (height / 2 - high) / (low - high) * (outer - inner)
            value = np.where(low == height / 2, outer, value)
            return np.where(
                detect & (height > 0) & outside[i, j] & valid[i, j], value, nan
            )

        left, right = crossing(-1), crossing(1)
        if x.ndim == 1 and descending:
            left, right = right, left
        width = abs(right - left)
        width[~np.isfinite(width)] = nan
    if report:
        status = np.select(
            [~available, ~good_rms, below, zero],
            [
                "unavailable",
                "missing_rms",
                f"below_{EMISSION_THRESHOLD_SIGMA}sigma",
                "zero_signal",
            ],
            default="signed_v" if signed else "detected",
        )
        return ProfileBatch(
            c,
            width,
            np.where(detect, x[k] if x.ndim == 1 else x[i, k], nan),
            np.where(available, height, nan),
            np.where(detect, k + first_channel, -1),
            status,
        )
    return (
        c,
        width,
        np.where(detect, k, -1),
        area,
        detect & ~np.isfinite(left),
        detect & ~np.isfinite(right),
    )
