"""Experimental native profile errors. All supplied rows retain their native slots.

RMS is the measured, post-processing regional RMS. Conditioning on the fitted
baseline excludes baseline estimation and velocity calibration uncertainty.
"""

from dataclasses import dataclass
from hashlib import blake2b
from math import copysign, inf, isfinite, nan, sqrt
from statistics import NormalDist

import numpy as np

from .integration_noise import IntegrationModel, ModelChoice, Taper, select_model
from .noise import _clip_masks

ANALYTIC = "delta_fieller_v1"
PERTURB = "observed_perturbation_v1"
BLOCK = "moving_block_v1"
PARAMETRIC = "latent_gaussian_noise_v1"
LEVELS = (0.6827, 0.9545)


@dataclass(frozen=True)
class Interval:
    value: float
    status: str
    lower: float = nan
    upper: float = nan
    valid: int = 0
    sigma: float = nan


@dataclass(frozen=True)
class Centroid:
    area: float
    area_error: float
    sigma: float
    kind: str
    # Inclusive bounds, including infinite endpoints for rays.
    sets: tuple[tuple[float, float], ...]
    var_moment: float
    covariance: float


@dataclass(frozen=True)
class ProfileResult:
    centroid: Interval
    fwhm: Interval
    peak: Interval
    analytical: Centroid
    model: ModelChoice
    method: str
    level: float
    seed: int
    draws: int
    detections: int
    missing_left: int
    missing_right: int
    invalid_samples: int
    reversed_area: int
    # Conditional masses in physical velocity order. Indices refer to input slice.
    probabilities: tuple[tuple[int, float], ...]
    peak_set: tuple[int, ...]
    retention: float
    adjacent: float
    block_length: int
    block_starts: int
    observation_id: str
    polarization: str
    rms: float
    signal: str
    noise_estimator: str

    @property
    def valid_fractions(self):
        return tuple(
            v.valid / self.draws if self.draws else nan
            for v in (self.centroid, self.fwhm, self.peak)
        )

    @property
    def modal_peak_index(self):
        return self.peak_set[0] if self.peak_set else None

    @property
    def detection_fraction(self):
        return self.detections / self.draws if self.draws else nan

    @property
    def interpretation(self):
        return (
            "conditional_on_detection_and_validity"
            if self.draws
            else "unconditional_gaussian_moments"
        )


def measure(axis, rows, rms, signed=False):
    """Same estimator for the observation and every replica. Rows are (draw, channel)."""
    x = np.asarray(axis, float)
    y = np.asarray(rows, float)
    n, m = y.shape
    valid = np.isfinite(y)
    safe = np.where(valid, y, -np.inf)
    k = safe.argmax(1) if x[0] <= x[-1] else m - 1 - safe[:, ::-1].argmax(1)
    i = np.arange(n)
    height = safe[i, k]
    detect = np.isfinite(height) & np.isfinite(rms) & (rms >= 0)
    if signed:
        detect &= (height != 0) | (y < 0).any(1)
    else:
        detect &= (height > 0) & (height >= 5 * rms)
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
            value = x[h] + (height / 2 - high) / (low - high) * (x[j] - x[h])
            value = np.where(low == height / 2, x[j], value)
            return np.where(
                detect & (height > 0) & outside[i, j] & valid[i, j], value, nan
            )

        left, right = crossing(-1), crossing(1)
        if x[0] > x[-1]:
            left, right = right, left
        width = abs(right - left)
        width[~np.isfinite(width)] = nan
    return (
        c,
        width,
        np.where(detect, k, -1),
        area,
        detect & ~np.isfinite(left),
        detect & ~np.isfinite(right),
    )


def fieller(a, b, c):
    """Solve a*t² + 2*b*t + c <= 0, including linear and point cases."""
    if not all(map(isfinite, (a, b, c))):
        return "unavailable", ()
    scale = max(abs(a), abs(b), abs(c), 1e-300)
    a, b, c = a / scale, b / scale, c / scale
    all_real = ("all_real", ((-inf, inf),))
    empty = ("empty", ())
    if not a:
        if not b:
            return all_real if c <= 0 else empty
        root = -c / (2 * b)
        return "ray", ((-inf, root),) if b > 0 else ((root, inf),)
    disc = b * b - a * c
    if disc < 0:
        return all_real if a < 0 else empty
    if not disc:
        return all_real if a < 0 else ("bounded", ((-b / a, -b / a),))
    q = -b - copysign(sqrt(disc), b)
    lower, upper = sorted((q / a, c / q))
    if a > 0:
        return "bounded", ((lower, upper),)
    return "disconnected", ((-inf, lower), (upper, inf))


def moments(x, area, center, rms, hanning, mask, z, *, numerator=nan):
    if not isfinite(area) or not isfinite(rms) or rms < 0:
        return Centroid(area, nan, nan, "unavailable", (), nan, nan)
    half = abs(np.diff(x)) / 2
    w = np.zeros_like(x, dtype=float)
    w[:-1] = half
    w[1:] += half
    w[mask] = 0

    # Factor C via the padded full-rate FIR. This never smooths the signal.
    def factor(u):
        return rms * (np.convolve(u, [1, 2, 1]) / sqrt(6) if hanning else u)

    a = factor(w)
    b = factor(w * x)
    va = a @ a
    error = sqrt(va)
    if not isfinite(center):
        if area == 0 and isfinite(numerator):
            kind, sets = fieller(
                -z * z * va, z * z * (a @ b), numerator**2 - z * z * (b @ b)
            )
            return Centroid(area, error, nan, kind, sets, b @ b, a @ b)
        return Centroid(area, error, nan, "unavailable", (), b @ b, a @ b)
    # Write candidate velocity as center + t before solving the inequality.
    g = factor(w * (x - center))
    vg = g @ g
    kind, sets = fieller(area**2 - z * z * va, z * z * (a @ g), -z * z * vg)
    return Centroid(
        area,
        error,
        sqrt(vg) / abs(area),
        kind,
        tuple((center + lo, center + hi) for lo, hi in sets),
        b @ b,
        a @ b,
    )


def gaussian(rng, n, m, hanning):
    z = rng.standard_normal((n, m + 2 if hanning else m))
    if not hanning:
        return z
    return (z[:, :-2] + 2 * z[:, 1:-1] + z[:, 2:]) / sqrt(6)


def blocks(regions, length):
    """One row per line-free window. Mark excluded slots NaN before calling."""
    if type(length) is not int or length < 1:
        raise ValueError("Invalid block length")
    parts = []
    for region in regions:
        x = np.ma.asarray(region, dtype=float).filled(nan)
        if x.ndim != 1 or x.size < length:
            continue
        good = _clip_masks(x[None, :])[0][0] & np.isfinite(x)
        if good.any():
            r = np.where(good, x - x[good].mean(), nan)
            windows = np.lib.stride_tricks.sliding_window_view(r, length)
            parts.append(windows[np.isfinite(windows).all(1)])
    return np.concatenate(parts) if parts else np.empty((0, length))


def stream(seed, identity, pol):
    key = f"{seed}:{pol}:{identity}".encode()
    return np.random.default_rng(
        int.from_bytes(blake2b(key, digest_size=16).digest(), "little")
    )


def profile_uncertainty(
    axis,
    samples,
    rms,
    polarization,
    *,
    observation_id,
    method,
    model=IntegrationModel.AUTO,
    provenance=Taper.UNKNOWN,
    declared=False,
    deterministic=None,
    level=0.6827,
    draws=0,
    seed=0,
    latent=None,
    signal=None,
    regions=(),
    block_length=0,
    noise_estimator="supplied_post_reduction_rms",
    progress=None,
):
    """One selected native slice. Return false from progress(done,total) to cancel.

    The analytical method reports Fieller bounds with a local delta sigma.
    Perturbation conditions on the measured row. Supply an independent or
    estimated signal explicitly for a parametric bootstrap. BLOCK takes
    separate line-free regions with rejected/deterministic slots set to NaN.
    """
    x = np.asarray(axis, float)
    y = np.ma.asarray(samples, dtype=float).filled(nan)
    if (
        x.ndim != 1
        or not x.size
        or x.shape != y.shape
        or not np.isfinite(x).all()
        or not ((np.diff(x) > 0).all() or (np.diff(x) < 0).all())
    ):
        raise ValueError("Expected one nonempty monotone native slice")
    mask = (
        np.zeros(x.size, bool) if deterministic is None else np.asarray(deterministic)
    )
    if mask.dtype != bool or mask.shape != x.shape:
        raise ValueError("Expected native deterministic mask")
    if (
        method not in (ANALYTIC, PERTURB, PARAMETRIC, BLOCK)
        or polarization not in ("I", "V", "LHC", "RHC")
        or not isinstance(observation_id, str)
        or not observation_id
        or level not in LEVELS
        or type(seed) is not int
        or not 0 <= seed < 2**64
        or type(draws) is not int
        or not (draws == 0 if method == ANALYTIC else 32 <= draws <= 10000)
    ):
        raise ValueError("Invalid profile request")
    if (method == PARAMETRIC and latent is None) or (
        latent is not None and (method not in (PARAMETRIC, BLOCK) or not signal)
    ):
        raise ValueError("Name and supply the latent signal")
    base = y if latent is None else np.asarray(latent, float)
    if base.shape != y.shape or not np.array_equal(np.isfinite(base), np.isfinite(y)):
        raise ValueError("Signal must preserve native gaps")
    if latent is None:
        signal = "observed"
    base = np.where(mask, y, base)
    choice = select_model(model, provenance, declared=declared)
    hann = choice.effective == IntegrationModel.HANNING_SINGLE_PASS
    signed = polarization == "V"
    c, w, k, a, *_ = measure(x, y[None, :], rms, signed)
    p = x[k[0]] if k[0] >= 0 else nan
    z = NormalDist().inv_cdf((1 + level) / 2)
    numerator = nan
    if a[0] == 0 and k[0] >= 0:
        product = x * y
        numerator = np.add.accumulate(
            abs(np.diff(x)) * (product[1:] + product[:-1]) / 2
        )[-1]
    info = moments(x, a[0], c[0], rms, hann, mask, z, numerator=numerator)
    bank = blocks(regions, block_length) if method == BLOCK else ()
    if method != BLOCK and block_length:
        raise ValueError("Only BLOCK accepts a block length")
    count = left = right = reverse = 0
    probabilities = peak_set = ()
    retain = adjacent = nan

    def result(ci, wi, pi):
        return ProfileResult(
            ci,
            wi,
            pi,
            info,
            choice,
            method,
            level,
            seed,
            done,
            count,
            left,
            right,
            done if not np.isfinite(y).all() else 0,
            reverse,
            probabilities,
            peak_set,
            retain,
            adjacent,
            block_length,
            len(bank),
            observation_id,
            polarization,
            rms,
            signal,
            noise_estimator,
        )

    done = 0
    if not draws or (method == BLOCK and not len(bank)) or not isfinite(rms) or rms < 0:
        status = "not_requested" if not draws else "no_blocks"
        if not isfinite(rms) or rms < 0:
            status = "missing_rms"
        ci = Interval(c[0], status)
        if not draws:
            if info.kind == "bounded":
                ci = Interval(c[0], "bounded", *info.sets[0], sigma=info.sigma)
            else:
                ci = Interval(c[0], info.kind if isfinite(c[0]) else "missing_point")
        return result(ci, Interval(w[0], status), Interval(p, status))
    rng = stream(seed, observation_id, polarization)
    values = np.empty((2, draws))
    hist = np.zeros(len(x), int)
    while done < draws:
        if progress and progress(done, draws) is False:
            raise InterruptedError
        n = min(draws - done, 512, max(1, 131072 // len(x)))
        if method == BLOCK:
            starts = rng.integers(
                len(bank), size=(n, (len(x) + block_length - 1) // block_length)
            )
            noise = bank[starts].reshape(n, -1)[:, : len(x)]
        else:
            noise = gaussian(rng, n, len(x), hann) * rms
        noise[:, mask] = 0
        cc, ww, kk, aa, ll, rr = measure(x, base + noise, rms, signed)
        values[:, done : done + n] = cc, ww
        hist += np.bincount(kk[kk >= 0], minlength=len(x))
        left += int(ll.sum())
        right += int(rr.sum())
        reverse += int(np.sum((aa * a[0]) < 0))
        done += n
    if progress:
        progress(done, draws)
    count = int(hist.sum())
    q = (1 - level) / 2

    def interval(point, v, flag):
        good = v[np.isfinite(v)]
        if not isfinite(point):
            return Interval(point, "missing_point", valid=len(good))
        if len(good) < 32:
            return Interval(point, "insufficient", valid=len(good))
        lo, hi = np.quantile(good, [q, 1 - q])
        return Interval(point, flag, lo, hi, len(good))

    ci = interval(
        c[0], values[0], "conditional" if info.kind == "bounded" else "unstable_ratio"
    )
    wi = interval(w[0], values[1], "truncated" if left or right else "conditional")
    pi = Interval(p, "missing_point" if k[0] < 0 else "insufficient", valid=count)
    if count:
        order = np.flatnonzero(hist)
        if x[0] > x[-1]:
            order = order[::-1]
        probabilities = tuple((int(j), hist[j] / count) for j in order)
        if k[0] >= 0:
            retain = hist[k[0]] / count
            adjacent = hist[abs(np.arange(len(hist)) - k[0]) == 1].sum() / count
        ranked = order[np.argsort(-hist[order], kind="stable")]
        limit = np.searchsorted(np.cumsum(hist[ranked]), level * count)
        peak_set = tuple(map(int, ranked[: limit + 1]))
        if count >= 32 and k[0] >= 0:
            split = np.any(np.diff(sorted(peak_set)) > 1)
            lo, hi = x[
                order[
                    np.searchsorted(
                        np.cumsum(hist[order]), np.array([q, 1 - q]) * count
                    )
                ]
            ]
            pi = Interval(p, "disconnected" if split else "conditional", lo, hi, count)
    return result(ci, wi, pi)
