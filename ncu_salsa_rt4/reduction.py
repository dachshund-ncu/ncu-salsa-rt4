"""Deterministic kernels for the SSDDR working-spectrum reduction convention.

Adapted from SSDDR's MIT-licensed reduction kernels.
Inputs are spectra and explicit decisions. See docs/ssddr-migration/kernels.md
for the coordinate, ownership and compatibility contracts.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from operator import index
from typing import ClassVar, Protocol

import numpy as np

from .spectral_axis import SpectralAxis
from .noise import LEGACY_REDUCTION_EDGE_RMS, POOLED_NOISE, reduction_noise


DEFAULT_EDGE_FRACTION = 0.01
_C_KMS = 299792.458
_GRID_TOLERANCE = 1e-9

ChannelRanges = Iterable[tuple[int, int]]


class BaselineSupportError(ValueError):
    """Selected samples cannot support the requested polynomial."""

    def __init__(self, message, *, detail=None):
        super().__init__(message)
        if detail:
            self.add_note(detail)

    @property
    def diagnostic(self):
        return " ".join((str(self), *getattr(self, "__notes__", ())))


@dataclass(frozen=True, slots=True, eq=False)
class BaselineFit:
    """Full-axis fit and residual, with the original least-squares diagnostics."""

    coefficients: np.ndarray
    baseline: np.ndarray
    residual: np.ndarray
    mask: np.ndarray
    least_squares_residuals: np.ndarray
    rank: int
    singular_values: np.ndarray
    rcond: float
    coverage: "BaselineCoverage"


@dataclass(frozen=True, slots=True, eq=False)
class ScanFit:
    """Scan fit on one-based channels and its corresponding stack contribution."""

    channels: np.ndarray
    fit: BaselineFit
    contribution: np.ndarray


@dataclass(frozen=True, slots=True)
class FinalBaseline:
    """Polynomial order and zero-based half-open continuum ranges."""

    order: int
    ranges: tuple[tuple[int, int], ...]
    edge_fraction: float = DEFAULT_EDGE_FRACTION


@dataclass(frozen=True, slots=True, eq=False)
class FinalSpectrum:
    """Final unscaled working spectrum and its optional baseline fit."""

    spectrum: np.ndarray
    fit: BaselineFit | None
    edit_mask: np.ndarray | None = None
    interpolated: np.ndarray | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ReductionGrid:
    """One BBC's increasing FITS frequencies and reversed working velocities."""

    rest_mhz: float
    frequency_mhz: np.ndarray
    velocity_kms: np.ndarray
    nominal_bandwidth_mhz: float | None = None


class _SpectralCoordinates(Protocol):
    @property
    def rest_mhz(self) -> float: ...

    @property
    def frequency_mhz(self) -> np.ndarray: ...

    @property
    def velocity_kms(self) -> np.ndarray: ...


@dataclass(frozen=True, slots=True, eq=False)
class Stokes:
    """I and V from explicitly paired working circular spectra."""

    convention: ClassVar[str] = "ssddr_working_stokes_v2"

    i: np.ndarray
    v: np.ndarray


def _row(values):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iuf":
        raise ValueError("Spectra and coordinates must be one-dimensional real numeric arrays.")
    return array


def _matching_mask(mask, spectrum):
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != spectrum.shape:
        raise ValueError("The mask must be Boolean and match the spectrum.")
    return mask


def _readonly(array):
    array.setflags(write=False)
    return array


def default_final_ranges(size: int) -> tuple[tuple[int, int], ...]:
    """SSDDR v1 final continuum, zero-based half-open on the current stack.

    Preserve the historic asymmetric central gap as fractions of the band.
    Round its boundaries outwards. Keep the ten-channel guard where it
    leaves samples on both sides, independently of the solver edge cut.
    """
    size = index(size)
    if size < 1:
        raise ValueError("A baseline needs a nonempty spectrum.")
    left = size * 900 // 2048
    right = (size * 1100 + 2047) // 2048
    guard = max(0, min(10, left - 1, size - right - 1))
    return tuple((a, b) for a, b in ((guard, left), (right, size - guard)) if a < b)


def default_scan_ranges(size: int, *, on_off: bool) -> tuple[tuple[int, int], ...]:
    """SSDDR v1 scan continuum, one-based inclusive before any folding."""
    size = index(size)
    if on_off:
        return tuple((a + 1, b) for a, b in default_final_ranges(size))
    if size < 2 or size % 2:
        raise ValueError("Frequency switching needs two equal halves.")
    # Preserve the two legacy 399-channel gaps in the unfolded pair.
    half = size // 2
    left = half * 824 // 2048
    right = (half * 1223 + 2047) // 2048
    guard = max(0, min(10, left - 1, half - right - 1))
    spans = ((max(1, guard), left), (right + 1, half + left), (half + right + 1, size - guard))
    return tuple((a, b) for a, b in spans if a <= b)


@dataclass(frozen=True, slots=True)
class BaselineCoverage:
    """Actual support in one-based channels and extrapolation in axis units normalized to full span."""

    count: int
    size: int
    first: int
    last: int
    order: int
    outside_fraction: float
    risky: bool

    def require_automatic_support(self):
        """Route unsupported automatic extrapolation through the existing fit fallback."""
        # No editable support exists beyond channels 2 and N-1. Retain the
        # warning even when only the mandatory single-bin cut is exposed.
        if self.risky and (self.first > 2 or self.last < self.size - 1):
            raise BaselineSupportError(
                f"Extrapolation over {self.outside_fraction:.1%} of the axis with order {self.order}, "
                f"{self.count}/{self.size} samples within channels {self.first}–{self.last}. Review manually."
            )


def baseline_coverage(axis: np.ndarray, mask: np.ndarray, order: int) -> BaselineCoverage:
    """Inspect an effective mask, including gaps due to nonfinite samples.

    On the fitted domain |T_d| <= 1. Outside it, |T_d(x)| / sqrt(m)
    lower-bounds the 2-norm of the prediction weights for any unbiased
    degree-d solver. Flag guaranteed amplification above single-sample
    white noise or loss of the midpoint. This does not change the basis.
    """
    axis = _row(axis)
    mask = _matching_mask(mask, axis)
    selected = np.flatnonzero(mask)
    order = index(order)
    if order < 0 or not np.isfinite(axis).all():
        raise ValueError("Baseline coverage needs a finite axis and nonnegative order.")
    if not selected.size:
        raise BaselineSupportError(f"Baseline order {order} has 0/{axis.size} usable channels.")
    low, high = float(axis.min()), float(axis.max())
    support = axis[mask]
    a, b = float(support.min()), float(support.max())
    if not high > low or not np.isfinite(high - low):
        raise BaselineSupportError("Baseline coordinates need a nondegenerate finite domain.")
    outside = ((a - low) + (high - b)) / (high - low)
    midpoint = low + (high - low) / 2
    risky = not a <= midpoint <= b
    if order and b > a:
        distance = max(a - low, high - b)
        risky |= order * np.arccosh(1 + 2 * distance / (b - a)) > np.arccosh(np.sqrt(selected.size))
    return BaselineCoverage(selected.size, axis.size, int(selected[0]) + 1, int(selected[-1]) + 1,
                            order, outside, bool(risky))


def channel_mask(size: int, ranges: ChannelRanges, *, offset: int = 0, inclusive: bool = True) -> np.ndarray:
    """Return the union of validated integer ranges in array index order."""
    mask = np.zeros(size, dtype=bool)
    for first, last in ranges:
        try:
            if isinstance(first, (bool, np.bool_)) or isinstance(last, (bool, np.bool_)):
                raise TypeError
            start, end = sorted((index(first) - offset, index(last) - offset))
        except TypeError as exc:
            raise ValueError("Channel bounds must be integer indices.") from exc
        stop = end + int(inclusive)
        if not 0 <= start < size or stop > size:
            raise ValueError(f"Channel range is outside the {size}-channel spectrum.")
        mask[start:stop] = True
    return mask


def velocity_intervals(axis: np.ndarray, ranges: Iterable[tuple[float, float]]) -> list[tuple[int, int]]:
    """Map physical intervals to inclusive zero-based channel bounds in array order."""
    axis = _row(axis)
    differences = np.diff(axis)
    if not len(axis) or not np.isfinite(axis).all() or not (
        (differences > 0).all() or (differences < 0).all()
    ):
        raise ValueError("The velocity grid must be finite and strictly monotonic.")
    channels = []
    for bounds in ranges:
        if len(bounds) != 2 or not np.isfinite(bounds).all():
            raise ValueError("Velocity bounds must be finite pairs.")
        lower, upper = sorted(bounds)
        selected = np.flatnonzero((axis >= lower) & (axis <= upper))
        if selected.size:
            channels.append((int(selected[0]), int(selected[-1])))
    return channels


def reduction_grid(
    rest_mhz: float, bandwidth_mhz: float, systemic_kms: float, channels: int, *, on_off: bool,
) -> ReductionGrid:
    """Construct the SSDDR grid for one BBC from raw channel count and tuning."""
    channels = index(channels)
    if channels < 2 or (not on_off and channels % 2):
        raise ValueError("The observation does not have a usable channel count for this mode.")
    if not np.isfinite([rest_mhz, bandwidth_mhz]).all() or rest_mhz <= 0 or bandwidth_mhz <= 0:
        raise ValueError("Rest frequency and bandwidth must be finite and positive.")
    if not np.isfinite(systemic_kms) or abs(systemic_kms) >= _C_KMS:
        raise ValueError("System velocity must be finite and below the speed of light in magnitude.")
    divisor = 1 if on_off else 2
    bandwidth = bandwidth_mhz / divisor
    model = SpectralAxis.full_band(channels // divisor, rest_mhz * 1e6, bandwidth, systemic_kms)
    return ReductionGrid(rest_mhz, _readonly(model.fits_frequencies_mhz()), _readonly(model.centres()), bandwidth)


def baseline_grid(rest_mhz: float, bandwidth: float, systemic_kms: float, count: int) -> ReductionGrid:
    """Frozen polynomial abscissa only. Inputs already describe the final channel count and band."""
    beta = systemic_kms / _C_KMS
    center = rest_mhz * ((1.0 / np.sqrt(1.0 - beta**2)) * (1.0 - beta))
    frequency = np.linspace(center - bandwidth / 2, center + bandwidth / 2, count)
    velocity = -_C_KMS * (frequency[::-1] / rest_mhz - 1.0)
    return ReductionGrid(rest_mhz, _readonly(frequency), _readonly(velocity))


def grid_differences(lhc: _SpectralCoordinates, rhc: _SpectralCoordinates) -> tuple[float, float] | None:
    """Compare SSDDR coordinates by index without interpreting their physical geometry."""
    if lhc.velocity_kms.shape != rhc.velocity_kms.shape:
        raise ValueError("Polarization grids must have equal channel counts.")
    velocity = float(np.max(np.abs(lhc.velocity_kms - rhc.velocity_kms)))
    frequency = float(np.max(np.abs(lhc.frequency_mhz - rhc.frequency_mhz)))
    if lhc.rest_mhz == rhc.rest_mhz and velocity <= _GRID_TOLERANCE and frequency <= _GRID_TOLERANCE:
        return None
    return velocity, frequency


def interpolate_channels(spectrum: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill selected channel indices from surviving finite anchors in a new row."""
    spectrum = _row(spectrum)
    mask = _matching_mask(mask, spectrum)
    if not mask.any():
        return spectrum.copy()
    anchors = np.flatnonzero(~mask & np.isfinite(spectrum))
    if not anchors.size:
        raise ValueError("Channel removal needs at least one finite channel outside the selection.")
    selected = np.flatnonzero(mask)
    result = spectrum.copy()
    result[selected] = np.interp(selected, anchors, spectrum[anchors])
    return result


def effective_fit_mask(
    spectrum: np.ndarray, continuum: np.ndarray, edge_fraction: float = DEFAULT_EDGE_FRACTION,
) -> np.ndarray:
    """Keep finite continuum samples outside the mandatory edge windows."""
    spectrum = _row(spectrum)
    continuum = _matching_mask(continuum, spectrum)
    if not 0 <= edge_fraction < 0.5:
        raise ValueError("The baseline edge fraction must be at least zero and less than 0.5 per side.")
    # Keep whole-channel boundaries exact for decimal settings.
    width = max(1, int(spectrum.size * Decimal(str(float(edge_fraction)))))
    samples = continuum & np.isfinite(spectrum)
    samples[:width] = False
    samples[-width:] = False
    return samples


def fit_baseline(
    axis: np.ndarray, spectrum: np.ndarray, continuum: np.ndarray, order: int,
    *, edge_fraction: float = DEFAULT_EDGE_FRACTION,
) -> BaselineFit:
    """Fit a full-rank ordinary polynomial and subtract it on the full supplied axis."""
    axis = _row(axis)
    spectrum = _row(spectrum)
    if axis.shape != spectrum.shape or not np.isfinite(axis).all():
        raise ValueError("The baseline axis must be finite and match the spectrum.")
    if isinstance(order, (bool, np.bool_)):
        raise ValueError("Use a nonnegative integer baseline order.")
    try:
        order = index(order)
    except TypeError as exc:
        raise ValueError("Use a nonnegative integer baseline order.") from exc
    if order < 0:
        raise ValueError("The baseline fit order must be nonnegative.")
    samples = effective_fit_mask(spectrum, continuum, edge_fraction)
    distinct = np.unique(axis[samples]).size
    if distinct <= order:
        raise BaselineSupportError(
            f"Baseline order {order} needs at least {order + 1} distinct finite samples after edge exclusion.",
            detail=f"Found {distinct} coordinates among {samples.sum()}/{axis.size} channels.",
        )
    coverage = baseline_coverage(axis, samples, order)
    try:
        coefficients, least_squares_residuals, rank, singular_values, rcond = np.polyfit(
            axis[samples], spectrum[samples], order, full=True,
        )
    except np.linalg.LinAlgError as exc:
        raise BaselineSupportError(f"Baseline order {order} could not be solved on the selected samples.") from exc
    if rank != order + 1:
        raise BaselineSupportError(
            f"Baseline order {order} is rank deficient on the selected samples.",
            detail=f"Rank {rank}/{order + 1}, {coverage.count}/{coverage.size} channels.",
        )
    baseline = np.polyval(coefficients, axis)
    if not np.isfinite(baseline).all():
        raise BaselineSupportError("The fitted baseline is nonfinite.")
    return BaselineFit(
        _readonly(coefficients), _readonly(baseline), _readonly(spectrum - baseline),
        _readonly(samples), _readonly(least_squares_residuals), rank, _readonly(singular_values), rcond, coverage,
    )


def fold_frequency_switch(residual: np.ndarray) -> np.ndarray:
    """Subtract the second half from the first and divide by two in array order."""
    first, second = np.split(_row(residual), 2)
    return (first - second) / 2.0


def fit_scan_residual(
    spectrum: np.ndarray, ranges: ChannelRanges, order: int,
    *, on_off: bool, edge_fraction: float = DEFAULT_EDGE_FRACTION,
) -> ScanFit:
    """Fit one-based channel centers and produce the selected mode's contribution."""
    spectrum = _row(spectrum)
    channels = np.arange(1, spectrum.size + 1, dtype=float)
    mask = channel_mask(spectrum.size, ranges, offset=1)
    fit = fit_baseline(channels, spectrum, mask, order, edge_fraction=edge_fraction)
    contribution = fit.residual if on_off else _readonly(fold_frequency_switch(fit.residual))
    return ScanFit(_readonly(channels), fit, contribution)


def stack_mean(residuals: Sequence[np.ndarray], *, channel_count: int) -> np.ndarray:
    """Average accepted residuals in supplied order on the caller's selected grid."""
    if len(residuals) == 0:
        return np.empty(0)
    rows = []
    for residual in residuals:
        row = _row(residual)
        if row.shape != (channel_count,):
            raise ValueError("Scan residuals do not match the selected BBC grid.")
        if not row.size or not np.isfinite(row).all():
            raise ValueError("Cannot stack a scan with empty or nonfinite residuals.")
        rows.append(row)
    return np.mean(rows, axis=0)


def finalize_spectrum(
    velocity: np.ndarray, mean: np.ndarray, *, rfi_ranges: ChannelRanges = (),
    baseline: FinalBaseline | None = None, retain_interpolation: bool = False,
) -> FinalSpectrum:
    """Apply final interpolation and optional velocity-axis baseline to an unscaled mean."""
    velocity = _row(velocity)
    mean = _row(mean)
    if not mean.size or not np.isfinite(mean).all():
        raise ValueError("A finite, nonempty stack is required to finish a polarization.")
    if velocity.shape != mean.shape or not np.isfinite(velocity).all():
        raise ValueError("The final axis must be finite and match the spectrum.")
    edit_mask = channel_mask(mean.size, rfi_ranges)
    edited = interpolate_channels(mean, edit_mask)
    interpolated = _readonly(edited) if retain_interpolation else None
    fit = None
    if baseline is not None:
        mask = channel_mask(edited.size, baseline.ranges, inclusive=False)
        fit = fit_baseline(velocity, edited, mask, baseline.order, edge_fraction=baseline.edge_fraction)
        edited = fit.residual
    if not np.isfinite(edited).all():
        raise ValueError("Final edits give nonfinite spectrum values.")
    return FinalSpectrum(_readonly(edited), fit, _readonly(edit_mask) if retain_interpolation else None,
                         interpolated)


def fit_rms(residual: np.ndarray) -> float:
    """Historical reduction RMS over the caller's samples in their given order.

    Preserve native sample arithmetic and multiply by the reciprocal sample
    count before taking the square root. A caller that scales by RMS owns its
    window and uses this fixed reduction operation.
    """
    residual = _row(residual)
    squared_sum = 0.0
    for sample in residual:
        squared_sum += sample * sample
    return np.sqrt((1.0 / len(residual)) * squared_sum)


def edge_rms(spectrum: np.ndarray) -> float:
    """About-zero RMS of [20:400] and [-400:-20], or -1 below 1024 channels."""
    return reduction_noise(_row(spectrum), estimator=LEGACY_REDUCTION_EDGE_RMS)


def _peak_to_noise(spectrum: np.ndarray, noise: float) -> float:
    return spectrum.max() / noise if noise > 0 else np.nan


def peak_snr(spectrum: np.ndarray, *, estimator=LEGACY_REDUCTION_EDGE_RMS) -> float:
    """Compatibility peak SNR with the historical reduction estimator by default."""
    spectrum = _row(spectrum)
    if not spectrum.size:
        return 0
    return _peak_to_noise(spectrum, reduction_noise(spectrum, estimator=estimator))


def scan_residual_rms(residual: np.ndarray) -> float:
    """Historical about-zero RMS of a whole scan residual or contribution."""
    return fit_rms(residual)


def scan_edge_rms(samples: np.ndarray) -> float:
    """Historical edge RMS on a scan-domain row with its existing masks."""
    return edge_rms(samples)


def scan_peak_snr(contribution: np.ndarray) -> float:
    """Historical peak SNR on an individual scan contribution."""
    return peak_snr(contribution)


def stack_peak_snr(stack: np.ndarray) -> float:
    """Historical peak SNR for the running stack during scan review."""
    return peak_snr(stack)


def final_spectrum_noise(samples: np.ndarray, *, diagnostics=False):
    """Pooled within-region standard deviation of an explicitly final row."""
    return reduction_noise(_row(samples), estimator=POOLED_NOISE, diagnostics=diagnostics)


def final_spectrum_snr(samples: np.ndarray) -> float:
    """Peak SNR from positive pooled noise on an explicitly final row."""
    return peak_snr(samples, estimator=POOLED_NOISE)


def stokes_from_circular(lhc: np.ndarray, rhc: np.ndarray) -> Stokes:
    """Combine explicitly paired rows with the corrected working Stokes convention."""
    lhc = _row(lhc)
    rhc = _row(rhc)
    if lhc.dtype.kind != "f" or rhc.dtype.kind != "f":
        raise ValueError("Working circular spectra must use floating-point samples.")
    if lhc.shape != rhc.shape or not lhc.size:
        raise ValueError("Circular spectra must be nonempty and have equal channel counts.")
    # Preserve the historical split-halves evaluation order for I.
    intensity = lhc / 2.0 + rhc / 2.0
    circular = (rhc - lhc) / 2.0
    return Stokes(_readonly(intensity), _readonly(circular))
