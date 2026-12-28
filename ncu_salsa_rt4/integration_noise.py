"""RT4-068: statistical uncertainty conditional on the adopted baseline."""
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite, nan, sqrt

import numpy as np


class IntegrationModel(StrEnum):
    AUTO = "auto"
    INDEPENDENT = "independent_trapezoid_v1"
    HANNING_SINGLE_PASS = "hanning_single_pass_trapezoid_v1"

    @classmethod
    def _missing_(cls, value):
        if value in ("independent_channel_trapezoid_weights", "independent_trapezoid_weights"):
            return cls.INDEPENDENT
        return None


class Taper(StrEnum):
    UNKNOWN = "unknown"
    HANNING = "hanning_single_full_rate"
    UNSUPPORTED = "unsupported"
    CONFLICT = "conflict"


def fits_taper(cards):
    """RT4SMTH is one atomic declaration for both hands in the spectral HDU."""
    values = [c.get("value") for c in cards if c.get("name") == "RT4SMTH"]
    if not values:
        return Taper.UNKNOWN
    if len(values) != 1:
        return Taper.CONFLICT
    return Taper.HANNING if values[0] == "HANN1FULL" else Taper.UNSUPPORTED


@dataclass(frozen=True, slots=True)
class ModelChoice:
    requested: IntegrationModel
    effective: IntegrationModel
    provenance: Taper
    reason: str


def select_model(requested=IntegrationModel.AUTO, provenance=Taper.UNKNOWN, *, declared=False):
    """A dataset declaration fills missing history only. It cannot erase a conflict."""
    requested, provenance = IntegrationModel(requested), Taper(provenance)
    if type(declared) is not bool:
        raise TypeError("declared must be a boolean")
    independent, hann = IntegrationModel.INDEPENDENT, IntegrationModel.HANNING_SINGLE_PASS
    if requested == independent:
        effective, reason = independent, "explicit_independent"
    elif provenance in (Taper.CONFLICT, Taper.UNSUPPORTED):
        effective, reason = independent, "fallback_" + provenance.value
    elif provenance == Taper.HANNING:
        effective, reason = hann, "confirmed"
    elif declared:
        effective, reason = hann, "dataset_declaration"
    elif requested == hann:
        effective, reason = hann, "explicit_assumption"
    else:
        effective, reason = independent, "fallback_unknown"
    return ModelChoice(requested, effective, provenance, reason)


@dataclass(frozen=True, slots=True)
class NoiseFactors:
    independent: float
    hanning: float

    def errors(self, rms, area, choice, *, enough=True):
        """Return historical, analytical and effective errors for one polarization."""
        if not enough or not isfinite(rms) or rms < 0:
            return nan, nan, nan
        old = self.independent * rms
        corrected = (self.hanning * rms if isfinite(area) and
                     choice.provenance not in (Taper.CONFLICT, Taper.UNSUPPORTED) else nan)
        return old, corrected, (corrected if choice.effective == IntegrationModel.HANNING_SINGLE_PASS else old)


def noise_factors(widths, *, first=0, count=None, zeroed_edges=0, deterministic=None):
    """Absolute native widths, zero-based start, full observation size.

    Keep native slots. Deterministic positions contribute to the historical
    norm only. A measured zero is an ordinary sample. Never bridge missing data.
    """
    half = np.asarray(widths, dtype=np.float64) / 2.
    if half.ndim != 1 or not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("Expected finite positive native widths")
    if not half.size:
        return NoiseFactors(nan, nan)
    w = np.empty(half.size + 1)
    w[0], w[-1] = half[0], half[-1]
    w[1:-1] = half[:-1] + half[1:]
    # Preserve the left-to-right accumulation used by the independent path.
    independent = sqrt(np.add.accumulate(w*w)[-1])
    if zeroed_edges:
        if count is None or first < 0 or first + w.size > count or zeroed_edges < 0:
            raise ValueError("Invalid native edge geometry")
        w[:max(0, zeroed_edges-first)] = 0.
        w[max(0, count-zeroed_edges-first):] = 0.
    if deterministic is not None:
        mask = np.asarray(deterministic)
        if mask.shape != w.shape or mask.dtype.kind != 'b':
            raise ValueError("Expected a native boolean mask")
        w[mask] = 0.
    g0, g1, g2 = w @ w, w[:-1] @ w[1:], w[:-2] @ w[2:]
    return NoiseFactors(independent, sqrt(g0 + (4*g1 + g2)/3))
