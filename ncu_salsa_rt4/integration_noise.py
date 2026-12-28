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
    RT4_PI = "rt4_native_pi_hanning_v1"
    UNKNOWN = "unknown"
    HANNING = "hanning_single_full_rate"
    UNSUPPORTED = "unsupported"
    CONFLICT = "conflict"


# The PI confirmed one full-rate pass for the native historical RT4
# backend, including AVR. This is separate from an explicit file declaration.
_TRANSFORMS = frozenset("""
    DECIM DECIMAT DECIMATE DECIMATED DECIMATION RT4DECIM REBIN REBINNED
    BINNING CHANBIN RESAMP RESAMPLE RESAMPLED RT4RSMP REGRID REGRIDDED
""".split())
_SMOOTHING = frozenset(("SMOOTH", "SMOOTHED", "SMOOTHING", "HANNING", "HANN", "NSMOOTH"))
_NO_CHANGE = frozenset(("F", "FALSE", "NO", "NONE", "0", "0.0"))
_UNCHANGED_HISTORY = (
    "NO RECALIBRATION OR RESAMPLING", "NO SPECTRAL ALIGNMENT OR RESAMPLING",
    "NO RESAMPLING", "NO DECIMATION", "NO REGRIDDING",
)


def _other_processing(key, value):
    if key in _TRANSFORMS:
        factor = key.startswith(("DECIM", "REBIN")) or key in ("RT4DECIM", "BINNING", "CHANBIN")
        return value not in _NO_CHANGE and not (factor and value in ("1", "1.0"))
    if key in _SMOOTHING:
        if key == "NSMOOTH":
            return value not in ("1", "1.0")
        if key in ("HANNING", "HANN") and value in ("T", "TRUE", "YES", "1"):
            return False
        return value not in ("HANN1FULL", "HANN", "HANNING", "HANNING SINGLE PASS")
    if key == "HISTORY":
        # Recognize explicit processing warnings, never infer a pass from prose.
        for text in _UNCHANGED_HISTORY:
            value = value.replace(text, "")
        return any(word in value for word in (
            "RESAMPL", "DECIMAT", "REGRID", "REBIN", "UNSMOOTH", "NO SMOOTH",
            "NO HANN", "GAUSSIAN SMOOTH", "BOXCAR", "TWICE", "SECOND PASS",
            "DOUBLE HANN", "TWO PASS", "TWO-PASS",
        ))
    return False


def fits_taper(cards, primary=()):
    """Classify the two headers of a reduced spectral table without reading samples."""
    declarations = []
    telescopes = set()
    native = True
    incompatible = False
    table = {}
    for spectral, records in ((False, primary), (True, cards)):
        for card in records:
            key = card.get("name")
            if spectral and key in ("NAXIS2", "TTYPE1", "TTYPE2", "XTENSION"):
                table[key] = card.get("value")
            if key == "RT4SMTH":
                declarations.append((spectral, card.get("value")))
            elif key == "TELESCOP":
                telescopes.add(str(card.get("value")).strip().upper())
            elif key == "INSTRUME":
                native &= str(card.get("value")).strip().upper() == "MYLOVE"
            elif key == "RT4AXIS":
                native &= card.get("value") == "rt4-full-band-v2"
            elif key in _TRANSFORMS or key in _SMOOTHING or key == "HISTORY":
                incompatible |= _other_processing(key, str(card.get("value")).strip().upper())
    if len(declarations) > 1 or len(telescopes) > 1:
        return Taper.CONFLICT
    if incompatible:
        return Taper.UNSUPPORTED
    if declarations:
        return Taper.HANNING if declarations == [(True, "HANN1FULL")] else Taper.UNSUPPORTED
    if telescopes == {"RT4"} and native and table == {
        "XTENSION": "BINTABLE", "TTYPE1": "Pol 1", "TTYPE2": "Pol 2", "NAXIS2": 2048,
    }:
        return Taper.RT4_PI
    return Taper.UNKNOWN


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
    elif provenance == Taper.RT4_PI:
        effective, reason = hann, "pi_confirmed_rt4_history"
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
