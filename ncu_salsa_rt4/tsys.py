"""RT4-101 v1. RAW temperature admission in kelvin, independent of calibration."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from numbers import Real


def maximum_override(value: float | None) -> float | None:
    """Normalize the Desktop (None) and Online (zero) automatic settings."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError("Maximum Tsys must be finite and positive, or zero for automatic.")
    return float(value) or None


@dataclass(frozen=True, slots=True)
class TsysReading:
    """One raw occurrence, using a zero-based scan index and one-based slot."""

    scan_index: int
    bbc_slot: int
    measured_k: float
    substituted: bool
    transition_id: str | None

    def check(self, max_tsys_k: float | None = None) -> "TsysCheck":
        override = maximum_override(max_tsys_k)
        limit = override or (70.0 if self.transition_id == "ch3oh_6668" else 300.0)
        if not isfinite(self.measured_k):
            reason = "nonfinite"
        elif self.substituted:
            reason = "substituted"
        elif self.measured_k <= 0:
            reason = "nonpositive"
        elif self.measured_k > limit:
            reason = "exceeds limit"
        else:
            reason = ""
        return TsysCheck(self, limit, "manual" if override else "automatic", reason)


@dataclass(frozen=True, slots=True)
class TsysCheck:
    reading: TsysReading
    limit_k: float
    origin: str
    reason: str

    @property
    def summary(self) -> str:
        r = self.reading
        measured = str(float(r.measured_k)).removesuffix(".0")
        limit = str(float(self.limit_k)).removesuffix(".0")
        return (f"Scan {r.scan_index + 1}, BBC slot {r.bbc_slot}, Tsys {measured} K, "
                f"limit {limit} K ({self.origin}, {r.transition_id or 'unidentified'}): "
                f"{self.reason or 'accepted'}")


def rejection_reason(checks: Iterable[TsysCheck]) -> str:
    """Report each failed member. Never average, replace or clamp a measurement."""
    return " · ".join(check.summary for check in checks if check.reason)


def legacy_pair_reason(temperatures, max_tsys_k=None) -> str:
    """Compatibility for old diagnostics with processed K only and no REST metadata.

    In this representation the historical 1000 K substitute is indistinguishable
    from a measurement. Real prepared scans carry the original and the flag.
    """
    for i, value in enumerate(temperatures):
        check = TsysReading(i, 1, value, value == 1000, None).check(max_tsys_k)
        if check.reason == "exceeds limit":
            return f"Raw-pair Tsys exceeds {check.limit_k:g} K"
        if check.reason:
            return "Invalid Tsys in raw pair"
    return ""
