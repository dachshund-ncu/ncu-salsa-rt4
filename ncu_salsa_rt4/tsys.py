"""RT4-101 v1. RAW temperature admission in kelvin, independent of calibration."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .scientific_contracts import RawReductionProvenance


def maximum_override(value: float | None) -> float | None:
    """Normalize the Desktop (None) and Online (zero) automatic settings."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError("Maximum Tsys must be finite and positive, or zero for automatic.")
    return float(value) or None


def hard_rejection_reason(measured_k: float, substituted: bool) -> str:
    """Classify the original reading in K independently of the upper threshold."""
    if not isfinite(measured_k):
        invalid = "nonfinite"
    elif measured_k <= 0:
        invalid = "nonpositive"
    else:
        invalid = ""
    if substituted:
        invalid = f"{invalid}, substituted" if invalid else "substituted"
    return f"hard rejection ({invalid})" if invalid else ""


@dataclass(frozen=True, slots=True)
class TsysReading:
    """One raw occurrence, using a zero-based scan index and one-based slot."""

    scan_index: int
    bbc_slot: int
    measured_k: float
    substituted: bool
    transition_id: str | None

    def check(self, max_tsys_k: float | None = None) -> "TsysCheck":
        hard_reason = hard_rejection_reason(self.measured_k, self.substituted)
        override = maximum_override(max_tsys_k)
        limit = override or (70.0 if self.transition_id == "ch3oh_6668" else 300.0)
        return TsysCheck(self, limit, "manual" if override else "automatic", hard_reason)


@dataclass(frozen=True, slots=True)
class TsysCheck:
    reading: TsysReading
    limit_k: float
    origin: str
    hard_reason: str

    @property
    def reason(self) -> str:
        if self.hard_reason:
            return self.hard_reason
        return "exceeds limit" if self.reading.measured_k > self.limit_k else ""

    @property
    def summary(self) -> str:
        r = self.reading
        measured = str(float(r.measured_k)).removesuffix(".0")
        limit = str(float(self.limit_k)).removesuffix(".0")
        return (f"Scan {r.scan_index + 1}, BBC slot {r.bbc_slot}, Tsys {measured} K, "
                f"limit {limit} K ({self.origin}, {r.transition_id or 'unidentified'}): "
                f"{self.reason or 'accepted'}")


def rejection_reason(checks: Iterable[TsysCheck]) -> str:
    """A hard failure in either member takes precedence over both upper bounds."""
    members = tuple(checks)
    invalid = [check for check in members if check.hard_reason]
    return " · ".join(check.summary for check in (invalid or members) if check.reason)


def accepted_tsys_k(raw: RawReductionProvenance, bbc_slot: int, accepted: tuple[int, ...]) -> float:
    """RT4-101. Mean original kelvin per contributing RAW scan of one hand.

    The final selection already reflects the operator's upper limit. Recheck
    unconditional exclusions here without imposing the automatic limit again.
    """
    readings, flags = raw.original_tsys_k, raw.tsys_substituted
    if not accepted or len(set(accepted)) != len(accepted):
        raise ValueError("RAW Tsys requires nonempty, unique accepted pair membership.")
    if (not readings or len(readings) != len(flags) or len(readings) % 2
            or (raw.rest_frequencies and len(readings) != len(raw.rest_frequencies))):
        raise ValueError("Missing or incomplete original RAW Tsys provenance.")
    values = []
    for pair in accepted:
        if pair < 0 or 2 * pair + 1 >= len(readings):
            raise ValueError("Invalid accepted pair index for RAW Tsys.")
        for scan in (2 * pair, 2 * pair + 1):
            if not 1 <= bbc_slot <= min(len(readings[scan]), len(flags[scan])):
                raise ValueError("Missing accepted BBC slot in RAW Tsys provenance.")
            value = readings[scan][bbc_slot - 1]
            if reason := hard_rejection_reason(value, flags[scan][bbc_slot - 1]):
                raise ValueError(f"Scan {scan + 1}, BBC slot {bbc_slot}, Tsys {value} K: {reason}")
            values.append(value)
    return float(np.mean(values, dtype=np.float64))


def legacy_pair_reason(temperatures, max_tsys_k=None) -> str:
    """Compatibility for old diagnostics with processed K only and no REST metadata.

    In this representation the historical 1000 K substitute is indistinguishable
    from a measurement. Real prepared scans carry the original and the flag.
    """
    checks = [TsysReading(i, 1, value, value == 1000, None).check(max_tsys_k)
              for i, value in enumerate(temperatures)]
    if any(check.hard_reason for check in checks):
        return "Invalid Tsys in raw pair"
    for check in checks:
        if check.reason:
            return f"Raw-pair Tsys exceeds {check.limit_k:g} K"
    return ""
