"""Advisory RT4 switching evidence on prepared, *unfolded* RAW differences.

No requested mode, derived grid, reduction decisions or object identifiers enter
the vote. Thresholds are conservative screening heuristics, not probabilities.
"""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

import numpy as np

from ._prepared_observation import PreparedObservation
from .scientific_contracts import RawMode


class ModeSuggestion(StrEnum):
    FREQUENCY_SWITCH = RawMode.FREQUENCY_SWITCH.value
    ON_OFF = RawMode.ON_OFF.value
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class SlotEvidence:
    """One-based BBC. Scores are lower bounds across two disjoint time blocks."""

    slot: int
    usable_pairs: int
    displacement: int | None
    reason: str
    correlation: tuple[float, ...] = ()
    autocorrelation: tuple[float, ...] = ()
    opposite_score: float | None = None
    positive_score: float | None = None
    fs_pattern: bool = False
    positive_channel: int | None = None


@dataclass(frozen=True, slots=True)
class ModeDetection:
    suggestion: ModeSuggestion
    reason: str
    pairs: int
    slots: tuple[SlotEvidence, ...]
    slew_like_cadence: bool


def _slew_like(scans):
    """Repeated extra dwell in both directions and phase-dependent return time.

    INT and UTC differences are in seconds. Dead time is only a proxy for
    movement. A gap or a long integration alone does not establish a slew.
    """
    if len(scans) < 8 or any(s.int_header is None for s in scans):
        return False
    duration = np.array([s.int_header for s in scans], dtype=float)
    mjd = np.array([s.mjd for s in scans], dtype=np.float64)
    if not (np.all(np.isfinite(duration) & (duration > 0)) and np.all(np.isfinite(mjd))):
        return False
    # Each stored MJD can round by half a binary64 spacing. Bound the
    # difference in seconds before normalizing by each scan's own INT.
    delta = np.diff(mjd) * 86400
    error = np.spacing(np.max(np.abs(mjd))) * 86400
    integration = duration[:-1]
    # Equality counts at twice INT, including a tie within rounding error.
    if np.any(delta + error < 2 * integration):
        return False
    # The median difference is strict. Require the lower return bound to
    # exceed the upper outward bound even when the true gap could be a tie.
    outward = (delta[::2] + error) / integration[::2]
    back = (delta[1::2] - error) / integration[1::2]
    return bool(np.median(back) > np.median(outward) + 0.25)


def _profile(rows):
    """Suppress isolated interference before subtracting a coarse continuum."""
    x = np.median(rows, axis=0)
    n = x.size
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, 3, mode="edge"), 7), axis=1)
    # Robust piecewise-linear background from 16 approximately equal sub-bands.
    bands = np.array_split(smooth, 16)
    sizes = np.array([len(b) for b in bands])
    centres = np.cumsum(sizes) - (sizes + 1) / 2
    y = smooth - np.interp(np.arange(n), centres, [np.median(b) for b in bands])
    edge = n // 32
    interior = y[edge:-edge]
    y -= np.median(interior)
    scale = 1.4826 * np.median(np.abs(interior))
    if not isfinite(scale) or scale <= 0:
        return None
    y[:edge] = y[-edge:] = 0
    return y / scale


def _resolved(profile):
    """Suppress isolated peaks narrower than the median filter's footprint."""
    support = np.lib.stride_tricks.sliding_window_view(np.pad(profile, 4), 9).min(axis=1)
    return np.where(support >= profile / 3, profile, 0.0)


def _score(slot, rows, shift):
    """Require the feature at the same lag and channel in both time blocks."""
    count = len(rows)
    if count < 4:
        return SlotEvidence(slot, count, shift, "Fewer than four usable pairs")
    mid = count // 2
    a, b = _profile(rows[:mid]), _profile(rows[mid:])
    if a is None or b is None:
        return SlotEvidence(slot, count, shift, "No measurable noise scale")
    correlations, ac = [], []
    for y in (a, b):
        left, right = y[:-shift], y[shift:]
        ac.append(float((left @ right) / (y @ y)))
        u, v = left - left.mean(), right - right.mean()
        norm = np.linalg.norm(u) * np.linalg.norm(v)
        correlations.append(float((u @ v) / norm) if norm else 0.0)
    common = np.minimum(a, b)
    partner = -np.maximum(a, b)[shift:]
    local = np.minimum(common[:-shift], partner)
    opposite = float(_resolved(local).max())
    paired = opposite >= 6 and max(correlations) <= -0.5 and max(ac) <= -0.18
    excess = _resolved(common)
    peak = int(excess.argmax())
    positive = float(excess[peak])
    # Persistent, strongly one-sided ON excess. Substantial OFF emission,
    # absorption or even local evidence for a shifted partner veto this vote.
    unipolar = positive >= 10 and local.max() < 6 and all(y[peak] >= -3 * y.min() for y in (a, b))
    reason = (
        "Repeated opposite profiles"
        if paired
        else "Repeated positive excess"
        if unipolar
        else "Weak, contaminated or inconsistent profiles"
    )
    return SlotEvidence(
        slot,
        count,
        shift,
        reason,
        tuple(correlations),
        tuple(ac),
        opposite,
        positive,
        paired,
        peak if unipolar else None,
    )


def _slot(obs, slot, throw_mhz):
    j = slot - 1
    first = obs.scans[0]
    width = first.bandwidth_mhz[j]
    n = obs.pairs[0].row(slot).size
    if not isfinite(width) or width <= 0 or n < 128:
        return SlotEvidence(slot, 0, None, "Unsupported input geometry")
    # Standard RT4 LO phases are separated by two quarter-band steps.
    throw = width / 2 if throw_mhz is None else throw_mhz
    bins = n * (throw / width)
    if not 8 <= bins <= n - 32 or abs(bins - round(bins)) > 1e-6:
        return SlotEvidence(slot, 0, None, "Unsupported switch displacement")
    shift = round(bins)

    def tuning(s):
        return (
            s.rest_mhz[j],
            s.systemic_kms[j],
            s.bandwidth_mhz[j],
            s.bandwidth_mhz[0],
            s.bbcfr_mhz[j : j + 1],
            s.declared_lo_mhz[:1],
            s.polarizations[j : j + 1],
            s.hardware_ids[j : j + 1],
        )

    reference = tuning(first)
    if any(tuning(s) != reference for s in obs.scans):
        return SlotEvidence(slot, 0, shift, "Inconsistent RAW settings")
    rows = []
    for pair in obs.pairs:
        if any(min(len(s.original_tsys_k), len(s.tsys_substituted)) <= j for s in pair.members):
            continue
        if any(c.reason for c in obs.check_tsys(pair.index, slot)):
            continue
        row = pair.row(slot)
        if np.isfinite(row).all():
            rows.append(row)
    return _score(slot, rows, shift)


def detect_observing_mode(
    observation: PreparedObservation,
    *,
    switch_throw_mhz: float | None = None,
) -> ModeDetection:
    """Suggest a mode without authorizing or changing any reduction.

    Call after prepare_observation, before any edits. Uses automatic Tsys
    admission per slot and both members. An optional positive full switch
    separation replaces BW/2 for known alternate instrument setups. There is
    no automatic fallback. ON_OFF is tentative even with positive evidence.
    """
    if switch_throw_mhz is not None and (not isfinite(switch_throw_mhz) or switch_throw_mhz <= 0):
        raise ValueError("Switch throw must be finite and positive in MHz.")
    if not observation.pairs:
        return ModeDetection(ModeSuggestion.INDETERMINATE, "No pairs", 0, (), False)
    slots = tuple(_slot(observation, i, switch_throw_mhz) for i in range(1, 5))
    slew = _slew_like(observation.scans)
    fs = sum(s.fs_pattern for s in slots)
    # Only compare channels on matching RAW tunings. Do not combine amplitudes
    # or consult the requested mode's prepared grid.
    first = observation.scans[0]
    positive = [s for s in slots if s.positive_channel is not None]
    coincident = any(
        abs(a.positive_channel - b.positive_channel) <= 7
        and all(
            field[a.slot - 1] == field[b.slot - 1]
            for field in (first.rest_mhz, first.bandwidth_mhz, first.systemic_kms)
        )
        for i, a in enumerate(positive)
        for b in positive[i + 1 :]
    )
    mode = ModeSuggestion.INDETERMINATE
    if fs and (slew or coincident):
        reason = "Conflicting switch profiles, positive excess or slew-like cadence"
    elif fs >= 2:
        mode = ModeSuggestion.FREQUENCY_SWITCH
        reason = "Repeated displaced opposite profiles in multiple BBCs"
    elif coincident and slew and not any((s.opposite_score or 0) >= 6 for s in slots):
        mode = ModeSuggestion.ON_OFF
        reason = "Coincident ON excess with repeated slew-like delays (tentative)"
    elif sum(s.usable_pairs >= 4 for s in slots) < 2:
        reason = "Insufficient usable pairs or BBCs"
    else:
        reason = "Insufficient consistent spectral and timing evidence"
    return ModeDetection(mode, reason, len(observation.pairs), slots, slew)


class ModeRequest(StrEnum):
    AUTO = "auto"
    FREQUENCY_SWITCH = RawMode.FREQUENCY_SWITCH.value
    ON_OFF = RawMode.ON_OFF.value


class ModeOrigin(StrEnum):
    AUTOMATIC = "automatic"
    FALLBACK = "fallback"
    MANUAL = "manual"


@dataclass(frozen=True, slots=True)
class ModeResolution:
    """Choice of reduction geometry only. Admission and product checks still apply."""

    requested: ModeRequest
    suggestion: ModeSuggestion
    effective: RawMode
    origin: ModeOrigin
    reason: str
    conflict: bool


def resolve_observing_mode(
    requested: ModeRequest | RawMode | str, detection: ModeDetection
) -> ModeResolution:
    """Apply the RT4-075 policy to an existing diagnostic without changing it.

    A conflict means an explicit choice contradicts a determinate suggestion.
    Conflicting detector evidence remains indeterminate, with its original reason.
    This function never prepares data, changes a grid or admits a pair.
    """
    request = ModeRequest(requested)
    if not isinstance(detection, ModeDetection):
        raise TypeError("An existing ModeDetection is required.")
    suggestion = ModeSuggestion(detection.suggestion)
    if request is not ModeRequest.AUTO:
        effective = RawMode(request.value)
        conflict = suggestion is not ModeSuggestion.INDETERMINATE and suggestion.value != effective.value
        reason = f"Manual {request.name}"
        if conflict:
            reason += f" conflicts with suggested {suggestion.name}"
        return ModeResolution(
            request, suggestion, effective, ModeOrigin.MANUAL, f"{reason}. {detection.reason}", conflict
        )
    if suggestion is ModeSuggestion.INDETERMINATE:
        return ModeResolution(
            request,
            suggestion,
            RawMode.FREQUENCY_SWITCH,
            ModeOrigin.FALLBACK,
            f"Indeterminate. Using FS fallback. {detection.reason}",
            False,
        )
    return ModeResolution(
        request,
        suggestion,
        RawMode(suggestion.value),
        ModeOrigin.AUTOMATIC,
        f"Automatic {suggestion.name}. {detection.reason}",
        False,
    )
