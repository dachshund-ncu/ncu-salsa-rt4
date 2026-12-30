"""Bounded, decode-transaction-local sharing of exact FITS metadata.

Tables own references only during one dataset load. Published records retain
the immutable objects, not their interning tables. No global strings, time
cache, observations or mutable astronomy configuration are retained.
"""
from dataclasses import replace
import re
from struct import pack
from sys import getsizeof
from threading import Lock

import numpy as np

from .spectral_axis import SpectralAxis
from .observation import HeaderCard, ObservationMetadata, _header_scalar


def _exact_key(value):
    """Typed scalar identity; do not use Python numeric equality for floats."""
    kind = type(value)
    if kind in (str, int, bool, type(None)):
        return kind, value
    if kind is SpectralAxis:
        return kind, value.convention, value.count, pack("=4d", value.rest_hz, value.reference_index,
                                                        value.reference_kms, value.step_kms)
    if kind is float:
        return kind, pack("=d", value)
    if kind is complex:
        return kind, pack("=dd", value.real, value.imag)
    if isinstance(value, np.generic) and value.dtype.kind in "biufc":
        return kind, value.dtype.str, value.tobytes()
    # Unexpected scalar subclasses are preserved but not pooled.
    return None


def _key_bytes(key):
    if isinstance(key, tuple):
        return getsizeof(key) + sum(_key_bytes(item) for item in key)
    return 0 if isinstance(key, type) else getsizeof(key)


class _MetadataPool:
    """Lossless sharing, with a conservative key budget and entry ceiling."""

    def __init__(self, *, byte_budget=4 * 1024**2, entry_limit=16384):
        self._remaining = byte_budget
        self._entry_limit = entry_limit
        self._entries = 0
        self._lock = Lock()
        self._scalars = {}
        self._cards = {}
        self._sequences = {}
        self._units = {}
        self._metadata = {}

    def clear(self):
        with self._lock:
            for table in (self._scalars, self._cards, self._sequences, self._units, self._metadata):
                table.clear()
            self._entries = 0

    def _remember(self, table, key, value):
        if self._entries < self._entry_limit and self._remaining > 0:
            # Include key payload, object header and an entry allowance.
            # This is a conservative admission budget, not an RSS estimate.
            # A small positive remainder can survive thousands of misses.
            # Reject impossible entries before walking nested keys. Existing
            # hits and smaller entries still use the full remaining budget.
            overhead = getsizeof(value) + 80
            if overhead + getsizeof(key) > self._remaining:
                return value
            cost = _key_bytes(key) + overhead
            if cost <= self._remaining:
                table[key] = value
                self._remaining -= cost
                self._entries += 1
        return value

    def _scalar(self, value):
        key = _exact_key(value)
        if key is None:
            return value
        if key in self._scalars:
            return self._scalars[key]
        return self._remember(self._scalars, key, value)

    def cards(self, records):
        """Capture authoritative FITSHDR records in their existing order."""
        with self._lock:
            cards = []
            for raw in records:
                keyword = str(raw.get("name", ""))
                value = _header_scalar(raw.get("value"))
                comment = str(raw.get("comment", ""))
                scalar = _exact_key(value)
                key = (keyword, scalar, comment)
                card = self._cards.get(key) if scalar is not None else None
                if card is None:
                    card = HeaderCard(self._scalar(keyword), self._scalar(value), self._scalar(comment))
                    if scalar is not None:
                        self._remember(self._cards, key, card)
                cards.append(card)
            sequence = tuple(cards)
            # Identity is exact here: each shared card was typed/bit-keyed.
            # A stored sequence keeps all of its card identities alive.
            key = tuple(id(card) for card in sequence)
            hit = self._sequences.get(key)
            return hit if hit is not None else self._remember(self._sequences, key, sequence)

    def _unit(self, unit):
        column = _exact_key(unit.column_value)
        fallback = _exact_key(unit.bunit_value)
        if column is None or fallback is None:
            return unit
        key = (unit.column_card, unit.column_present, column, unit.bunit_present, fallback)
        hit = self._units.get(key)
        if hit is not None:
            return hit
        values = dict(column_card=self._scalar(unit.column_card),
                      column_value=self._scalar(unit.column_value),
                      bunit_value=self._scalar(unit.bunit_value))
        if any(getattr(unit, name) is not value for name, value in values.items()):
            unit = replace(unit, **values)
        return self._remember(self._units, key, unit)

    def metadata(self, *, _admission_status=False, **values):
        """Build typed metadata once, or reuse exactly equivalent metadata."""
        with self._lock:
            values["lhc_unit"] = self._unit(values["lhc_unit"])
            values["rhc_unit"] = self._unit(values["rhc_unit"])
            special = {"lhc_unit", "rhc_unit", "header_cards", "polarization_grid_mismatches"}
            scalars = {name: _exact_key(value) for name, value in values.items() if name not in special}
            key = (tuple(scalars.items()), id(values["lhc_unit"]), id(values["rhc_unit"]),
                   id(values["header_cards"]), values["polarization_grid_mismatches"])
            shareable = all(item is not None for item in scalars.values())
            hit = self._metadata.get(key) if shareable else None
            if hit is not None:
                return (hit, True) if _admission_status else hit
            for name in scalars:
                values[name] = self._scalar(values[name])
            values["polarization_grid_mismatches"] = tuple(
                self._scalar(item) for item in values["polarization_grid_mismatches"]
            )
            metadata = ObservationMetadata(**values)
            if shareable:
                self._remember(self._metadata, key, metadata)
            if _admission_status:
                return metadata, shareable and self._metadata.get(key) is metadata
            return metadata


# Reuse only canonical, ordinary timestamps; leap-second and unusual
# syntax always follow the original Astropy path. The status probe is
# an admission check, never a replacement MJD computation.
_CACHEABLE_ISOT = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-5][0-9](?:\.[0-9]{1,6})?)\Z"
)


def _ordinary_utc(match):
    """Probe calendar validity and warning status only. Astropy computes MJD."""
    import erfa

    y, m, d, h, minute, sec = match.groups()
    _, _, status = erfa.ufunc.dtf2d("UTC", int(y), int(m), int(d),
                                   int(h), int(minute), float(sec))
    return status == 0


def validate_utc_second(text):
    """Reject spurious leap seconds that Astropy otherwise rolls forward."""
    import erfa

    if text[17:19].isdigit() and int(text[17:19]) >= 60:
        _, _, status = erfa.ufunc.dtf2d(
            "UTC", int(text[:4]), int(text[5:7]), int(text[8:10]),
            int(text[11:13]), int(text[14:16]), float(text[17:].rstrip("Z")),
        )
        # +1 alone means dubious year. +2 includes time beyond end of day.
        if status not in (0, 1):
            raise ValueError(f"Invalid UTC second in {text!r}")


def can_batch_utc(text):
    match = _CACHEABLE_ISOT.fullmatch(text)
    return match is not None and _ordinary_utc(match)


class _TimestampCache:
    """Exact successful Astropy MJD reuse with a bounded, leap-table key."""

    def __init__(self, limit=2048):
        self._limit = limit
        self._lock = Lock()
        self._values = {}
        self._leaps = None

    def clear(self):
        with self._lock:
            self._values.clear()
            self._leaps = None

    def mjd(self, text, parse):
        import erfa

        # Noncanonical syntax and leap-second values retain scalar parsing,
        # including any warnings/errors, on every occurrence.
        match = _CACHEABLE_ISOT.fullmatch(text)
        if match is None:
            return parse()
        leaps = erfa.leap_seconds.get().tobytes()
        with self._lock:
            if leaps != self._leaps:
                self._values.clear()
                self._leaps = leaps
            if text in self._values:
                return self._values[text]

        result = parse()
        # Only status-zero canonical UTC timestamps are eligible. In
        # particular preserve ERFA dubious-year and end-of-day warnings.
        if _ordinary_utc(match) and erfa.leap_seconds.get().tobytes() == leaps:
            with self._lock:
                if self._leaps == leaps and len(self._values) < self._limit:
                    self._values.setdefault(text, result)
        return result


class _NativeDecode:
    """One context per transactional dataset load, shared only by its decoders."""

    def __init__(self):
        self.metadata = _MetadataPool()
        self.timestamps = _TimestampCache()
        self.batch_utc = False

    def close(self):
        # A retained failure traceback may keep this context alive; it
        # must not keep the interning tables or timestamp cache alive too.
        self.metadata.clear()
        self.timestamps.clear()
