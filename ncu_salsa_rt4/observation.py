"""Immutable reduced-observation records, retaining the legacy SALSA science.

Array storage is immutable bytes, not merely a NumPy WRITEABLE flag. Each
access returns a fresh read-only ndarray header over that storage; reshaping
a returned view cannot mutate a record or another observation's axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TYPE_CHECKING
from uuid import uuid4

import numpy as np

from .noise import CLIPPED_NOISE, ClippedEstimate

from .spectral_axis import SpectralAxis, TabulatedAxis, EXPLICIT, FULL_BAND, ROW_CENTRES
from .scientific_contracts import (
    RT4_FULL_BAND, RT4_ROW_CENTRES, RT4_EXPLICIT,
    FitsUpstreamProvenance, NativeGridGeometry, SALSA_FITS, ScientificProfile,
    UNKNOWN_FITS_UPSTREAM,
)

if TYPE_CHECKING:
    from .fits_spectrum import FitsSpectrum

HeaderValue = str | int | float | bool | complex | None
Polarization = Literal["I", "V", "LHC", "RHC"]


def _header_scalar(value) -> HeaderValue:
    # FITS header values are normally immutable scalars. Preserve unusual
    # declarations as text rather than passing mutable foreign objects through.
    if isinstance(value, (str, int, float, bool, complex)) or value is None:
        return value
    return repr(value)


@dataclass(frozen=True, slots=True)
class HeaderCard:
    keyword: str
    value: HeaderValue
    comment: str = ""


@dataclass(frozen=True, slots=True)
class UnitDeclaration:
    """Original per-column and BUNIT declarations plus the effective fallback."""

    column_card: str
    column_present: bool
    column_value: HeaderValue
    bunit_present: bool
    bunit_value: HeaderValue

    @classmethod
    def from_header(cls, header, column_card: str) -> UnitDeclaration:
        missing = object()
        column = header.get(column_card, missing)
        fallback = header.get("BUNIT", missing)
        return cls(column_card, column is not missing, _header_scalar(None if column is missing else column),
                   fallback is not missing, _header_scalar(None if fallback is missing else fallback))

    @property
    def effective(self) -> str | None:
        for value in (self.column_value, self.bunit_value):
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @property
    def source_card(self) -> str | None:
        if isinstance(self.column_value, str) and self.column_value.strip():
            return self.column_card
        if isinstance(self.bunit_value, str) and self.bunit_value.strip():
            return "BUNIT"
        return None

    @property
    def malformed_cards(self) -> tuple[str, ...]:
        return tuple(card for card, value in ((self.column_card, self.column_value), ("BUNIT", self.bunit_value))
                     if value is not None and not isinstance(value, str))

    @property
    def conflicting_fallback(self) -> bool:
        a, b = self.column_value, self.bunit_value
        return (isinstance(a, str) and isinstance(b, str) and bool(a.strip()) and bool(b.strip())
                and a.strip() != b.strip())


@dataclass(frozen=True, slots=True)
class AmplitudeUnitDiagnostics:
    """Informational only, never a sample-selection or admission criterion."""

    declared: tuple[str, ...]
    undeclared_count: int
    malformed_count: int
    conflicting_fallback_count: int

    @classmethod
    def from_declarations(cls, declarations) -> AmplitudeUnitDiagnostics:
        known = set()
        missing = malformed = fallback = 0
        for declaration in declarations:
            effective = declaration.effective
            if effective is None:
                missing += 1
            else:
                known.add(effective)
            malformed += bool(declaration.malformed_cards)
            fallback += declaration.conflicting_fallback
        return cls(tuple(sorted(known)), missing, malformed, fallback)

    @property
    def conflicting(self) -> bool:
        return len(self.declared) > 1 or self.conflicting_fallback_count > 0

    @property
    def label(self) -> str:
        if self.conflicting:
            return "mixed units"
        if self.malformed_count or (self.declared and self.undeclared_count):
            return "uncertain units"
        return self.declared[0] if self.declared else "undeclared"

    @property
    def messages(self) -> tuple[str, ...]:
        messages = []
        if self.conflicting:
            messages.append("Conflicting amplitude units: raw arithmetic may be physically meaningless; no conversion.")
        if self.undeclared_count:
            messages.append("Missing amplitude unit declarations; no unit inferred.")
        if self.malformed_count:
            messages.append("Malformed amplitude unit declarations; preserved as metadata.")
        return tuple(messages)


@dataclass(frozen=True, slots=True)
class ObservationIdentity:
    """Identity of an admitted occurrence, not a physical source or epoch ID.

    IDs survive record selection and adapter round trips, but independent
    loads allocate new IDs. Input ordinals include filtered occurrences.
    """

    observation_id: str
    input_index: int
    filename: str
    source_path: str | None = None

    @classmethod
    def create(cls, filename: str, source_path: str | None = None,
               input_index: int = 0) -> ObservationIdentity:
        return cls(uuid4().hex, input_index, filename, source_path)


@dataclass(frozen=True, slots=True)
class ObservationMetadata:
    """Typed legacy RT4 FITS metadata. Range is the declared FRQ_RANG card.

    No physical reinterpretation of coordinate, time or window conventions
    is implied by this record. Header cards preserve HDU 1 declarations.
    """

    source_name: str
    iso_time: str
    mjd: float
    rest_frequency_hz: float
    declared_range_mhz: float
    systemic_velocity_kms: float
    doppler_total_kms: float
    equinox: float
    right_ascension: str | int | float
    declination: str | int | float
    azimuth_deg: float
    zenith_distance_deg: float
    molecule: str
    system_temperature_k: float
    tsys_lhc_k: float
    tsys_rhc_k: float
    lhc_unit: UnitDeclaration
    rhc_unit: UnitDeclaration
    has_polarization_rest: bool
    polarization_grid_mismatches: tuple[str, ...]
    header_cards: tuple[HeaderCard, ...] = ()
    coordinate_policy: str = "legacy_salsa"
    time_scale: str = "UTC"
    taper_provenance: str = "unknown"
    input_axis: SpectralAxis | TabulatedAxis | None = None
    axis_warning: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "header_cards", tuple(self.header_cards))
        object.__setattr__(self, "polarization_grid_mismatches", tuple(self.polarization_grid_mismatches))

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return AmplitudeUnitDiagnostics.from_declarations((self.lhc_unit, self.rhc_unit))

    @property
    def scientific_profile(self) -> ScientificProfile:
        """Reader convention only; not a claim about the upstream producer."""
        if self.coordinate_policy == FULL_BAND:
            return RT4_FULL_BAND
        if self.coordinate_policy == EXPLICIT:
            return RT4_EXPLICIT
        if self.coordinate_policy == ROW_CENTRES:
            return RT4_ROW_CENTRES
        return SALSA_FITS

    @property
    def upstream_provenance(self) -> FitsUpstreamProvenance:
        """Original cards remain available; this reader does not establish their provenance."""
        return UNKNOWN_FITS_UPSTREAM

    def header_value(self, keyword: str, default=None):
        """Return a preserved original HDU 1 card value (last occurrence)."""
        for card in reversed(self.header_cards):
            if card.keyword == keyword:
                return card.value
        return default


@dataclass(frozen=True, slots=True)
class _ArrayStorage:
    dtype: np.dtype
    data: bytes = field(repr=False)

    @classmethod
    def capture(cls, values: np.ndarray) -> _ArrayStorage:
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iuf":
            raise ValueError("Native spectral arrays must be one-dimensional and real numeric")
        # A complete contiguous view already backed by immutable bytes can
        # survive an adapter round trip without another payload allocation.
        if isinstance(array.base, bytes) and array.flags.c_contiguous and array.nbytes == len(array.base):
            return cls(array.dtype, array.base)
        return cls(array.dtype, array.tobytes(order="C"))

    @property
    def values(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=self.dtype)

    @property
    def size(self) -> int:
        return len(self.data) // self.dtype.itemsize


@dataclass(frozen=True, slots=True, eq=False)
class NativeVelocityAxis:
    """Exact immutable native velocity centers in km/s, in reader order."""

    _storage: _ArrayStorage = field(repr=False)

    @classmethod
    def from_values(cls, values: np.ndarray) -> NativeVelocityAxis:
        storage = _ArrayStorage.capture(values)
        array = storage.values
        if not np.isfinite(array).all() or not (np.all(array[1:] > array[:-1]) or np.all(array[1:] < array[:-1])):
            raise ValueError("Native velocity centers must be finite and strictly monotone")
        return cls(storage)

    @property
    def values(self) -> np.ndarray:
        return self._storage.values

    @property
    def size(self) -> int:
        return self._storage.size

    @property
    def nbytes(self) -> int:
        return len(self._storage.data)

    @property
    def geometry(self) -> NativeGridGeometry:
        """Measure the existing axis on demand; retain no additional buffers."""
        values = self.values
        if not self.size:
            return NativeGridGeometry(0, None, None, None, None, None)
        first, last = float(values[0]), float(values[-1])
        spacing = np.abs(np.diff(values.astype(float, copy=False)))
        return NativeGridGeometry(self.size, first, last, abs(last - first),
                                  float(spacing.min()) if spacing.size else None,
                                  float(spacing.max()) if spacing.size else None)


class _AxisPool:
    """Dataset-local exact byte interning; no approximate matching or global cache."""

    def __init__(self):
        self._axes: dict[_ArrayStorage, NativeVelocityAxis] = {}
        self._canonical: set[NativeVelocityAxis] = set()

    def intern(self, axis: NativeVelocityAxis) -> NativeVelocityAxis:
        # Already interned axis objects (e.g. publication of a prepared
        # dataset) need not hash their entire immutable byte payload again.
        if axis in self._canonical:
            return axis
        canonical = self._axes.setdefault(axis._storage, axis)
        self._canonical.add(canonical)
        return canonical


    def clear(self):
        self._axes.clear()
        self._canonical.clear()


@dataclass(frozen=True, slots=True)
class PolarizationRms:
    i: float
    v: float
    lhc: float
    rhc: float
    estimator: str | None = None
    region_policy: str | None = None
    diagnostics: tuple[ClippedEstimate, ...] = ()


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class NativeSpectrum:
    """Immutable reduced spectrum with its own identity and native grid.

    Values preserve the decoded dtype (including byte order), established
    Stokes arithmetic, named noise provenance and zeroed edges. Derived rows are stored, not
    recalculated on access. All views borrow immutable storage.
    """

    identity: ObservationIdentity
    metadata: ObservationMetadata
    axis: NativeVelocityAxis
    rms: PolarizationRms
    _i: _ArrayStorage = field(repr=False)
    _v: _ArrayStorage = field(repr=False)
    _lhc: _ArrayStorage = field(repr=False)
    _rhc: _ArrayStorage = field(repr=False)
    zeroed_edges: int = 0

    def __post_init__(self):
        if any(row.size != self.axis.size for row in (self._i, self._v, self._lhc, self._rhc)):
            raise ValueError("Native spectral rows must match their native velocity axis")
        if not np.isfinite(self.metadata.mjd):
            raise ValueError("Observation MJD must be finite")

    @classmethod
    def from_fits(cls, source, *, noise_estimator=CLIPPED_NOISE) -> NativeSpectrum:
        from .fits_spectrum import FitsSpectrum
        from os import PathLike, fspath
        return FitsSpectrum(fspath(source) if isinstance(source, PathLike) else source,
                            noise_estimator=noise_estimator).to_record()

    @property
    def velocity(self) -> np.ndarray:
        return self.axis.values

    @property
    def channel_count(self) -> int:
        return self.axis.size

    @property
    def stokes_i(self) -> np.ndarray:
        return self._i.values

    @property
    def stokes_v(self) -> np.ndarray:
        return self._v.values

    @property
    def lhc(self) -> np.ndarray:
        return self._lhc.values

    @property
    def rhc(self) -> np.ndarray:
        return self._rhc.values

    def samples(self, polarization: Polarization = "I") -> np.ndarray:
        """Read-only borrowed 1D row, in the observation's native order."""
        return {"I": self._i, "V": self._v, "LHC": self._lhc, "RHC": self._rhc}[polarization].values

    @property
    def sample_nbytes(self) -> int:
        return sum(len(r.data) for r in (self._i, self._v, self._lhc, self._rhc))

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return self.metadata.unit_diagnostics

    @property
    def scientific_profile(self) -> ScientificProfile:
        return self.metadata.scientific_profile

    def to_fits_spectrum(self, *, writable: bool = True) -> FitsSpectrum:
        """Compatibility adapter: independent writable arrays or borrowed read-only views."""
        from .fits_spectrum import FitsSpectrum
        return FitsSpectrum.from_record(self, writable=writable)
