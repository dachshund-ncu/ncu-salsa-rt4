"""Deterministic SSDDR amplitude calibration from caller-supplied resources."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from operator import index
from pathlib import Path
from typing import Literal

import numpy as np

from .observation import _ArrayStorage

CircularPolarization = Literal["LHC", "RHC"]
_POLARIZATIONS = ("LHC", "RHC")
_MEMBERS = ("CALTAB_L1", "CALTAB_R1")


class InvalidCalibrationError(ValueError):
    """The supplied resource, factor or calibration request is invalid."""


class CalibrationUnavailableError(ValueError):
    """No supplied table covers the requested observing band."""


class CalibrationDomainError(ValueError):
    """The epoch is outside the chosen polarization's table coverage."""


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationCurve:
    """Effective samples for one polarization, after stable duplicate handling."""

    identity: str
    checksum: str
    _epochs: _ArrayStorage = field(repr=False)
    _coefficients: _ArrayStorage = field(repr=False)

    @property
    def samples(self) -> tuple[np.ndarray, np.ndarray]:
        return self._epochs.values, self._coefficients.values

    @property
    def coverage_mjd(self) -> tuple[float, float]:
        epochs = self._epochs.values
        return float(epochs[0]), float(epochs[-1])


def _parse_curve(raw: bytes | str, identity: str) -> CalibrationCurve:
    if not isinstance(raw, (bytes, str)):
        raise InvalidCalibrationError(f"A complete UTF-8 table is required for {identity}.")
    try:
        if isinstance(raw, str):
            content = raw
            checksum = sha256(raw.encode("utf-8")).hexdigest()
        else:
            content = raw.decode("utf-8")
            checksum = sha256(raw).hexdigest()
    except UnicodeError as exc:
        raise InvalidCalibrationError(f"Invalid UTF-8 in {identity}.") from exc
    rows = [line for line in content.splitlines() if line.split("#", 1)[0].strip()]
    if not rows:
        raise InvalidCalibrationError(f"Empty calibration table: {identity}")
    try:
        epochs, coefficients = np.loadtxt(rows, usecols=(0, 1), unpack=True, ndmin=2)
    except ValueError as exc:
        raise InvalidCalibrationError(f"Calibration parsing failed for {identity}: {exc}") from exc
    epochs += 50000.
    if not np.isfinite(epochs).all():
        raise InvalidCalibrationError(f"Calibration epochs must be finite: {identity}")
    if not np.isfinite(coefficients).all() or not (coefficients > 0).all():
        raise InvalidCalibrationError(f"Calibration coefficients must be finite and positive: {identity}")
    order = np.argsort(epochs, kind="stable")
    epochs = epochs[order]
    coefficients = coefficients[order]
    keep = np.r_[epochs[:-1] != epochs[1:], True]
    return CalibrationCurve(identity, checksum,
                            _ArrayStorage.capture(epochs[keep]), _ArrayStorage.capture(coefficients[keep]))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class CalibrationBand:
    """A complete LHC/RHC pair for an explicitly supplied open GHz interval."""

    label: str
    bounds_ghz: tuple[float, float]
    generation: str | None
    lhc: CalibrationCurve
    rhc: CalibrationCurve

    def __init__(self, label: str, bounds_ghz: tuple[float, float], *,
                 lhc: bytes | str, rhc: bytes | str, generation: str | None = None):
        try:
            limits = np.asarray(bounds_ghz, dtype=float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise InvalidCalibrationError("Invalid calibration frequency bounds.") from exc
        if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 < limits[0] < limits[1]:
            raise InvalidCalibrationError("Calibration frequency bounds must be finite, positive and increasing.")
        if not isinstance(label, str) or not label.strip():
            raise InvalidCalibrationError("A calibration band label is required.")
        if generation is not None and not isinstance(generation, str):
            raise InvalidCalibrationError("Calibration generation must be text or None.")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "bounds_ghz", (float(limits[0]), float(limits[1])))
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "lhc", _parse_curve(lhc, f"{label}/{_MEMBERS[0]}"))
        object.__setattr__(self, "rhc", _parse_curve(rhc, f"{label}/{_MEMBERS[1]}"))

    @classmethod
    def from_files(cls, label: str, bounds_ghz: tuple[float, float], *,
                   lhc: str | Path, rhc: str | Path, generation: str | None = None) -> "CalibrationBand":
        """Read two explicitly named local files. Missing files propagate OSError."""
        return cls(label, bounds_ghz, lhc=Path(lhc).read_bytes(), rhc=Path(rhc).read_bytes(),
                   generation=generation)


def parse_calibration_snapshot(snapshot: Mapping) -> tuple[CalibrationBand, ...]:
    """Interpret the scientific fields of an SSDDR version-1 snapshot in memory."""
    try:
        if type(snapshot["version"]) is not int or snapshot["version"] != 1:
            raise InvalidCalibrationError("Unsupported calibration snapshot version.")
        generation = snapshot["generation"]
        if not isinstance(generation, str):
            raise InvalidCalibrationError("Calibration snapshot generation must be text.")
        bands = []
        for entry in snapshot["bands"]:
            members = entry["tables"]
            if tuple(member["name"] for member in members) != _MEMBERS:
                raise InvalidCalibrationError(f"{entry['label']}: incomplete or unordered LHC/RHC pair.")
            left, right = members
            if not isinstance(left["text"], str) or not isinstance(right["text"], str):
                raise InvalidCalibrationError(f"{entry['label']}: snapshot member text must be UTF-8 text.")
            band = CalibrationBand(entry["label"], entry["bounds_ghz"], lhc=left["text"],
                                   rhc=right["text"], generation=generation)
            for curve, member in zip((band.lhc, band.rhc), members, strict=True):
                if curve.checksum != member["sha256"]:
                    raise InvalidCalibrationError(f"{curve.identity}: checksum mismatch.")
                if curve.coverage_mjd != tuple(member["coverage_mjd"]):
                    raise InvalidCalibrationError(f"{curve.identity}: incorrect coverage metadata.")
            bands.append(band)
    except (TypeError, KeyError) as exc:
        raise InvalidCalibrationError("Malformed calibration snapshot.") from exc

    if not bands:
        raise InvalidCalibrationError("Calibration snapshot contains no complete table pairs.")
    if len({band.label for band in bands}) != len(bands):
        raise InvalidCalibrationError("Duplicate calibration band labels.")
    ordered = sorted(band.bounds_ghz for band in bands)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise InvalidCalibrationError("Calibration frequency bands overlap.")
    return tuple(bands)


@dataclass(frozen=True, slots=True)
class TableProvenance:
    band: CalibrationBand
    polarization: CircularPolarization
    rest_mhz: float
    observation_mjd: float
    epochs: tuple[float, float]

    @property
    def curve(self) -> CalibrationCurve:
        return self.band.lhc if self.polarization == "LHC" else self.band.rhc


def _positive_factor(value: float | None) -> float:
    if not isinstance(value, (float, int, np.floating, np.integer)):
        raise InvalidCalibrationError("Calibration coefficients must be finite and positive.")
    try:
        factor = float(value)
    except OverflowError as exc:
        raise InvalidCalibrationError("Calibration coefficients must be finite and positive.") from exc
    if not np.isfinite(factor) or factor <= 0:
        raise InvalidCalibrationError("Calibration coefficients must be finite and positive.")
    return factor


@dataclass(frozen=True, slots=True)
class ImportedCalibration:
    """An external declaration about supplied samples and its original binding."""

    factor: float | None
    method: str | None
    table_identity: str | None = None
    table_checksum: str | None = None
    generation: str | None = None
    observation_mjd: float | None = None
    epochs: tuple[float | None, float | None] | None = None
    coverage_mjd: tuple[float | None, float | None] | None = None
    polarization: CircularPolarization | None = None
    bbc_slot: int | None = None
    hardware_id: int | None = None
    rest_mhz: float | None = None

    def __post_init__(self):
        if self.factor is not None:
            if self.method == "NONE":
                raise InvalidCalibrationError("An applied factor cannot use method NONE.")
            object.__setattr__(self, "factor", _positive_factor(self.factor))
        if self.polarization is not None and self.polarization not in _POLARIZATIONS:
            raise InvalidCalibrationError("Imported polarization must be LHC, RHC or None.")
        if self.bbc_slot is not None:
            slot = index(self.bbc_slot)
            if not 1 <= slot <= 4:
                raise InvalidCalibrationError("An imported BBC slot is a one-based index from 1 to 4.")
            object.__setattr__(self, "bbc_slot", slot)
        if self.hardware_id is not None:
            object.__setattr__(self, "hardware_id", index(self.hardware_id))
        for field_name in ("method", "table_identity", "table_checksum", "generation"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or
                                      (value and not value.isprintable()) or
                                      (field_name != "table_identity" and not value.isascii())):
                raise InvalidCalibrationError(f"Invalid text for imported {field_name}.")
        for field_name in ("observation_mjd", "rest_mhz"):
            value = getattr(self, field_name)
            if value is not None:
                if not np.isfinite(value) or (field_name == "rest_mhz" and value <= 0):
                    raise InvalidCalibrationError(f"Invalid imported {field_name}.")
                object.__setattr__(self, field_name, float(value))
        for field_name in ("epochs", "coverage_mjd"):
            pair = getattr(self, field_name)
            if pair is not None:
                values = tuple(pair)
                if len(values) != 2 or any(value is not None and not np.isfinite(value) for value in values):
                    raise InvalidCalibrationError(f"Imported {field_name} requires two finite or unknown epochs.")
                object.__setattr__(self, field_name, tuple(None if v is None else float(v) for v in values))


@dataclass(frozen=True, slots=True)
class Calibration:
    """The effective decision for a single circular polarization."""

    method: Literal["NONE", "MANUAL", "EXACT", "INTERP", "ENDPOINT"]
    factor: float | None = None
    table: TableProvenance | None = None
    manual_source: str | None = None
    reason: str | None = None

    def __post_init__(self):
        if self.method == "NONE":
            if self.factor is not None or self.table is not None or self.manual_source is not None:
                raise InvalidCalibrationError("Uncalibrated data cannot carry an applied factor or source.")
            if not isinstance(self.reason, str) or not self.reason.strip():
                raise InvalidCalibrationError("An uncalibrated result needs an explicit reason.")
        else:
            object.__setattr__(self, "factor", _positive_factor(self.factor))
            if self.reason is not None:
                raise InvalidCalibrationError("An applied calibration cannot carry an uncalibrated reason.")
            if self.method == "MANUAL":
                if self.table is not None:
                    raise InvalidCalibrationError("A manual factor cannot carry table provenance.")
                if self.manual_source is not None and not isinstance(self.manual_source, str):
                    raise InvalidCalibrationError("Manual provenance must be text or None.")
            elif (self.method not in ("EXACT", "INTERP", "ENDPOINT")
                  or not isinstance(self.table, TableProvenance) or self.manual_source is not None):
                raise InvalidCalibrationError("A table factor requires table provenance.")


def no_calibration(*, reason: str = "disabled") -> Calibration:
    """Explicitly retain unscaled amplitudes, optionally recording unavailability."""
    return Calibration("NONE", reason=reason)


def manual_calibration(factor: float, *, source: str | None = None) -> Calibration:
    """Use a supplied positive Jy/K factor with optional caller provenance."""
    return Calibration("MANUAL", factor, manual_source=source)


def unscale_supplied_calibrated_row(samples: np.ndarray, factor: float) -> np.ndarray:
    """Divide a supplied working row in Float64 and return caller-owned samples."""
    factor = _positive_factor(factor)
    working = np.array(samples, dtype=float, copy=True)
    if working.ndim != 1:
        raise ValueError("Inverse calibration requires a one-dimensional supplied row.")
    working /= factor
    return working


def table_calibration(
    bands: Iterable[CalibrationBand], *, rest_mhz: float, observation_mjd: float,
    polarization: CircularPolarization, use_nearest: bool = False,
) -> Calibration:
    """Evaluate one polarization of the unique supplied band covering rest_mhz."""
    if polarization not in _POLARIZATIONS:
        raise InvalidCalibrationError("Select LHC or RHC for table calibration.")
    if not np.isfinite(rest_mhz) or rest_mhz <= 0:
        raise InvalidCalibrationError("Rest frequency must be finite and positive.")
    if not np.isfinite(observation_mjd):
        raise InvalidCalibrationError("Observation MJD must be finite.")
    if type(use_nearest) is not bool:
        raise InvalidCalibrationError("Endpoint fallback must be explicitly True or False.")
    frequency = rest_mhz / 1000.0
    matches = [band for band in bands if band.bounds_ghz[0] < frequency < band.bounds_ghz[1]]
    if not matches:
        raise CalibrationUnavailableError(f"No calibration table covers {frequency:g} GHz.")
    if len(matches) > 1:
        raise InvalidCalibrationError(f"Multiple calibration tables cover {frequency:g} GHz.")
    (band,) = matches
    curve = band.lhc if polarization == "LHC" else band.rhc
    epochs, coefficients = curve.samples
    date = observation_mjd
    if not epochs[0] <= date <= epochs[-1]:
        if not use_nearest:
            raise CalibrationDomainError(
                f"{band.label} {polarization}: observation MJD {date} is outside calibration "
                f"coverage [{epochs[0]}, {epochs[-1]}]."
            )
        index = 0 if date < epochs[0] else -1
        method = "ENDPOINT"
        factor = float(coefficients[index])
        lower = upper = epochs[index]
    else:
        factor = float(np.interp(date, epochs, coefficients))
        index = np.searchsorted(epochs, date)
        upper = epochs[index]
        method = "EXACT" if upper == date else "INTERP"
        lower = upper if method == "EXACT" else epochs[index - 1]
    provenance = TableProvenance(band, polarization, float(rest_mhz), float(date),
                                 (float(lower), float(upper)))
    return Calibration(method, factor, table=provenance)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class UnscaledSpectrum:
    """Owned working samples before physical flux-density calibration."""

    _samples: _ArrayStorage = field(repr=False)
    amplitude_unit: str | None

    def __init__(self, samples: np.ndarray, *, amplitude_unit: str | None):
        if np.ma.is_masked(samples):
            raise ValueError("Supply the edited working row with its mask already applied.")
        row = np.asarray(samples)
        if row.ndim != 1 or not row.size or row.dtype.kind != "f":
            raise ValueError("An unscaled spectrum needs a nonempty one-dimensional floating-point row.")
        object.__setattr__(self, "_samples", _ArrayStorage.capture(row))
        object.__setattr__(self, "amplitude_unit", amplitude_unit)

    @property
    def samples(self) -> np.ndarray:
        return self._samples.values


@dataclass(frozen=True, slots=True, eq=False)
class CalibratedSpectrum:
    """A row with an explicit calibration state, including intentional no calibration."""

    unscaled: UnscaledSpectrum
    calibration: Calibration
    _samples: _ArrayStorage = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.calibration, Calibration):
            raise TypeError("Supply an explicit Calibration decision.")

    @property
    def samples(self) -> np.ndarray:
        return self._samples.values

    @property
    def amplitude_unit(self) -> str | None:
        return self.unscaled.amplitude_unit if self.calibration.factor is None else "Jy"


def apply_calibration(unscaled: UnscaledSpectrum, calibration: Calibration) -> CalibratedSpectrum:
    """Apply a factor once to the original unscaled row, preserving its dtype."""
    if not isinstance(unscaled, UnscaledSpectrum):
        raise TypeError("Calibration requires the original UnscaledSpectrum.")
    if not isinstance(calibration, Calibration):
        raise TypeError("Supply an explicit Calibration decision.")
    if calibration.factor is None:
        return CalibratedSpectrum(unscaled, calibration, unscaled._samples)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = unscaled.samples * calibration.factor
    if not np.isfinite(scaled).all():
        raise InvalidCalibrationError("Calibration gives nonfinite spectrum values.")
    return CalibratedSpectrum(unscaled, calibration, _ArrayStorage.capture(scaled))
