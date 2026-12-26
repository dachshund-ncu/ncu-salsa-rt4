"""Scientific SSDDR working products assembled from finished polarization rows."""

from dataclasses import dataclass, field
from datetime import date
from operator import index
import re

import numpy as np

from ._fits_metadata import validate_utc_second
from .calibration import CalibratedSpectrum, CircularPolarization, ImportedCalibration
from .observation import _ArrayStorage
from .reduction import (
    _C_KMS,
    ReductionGrid,
    Stokes,
    _peak_to_noise,
    edge_rms,
    final_spectrum_noise,
    peak_snr,
    grid_differences,
    stokes_from_circular,
)
from .scientific_contracts import ProfileId, RawReductionProvenance, RestFrequencyPolicy
from .transitions import TransitionRegistry, _bind_registry

Sexagesimal = tuple[str | int | float, str | int | float, str | int | float]
_ISOT = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?", re.ASCII)
_ANGLE_COMPONENT = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")


def _sexagesimal(parts: Sexagesimal, suffixes: str) -> str:
    fields = tuple(str(part) for part in parts)
    if len(fields) != 3 or not all(_ANGLE_COMPONENT.fullmatch(part) for part in fields):
        raise ValueError("Coordinates require three numeric sexagesimal components.")
    padded = [part.zfill(3 if part.startswith("-") else 2) for part in fields]
    return "".join(part + suffix for part, suffix in zip(padded, suffixes, strict=True))


@dataclass(frozen=True, slots=True)
class TuningDifference:
    """One selected occurrence compared with the first scan in the same slot."""

    scan_index: int
    bbc_slot: int
    fields: tuple[str, ...]
    grid_compatible: bool | None
    reference_transition_id: str | None
    transition_id: str | None
    possible_switch_phase: bool

    @property
    def same_effective_rest(self) -> bool:
        """Different declarations that coincide on the effective grid."""
        return "declared_rest_mhz" in self.fields and "rest_mhz" not in self.fields


@dataclass(frozen=True, slots=True)
class SelectionProvenance:
    observation_id: str
    bbc_slot: int
    rest_policy: RestFrequencyPolicy | None
    accepted: tuple[int, ...]
    differences: tuple[TuningDifference, ...]
    registry_digest: str | None = None


@dataclass(frozen=True, slots=True)
class ProductObservation:
    """Observation-average MJD and metadata for the historical first-scan cards."""

    source: str
    observation_mjd: float
    first_utc: str
    ra: Sexagesimal
    dec: Sexagesimal
    az_deg: float
    el_deg: float
    lsr_kms: float | None = None
    barycentric_kms: float | None = None
    integration_seconds: float | None = None
    observation_id: str | None = None
    raw_provenance: RawReductionProvenance | None = field(default=None, kw_only=True, repr=False)
    registry: TransitionRegistry | None = field(default=None, kw_only=True, repr=False)
    source_ra: str = field(init=False)
    source_dec: str = field(init=False)

    def __post_init__(self):
        if self.raw_provenance is not None and self.raw_provenance.registry is not None:
            object.__setattr__(self, "registry", _bind_registry(self.registry, self.raw_provenance.registry))
        if not isinstance(self.source, str) or not self.source.strip() or not self.source.isascii() or not self.source.isprintable():
            raise ValueError("A printable ASCII source name is required.")
        if not np.isfinite((self.observation_mjd, self.az_deg, self.el_deg)).all():
            raise ValueError("Observation MJD, azimuth and elevation must be finite.")
        timestamp = _ISOT.fullmatch(self.first_utc)
        if timestamp is None:
            raise ValueError("First-scan UTC must be an ISO timestamp with a T separator.")
        calendar, hour, minute, second = timestamp.groups()
        date.fromisoformat(calendar)
        validate_utc_second(self.first_utc)
        if int(hour) > 23 or int(minute) > 59 or int(second) > 60:
            raise ValueError("Invalid first-scan UTC time.")
        if self.integration_seconds is not None and (not np.isfinite(self.integration_seconds)
                                                     or self.integration_seconds < 0):
            raise ValueError("Integration time must be finite and nonnegative.")
        object.__setattr__(self, "ra", tuple(self.ra))
        object.__setattr__(self, "dec", tuple(self.dec))
        object.__setattr__(self, "source_ra", _sexagesimal(self.ra, "hms"))
        object.__setattr__(self, "source_dec", _sexagesimal(self.dec, "dms"))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ProductPolarization:
    """One selected BBC grid, its working row and first-raw-scan settings."""

    spectrum: CalibratedSpectrum
    selection: SelectionProvenance | None
    bbc_slot: int
    systemic_kms: float
    hardware_id: int | None
    first_tsys_mk: float | None
    _rest_mhz: float
    nominal_bandwidth_mhz: float | None
    _frequencies: _ArrayStorage = field(repr=False)
    _velocities: _ArrayStorage = field(repr=False)
    rms: float
    snr: float

    def __init__(self, spectrum: CalibratedSpectrum, grid: ReductionGrid, *,
                 bbc_slot: int, systemic_kms: float, hardware_id: int | None = None,
                 first_tsys_mk: float | None = None, selection: SelectionProvenance | None = None):
        if not isinstance(spectrum, CalibratedSpectrum):
            raise TypeError("A ProductPolarization requires a CalibratedSpectrum.")
        slot = index(bbc_slot)
        if not 1 <= slot <= 4:
            raise ValueError("A BBC slot is a one-based index from 1 to 4.")
        if not np.isfinite(grid.rest_mhz) or grid.rest_mhz <= 0 or grid.rest_mhz > np.finfo(float).max / 1e6:
            raise ValueError("Rest frequency must be finite, positive and representable in Hz.")
        if not np.isfinite(systemic_kms) or abs(systemic_kms) >= _C_KMS:
            raise ValueError("Systemic velocity must be finite and below the speed of light in magnitude.")
        row = spectrum.samples
        if row.size < 2 or not np.isfinite(row).all():
            raise ValueError("A scientific FITS polarization needs at least two finite channels.")
        frequencies = np.asarray(grid.frequency_mhz, dtype=np.float64)
        velocities = np.asarray(grid.velocity_kms, dtype=np.float64)
        for axis in (frequencies, velocities):
            if (axis.shape != row.shape or not np.isfinite(axis).all()
                    or not (axis[1:] > axis[:-1]).all()):
                raise ValueError("Both working axes must be finite, increasing and match the spectrum.")
        rms = final_spectrum_noise(row)
        if selection is not None and selection.bbc_slot != slot:
            raise ValueError("Selected BBC differs from the reduction provenance.")
        object.__setattr__(self, "selection", selection)
        object.__setattr__(self, "spectrum", spectrum)
        object.__setattr__(self, "bbc_slot", slot)
        object.__setattr__(self, "systemic_kms", float(systemic_kms))
        object.__setattr__(self, "hardware_id", None if hardware_id is None else index(hardware_id))
        object.__setattr__(self, "first_tsys_mk", None if first_tsys_mk is None else float(first_tsys_mk))
        object.__setattr__(self, "_rest_mhz", float(grid.rest_mhz))
        object.__setattr__(self, "nominal_bandwidth_mhz", grid.nominal_bandwidth_mhz)
        object.__setattr__(self, "_frequencies", _ArrayStorage.capture(frequencies))
        object.__setattr__(self, "_velocities", _ArrayStorage.capture(velocities))
        object.__setattr__(self, "rms", rms)
        object.__setattr__(self, "snr", _peak_to_noise(row, rms))

    @property
    def noise_std(self) -> float:
        return self.rms

    @property
    def noise_snr(self) -> float:
        return self.snr

    @property
    def legacy_rms(self) -> float:
        return edge_rms(self.spectrum.samples)

    @property
    def legacy_snr(self) -> float:
        return peak_snr(self.spectrum.samples)

    @property
    def grid(self) -> ReductionGrid:
        return ReductionGrid(self._rest_mhz, self._frequencies.values, self._velocities.values, self.nominal_bandwidth_mhz)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ReducedProduct:
    """An SSDDR working pair and derived Stokes values before FITS conversion."""

    observation: ProductObservation
    lhc: ProductPolarization
    rhc: ProductPolarization
    grid_differences: tuple[float, float] | None
    _i: _ArrayStorage = field(repr=False)
    _v: _ArrayStorage = field(repr=False)

    @property
    def fits_profile(self) -> ProfileId:
        """Coordinate provenance of the default serialized product."""
        if self.lhc.nominal_bandwidth_mhz is None or self.rhc.nominal_bandwidth_mhz is None:
            return ProfileId.RT4_EXPLICIT
        return ProfileId.RT4_FULL_BAND

    def __init__(self, observation: ProductObservation, lhc: ProductPolarization,
                 rhc: ProductPolarization, *, allow_grid_mismatch: bool = False):
        if not isinstance(lhc, ProductPolarization) or not isinstance(rhc, ProductPolarization):
            raise TypeError("A ReducedProduct requires validated ProductPolarization rows.")
        raw = observation.raw_provenance
        for row in (lhc, rhc):
            if row.selection is not None and (
                row.selection.observation_id != observation.observation_id
                or row.selection.rest_policy != (raw.rest_policy if raw else None)
                or row.selection.registry_digest != (observation.registry.digest if observation.registry else None)
            ):
                raise ValueError("Polarization belongs to a different observation, REST policy or registry.")
        left = lhc.spectrum.samples
        right = rhc.spectrum.samples
        if left.shape != right.shape:
            raise ValueError("Circular polarizations must have the same channel count.")
        if (lhc.spectrum.calibration.factor is None) != (rhc.spectrum.calibration.factor is None):
            raise ValueError("The SSDDR product requires both polarizations calibrated or both uncalibrated.")
        self._check_calibration(lhc, "LHC", observation.observation_mjd)
        self._check_calibration(rhc, "RHC", observation.observation_mjd)
        differences = grid_differences(lhc.grid, rhc.grid)
        if differences is not None and not allow_grid_mismatch:
            raise ValueError("The BBC grids differ. Explicitly allow index-wise pairing.")
        stokes = stokes_from_circular(left, right)
        object.__setattr__(self, "observation", observation)
        object.__setattr__(self, "lhc", lhc)
        object.__setattr__(self, "rhc", rhc)
        object.__setattr__(self, "grid_differences", differences)
        object.__setattr__(self, "_i", _ArrayStorage.capture(stokes.i))
        object.__setattr__(self, "_v", _ArrayStorage.capture(stokes.v))

    @staticmethod
    def _check_calibration(row: ProductPolarization, pol: CircularPolarization, mjd: float) -> None:
        source = row.spectrum.calibration.table
        if source is not None and (source.polarization != pol or source.rest_mhz != row.grid.rest_mhz
                                   or source.observation_mjd != mjd):
            raise ValueError(f"{pol} table calibration coordinates differ from the product metadata.")

    @property
    def stokes(self) -> Stokes:
        return Stokes(self._i.values, self._v.values)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SuppliedPolarization:
    """External working samples with frequencies in FITS order and velocities in working order."""

    bbc_slot: int
    systemic_kms: float
    hardware_id: int | None
    first_tsys_mk: float | None
    rest_mhz: float
    amplitude_unit: str | None
    calibration: ImportedCalibration | None
    nominal_bandwidth_mhz: float | None
    _samples: _ArrayStorage = field(repr=False)
    _frequencies: _ArrayStorage = field(repr=False)
    _velocities: _ArrayStorage = field(repr=False)

    def __init__(self, samples: np.ndarray, frequency_mhz: np.ndarray, velocity_kms: np.ndarray, *,
                 rest_mhz: float, bbc_slot: int, systemic_kms: float, amplitude_unit: str | None,
                 hardware_id: int | None = None, first_tsys_mk: float | None = None,
                 calibration: ImportedCalibration | None = None, nominal_bandwidth_mhz: float | None = None):
        slot = index(bbc_slot)
        if not 1 <= slot <= 4:
            raise ValueError("A BBC slot is a one-based index from 1 to 4.")
        if not np.isfinite(rest_mhz) or rest_mhz <= 0 or rest_mhz > np.finfo(float).max / 1e6:
            raise ValueError("Rest frequency must be finite, positive and representable in Hz.")
        if not np.isfinite(systemic_kms):
            raise ValueError("Supplied systemic velocity must be finite.")
        if amplitude_unit is not None and not isinstance(amplitude_unit, str):
            raise TypeError("A supplied amplitude unit must be text or None.")
        if calibration is not None and not isinstance(calibration, ImportedCalibration):
            raise TypeError("Supplied calibration requires an ImportedCalibration declaration.")
        arrays = (samples, frequency_mhz, velocity_kms)
        if any(np.ma.is_masked(array) for array in arrays):
            raise ValueError("Supply samples and axes with any masks already applied.")
        storage = tuple(_ArrayStorage.capture(array) for array in arrays)
        size = storage[0].size
        if not size or any(array.size != size or not np.isfinite(array.values).all() for array in storage):
            raise ValueError("Supplied samples and axes must have the same nonzero length and finite values.")
        object.__setattr__(self, "bbc_slot", slot)
        object.__setattr__(self, "systemic_kms", float(systemic_kms))
        object.__setattr__(self, "hardware_id", None if hardware_id is None else index(hardware_id))
        object.__setattr__(self, "first_tsys_mk", None if first_tsys_mk is None else float(first_tsys_mk))
        object.__setattr__(self, "rest_mhz", float(rest_mhz))
        object.__setattr__(self, "amplitude_unit", amplitude_unit)
        object.__setattr__(self, "calibration", calibration)
        object.__setattr__(self, "nominal_bandwidth_mhz", nominal_bandwidth_mhz)
        for name, array in zip(("_samples", "_frequencies", "_velocities"), storage, strict=True):
            object.__setattr__(self, name, array)

    @property
    def samples(self) -> np.ndarray:
        return self._samples.values

    @property
    def frequency_mhz(self) -> np.ndarray:
        return self._frequencies.values

    @property
    def velocity_kms(self) -> np.ndarray:
        return self._velocities.values


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SuppliedSpectralProduct:
    """Two externally supplied circular rows and explicit observation metadata."""

    observation: ProductObservation
    lhc: SuppliedPolarization
    rhc: SuppliedPolarization
    grid_differences: tuple[float, float] | None

    @property
    def fits_profile(self) -> ProfileId:
        """Coordinate provenance of the default serialized product."""
        if self.lhc.nominal_bandwidth_mhz is None or self.rhc.nominal_bandwidth_mhz is None:
            return ProfileId.RT4_EXPLICIT
        return ProfileId.RT4_FULL_BAND

    def __init__(self, observation: ProductObservation, lhc: SuppliedPolarization,
                 rhc: SuppliedPolarization):
        if not isinstance(observation, ProductObservation):
            raise TypeError("A supplied product requires explicit ProductObservation metadata.")
        if not isinstance(lhc, SuppliedPolarization) or not isinstance(rhc, SuppliedPolarization):
            raise TypeError("A supplied product requires two SuppliedPolarization rows.")
        if lhc._samples.size != rhc._samples.size:
            raise ValueError("Circular polarizations must have the same channel count.")
        object.__setattr__(self, "observation", observation)
        object.__setattr__(self, "lhc", lhc)
        object.__setattr__(self, "rhc", rhc)
        object.__setattr__(self, "grid_differences", grid_differences(lhc, rhc))
