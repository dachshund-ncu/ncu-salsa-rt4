from collections.abc import Iterable
from copy import copy
from dataclasses import replace
from functools import partial
from operator import attrgetter
import os
from typing import BinaryIO, Literal
import warnings

import numpy as np
import pandas as pd
from werkzeug.datastructures import FileStorage

from ._fits_loading import ordered_decode, validate_workers
from ._fits_selection import FitsLoadDiagnostics, select_inputs
from .fits_spectrum import FitsSpectrum, REST_TOLERANCE_HZ, VELOCITY_TOLERANCE_KMS
from .noise import CLIPPED_NOISE, validate_fits_estimator
from .observation import AmplitudeUnitDiagnostics, ObservationIdentity, _AxisPool


class SpectralGridWarning(UserWarning):
    """A cube operation pairs channels with differing spectral metadata."""


class AmplitudeUnitWarning(SpectralGridWarning):
    """Informational amplitude declaration conflict (legacy warning compatibility)."""


class SpectralGridError(ValueError):
    """A cube operation failed spectral compatibility validation."""


# The compatible Cep A historical products include a 70 Hz rest-card rounding difference.
LEGACY_REST_TOLERANCE_HZ = 100.0
POLARIZATION_ARRAYS = ("i_tab", "v_tab", "lhc_tab", "rhc_tab")


def _archive_files(directory) -> tuple[list[str], bool]:
    try:
        entries = os.scandir(directory)
    except FileNotFoundError:
        return [], False
    with entries:
        return [entry.path for entry in entries
                if not entry.name.startswith(".") and entry.name.lower().endswith(".fits")], True


class FitsCube:
    def __init__(
            self,
            cat_with_source: str | os.PathLike[str] = ".",
            fits_files: list[str | os.PathLike[str] | BinaryIO | FileStorage] | None = None,
            *,
            strict: bool = False,
            max_workers: int = 1,
            noise_estimator: str = CLIPPED_NOISE,
            flagged_names: Iterable[str] | None = None,
            flag_file: str | os.PathLike[str] | None = None,
    ) -> None:
        """Load an archive or explicit inputs and stably sort by MJD.

        With fits_files=None, discover FITS in cat_with_source. No input
        mode looks for flags. Supply flagged_names (including an empty
        iterable) or a UTF-8 flag_file. Missing explicit files raise OSError.
        Exact basenames match all path occurrences. Streams need a unique
        name to match a flag. Anonymous streams remain in the sample.
        See load_diagnostics for selection and to_dataset for a snapshot.
        """
        self.data_catalog = cat_with_source
        self.strict = strict
        validate_workers(max_workers)
        self.max_workers = max_workers
        validate_fits_estimator(noise_estimator)
        self.noise_estimator = noise_estimator

        archive_exists = None
        if fits_files is None:
            fits_files, archive_exists = _archive_files(cat_with_source)
        admitted, indices, excluded, names, info = select_inputs(fits_files, flagged_names, flag_file)
        self.flagged_obs = np.asarray(sorted(names), dtype=str)
        decode = partial(FitsSpectrum, noise_estimator=self.noise_estimator)
        self.spectra = list(ordered_decode(admitted, decode, self.max_workers))
        # Keep original ordinals across filtering, MJD sorting and native conversion.
        for spectrum, index in zip(self.spectra, indices, strict=True):
            spectrum._identity = ObservationIdentity.create(
                spectrum.fits_original_fname, spectrum._source_path, index,
            )
        self._sort_data()
        self._native_excluded = excluded
        self.load_diagnostics = replace(
            info, archive_exists=archive_exists,
            loaded_indices=tuple(s._identity.input_index for s in self.spectra),
        )

    def _sort_data(self):
        self.spectra.sort(key=attrgetter("mjd"))

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return AmplitudeUnitDiagnostics.from_declarations(
            unit for spectrum in self.spectra for unit in spectrum._unit_declarations
        )

    def to_dataset(self):
        """Snapshot live compatibility values, preserving identities and order of ties."""
        from .dataset import SpectralDataset

        records = []
        seen = set()
        pool = _AxisPool()
        for index, spectrum in enumerate(self.spectra):
            identity = spectrum._identity
            if identity is None or identity.observation_id in seen:
                identity = ObservationIdentity.create(spectrum.fits_original_fname, spectrum._source_path, index)
                if spectrum._identity is None:
                    spectrum._identity = identity
            seen.add(identity.observation_id)
            record = spectrum.to_record(identity=identity)
            axis = pool.intern(record.axis)
            records.append(record if axis is record.axis else replace(record, axis=axis))
        return SpectralDataset(
            tuple(records), excluded=getattr(self, "_native_excluded", ()),
            flagged_names=frozenset(self.flagged_obs.flat),
        )

    @classmethod
    def from_dataset(cls, dataset, *, strict: bool = False, writable: bool = True):
        """Writable copies (default) or borrowed read-only views; no rereading."""
        cube = cls.__new__(cls)
        cube.data_catalog = None
        cube.strict = strict
        cube.max_workers = 1
        cube.flagged_obs = np.asarray(sorted(dataset.flagged_names), dtype=str)
        cube._native_excluded = dataset.excluded
        cube.spectra = [FitsSpectrum.from_record(record, writable=writable) for record in dataset]
        cube.load_diagnostics = FitsLoadDiagnostics.inherited(dataset, dataset.excluded, dataset.flagged_names)
        return cube

    def __str__(self):
        if len(self.spectra) > 0:
            return f"{len(self.spectra)}"
        else:
            return "None"

    # =======================
    # === UTILITY METHODS ===
    # =======================

    def _check_channel_compatibility(self, operation, arrays=POLARIZATION_ARRAYS, *, channel=None):
        if not self.spectra:
            return
        reference = self.spectra[0]
        shape = reference.velocity_table.shape
        if len(shape) != 1:
            raise SpectralGridError(f"{operation}: {reference.fits_original_fname!r} has an invalid velocity array")

        counts = {}
        examples = {}
        units = {}
        modern_rest = reference if reference._has_polarization_rest else None

        def record(problem, example):
            counts[problem] = counts.get(problem, 0) + 1
            examples.setdefault(problem, example)

        for spectrum in self.spectra:
            name = repr(spectrum.fits_original_fname)
            velocity = spectrum.velocity_table
            expected_shape = shape if channel is None else velocity.shape
            for field in ("velocity_table", *arrays):
                actual = getattr(spectrum, field).shape
                if actual != expected_shape:
                    raise SpectralGridError(
                        f"{operation}: incompatible channel counts or dimensions in {name}, "
                        f"{field} has shape {actual}, expected {expected_shape}"
                    )
            if velocity.ndim != 1:
                raise SpectralGridError(f"{operation}: {name} does not have a one-dimensional velocity array")
            if velocity.shape != shape:
                if channel >= velocity.size:
                    raise SpectralGridError(
                        f"{operation}: incompatible channel counts, {name} has {velocity.size} channels "
                        f"and cannot supply channel {channel + 1}"
                    )
                record("channel counts", f"{name} has {velocity.size} channels vs {shape[0]} in the reference")
            elif not np.isfinite(velocity).all() or not (np.diff(velocity) > 0).all():
                record("velocity grids", f"{name} has a nonfinite or unordered velocity grid")
            elif velocity.size:
                delta = np.max(np.abs(velocity - reference.velocity_table))
                if delta > VELOCITY_TOLERANCE_KMS:
                    record("velocity grids", f"{name}, maximum offset {delta:.6g} km/s")

            tolerance = REST_TOLERANCE_HZ
            if not (spectrum._has_polarization_rest and reference._has_polarization_rest):
                tolerance = LEGACY_REST_TOLERANCE_HZ
            rest = spectrum._rest_frequency_hz
            rest_reference = reference
            if spectrum._has_polarization_rest and modern_rest is not None:
                # Compare explicit per-polarization rest settings even with a legacy first epoch.
                if abs(rest - modern_rest._rest_frequency_hz) > REST_TOLERANCE_HZ:
                    rest_reference, tolerance = modern_rest, REST_TOLERANCE_HZ
            if abs(rest - rest_reference._rest_frequency_hz) > tolerance:
                other = rest_reference.fits_original_fname
                record("rest frequencies", f"{name} ({rest} Hz) vs {other!r} ({rest_reference._rest_frequency_hz} Hz)")
            if spectrum._has_polarization_rest and modern_rest is None:
                modern_rest = spectrum

            if spectrum._polarization_grid_mismatches:
                fields = ", ".join(spectrum._polarization_grid_mismatches)
                record("polarization grids", f"{name} ({fields})")
            for unit in sorted(spectrum._amplitude_units):
                units.setdefault(unit, name)

        messages = [
            f"{problem} for {count} {'spectrum' if count == 1 else 'spectra'} (e.g. {examples[problem]})"
            for problem, count in counts.items()
        ]
        if len(units) > 1:
            sample = ", ".join(f"{unit!r} in {name}" for unit, name in list(units.items())[:2])
            warnings.warn(f"{operation}: conflicting amplitude units ({len(units)} known, including {sample}). "
                          "Raw arithmetic may be physically meaningless; no conversion.",
                          AmplitudeUnitWarning, stacklevel=3)
        elif self.unit_diagnostics.conflicting:
            warnings.warn(f"{operation}: conflicting amplitude unit declarations; no conversion.",
                          AmplitudeUnitWarning, stacklevel=3)
        if messages:
            message = (
                f"{operation}: incompatible FITS spectra with reference {reference.fits_original_fname!r}. "
                + ", ".join(messages)
            )
            if self.strict:
                raise SpectralGridError(message)
            warnings.warn(message + ". Using channel indices from the existing arrays.", SpectralGridWarning, stacklevel=3)

    def get2_ddata_array(self, pol: Literal["I", "V", "LHC", "RHC"] = "I") -> np.ndarray:
        """
        returns the 2D container, containing data from the loaded spectra
        """
        if len(self.spectra) == 0:
            return np.empty((0, 0))
        field = {"V": "v_tab", "LHC": "lhc_tab", "RHC": "rhc_tab"}.get(pol, "i_tab")
        self._check_channel_compatibility("spectral matrix", (field,))
        z_array = np.empty((len(getattr(self.spectra[0], field)), len(self.spectra)))
        for i, spectrum in enumerate(self.spectra):
            z_array[:, i] = getattr(spectrum, field)
        return z_array

    def get_vel_array(self):
        """
        returns the VELOCITY table from the first spectrum
        """
        if len(self.spectra) == 0:
            raise BufferError("No data loaded!")
        else:
            return self.spectra[0].velocity_table

    def get_mjd_array(self):
        """
        returns the dates array from the loaded dataset
        """
        if len(self.spectra) == 0:
            raise BufferError("No data loaded!")
        else:
            return np.asarray([s.mjd for s in self.spectra])

    def get_mean_spectrum(self):
        """
        Returns the mean spectrum as a data frame
        """
        columns = ["Velocity", "I", "V", "LHC", "RHC"]
        if not self.spectra:
            return pd.DataFrame(np.empty((0, len(columns))), columns=columns)
        self._check_channel_compatibility("mean spectrum")
        velocity = self.get_vel_array()
        i_mean = np.mean(np.asarray([sp.i_tab for sp in self.spectra]), axis=0)
        v_mean = np.mean(np.asarray([sp.v_tab for sp in self.spectra]), axis=0)
        lhc_mean = np.mean(np.asarray([sp.lhc_tab for sp in self.spectra]), axis=0)
        rhc_mean = np.mean(np.asarray([sp.rhc_tab for sp in self.spectra]), axis=0)
        return pd.DataFrame(
            np.column_stack(
                (
                    velocity,
                    i_mean,
                    v_mean,
                    lhc_mean,
                    rhc_mean)),
            columns=columns)

    def integrated_curve(self, selection, **options):
        """Return the native CurveResult, including RT4-068 uncertainties."""
        from .spectral_analysis import integrated_flux_density
        return integrated_flux_density(self.to_dataset(), selection, **options)

    def get_integrated_flux_density(
            self,
            min_chan: int,
            max_chan: int,
            df= False) -> np.ndarray | pd.DataFrame:
        """
        Closed one-based native channel interval. A singleton has undefined area.
        """
        array = np.asarray([sp.get_integrated_flux_density(min_chan, max_chan) for sp in self.spectra]).reshape(-1, 5)
        if df:
            return pd.DataFrame(array, columns=["MJD", "I", "V", "LHC", "RHC"])
        else:
            return array

    def make_slice(
            self,
            velocities: tuple,
            epochs: tuple):
        """Return an independent cube selected by inclusive velocity and MJD bounds."""
        velocity_min, velocity_max = sorted(velocities)
        epoch_min, epoch_max = sorted(epochs)
        new_slice = copy(self)
        new_slice.flagged_obs = self.flagged_obs.copy()
        new_slice.spectra = [
            spectrum.make_slice((spectrum.velocity_table >= velocity_min) & (spectrum.velocity_table <= velocity_max))
            for spectrum in self.spectra if epoch_min <= spectrum.mjd <= epoch_max
        ]
        return new_slice

    def get_light_curve(self, velocity: float, df= True) -> np.ndarray | pd.DataFrame:
        """
        Returns the light curve at a given velcoity
        """
        veltab = self.get_vel_array()
        if veltab.ndim != 1 or veltab.size == 0:
            raise SpectralGridError("light curve: the first spectrum has an invalid velocity array")
        if velocity < veltab.min():
            channel = 0
        elif velocity > veltab.max():
            channel = len(veltab) - 1
        else:
            channel = self._get_channel_for_velocity(veltab, velocity)
        self._check_channel_compatibility("light curve", channel=channel)
        # extract the data
        # epochs
        mjd_table = self.get_mjd_array()
        # stokes
        i_table = np.asarray([sp.i_tab[channel] for sp in self.spectra])
        v_table = np.asarray([sp.v_tab[channel] for sp in self.spectra])
        lhc_table = np.asarray([sp.lhc_tab[channel] for sp in self.spectra])
        rhc_table = np.asarray([sp.rhc_tab[channel] for sp in self.spectra])
        # rms
        i_table_rms = np.asarray([sp.rmsIhc for sp in self.spectra])
        v_table_rms = np.asarray([sp.rmsVhc for sp in self.spectra])
        lhc_table_rms = np.asarray([sp.rmsLhc for sp in self.spectra])
        rhc_table_rms = np.asarray([sp.rmsRhc for sp in self.spectra])
        htop = np.column_stack((
            mjd_table,
            i_table,
            i_table_rms,
            v_table,
            v_table_rms,
            lhc_table,
            lhc_table_rms,
            rhc_table,
            rhc_table_rms
        ))
        if not df:
            return htop
        else:
            return pd.DataFrame(
                htop,
                columns=[
                    "MJD",
                    "I",
                    "I_rms",
                    "V",
                    "V_rms",
                    "LHC",
                    "LHC_rms",
                    "RHC",
                    "RHC_rms"
                ]
            )

    def _get_channel_for_velocity(self, veltab: np.ndarray, velocity: float) -> int:
        """Finds the nearest channel for the given velocity."""
        return int(np.argmin(np.abs(veltab - velocity)))
