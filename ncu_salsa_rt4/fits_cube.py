from sys import flags
from typing import Literal, BinaryIO, Any
import warnings

from numpy import dtype, ndarray
from werkzeug.datastructures import FileStorage

from .fits_spectrum import FitsSpectrum, REST_TOLERANCE_HZ, VELOCITY_TOLERANCE_KMS
import numpy as np
import os
from operator import attrgetter
import glob
import pandas as pd


class SpectralGridWarning(UserWarning):
    """A cube operation pairs channels with differing spectral metadata."""


class SpectralGridError(ValueError):
    """A cube operation failed spectral compatibility validation."""


# The compatible Cep A historical products include a 70 Hz rest-card rounding difference.
LEGACY_REST_TOLERANCE_HZ = 100.0
POLARIZATION_ARRAYS = ("i_tab", "v_tab", "lhc_tab", "rhc_tab")


class FitsCube:
    def __init__(
            self,
            cat_with_source: str = ".",
            fits_files: list[str | BinaryIO | FileStorage] | None = None,
            *,
            strict: bool = False,
    ) -> None:
        """
        initializes the class
        """
        self.data_catalog = cat_with_source
        self.strict = strict
        self.flagged_obs = self.__read_flagged_obs(self.data_catalog)
        if fits_files is not None:
            self.spectra = self.__load_spectra_from_list(fits_files)
        else:
            self.spectra = self.__load_spectra_from_cat(self.data_catalog)
        self._sort_data()

    def __load_spectra_from_list(self, fits_files_repr: list[str | BinaryIO | FileStorage]) -> list[FitsSpectrum]:
        """
        Loads .fits files from a files given in a list
        :param fits_files: array of .fits files
        :return: list of FitsSpectrum
        """
        fits_files = []
        for fle_representation in fits_files_repr:
            if isinstance(fle_representation, str):
                if os.path.basename(fle_representation) not in self.flagged_obs:
                    fits_files.append(fle_representation)
            else:
                fits_files.append(fle_representation)
        return [FitsSpectrum(fitsFileName) for no, fitsFileName in enumerate(fits_files)]

    def __load_spectra_from_cat(self, cat_with_source: str) -> list[FitsSpectrum]:
        """
        Loads all the .FITS files from given directory
        """
        fits_filenames = glob.glob(os.path.join(cat_with_source, "*.[fF][iI][tT][sS]"))
        return self.__load_spectra_from_list(fits_filenames)

    def _sort_data(self):
        """
        bubble-sorts spectra
        """
        self.spectra.sort(key=attrgetter('mjd'), reverse=False)

    def __read_flagged_obs(self, directory: str = ".") -> np.ndarray:
        """
        Reads the flagged filenames
        """
        filepath = os.path.join(directory, "flagged_obs.dat")
        try:
            return np.loadtxt(filepath, dtype=str, ndmin=1)
        except (FileNotFoundError, ValueError):
            return np.array([], dtype=str)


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
        if len(shape) != 1 or not shape[0]:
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
            else:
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
            messages.append(f"conflicting amplitude units ({len(units)} known, including {sample})")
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
            return np.ndarray([])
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
            columns=["Velocity", "I", "V", "LHC", "RHC"])

    def get_integrated_flux_density(
            self,
            min_chan: int,
            max_chan: int,
            df= False) -> np.ndarray | pd.DataFrame:
        """
        Returns the integrated flux density for whole time series
        """
        array = np.asarray([sp.get_integrated_flux_density(min_chan, max_chan) for sp in self.spectra])
        if df:
            return pd.DataFrame(array, columns=["MJD", "I", "V", "LHC", "RHC"])
        else:
            return array

    def make_slice(
            self,
            velocities: tuple,
            epochs: tuple):
        """
        Returns a slice of the current object, constrained by the values in the arguments
        TODO: change slicing from indices to velocity calculated indepedently for every spectrum
        """
        # failsafes
        if epochs[1] < epochs[0]:
            epochs[0], epochs[1] = epochs[1], epochs[0]
        if velocities[0] > velocities[1]:
            velocities[0], velocities[1] = velocities[1], velocities[0]

        # -- create new SetOfFitsSpectra --
        new_slice = FitsCube(self.data_catalog, load_on_creation=False)
        new_slice.flagged_obs = self.flagged_obs

        # -- populate new objects with sliced spectra --
        vels = self.get_vel_array()
        velocity_indices = np.logical_and(vels >= velocities[0], vels <= velocities[1])
        new_slice.spectra = [
            sp.make_slice(velocity_indices) for i, sp in enumerate(self.spectra) if
            epochs[0] <= sp.mjd <= epochs[1]]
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
