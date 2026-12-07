__doc__ = "This file contains simple set of classes that allow simple fits_files reading. There are two classes:\
    - Spectrum, which allows for reading single fits file\
    - setOfSpec, which reads a bunch of the .fits files\
For performance reasons, classes below utilize fitsio package for reading fits files."

import fitsio as fits
import numpy as np
from astropy.time import Time
import pandas as pd
import copy
from typing import BinaryIO, Any
from werkzeug.datastructures import FileStorage
import tempfile
import os

# Absolute tolerances for matching modern rest settings and radio velocity grids.
REST_TOLERANCE_HZ = 1e-5
VELOCITY_TOLERANCE_KMS = 1e-6
EDGE_CHANNELS = 25


class FitsLoadError(ValueError):
    """A FITS file could not be decoded as an RT4 spectrum."""


class FitsSpectrum:
    def __init__(
            self,
            fits_input: str | BinaryIO | FileStorage):
        """
        initializes the class instance
        """
        self.fits_original_fname = self._get_original_filename(fits_input)
        self.fits_input: str = self._preprocess_input(fits_input)
        self.read_data_from_header(self.__read_data_header(self.fits_input))

    def _get_original_filename(self, fits_input: str | BinaryIO | FileStorage) -> str:
        if hasattr(fits_input, "filename") and fits_input.filename:
            fits_file_name = os.path.basename(fits_input.filename)
        elif isinstance(fits_input, str):
            fits_file_name = os.path.basename(fits_input)
        elif hasattr(fits_input, "name") and isinstance(fits_input.name, str):  # Standardowy file object
            fits_file_name = os.path.basename(fits_input.name)
        else:
            fits_file_name = "spectrum.fits"
        return fits_file_name

    def _preprocess_input(self, fits_input: str | BinaryIO | FileStorage) -> str:
        if isinstance(fits_input, str):
            return fits_input
        # -- handle data stream file (create temporary file) --
        if hasattr(fits_input, "stream"):
            fits_input = fits_input.stream
        if hasattr(fits_input, "read"):
            fits_input.seek(0)
            self._tmp_file = tempfile.NamedTemporaryFile(delete=True, suffix=".fits")
            self._tmp_file.write(fits_input.read())
            self._tmp_file.flush()
            fits_path = self._tmp_file.name
        else:
            raise TypeError(f"Provided data type ({type(fits_input)}) is not supported!")
        return fits_path

    def _load_error(self, field, reason):
        return FitsLoadError(f"FITS {self.fits_original_fname!r}, {field}: {reason}")

    def __read_data_header(self, filename: str) -> Any:
        try:
            return fits.FITS(filename)[1]
        except (OSError, IndexError, ValueError) as exc:
            raise self._load_error("HDU 1", f"could not open the spectrum extension ({exc})") from exc

    def _header_value(self, header, key, kinds):
        if key not in header:
            raise self._load_error(key, "required header card is missing")
        value = header[key]
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise self._load_error(key, f"invalid header value {value!r}")
        if isinstance(value, str) and not value.strip():
            raise self._load_error(key, "header value is blank")
        if isinstance(value, (int, float)) and not np.isfinite(value):
            raise self._load_error(key, "header value must be finite")
        return value

    def _read_temperature(self, header, key):
        value = header.get(key)
        if value is None:
            return np.nan
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self._load_error(key, f"expected a numeric temperature, got {value!r}")
        return value if np.isfinite(value) else np.nan

    def _read_units(self, header, columns):
        units = set()
        for name in ("Pol 1", "Pol 2"):
            key = f"TUNIT{columns.index(name) + 1}"
            value = header.get(key)
            if value is None or value == "":
                key = "BUNIT"
                value = header.get(key)
            if value is None:
                continue
            if not isinstance(value, str):
                raise self._load_error(key, f"expected an amplitude unit string, got {value!r}")
            if value.strip():
                units.add(value.strip())
        if len(units) > 1:
            raise self._load_error("polarization units", f"conflicting amplitude units {sorted(units)}")
        return next(iter(units), None)

    def _validate_polarization_grid(self, header):
        grid_match = header.get("GRIDMATCH")
        if grid_match is False:
            raise self._load_error("GRIDMATCH", "the two polarizations do not share a spectral grid")
        if grid_match is not None and not isinstance(grid_match, bool):
            raise self._load_error("GRIDMATCH", "expected a FITS logical value")

        pairs = (
            ("FREQ", REST_TOLERANCE_HZ),
            ("FRQ_MIN", REST_TOLERANCE_HZ / 1e6), ("FRQ_MAX", REST_TOLERANCE_HZ / 1e6),
            ("VEL_MIN", VELOCITY_TOLERANCE_KMS), ("VEL_MAX", VELOCITY_TOLERANCE_KMS),
        )
        self._has_polarization_rest = False
        for key, tolerance in pairs:
            cards = (f"{key}1", f"{key}2")
            if all(header.get(card) is not None for card in cards):
                first, second = (self._header_value(header, card, (int, float)) for card in cards)
                if abs(first - second) > tolerance:
                    raise self._load_error("/".join(cards), "polarizations have incompatible spectral coordinates")
                if key == "FREQ":
                    self._has_polarization_rest = True
                    if abs(first - self._rest_frequency_hz) > tolerance:
                        raise self._load_error("FREQ/FREQ1", "shared and polarization rest frequencies differ")

    def read_data_from_header(self, data_section_of_fits_file: Any):
        """Read and validate the RT4 spectral table and its metadata."""
        hdu = data_section_of_fits_file
        if hdu.get_exttype() != "BINARY_TBL":
            raise self._load_error("HDU 1", "expected a binary table")
        try:
            header = hdu.read_header()
            columns = hdu.get_colnames()
            nrows = hdu.get_nrows()
        except (OSError, ValueError) as exc:
            raise self._load_error("HDU 1", f"could not read the binary table metadata ({exc})") from exc

        for name in ("Pol 1", "Pol 2"):
            if columns.count(name) != 1:
                raise self._load_error(name, "expected exactly one polarization column")
        if nrows <= 2 * EDGE_CHANNELS:
            raise self._load_error("NAXIS2", f"{nrows} channels leave no data inside the zeroed edges")

        self.sourcename = self._header_value(header, "OBJECT", str)
        self.v_lsr = self._header_value(header, "VSYS", (int, float))
        self.__freqRang = self._header_value(header, "FRQ_RANG", (int, float))
        self._rest_frequency_hz = self._header_value(header, "FREQ", (int, float))
        self.__restFreq = self._rest_frequency_hz / 1000000.0
        self.__dopp_vto = self._header_value(header, "DOPP_VTO", (int, float))
        if self._rest_frequency_hz <= 0 or self.__restFreq == 0:
            raise self._load_error("FREQ", "rest frequency must be positive")
        if self.__freqRang <= 0:
            raise self._load_error("FRQ_RANG", "bandwidth must be positive")
        if abs(self.v_lsr + self.__dopp_vto) >= 299792.458:
            raise self._load_error("VSYS/DOPP_VTO", "combined velocity must be below the speed of light")

        self.__epoch = self._header_value(header, "EQUINOX", (int, float))
        self.__ra = self._header_value(header, "SRC_RA", (str, int, float))
        self.__dec = self._header_value(header, "SRC_DEC", (str, int, float))
        self.__azimuth_angle = self._header_value(header, "AZ", (int, float))
        self.__zenital_distance = self._header_value(header, "Z", (int, float))
        self.__molecule = self._header_value(header, "MOLECULE", str)
        self._amplitude_unit = self._read_units(header, columns)
        self._validate_polarization_grid(header)

        self.__tsys1 = self._read_temperature(header, "TSYS1")
        self.__tsys2 = self._read_temperature(header, "TSYS2")
        if np.isfinite(self.__tsys1) and np.isfinite(self.__tsys2):
            self.tsys = np.mean([self.__tsys1, self.__tsys2])
        else:
            self.tsys = self._read_temperature(header, "TSYS")

        self.isotime = self._header_value(header, "DATE-OBS", str)
        try:
            self.mjd = Time(self.isotime, format="isot", scale="utc").mjd
        except ValueError as exc:
            raise self._load_error("DATE-OBS", f"invalid UTC timestamp {self.isotime!r}") from exc
        if not np.isfinite(self.mjd):
            raise self._load_error("DATE-OBS", "UTC timestamp must yield a finite MJD")

        try:
            table = hdu.read()
        except (OSError, ValueError, TypeError) as exc:
            raise self._load_error("HDU 1", f"could not decode the polarization table ({exc})") from exc
        self.lhc_tab, self.rhc_tab = self.__read_pol_data(table, nrows)

        self.i_tab, self.v_tab = self.__make_iv_tabs(self.lhc_tab, self.rhc_tab)
        self.rmsLhc = self.__calculate_rms(self.lhc_tab, [25, 300], [-300, -25])
        self.rmsRhc = self.__calculate_rms(self.rhc_tab, [25, 300], [-300, -25])
        self.rmsIhc = self.__calculate_rms(self.i_tab, [25, 300], [-300, -25])
        self.rmsVhc = self.__calculate_rms(self.v_tab, [25, 300], [-300, -25])
        self.velocity_table = self.__generate_velocity_tab(self.v_lsr, self.__dopp_vto, self.__restFreq, self.__freqRang)
        if not np.isfinite(self.velocity_table).all() or not (np.diff(self.velocity_table) > 0).all():
            raise self._load_error("velocity grid", "header must define finite, strictly increasing channel velocities")

    def get_header_data(self) -> dict:
        """
        Get a dictionary with basic header data
        :return: a dictionary with fits file header data
        """
        return {
            "Source name": str(self.sourcename),
            "V_lsr (km/s)": str(self.v_lsr),
            "Molecule": str(self.__molecule),
            "Frequency (MHz)": str(self.__restFreq),
            "Bandwidth (MHz)": str(self.__freqRang),
            "Obs. time (iso)": str(self.isotime),
            "Obs. time (mjd)": str(self.mjd),
            "Epoch": str(self.__epoch),
            "RA": str(self.__ra),
            "DEC": str(self.__dec),
            "AZ": str(self.__azimuth_angle),
            "Z": str(self.__zenital_distance),
            "RMS I": str(round(self.rmsIhc, 3)),
            "RMS V": str(round(self.rmsVhc, 3)),
            "RMS LHC": str(round(self.rmsLhc, 3)),
            "RMS RHC": str(round(self.rmsRhc, 3))
        }


    def __generate_velocity_tab(
            self,
            v_lsr: float,
            dopp_vto: float,
            rest_freq: float,
            freq_rang: float) -> np.ndarray:
        """
        generates doppler-tracked velocity table
        """
        full_velocity = v_lsr + dopp_vto
        c = 299792.458  # km/s
        beta = full_velocity / c
        gamma = 1.0 / np.sqrt(1.0 - beta * beta)
        f_centr = rest_freq * (gamma * (1.0 - beta))
        f_beg = f_centr - (freq_rang / 2.0)
        # --
        freqs: np.ndarray = np.linspace(f_beg, f_beg + freq_rang, len(self.lhc_tab))
        vels = -c * ((freqs / rest_freq) - 1.0)
        # --
        vels: np.ndarray = vels[::-1]
        return vels

    def __calculate_rms(
            self,
            tab: np.ndarray,
            left_rms_chan_idxs: list[int],
            right_rms_chan_idxs: list[int]) -> float:
        """
        Calculates rms (root-mean-square) errors for the spectrum
        This is done by calculating the noise levels on the left and right part of the spectrum
        :param tab: table with a spectrum samples
        :param left_rms_chan_idxs: left-window channel indexes
        :param right_rms_chan_idxs: right-window channel indexes
        :return: rms noise value
        """
        suma: float = 0.0
        suma += np.sum(tab[left_rms_chan_idxs[0]:left_rms_chan_idxs[1]] * tab[left_rms_chan_idxs[0]:left_rms_chan_idxs[1]])
        suma += np.sum(tab[right_rms_chan_idxs[0]:right_rms_chan_idxs[1]] * tab[right_rms_chan_idxs[0]:right_rms_chan_idxs[1]])
        suma /= (abs(left_rms_chan_idxs[1] - left_rms_chan_idxs[0]) + abs(right_rms_chan_idxs[1] - right_rms_chan_idxs[0])) - 1.0
        rms = np.sqrt(suma)
        return rms

    def __read_pol_data(self, table, nrows):
        polarizations = []
        for name in ("Pol 1", "Pol 2"):
            samples = np.asarray(table[name])
            if samples.shape != (nrows,) or samples.dtype.kind not in "iuf":
                raise self._load_error(name, f"expected {nrows} scalar real samples, got {samples.dtype} {samples.shape}")
            finite = np.isfinite(samples)
            if not finite.all():
                row = int(np.flatnonzero(~finite)[0]) + 1
                raise self._load_error(name, f"nonfinite sample at FITS row {row}")
            polarizations.append(samples[::-1])

        for samples in polarizations:
            samples[:EDGE_CHANNELS] = 0.0
            samples[-EDGE_CHANNELS:] = 0.0
        return polarizations

    def __make_iv_tabs(self, lhc_tab: np.ndarray, rhc_tab: np.ndarray):
        """
        Makes the I and V stokes parameters tables, based on input of the LHC and RHC tables data
        """
        i_tab = (lhc_tab + rhc_tab) / 2.0
        v_tab = (rhc_tab - lhc_tab) / 2.0
        return i_tab, v_tab

    def get_dataframe(self) -> pd.DataFrame:
        """
        returns a pandas dataframe with this spectrum
        """
        return pd.DataFrame(np.column_stack((self.velocity_table, self.i_tab, self.lhc_tab, self.rhc_tab, self.v_tab)),
                            columns=["Velocity", "I", "LHC", "RHC", "V"])

    def get_integrated_flux_density(self, min_chan: int, max_chan: int) -> np.ndarray:
        """
        Returns the integrated flux density of the obs, based on min and max channels
        """
        channels = np.asarray(range(1, len(self.i_tab) + 1))
        indices = np.logical_and(channels > min_chan, channels < max_chan)
        velocity = self.velocity_table[indices]
        i_integrated = np.trapezoid(self.i_tab[indices], velocity)
        v_integrated = np.trapezoid(self.v_tab[indices], velocity)
        lhc_integrated = np.trapezoid(self.lhc_tab[indices], velocity)
        rhc_integrated = np.trapezoid(self.rhc_tab[indices], velocity)
        return np.asarray([self.mjd, i_integrated, v_integrated, lhc_integrated, rhc_integrated])

    def make_slice(self, indices: np.ndarray):
        """
        Returns the slice of a spectrum
        """
        new_slice = copy.deepcopy(self)
        # slice the arrays
        new_slice.i_tab = new_slice.i_tab[indices]
        new_slice.v_tab = new_slice.v_tab[indices]
        new_slice.lhc_tab = new_slice.lhc_tab[indices]
        new_slice.rhc_tab = new_slice.rhc_tab[indices]
        new_slice.velocity_table = new_slice.velocity_table[indices]
        return new_slice

    def __str__(self):
        return repr(self.mjd)

    def __del__(self):
        if getattr(self, "_tmp_file", None) is not None:
            self._tmp_file.close()

