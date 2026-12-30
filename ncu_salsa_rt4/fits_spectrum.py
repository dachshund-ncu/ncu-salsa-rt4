__doc__ = "This file contains simple set of classes that allow simple fits_files reading. There are two classes:\
    - Spectrum, which allows for reading single fits file\
    - setOfSpec, which reads a bunch of the .fits files\
For performance reasons, classes below utilize fitsio package for reading fits files."

import fitsio as fits
import numpy as np
from astropy.time import Time
import pandas as pd
import copy
from contextlib import ExitStack
from shutil import copyfileobj
from typing import BinaryIO, Any
from werkzeug.datastructures import FileStorage
import tempfile
import os
from contextlib import nullcontext

from .spectral_axis import TabulatedAxis, calibration_warning, fits_axis
from ._fits_loading import parallel_fits_supported, _backend_lock
from ._fits_metadata import can_batch_utc, validate_utc_second
from .noise import (CLIPPED_NOISE, SALSA_FITS_POLICY, clipped_noise, fits_noise,
                    reduced_regions, validate_fits_estimator, _clipped_batch)
from .integration_noise import fits_taper
from .observation import (
    AmplitudeUnitDiagnostics, HeaderCard, NativeSpectrum, NativeVelocityAxis,
    ObservationIdentity, ObservationMetadata, PolarizationRms, UnitDeclaration,
    _ArrayStorage, _header_scalar,
)

# Absolute tolerances for matching modern rest settings and radio velocity grids.
REST_TOLERANCE_HZ = 1e-5
VELOCITY_TOLERANCE_KMS = 1e-6
EDGE_CHANNELS = 24
_MISSING = object()
_UTC_BLOCK = 64


def _table_header(cards, *, callback):
    """Return lookup and ordered records for the lifetime of one decode."""
    if not callback:
        # All internal lookups use uppercase keys. For unique names the
        # fitsio list already has FITSHDR order and authoritative values.
        # Avoid making a second dictionary per card and an index map.
        try:
            values = {card["name"].upper(): card["value"] for card in cards}
        except (AttributeError, KeyError, TypeError):
            pass
        else:
            if len(values) == len(cards):
                return values, cards
    # Keep fitsio's replacement semantics for duplicates and its full
    # public header interface for borrowed-header callbacks.
    header = fits.FITSHDR(cards)
    return header, header.records()


class FitsLoadError(ValueError):
    """A FITS file could not be decoded as an RT4 spectrum."""


class FitsSpectrum:
    def __init__(
            self,
            fits_input: str | BinaryIO | FileStorage, *, noise_estimator=CLIPPED_NOISE):
        """
        initializes the class instance
        """
        validate_fits_estimator(noise_estimator)
        self.noise_estimator = noise_estimator
        self.noise_region_policy = SALSA_FITS_POLICY
        self.fits_original_fname = getattr(self, "_input_name", None) or self._get_original_filename(fits_input)
        self._identity = None
        self._source_path = os.path.abspath(fits_input) if isinstance(fits_input, str) else None
        if isinstance(fits_input, str):
            self.fits_input = fits_input
            self._read_fits_file(self.fits_input)
        else:
            stream = getattr(fits_input, "stream", fits_input)
            if not hasattr(stream, "read"):
                raise TypeError(f"Provided data type ({type(stream)}) is not supported!")
            stream.seek(0)
            target = tempfile.NamedTemporaryFile(delete=False, suffix=".fits")
            filename = self.fits_input = target.name
            try:
                # Close the writer before reopening by filename, including on Windows.
                with target:
                    copyfileobj(stream, target)
                self._read_fits_file(filename)
            finally:
                os.unlink(filename)

    @classmethod
    def _for_native(cls, source, context, noise_estimator):
        """Private decoder used only by a transactional native load."""
        self = cls.__new__(cls)
        self._native_load = context
        try:
            self.__init__(source, noise_estimator=noise_estimator)
        finally:
            del self._native_load
        return self

    @staticmethod
    def _get_original_filename(fits_input: str | BinaryIO | FileStorage) -> str:
        if hasattr(fits_input, "filename") and fits_input.filename:
            fits_file_name = os.path.basename(fits_input.filename)
        elif isinstance(fits_input, str):
            fits_file_name = os.path.basename(fits_input)
        elif hasattr(fits_input, "name") and isinstance(fits_input.name, str):  # Standardowy file object
            fits_file_name = os.path.basename(fits_input.name)
        else:
            fits_file_name = "spectrum.fits"
        return fits_file_name

    def _load_error(self, field, reason):
        error = FitsLoadError(f"FITS {self.fits_original_fname!r}, {field}: {reason}")
        error.filename = self.fits_original_fname
        error.field = field
        return error

    def _read_fits_file(self, filename: str) -> None:
        with (nullcontext() if parallel_fits_supported() else _backend_lock), ExitStack() as stack:
            try:
                handle = stack.enter_context(fits.FITS(filename))
                hdu = handle[1]
            except (OSError, IndexError, ValueError) as exc:
                raise self._load_error("HDU 1", f"could not open the spectrum extension ({exc})") from exc
            context = getattr(self, "_native_load", None)
            guard = getattr(context, "admit_hdu", None)
            if guard is not None:
                guard(hdu)
            batch = getattr(self, "_batch", None)
            if batch is not None and batch.admit is not None:
                try:
                    rows = hdu.get_nrows() if hdu.get_exttype() == "BINARY_TBL" else 0
                    width = hdu.get_rec_dtype()[0].itemsize if rows else 0
                except (OSError, ValueError, TypeError, IndexError) as exc:
                    raise self._load_error("HDU 1", "could not inspect the binary table") from exc
                batch.admit(rows, width)
            try:
                primary = handle[0].read_header_list()
            except (OSError, ValueError, IndexError) as exc:
                raise self._load_error("HDU 0", "could not read primary header") from exc
            header = self._decode_table(hdu, primary)
            if batch is not None and batch.headers is not None:
                batch.headers(fits.FITSHDR(primary), header)

    def _header_value(self, header, key, kinds):
        value = header.get(key, _MISSING)
        if value is _MISSING:
            raise self._load_error(key, "required header card is missing")
        return self._validate_header_value(value, key, kinds)

    def _validate_header_value(self, value, key, kinds):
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
        self._unit_declarations = tuple(
            UnitDeclaration.from_header(header, f"TUNIT{columns.index(name) + 1}")
            for name in ("Pol 1", "Pol 2")
        )
        # Retain this compatibility attribute for downstream users, while
        # preserving original declarations and their diagnostics separately.
        return frozenset(unit.effective for unit in self._unit_declarations if unit.effective is not None)

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return AmplitudeUnitDiagnostics.from_declarations(self._unit_declarations)

    def _read_polarization_grid(self, header):
        grid_match = header.get("GRIDMATCH")
        if grid_match is not None and not isinstance(grid_match, bool):
            raise self._load_error("GRIDMATCH", "expected a FITS logical value")

        mismatches = ["GRIDMATCH=False"] if grid_match is False else []
        pairs = (
            ("FREQ", REST_TOLERANCE_HZ),
            ("FRQ_MIN", REST_TOLERANCE_HZ / 1e6), ("FRQ_MAX", REST_TOLERANCE_HZ / 1e6),
            ("VEL_MIN", VELOCITY_TOLERANCE_KMS), ("VEL_MAX", VELOCITY_TOLERANCE_KMS),
        )
        self._has_polarization_rest = False
        for key, tolerance in pairs:
            cards = (f"{key}1", f"{key}2")
            values = tuple(header.get(card) for card in cards)
            if all(value is not None for value in values):
                first, second = (self._validate_header_value(value, card, (int, float))
                                 for card, value in zip(cards, values, strict=True))
                if abs(first - second) > tolerance:
                    mismatches.append("/".join(cards))
                if key == "FREQ":
                    self._has_polarization_rest = True
                    if abs(first - self._rest_frequency_hz) > tolerance:
                        mismatches.append("FREQ/FREQ1")
        return tuple(mismatches)

    def read_data_from_header(self, data_section_of_fits_file: Any):
        """Read and validate the RT4 spectral table and its metadata."""
        self._decode_table(data_section_of_fits_file)

    def _decode_table(self, hdu, primary=()):
        if hdu.get_exttype() != "BINARY_TBL":
            raise self._load_error("HDU 1", "expected a binary table")
        try:
            cards = hdu.read_header_list()
            batch = getattr(self, "_batch", None)
            header, records = _table_header(cards, callback=batch is not None and batch.headers is not None)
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
        self._amplitude_units = self._read_units(header, columns)
        self._polarization_grid_mismatches = self._read_polarization_grid(header)

        self.__tsys1 = self._read_temperature(header, "TSYS1")
        self.__tsys2 = self._read_temperature(header, "TSYS2")
        if np.isfinite(self.__tsys1) and np.isfinite(self.__tsys2):
            self.tsys = np.mean([self.__tsys1, self.__tsys2])
        else:
            self.tsys = self._read_temperature(header, "TSYS")

        self.isotime = self._header_value(header, "DATE-OBS", str)
        context = getattr(self, "_native_load", None)
        batch_utc = (batch is not None and batch.batch_utc) or (context is not None and context.batch_utc)
        if batch_utc and can_batch_utc(self.isotime):
            # Private until _complete_utc. Invalid, noncanonical and warning
            # dates still use the original scalar call here, before table I/O.
            self.mjd = None
        else:
            self.mjd = (self._read_mjd() if context is None else
                        context.timestamps.mjd(self.isotime, self._read_mjd))

        try:
            table = hdu.read()
        except (OSError, ValueError, TypeError) as exc:
            raise self._load_error("HDU 1", f"could not decode the polarization table ({exc})") from exc
        self.lhc_tab, self.rhc_tab = self.__read_pol_data(table, nrows)

        self.i_tab, self.v_tab = self.__make_iv_tabs(self.lhc_tab, self.rhc_tab)
        # Only private, transactional batches may defer publication. Nothing
        # observable escapes until all four native estimates are available.
        if self.noise_estimator != CLIPPED_NOISE or not batch_utc or nrows < 600:
            self._set_noise()
        self.axis_warning = None
        try:
            self.input_axis = fits_axis(header, nrows, self._rest_frequency_hz, self.__freqRang,
                                        self.v_lsr + self.__dopp_vto)
        except ValueError as exc:
            raise self._load_error("RT4AXIS", str(exc)) from exc
        self.axis_warning = calibration_warning(header, self.input_axis, self.__freqRang)
        if isinstance(self.input_axis, TabulatedAxis):
            if columns.count("RT4VEL1") != 1 or table["RT4VEL1"].shape != (nrows,):
                raise self._load_error("RT4VEL1", "expected one velocity per FITS row")
            unit = header.get(f"TUNIT{columns.index('RT4VEL1') + 1}")
            if unit != "km/s" or table["RT4VEL1"].dtype.type != np.float64:
                raise self._load_error("RT4VEL1", "expected float64 in km/s")
            self.velocity_table = np.array(table["RT4VEL1"][::-1], dtype=np.float64)
        else:
            self.velocity_table = self.input_axis.centres()
        if not np.isfinite(self.velocity_table).all() or not (np.diff(self.velocity_table) > 0).all():
            raise self._load_error("velocity grid", "header must define finite, strictly increasing channel velocities")
        if context is None:
            self._header_cards = tuple(
                HeaderCard(str(card.get("name", "")), _header_scalar(card.get("value")),
                           str(card.get("comment", "")))
                for card in records
            )
        else:
            # This array has just passed the same validation above. Only
            # the private native path captures it without a second pass.
            self._native_axis = NativeVelocityAxis(_ArrayStorage.capture(self.velocity_table))
            self._header_cards = context.metadata.cards(records)
            if context.batch_utc:
                self._decode_bytes = table.nbytes + self.i_tab.nbytes + self.v_tab.nbytes + self.velocity_table.nbytes
        self.taper_provenance = fits_taper(cards, primary).value
        self.zeroed_edges = EDGE_CHANNELS
        return header

    def _set_noise(self, diagnostics=None):
        rows = (self.i_tab, self.v_tab, self.lhc_tab, self.rhc_tab)
        self.noise_diagnostics = ()
        if self.noise_estimator == CLIPPED_NOISE:
            windows = reduced_regions(len(self.i_tab))
            self.noise_diagnostics = diagnostics or tuple(clipped_noise(row, windows, diagnostics=True) for row in rows)
            errors = (estimate.noise_std for estimate in self.noise_diagnostics)
        else:
            errors = (fits_noise(row, estimator=self.noise_estimator) for row in rows)
        self.rmsIhc, self.rmsVhc, self.rmsLhc, self.rmsRhc = errors

    def _read_mjd(self):
        try:
            validate_utc_second(self.isotime)
            mjd = Time(self.isotime, format="isot", scale="utc").mjd
        except ValueError as exc:
            raise self._load_error("DATE-OBS", f"invalid UTC timestamp {self.isotime!r}") from exc
        if not np.isfinite(mjd):
            raise self._load_error("DATE-OBS", "UTC timestamp must yield a finite MJD")
        return mjd

    def to_record(self, *, identity: ObservationIdentity | None = None) -> NativeSpectrum:
        """Snapshot the current writable values; never recompute legacy science."""
        return self._to_record(identity=identity)

    def _to_record(self, *, identity=None, metadata_pool=None, axis_pool=None, verified_axis=None):
        if identity is None:
            if self._identity is None:
                self._identity = ObservationIdentity.create(self.fits_original_fname, self._source_path)
            identity = self._identity
        metadata_factory = ObservationMetadata if metadata_pool is None else metadata_pool.metadata
        metadata = metadata_factory(
            source_name=self.sourcename, iso_time=self.isotime, mjd=self.mjd,
            rest_frequency_hz=self._rest_frequency_hz, declared_range_mhz=self.__freqRang,
            systemic_velocity_kms=self.v_lsr, doppler_total_kms=self.__dopp_vto,
            equinox=self.__epoch, right_ascension=self.__ra, declination=self.__dec,
            azimuth_deg=self.__azimuth_angle, zenith_distance_deg=self.__zenital_distance,
            molecule=self.__molecule, system_temperature_k=self.tsys,
            tsys_lhc_k=self.__tsys1, tsys_rhc_k=self.__tsys2,
            lhc_unit=self._unit_declarations[0], rhc_unit=self._unit_declarations[1],
            has_polarization_rest=self._has_polarization_rest,
            polarization_grid_mismatches=self._polarization_grid_mismatches,
            taper_provenance=self.taper_provenance, header_cards=self._header_cards, input_axis=self.input_axis, axis_warning=self.axis_warning,
            coordinate_policy=self.input_axis.convention if self.input_axis else "explicit",
        )
        axis = NativeVelocityAxis.from_values(self.velocity_table) if verified_axis is None else verified_axis
        if axis_pool is not None:
            axis = axis_pool.intern(axis)
        return NativeSpectrum(
            identity, metadata, axis,
            PolarizationRms(self.rmsIhc, self.rmsVhc, self.rmsLhc, self.rmsRhc,
                            self.noise_estimator, self.noise_region_policy, self.noise_diagnostics),
            *(_ArrayStorage.capture(row) for row in (self.i_tab, self.v_tab, self.lhc_tab, self.rhc_tab)),
            zeroed_edges=self.zeroed_edges,
        )

    @classmethod
    def from_record(cls, record: NativeSpectrum, *, writable: bool = True):
        """Create an adapter without decoding. Borrow samples only when requested."""
        self = cls.__new__(cls)
        m = record.metadata
        self._identity = record.identity
        self._source_path = record.identity.source_path
        self.fits_original_fname = record.identity.filename
        self.fits_input = record.identity.source_path
        self.sourcename, self.isotime, self.mjd = m.source_name, m.iso_time, m.mjd
        self._rest_frequency_hz, self.__freqRang = m.rest_frequency_hz, m.declared_range_mhz
        self.__restFreq = m.rest_frequency_hz / 1000000.0
        self.v_lsr, self.__dopp_vto = m.systemic_velocity_kms, m.doppler_total_kms
        self.__epoch, self.__ra, self.__dec = m.equinox, m.right_ascension, m.declination
        self.__azimuth_angle, self.__zenital_distance = m.azimuth_deg, m.zenith_distance_deg
        self.__molecule = m.molecule
        self.tsys, self.__tsys1, self.__tsys2 = m.system_temperature_k, m.tsys_lhc_k, m.tsys_rhc_k
        self._unit_declarations = (m.lhc_unit, m.rhc_unit)
        self._amplitude_units = frozenset(unit.effective for unit in self._unit_declarations if unit.effective is not None)
        self._has_polarization_rest = m.has_polarization_rest
        self._polarization_grid_mismatches = m.polarization_grid_mismatches
        self._header_cards = m.header_cards
        self.taper_provenance = m.taper_provenance
        self.zeroed_edges = record.zeroed_edges
        def adapt(values):
            return values.copy() if writable else values

        self.input_axis = m.input_axis
        self.axis_warning = m.axis_warning
        self.velocity_table = adapt(record.velocity)
        self.i_tab, self.v_tab = adapt(record.stokes_i), adapt(record.stokes_v)
        self.lhc_tab, self.rhc_tab = adapt(record.lhc), adapt(record.rhc)
        self.noise_diagnostics = record.rms.diagnostics
        self.noise_estimator = record.rms.estimator
        self.noise_region_policy = record.rms.region_policy
        self.rmsIhc, self.rmsVhc = record.rms.i, record.rms.v
        self.rmsLhc, self.rmsRhc = record.rms.lhc, record.rms.rhc
        return self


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

    def integrated_curve(self, selection, **options):
        """Return the native CurveResult, including RT4-068 uncertainties."""
        from .spectral_analysis import integrated_flux_density
        from .dataset import SpectralDataset
        return integrated_flux_density(SpectralDataset((self.to_record(),)), selection, **options)

    def get_integrated_flux_density(self, min_chan: int, max_chan: int) -> np.ndarray:
        """Signed area on a closed one-based interval, in either axis order."""
        channels = np.arange(1, len(self.i_tab) + 1)
        indices = (channels >= min_chan) & (channels <= max_chan)
        if indices.sum() < 2:
            return np.asarray([self.mjd, *([np.nan] * 4)])
        widths = np.abs(np.diff(self.velocity_table[indices]))
        def area(row):
            values = np.asarray(row[indices], dtype=np.float64)
            return np.sum(widths * (values[:-1] + values[1:]) / 2.)
        return np.asarray([self.mjd, *(area(row) for row in
                          (self.i_tab, self.v_tab, self.lhc_tab, self.rhc_tab))])

    def make_slice(self, indices: np.ndarray):
        """Return independently writable channels with the original observation metadata."""
        new_slice = copy.copy(self)
        for field in ("velocity_table", "i_tab", "v_tab", "lhc_tab", "rhc_tab"):
            selected = np.atleast_1d(getattr(self, field)[indices])
            if selected.ndim != 1:
                raise ValueError("A spectrum slice must select a one-dimensional channel array")
            setattr(new_slice, field, selected.copy())
        # A slice is no longer a full FITS product. Do not infer native
        # adjacency or deterministic edges after an arbitrary gather.
        new_slice.zeroed_edges = 0
        new_slice.taper_provenance = "unsupported"
        return new_slice

    def __str__(self):
        return repr(self.mjd)


def _complete_noise(spectra):
    by_width = {}
    for spectrum in spectra:
        if not hasattr(spectrum, "noise_diagnostics"):
            by_width.setdefault(len(spectrum.i_tab), []).append(spectrum)
    for width, group in by_width.items():
        if len(group) == 1:
            group[0]._set_noise()
            continue
        rows = [row for s in group for row in (s.i_tab, s.v_tab, s.lhc_tab, s.rhc_tab)]
        estimates = _clipped_batch(rows, reduced_regions(width))
        for i, spectrum in enumerate(group):
            spectrum._set_noise(tuple(estimates[4*i:4*i+4]))


def _complete_utc(spectra):
    pending = [s for s in spectra if s.mjd is None]
    if not pending:
        return
    texts = list(dict.fromkeys(s.isotime for s in pending))
    try:
        values = Time(texts, format="isot", scale="utc").mjd
        if not np.isfinite(values).all():
            raise ValueError("nonfinite UTC result")
    except ValueError:
        # Preserve scalar diagnostics and the failing input's identity.
        for spectrum in pending:
            spectrum.mjd = spectrum._read_mjd()
    else:
        lookup = dict(zip(texts, values, strict=True))
        for spectrum in pending:
            spectrum.mjd = lookup[spectrum.isotime]


class FitsSpectrumBatch:
    """One caller's ordered, serial transaction over staged FITS paths.

    add() closes each file before returning its channel count. Optional
    synchronous callbacks admit(rows, decoded_record_bytes) before table
    allocation and headers(primary, extension) after decoding. Treat the
    fitsio headers as borrowed, read-only values. Neither callback gets
    a handle. finish() returns complete FitsSpectrum objects in input order.
    A failure invalidates the batch. Keep ERFA configuration stable during
    the transaction. Use batch_utc=False for immediate scalar time checks.
    """

    def __init__(self, *, noise_estimator=CLIPPED_NOISE, batch_utc=True):
        validate_fits_estimator(noise_estimator)
        self.noise_estimator = noise_estimator
        self.batch_utc = batch_utc
        self._spectra = []
        self._closed = False

    def noise_workspace_bytes(self, files):
        """Conservative transient budget for a full clipping block or its tail."""
        if self.noise_estimator != CLIPPED_NOISE or not self.batch_utc or files < 2:
            return 0
        # 4 polarizations × 550 values, masks and temporary float64 matrices.
        return min(files, _UTC_BLOCK) * 160 * 1024

    def add(self, path, *, admit=None, headers=None, filename=None):
        if self._closed:
            raise RuntimeError("FITS batch already closed")
        self._closed = True
        self.admit, self.headers = admit, headers
        spectrum = FitsSpectrum.__new__(FitsSpectrum)
        spectrum._batch = self
        spectrum._input_name = filename
        try:
            spectrum.__init__(os.fspath(path), noise_estimator=self.noise_estimator)
            self._spectra.append(spectrum)
            if len(self._spectra) % _UTC_BLOCK == 0:
                _complete_utc(self._spectra[-_UTC_BLOCK:])
                _complete_noise(self._spectra[-_UTC_BLOCK:])
        except BaseException:
            self._spectra.clear()
            raise
        finally:
            del spectrum._batch, spectrum._input_name
            self.admit = self.headers = None
        self._closed = False
        return len(spectrum.velocity_table)

    def finish(self) -> list[FitsSpectrum]:
        if self._closed:
            raise RuntimeError("FITS batch already closed")
        self._closed = True
        spectra, self._spectra = self._spectra, []
        try:
            _complete_utc(spectra[-_UTC_BLOCK:])
            _complete_noise(spectra[-_UTC_BLOCK:])
            return spectra
        except BaseException:
            spectra.clear()
            raise
