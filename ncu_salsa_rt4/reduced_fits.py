"""Scientific serialization using the historical SSDDR FITS product schema."""

from os import O_EXCL, PathLike, open as open_fd
from pathlib import Path

import numpy as np
from astropy.io import fits

from .reduced_product import ReducedProduct
from .scientific_contracts import SALSA_FITS

_TRANSITIONS = {6030.747: "exOH 6031", 6035.092: "exOH 6035", 6668.518: "CH3OH 6668", 22235.080: "H2O 22235"}


def _primary_hdu(producer_release: str | None) -> fits.PrimaryHDU:
    header = fits.Header()
    header["ORIGIN"] = ("TCfA    ", "Torun Centre for Astronomy")
    header["SOFTWARE"] = ("simpleSingleDishDataReductor", "Reduction software")
    header["VERSION"] = (producer_release, "Reduction software release")
    header["AUTHOR"] = ("Michal Durjasz (TCfA)", "Software author.")
    header["CONTACT"] = ("md@astro.umk.pl", "Contact to software author.")
    return fits.PrimaryHDU(header=header)


def _spectral_header(header: fits.Header, product: ReducedProduct) -> None:
    obs = product.observation
    lhc_grid = product.lhc.grid
    rest = lhc_grid.rest_mhz
    frequencies = lhc_grid.frequency_mhz
    velocities = lhc_grid.velocity_kms

    header["AUTHOR"] = "Michal Durjasz"
    header["INSTRUME"] = "MYLOVE"
    header["TELESCOP"] = "RT4     "
    header["ORIGIN"] = "TRAO    "
    header["OBSERVER"] = (None, "Observer unavailable in reader metadata")
    header["OBJECT"] = (obs.source, "Name of the observed object")
    header["EQUINOX"] = (2000.0, "Equinox of celestial coordinate system")
    header["SRC_RA"] = (obs.source_ra, "RA of source")
    header["SRC_DEC"] = (obs.source_dec, "DEC of source")
    header["DATE-OBS"] = (obs.first_utc, "Format: 'yyyy-mm-ddTHH:MM:SS[.sss]'")
    matches = product.grid_differences is None
    header["HIERARCH GRIDMATCH"] = (matches, "LHC and RHC spectral grids match")
    if not matches:
        header.add_history("Shared spectral coordinates use the LHC reference grid.")
        header.add_history("No spectral alignment or resampling was performed.")
        header.add_history("Stokes I and V use index-wise pairing on these grids.")
    header["FREQ"] = (rest * 1e6, "Rest frequency in Hz")
    header["FRQ_BEG"] = (frequencies[0], "Frequency of first FITS row [MHz]")
    header["FRQ_MID"] = ((frequencies[0] + frequencies[-1]) / 2, "Center frequency [MHz]")
    header["FRQ_END"] = (frequencies[-1], "Frequency of last FITS row [MHz]")
    header["FRQ_RANG"] = (frequencies[-1] - frequencies[0], "Bandwidth [MHz]")
    header["VEL_BEG"] = (velocities[-1], "Radio LSR velocity of first FITS row [km/s]")
    header["VEL_END"] = (velocities[0], "Radio LSR velocity of last FITS row [km/s]")
    header["VSYS"] = (product.lhc.systemic_kms, "System velocity in km/s.")
    for key, value, comment in (
        ("DOPP_VSU", obs.lsr_kms, "First raw scan solar LSR term [km/s]"),
        ("DOPP_VOB", obs.barycentric_kms, "First raw scan barycentric correction [km/s]"),
    ):
        header[key] = (float(value) if value is not None and np.isfinite(value) else None, comment)
    header["DOPP_VTO"] = (0.0, "Residual Doppler correction on LSR grid [km/s]")
    header["RESTFRQ"] = rest * 1e6
    header["MOLECULE"] = (_TRANSITIONS.get(rest, "UNKNOWN"), "Nominal transition for LHC rest setting")
    header["TIME"] = obs.first_utc
    header["AZ"] = float(round(obs.az_deg, 4))
    header["Z"] = float(round(90.0 - obs.el_deg, 4))
    header["SCAN_TYP"] = "FINAL   "

    for number, (pol, row) in enumerate((("LHC", product.lhc), ("RHC", product.rhc)), 1):
        grid = row.grid
        frequency = grid.frequency_mhz
        velocity = grid.velocity_kms
        calibration = row.spectrum.calibration
        header[f"BBC{number}"] = (row.bbc_slot, f"{pol} BBC slot (one-based)")
        header[f"BBCID{number}"] = (row.hardware_id, f"{pol} hardware BBC ID from first raw scan")
        if row.first_tsys_mk is not None and np.isfinite(row.first_tsys_mk):
            header[f"TSYS{number}"] = (row.first_tsys_mk / 1000.0, f"{pol} reader Tsys, first raw scan [K]")
        header[f"FREQ{number}"] = (grid.rest_mhz * 1e6, f"{pol} rest frequency [Hz]")
        header[f"FRQ_MIN{number}"] = (float(frequency[0]), f"{pol} minimum frequency [MHz]")
        header[f"FRQ_MAX{number}"] = (float(frequency[-1]), f"{pol} maximum frequency [MHz]")
        header[f"VEL_MIN{number}"] = (float(velocity[0]), f"{pol} minimum radio LSR velocity [km/s]")
        header[f"VEL_MAX{number}"] = (float(velocity[-1]), f"{pol} maximum radio LSR velocity [km/s]")
        header[f"CALCOEF{number}"] = (calibration.factor, f"{pol} calibration factor [Jy/K]")
        header[f"CALMETH{number}"] = (calibration.method, f"{pol} calibration method")
        source = calibration.table
        if source is not None:
            identity = source.curve.identity.encode("ascii", "backslashreplace").decode("ascii")
            header[f"CALTAB{number}"] = identity
            header[f"CALSHA{number}"] = source.curve.checksum
            header[f"CALGEN{number}"] = source.band.generation or "UNKNOWN"
            header[f"CALOBS{number}"] = (source.observation_mjd, "Observation epoch used [MJD]")
            header[f"CALMJD{number}A"] = (source.epochs[0], "Lower calibration epoch [MJD]")
            header[f"CALMJD{number}B"] = (source.epochs[1], "Upper calibration epoch [MJD]")


def build_reduced_fits(product: ReducedProduct, *, producer_release: str | None) -> fits.HDUList:
    """Build caller-owned HDUs, with the explicit SSDDR compatibility producer version."""
    if producer_release is not None and not isinstance(producer_release, str):
        raise ValueError("Producer release must be text or None.")
    columns = []
    for number, row in enumerate((product.lhc, product.rhc), 1):
        working = row.spectrum.samples
        if working.size <= 2 * SALSA_FITS.edge_zero_channels:
            raise ValueError("The FITS reader needs at least one channel inside the zeroed edges.")
        with np.errstate(over="ignore"):
            samples = working[::-1].astype(np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Polarization {number} exceeds the finite FITS column range.")
        unit = row.spectrum.amplitude_unit
        if not isinstance(unit, str) or not unit.isascii() or not unit.isprintable():
            unit = None  # The numerical product remains valid when a label cannot be encoded.
        columns.append(fits.Column(name=f"Pol {number}", format="E", unit=unit, array=samples))
    table = fits.BinTableHDU.from_columns(columns)
    _spectral_header(table.header, product)
    return fits.HDUList([_primary_hdu(producer_release), table])


def _open_exclusive(path, flags):
    # Astropy accepts a "wb" descriptor, while the actual open must be exclusive.
    return open_fd(path, flags | O_EXCL, 0o666)


def write_reduced_fits(product: ReducedProduct, destination: str | PathLike, *,
                       producer_release: str | None) -> None:
    """Write to a new explicit path, removing a partial file if serialization fails."""
    path = Path(destination)
    with build_reduced_fits(product, producer_release=producer_release) as hdus:
        stream = open(path, "wb", opener=_open_exclusive)
        try:
            with stream:
                hdus.writeto(stream)
        except BaseException as exc:
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup:
                exc.add_note(f"Could not remove partial FITS file: {cleanup}")
            raise
