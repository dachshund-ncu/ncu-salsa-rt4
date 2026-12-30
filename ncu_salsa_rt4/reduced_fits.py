"""Scientific serialization using the historical SSDDR FITS product schema."""

from enum import Enum
from os import O_EXCL, PathLike, open as open_fd
from pathlib import Path
from types import MappingProxyType

import numpy as np
from astropy.io import fits

from .calibration import Calibration, ImportedCalibration
from .reduced_product import ProductPolarization, ReducedProduct, SuppliedSpectralProduct
from .scientific_contracts import RestFrequencyPolicy, SALSA_FITS
from .spectral_axis import EXPLICIT, FULL_BAND, SpectralAxis
from .transitions import TransitionLabelPolicy, TransitionRegistry, _bind_registry
from .tsys import accepted_tsys_k

# Byte-replay contract at f4bac30. Keys must stay in binary64 MHz, even for custom registries.
_LEGACY_LABELS = MappingProxyType({
    6030.747: "exOH 6031", 6035.092: "exOH 6035", 6668.518: "CH3OH 6668", 22235.080: "H2O 22235",
})


class FitsSerializationProfile(Enum):
    """Admission rules for the shared scientific FITS schema."""

    STRICT = "strict"
    SSDDR_SUPPLIED = "ssddr_supplied"


def _primary_hdu(producer_release: str | None) -> fits.PrimaryHDU:
    header = fits.Header()
    header["ORIGIN"] = ("TCfA    ", "Torun Centre for Astronomy")
    header["SOFTWARE"] = ("simpleSingleDishDataReductor", "Reduction software")
    header["VERSION"] = (producer_release, "Reduction software release")
    header["AUTHOR"] = ("Michal Durjasz (TCfA)", "Software author.")
    header["CONTACT"] = ("md@astro.umk.pl", "Contact to software author.")
    return fits.PrimaryHDU(header=header)


def _calibration_header(header: fits.Header, number: int, pol: str,
                        calibration: Calibration | ImportedCalibration | None) -> None:
    factor = calibration.factor if calibration is not None else None
    method = calibration.method if calibration is not None else None
    header[f"CALCOEF{number}"] = (factor, f"{pol} calibration factor [Jy/K]")
    header[f"CALMETH{number}"] = (method, f"{pol} calibration method")
    if isinstance(calibration, Calibration):
        source = calibration.table
        if source is None:
            return
        identity = source.curve.identity
        checksum = source.curve.checksum
        generation = source.band.generation
        observation_mjd = source.observation_mjd
        epochs = source.epochs
    elif isinstance(calibration, ImportedCalibration) and calibration.epochs is not None and method != "NONE":
        identity = calibration.table_identity or "UNKNOWN"
        checksum = calibration.table_checksum or "UNKNOWN"
        generation = calibration.generation
        observation_mjd = calibration.observation_mjd
        epochs = calibration.epochs
    else:
        return
    header[f"CALTAB{number}"] = identity.encode("ascii", "backslashreplace").decode("ascii")
    header[f"CALSHA{number}"] = checksum
    header[f"CALGEN{number}"] = generation or "UNKNOWN"
    header[f"CALOBS{number}"] = (observation_mjd, "Observation epoch used [MJD]")
    header[f"CALMJD{number}A"] = (epochs[0], "Lower calibration epoch [MJD]")
    header[f"CALMJD{number}B"] = (epochs[1], "Upper calibration epoch [MJD]")


def _transition_header(header: fits.Header, product: ReducedProduct | SuppliedSpectralProduct,
                       registry: TransitionRegistry | None) -> None:
    registry = _bind_registry(registry, product.observation.registry)
    raw = product.observation.raw_provenance

    def identify(row, n):
        if raw and raw.rest_frequencies:
            record = raw.rest_frequencies[0][row.bbc_slot - 1]
            if record.effective_mhz * 1e6 == header[f"FREQ{n}"]:
                return record.identify(registry)
        return registry.identify(header[f"FREQ{n}"])

    left, right = identify(product.lhc, 1), identify(product.rhc, 2)
    conflict = left.transition != right.transition
    if conflict:
        if left.transition and not right.transition:
            header["MOLECULE"] = (left.fits_label, "LHC only. RHC unidentified.")
        else:
            header["MOLECULE"] = ("UNKNOWN", "No common transition identification")
        header.add_history("LHC and RHC transition identifications differ. See TRNID1 and TRNID2.")
    else:
        header["MOLECULE"] = (left.fits_label, "Transition identification on reference grids")
    header["TRNVER"] = registry.registry_version
    header["TRNSHA"] = registry.digest
    header["TRNCONF"] = (conflict, "Different or partially identified hands")
    for n, match in enumerate((left, right), 1):
        header[f"TRNID{n}"] = match.transition.id if match.transition else "UNKNOWN"
        header[f"TRNMAT{n}"] = match.kind.value


def _rest_header(header: fits.Header, product: ReducedProduct | SuppliedSpectralProduct) -> None:
    raw = product.observation.raw_provenance
    header["RESTPOL"] = (raw.rest_policy.value if raw else "unknown", "RAW REST handling")
    if raw and raw.registry is not None:
        header["TRNVER"] = raw.registry.registry_version
        header["TRNSHA"] = raw.registry.digest
    if raw and raw.rest_frequencies:
        a, b = product.lhc.bbc_slot - 1, product.rhc.bbc_slot - 1
        different = sum(scan[a].declared_mhz != scan[b].declared_mhz for scan in raw.rest_frequencies)
        header["RHDIFF"] = (different, "RAW scans with unequal hand declarations")
    for n, row in enumerate((product.lhc, product.rhc), 1):
        if raw and raw.rest_frequencies:
            first = raw.rest_frequencies[0][row.bbc_slot - 1]
            header[f"RDECL{n}"] = (first.declared_mhz * 1e6, "First scan declared REST [Hz]")
            header[f"RCHANG{n}"] = (first.replaced, "First scan REST numerically changed")
            header[f"RDECIS{n}"] = (first.decision.value, "First scan REST decision")
            header[f"RCORR{n}"] = (first.correction_hz, "First scan effective minus declared [Hz]")
        if isinstance(row, ProductPolarization) and row.selection:
            differences = row.selection.differences
            header[f"TUNDIFF{n}"] = (len(differences), "Selected scans differing from first tuning")
            header[f"TUNGRID{n}"] = (all(d.grid_compatible is True for d in differences),
                                     "All selected working grids compatible")
            if any("transition" in d.fields for d in differences):
                header.add_history(f"Hand {n} includes different transitions. Label refers to first scan.")


def _spectral_header(header: fits.Header, product: ReducedProduct | SuppliedSpectralProduct,
                     policy: TransitionLabelPolicy, registry: TransitionRegistry | None) -> None:
    obs = product.observation
    lhc = product.lhc
    lhc_grid = lhc.grid if isinstance(lhc, ProductPolarization) else lhc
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
    width = lhc_grid.nominal_bandwidth_mhz
    if width is None:
        header["FRQ_MID"] = ((frequencies[0] + frequencies[-1]) / 2, "Center frequency [MHz]")
    else:
        tuning_row = len(frequencies) - len(frequencies) // 2
        header["FRQ_MID"] = (frequencies[tuning_row - 1], "Frequency at RT4REF [MHz]")
    header["FRQ_END"] = (frequencies[-1], "Frequency of last FITS row [MHz]")
    if width is None:
        header["FRQ_RANG"] = (frequencies[-1] - frequencies[0], "Bandwidth [MHz]")
    else:
        header["FRQ_RANG"] = (width, "Nominal full bandwidth [MHz]")
        header["RT4AXIS"] = (FULL_BAND, "Nominal bandwidth divided by channel count")
        header["RT4REF"] = (tuning_row, "One-based tuning row in increasing frequency")
    header["VEL_BEG"] = (velocities[-1], "Radio LSR velocity of first FITS row [km/s]")
    header["VEL_END"] = (velocities[0], "Radio LSR velocity of last FITS row [km/s]")
    header["VSYS"] = (lhc.systemic_kms, "System velocity in km/s.")
    for key, value, comment in (
        ("DOPP_VSU", obs.lsr_kms, "First raw scan solar LSR term [km/s]"),
        ("DOPP_VOB", obs.barycentric_kms, "First raw scan barycentric correction [km/s]"),
    ):
        header[key] = (float(value) if value is not None and np.isfinite(value) else None, comment)
    header["DOPP_VTO"] = (0.0, "Residual Doppler correction on LSR grid [km/s]")
    header["RESTFRQ"] = rest * 1e6
    if policy is TransitionLabelPolicy.LEGACY:
        if registry is not None:
            raise ValueError("The historical label policy does not accept a registry.")
        # Keep the original value, comment and position in the historical schema.
        header["MOLECULE"] = (_LEGACY_LABELS.get(rest, "UNKNOWN"), "Nominal transition for LHC rest setting")
    header["TIME"] = obs.first_utc
    header["AZ"] = float(round(obs.az_deg, 4))
    header["Z"] = float(round(90.0 - obs.el_deg, 4))
    header["SCAN_TYP"] = "FINAL   "

    for number, (pol, row) in enumerate((("LHC", product.lhc), ("RHC", product.rhc)), 1):
        validated = isinstance(row, ProductPolarization)
        grid = row.grid if validated else row
        frequency = grid.frequency_mhz
        velocity = grid.velocity_kms
        header[f"BBC{number}"] = (row.bbc_slot, f"{pol} BBC slot (one-based)")
        header[f"BBCID{number}"] = (row.hardware_id, f"{pol} hardware BBC ID from first raw scan")
        if obs.raw_provenance is not None and validated:
            accepted = row.selection.accepted if row.selection else ()
            temperature = accepted_tsys_k(obs.raw_provenance, row.bbc_slot, accepted)
            header[f"TSYS{number}"] = (temperature, f"{pol} mean Tsys of accepted RAW scans [K]")
        elif obs.raw_provenance is not None:
            # Supplied rows carry no pair membership, even with RAW tuning metadata.
            header.add_history(f"{pol} Tsys omitted. Supplied row lacks accepted RAW membership.")
        elif row.first_tsys_mk is not None and np.isfinite(row.first_tsys_mk):
            header[f"TSYS{number}"] = (row.first_tsys_mk / 1000.0, f"{pol} reader Tsys, first raw scan [K]")
        header[f"FREQ{number}"] = (grid.rest_mhz * 1e6, f"{pol} rest frequency [Hz]")
        header[f"FRQ_MIN{number}"] = (float(frequency[0] if validated else frequency.min()),
                                     f"{pol} minimum frequency [MHz]")
        header[f"FRQ_MAX{number}"] = (float(frequency[-1] if validated else frequency.max()),
                                     f"{pol} maximum frequency [MHz]")
        header[f"VEL_MIN{number}"] = (float(velocity[0] if validated else velocity.min()),
                                     f"{pol} minimum radio LSR velocity [km/s]")
        header[f"VEL_MAX{number}"] = (float(velocity[-1] if validated else velocity.max()),
                                     f"{pol} maximum radio LSR velocity [km/s]")
        _calibration_header(header, number, pol, row.spectrum.calibration if validated else row.calibration)
    if policy is TransitionLabelPolicy.REGISTRY:
        _transition_header(header, product, registry)
        _rest_header(header, product)
    elif obs.raw_provenance and obs.raw_provenance.rest_policy.canonical is not RestFrequencyPolicy.LEGACY_EXACT:
        # Only exact historical replay omits RAW provenance.
        _rest_header(header, product)


_TUNING_FIELDS = (
    ("HAND", "B", None), ("SLOT", "B", None), ("BBCID", "J", None),
    ("SCAN", "J", None), ("PAIR", "J", None), ("PHASE", "B", None),
    ("LO1RAW", "D", "Hz"), ("LO1EFF", "D", "Hz"), ("BBCFR", "D", "Hz"),
    ("FSKY", "D", "Hz"), ("FVIDEO", "D", "Hz"), ("REST", "D", "Hz"),
    ("BW", "D", "Hz"), ("ROTBIN", "D", None), ("SIDE", "4A", None),
)


def _tuning_hdu(header: fits.Header, product: ReducedProduct) -> fits.BinTableHDU | None:
    """Project actual accepted pairs only. SCAN and PAIR are archive ordinals."""
    raw = product.observation.raw_provenance
    if not raw or not raw.mixer_settings:
        return None
    records = []
    header["RT4TUNE"] = (1, "RT4TUNE table schema")
    if raw.rotation_convention:
        header["ROTVER"] = (raw.rotation_convention, "ACF modulation convention")
    header["TUNMODE"] = (raw.requested_mode.value, "Requested reduction mode")
    for hand, row in enumerate((product.lhc, product.rhc), 1):
        accepted = row.selection.accepted if row.selection else ()
        if not accepted:
            header[f"SIDE{hand}"] = "UNKNOWN"
            continue
        if len(set(accepted)) != len(accepted) or any(
                p < 0 or 2 * p + 1 >= len(raw.mixer_settings) for p in accepted):
            raise ValueError("Invalid pair membership for RT4TUNE.")
        selected = [(2 * p + phase, raw.mixer_settings[2 * p + phase][row.bbc_slot - 1])
                    for p in accepted for phase in (0, 1)]
        scan, first = selected[0]
        sides = {s.side for _, s in selected}
        header[f"TUNREF{hand}"] = (scan + 1, "First used RAW scan in stack order (1-based)")
        header[f"TUNVAR{hand}"] = (any(s != first for _, s in selected), "Any mixer field varies")
        header[f"SIDE{hand}"] = (first.side if len(sides) == 1 else "MIXED", "All used effective sidebands")
        header[f"TUNBBC{hand}"] = (first.hardware_id, "Hardware BBC at TUNREF")
        for key, value in (("LO1RAW", first.lo1_raw), ("LO1EFF", first.lo1_effective),
                           ("BBCFR", first.bbcfr), ("FVIDEO", first.video)):
            header[f"{key}{hand}"] = (value * 1e6, f"At TUNREF{hand} [Hz]")
        for i, setting in selected:
            records.append((
                hand, row.bbc_slot, setting.hardware_id, i + 1, i // 2 + 1, i % 2 + 1,
                setting.lo1_raw * 1e6, setting.lo1_effective * 1e6, setting.bbcfr * 1e6,
                setting.sky * 1e6, setting.video * 1e6, setting.rest * 1e6,
                setting.bandwidth * 1e6, setting.rotation_bins, setting.side,
            ))
    if not records:
        del header["RT4TUNE"]
        return None
    columns = [fits.Column(name=name, format=fmt, unit=unit, array=values)
               for (name, fmt, unit), values in zip(_TUNING_FIELDS, zip(*records), strict=True)]
    return fits.BinTableHDU.from_columns(columns, name="RT4TUNE")


def build_reduced_fits(product: ReducedProduct | SuppliedSpectralProduct, *, producer_release: str | None,
                       profile: FitsSerializationProfile = FitsSerializationProfile.STRICT,
                       label_policy: TransitionLabelPolicy = TransitionLabelPolicy.REGISTRY,
                       historical_layout: bool = False,
                       registry: TransitionRegistry | None = None) -> fits.HDUList:
    """Build caller-owned HDUs. Supplied products require the SSDDR_SUPPLIED profile.

    historical_layout is for byte replay of frozen legacy products only.
    It drops independent coordinate columns, regardless of transition labels.
    """
    if producer_release is not None and not isinstance(producer_release, str):
        raise ValueError("Producer release must be text or None.")
    if profile is FitsSerializationProfile.STRICT:
        if not isinstance(product, ReducedProduct):
            raise TypeError("The strict FITS profile requires a ReducedProduct.")
        rows = (product.lhc.spectrum, product.rhc.spectrum)
    elif profile is FitsSerializationProfile.SSDDR_SUPPLIED:
        if not isinstance(product, SuppliedSpectralProduct):
            raise TypeError("The SSDDR_SUPPLIED FITS profile requires a SuppliedSpectralProduct.")
        rows = (product.lhc, product.rhc)
    else:
        raise ValueError("Select a FitsSerializationProfile.")
    columns = []
    for number, row in enumerate(rows, 1):
        working = row.samples
        if profile is FitsSerializationProfile.STRICT and working.size <= 2 * SALSA_FITS.edge_zero_channels:
            raise ValueError("The FITS reader needs at least one channel inside the zeroed edges.")
        with np.errstate(over="ignore"):
            samples = working[::-1].astype(np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Polarization {number} exceeds the finite FITS column range.")
        unit = row.amplitude_unit
        if not isinstance(unit, str) or not unit.isascii() or not unit.isprintable():
            unit = None  # The numerical product remains valid when a label cannot be encoded.
        columns.append(fits.Column(name=f"Pol {number}", format="E", unit=unit, array=samples))
    grids = [row.grid if isinstance(row, ProductPolarization) else row for row in (product.lhc, product.rhc)]
    tabulated = False
    for grid, row in zip(grids, (product.lhc, product.rhc), strict=True):
        if grid.nominal_bandwidth_mhz is not None:
            model = SpectralAxis.full_band(grid.velocity_kms.size, grid.rest_mhz * 1e6,
                                           grid.nominal_bandwidth_mhz, row.systemic_kms)
            if (not np.array_equal(grid.velocity_kms, model.centres())
                    or not np.array_equal(grid.frequency_mhz, model.fits_frequencies_mhz())):
                raise ValueError("Supplied coordinates conflict with nominal RT4 bandwidth and tuning")
        elif not historical_layout:
            tabulated = True
    if tabulated:
        # Keep each hand in FITS row order, including independently supplied irregular axes.
        for number, grid in enumerate(grids, 1):
            columns.append(fits.Column(name=f"RT4VEL{number}", format="D", unit="km/s", array=grid.velocity_kms[::-1]))
            columns.append(fits.Column(name=f"RT4FRQ{number}", format="D", unit="MHz", array=grid.frequency_mhz))
    table = fits.BinTableHDU.from_columns(columns)
    _spectral_header(table.header, product, TransitionLabelPolicy(label_policy), registry)
    if tabulated:
        table.header["RT4AXIS"] = (EXPLICIT, "See RT4VELn and RT4FRQn columns in FITS order")
        table.header.remove("RT4REF", ignore_missing=True)
        if grids[0].nominal_bandwidth_mhz is None:
            table.header.comments["FRQ_RANG"] = "Endpoint span [MHz], not nominal bandwidth"
    hdus = fits.HDUList([_primary_hdu(producer_release), table])
    if not historical_layout and isinstance(product, ReducedProduct):
        raw = product.observation.raw_provenance
        if raw and raw.single_hanning_full_rate:
            table.header["RT4SMTH"] = ("HANN1FULL", "One Hanning pass, no channel decimation")
        tuning = _tuning_hdu(table.header, product)
        if tuning is not None:
            hdus.append(tuning)
    return hdus


def _open_exclusive(path, flags):
    # Astropy accepts a "wb" descriptor, while the actual open must be exclusive.
    return open_fd(path, flags | O_EXCL, 0o666)


def write_reduced_fits(product: ReducedProduct | SuppliedSpectralProduct, destination: str | PathLike, *,
                       producer_release: str | None,
                       profile: FitsSerializationProfile = FitsSerializationProfile.STRICT,
                       label_policy: TransitionLabelPolicy = TransitionLabelPolicy.REGISTRY,
                       historical_layout: bool = False,
                       registry: TransitionRegistry | None = None) -> None:
    """Write to a new explicit path, removing a partial file if serialization fails."""
    path = Path(destination)
    with build_reduced_fits(product, producer_release=producer_release, profile=profile,
                            label_policy=label_policy, historical_layout=historical_layout, registry=registry) as hdus:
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
