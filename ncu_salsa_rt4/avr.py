"""Read the RT4 four-block final_write AVR format and export reduced FITS."""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import version
from io import BytesIO
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from astropy.io import fits
from astropy.time import Time

from .fits_spectrum import FitsSpectrum
from .spectral_axis import SpectralAxis
from .transitions import load_transition_registry

MAX_AVR_BYTES = 128 * 1024
_CHANNELS = 2048
_EDGE = 24
_BLOCK = 270
_SAMPLE = re.compile(r" *[+-]?[0-9]+\.[0-9]")


class AvrError(ValueError):
    """Invalid or unsupported AVR input, or failed round-trip verification."""


@dataclass(frozen=True)
class AvrMetadata:
    source: str
    utc: str
    mjd: float
    rest_hz: int
    bandwidth_mhz: float
    tracking_kms: float
    ra: str
    dec: str
    az_deg: float
    z_deg: float
    tsys_k: float | None
    declared_channels: int


@dataclass(frozen=True)
class AvrObservation:
    """Full-band circular spectra in increasing radio velocity order."""

    filename: str
    metadata: AvrMetadata
    axis: SpectralAxis
    lhc: np.ndarray
    rhc: np.ndarray
    warnings: tuple[str, ...]
    records: tuple[str, ...]
    edge_fields: tuple[str, ...]


def _integers(line, count, label):
    values = line.split()
    if len(values) != count or any(not re.fullmatch(r"[+-]?[0-9]{1,6}", v) for v in values):
        raise AvrError(f"{label} requires {count} integers")
    return [int(v) for v in values]


def _metadata(records):
    hour, minute, second, degree, dm, ds = _integers(records[1], 6, "line 2, RA and Dec")
    if not (0 <= hour < 24 and abs(degree) <= 90 and all(0 <= n < 60 for n in (minute, second, dm, ds))
            and (abs(degree) < 90 or dm == ds == 0)):
        raise AvrError("line 2, invalid RA or Dec")
    ra = f"{hour:02}h{minute:02}m{second:02}s"
    sign = "-" if records[1].split()[3].startswith("-") else ""
    dec = f"{sign}{abs(degree):02}d{dm:02}m{ds:02}s"
    az, am, el, em = _integers(records[3], 4, "line 4, azimuth and elevation")
    if not (abs(az) <= 360 and 0 <= am < 60 and 0 <= em < 60 and 0 <= el + em / 60 <= 90):
        raise AvrError("line 4, invalid azimuth or elevation")

    date = records[4]
    if not re.fullmatch(r"    [0-9]{6} *", date):
        raise AvrError("line 5, expected DDMMYY in columns 5-10")
    fields = len(records[13].split())
    clock = _integers(records[13], 4 if fields == 4 else 3, "line 14, UTC")
    try:
        utc = datetime(2000 + int(date[8:10]), int(date[6:8]), int(date[4:6]), *clock[:3]).isoformat()
    except ValueError as exc:
        raise AvrError(f"lines 5/14, invalid UTC date or time ({exc})") from exc
    tsys = records[6].strip()
    if tsys and not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", tsys):
        raise AvrError("line 7, invalid system temperature")
    source = records[11].strip()
    if not source:
        raise AvrError("line 12, missing source")

    tuning = records[10]
    # Two observed widths for the last field. Never shift later fields
    # into the place of a blank or overflowing Fortran field.
    if len(tuning) not in (71, 72):
        raise AvrError("line 11, unsupported tuning record width (expected 71 or 72)")
    values = []
    end = 0
    for start, stop, field, digits in (
        (5, 9, "channel count", 0), (18, 24, "bandwidth", 3), (33, 42, "PV", 7),
        (46, 55, "tracking velocity", 4), (61, len(tuning), "REST", 5),
    ):
        value = tuning[start:stop].strip()
        pattern = r"[+-]?[0-9]+" + (rf"\.[0-9]{{{digits}}}" if digits else "")
        if tuning[end:start].strip() or not re.fullmatch(pattern, value):
            raise AvrError(f"line 11, invalid or missing {field}")
        values.append(Decimal(value))
        end = stop
    count, bandwidth, pv, tracking, rest = values
    if count not in (2000, _CHANNELS) or pv != Decimal("0.5"):
        raise AvrError("line 11, unsupported channel count or PV (expected 2000/2048 and 0.5)")
    if bandwidth <= 0 or rest <= 0:
        raise AvrError("line 11, bandwidth and REST must be positive")
    return AvrMetadata(source, utc, float(Time(utc, format="isot", scale="utc").mjd),
                       int(rest * 1_000_000), float(bandwidth), float(tracking), ra, dec,
                       az + am / 60, 90 - (el + em / 60), float(tsys) if tsys else None, int(count))


def _hand(lines, offset, name):
    samples = np.zeros(_CHANNELS, dtype=np.float64)
    edges = []
    for row in range(256):
        line = lines[offset + row]
        label = f"line {offset + row + 1}, {name}"
        if len(line) != 81 or line[0] != " ":
            raise AvrError(f"{label} requires eight F10.1 samples")
        for column in range(8):
            start = 1 + 10 * column
            field = line[start:start + 10]
            if not _SAMPLE.fullmatch(field):
                raise AvrError(f"{label}, invalid sample {column + 1}")
            channel = row * 8 + column
            if _EDGE <= channel < _CHANNELS - _EDGE:
                samples[channel] = float(field) / 1000.
            else:
                edges.append(field)
    samples.flags.writeable = False
    return samples, edges


def _parse(data, name):
    if len(data) > MAX_AVR_BYTES:
        raise AvrError("file exceeds the 128 KiB AVR limit")
    lines = data.replace(b"\r\n", b"\n").removesuffix(b"\n").split(b"\n")
    if len(lines) != 4 * _BLOCK:
        raise AvrError(f"expected four complete blocks (1080 lines), found {len(lines)} lines")
    for start in range(0, len(lines), _BLOCK):
        for i in range(start, start + 14):
            if len(lines[i]) > (72 if i == start + 10 else 60) or not re.fullmatch(rb"[ -~]*", lines[i]):
                raise AvrError(f"line {i + 1}, invalid header width or non-ASCII text")
            lines[i] = lines[i].decode("ascii")
        for pos, marker in ((0, "???"), (9, "$$$"), (12, "***")):
            if lines[start + pos].strip() != marker:
                raise AvrError(f"line {start + pos + 1}, expected {marker} block marker")
        if not start:
            meta = _metadata(lines)
        else:
            for i in range(14):
                if lines[start + i].rstrip() != lines[i].rstrip():
                    raise AvrError(f"line {start + i + 1}, inconsistent repeated header (record {i + 1})")
    # I and V payloads are deliberately opaque, including invalid numbers.
    for i in range(2 * _BLOCK + 14, len(lines)):
        if not isinstance(lines[i], str):
            lines[i] = lines[i].decode("ascii", "replace")
    lhc, left = _hand(lines, 2 * _BLOCK + 14, "LHC")
    rhc, right = _hand(lines, 3 * _BLOCK + 14, "RHC")
    axis = SpectralAxis.full_band(_CHANNELS, meta.rest_hz, meta.bandwidth_mhz, meta.tracking_kms)
    warnings = ["Amplitude unit unknown. Equinox 2000 follows the Desktop convention."]
    if meta.tsys_k is None or meta.tsys_k <= 0:
        warnings.append("System temperature unavailable or nonpositive.")
    if load_transition_registry().identify(meta.rest_hz).fits_label == "UNKNOWN":
        warnings.append("No unique transition identification. Original REST retained.")
    return AvrObservation(name, meta, axis, lhc, rhc, tuple(warnings),
                          tuple(line.strip() for line in lines[:14]), tuple(left + right))


def read_avr(source, *, filename=None) -> AvrObservation:
    """Read a path or a binary stream at its current position. No suffix required."""
    path = isinstance(source, (str, os.PathLike))
    name = str(filename or (source if path else getattr(source, "name", None)) or "input")
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^ -~]", "_", name).strip(" .")[:255] or "input"
    try:
        if path:
            with open(source, "rb") as stream:
                data = stream.read(MAX_AVR_BYTES + 1)
        else:
            data = source.read(MAX_AVR_BYTES + 1)
        return _parse(data, name)
    except OSError as exc:
        raise AvrError(f"{name}: cannot read input ({exc.strerror})") from exc
    except AvrError as exc:
        raise AvrError(f"{name}: {exc}") from exc


def _serialize(obs):
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="Pol 1", format="D", array=obs.lhc[::-1]),
        fits.Column(name="Pol 2", format="D", array=obs.rhc[::-1]),
    ])
    h = table.header
    m, axis = obs.metadata, obs.axis
    frequencies = axis.fits_frequencies_mhz()
    row = axis.count - axis.reference_index
    h.update({
        "TELESCOP": "RT4", "OBJECT": m.source, "SRC_RA": m.ra, "SRC_DEC": m.dec,
        "EQUINOX": (2000., "Desktop convention, absent from AVR"),
        "AZ": m.az_deg, "Z": m.z_deg, "DATE-OBS": m.utc, "TIME": m.utc, "TIMESYS": "UTC",
        "MJD-OBS": m.mjd, "FREQ": (m.rest_hz, "Original AVR REST [Hz]"), "RESTFRQ": m.rest_hz,
        "FRQ_RANG": (m.bandwidth_mhz, "Nominal full bandwidth [MHz]"),
        "FRQ_BEG": frequencies[0], "FRQ_MID": frequencies[row - 1], "FRQ_END": frequencies[-1],
        "RT4AXIS": axis.convention, "RT4REF": row,
        "VSYS": (m.tracking_kms, "AVR tracking velocity [km/s]"),
        "DOPP_VTO": (0., "No additional correction"),
        "MOLECULE": (load_transition_registry().identify(m.rest_hz).fits_label, "Derived by SALSA from REST"),
        "ORIGFMT": "AVR", "ORIGFILE": obs.filename, "CREATOR": "SALSA AVR v1",
        "SALSA": version("ncu-salsa-rt4"), "DATE": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
    })
    if m.tsys_k is not None:
        h["TSYS"] = (m.tsys_k, "Single AVR system temperature [K]")
    for record in (3, 4, 6, 8, 9, 11, 14):
        h[f"AVRREC{record:02}"] = obs.records[record - 1]
    for hand, start in (("L", 0), ("R", 48)):
        for i in range(8):
            pos = start + i * 6
            h[f"AVR{hand}{i+1:02}"] = "".join(obs.edge_fields[pos:pos + 6])
    h.add_history("AVR LHC/RHC only, divided by 1000. Historical I/V discarded.")
    h.add_history("24 zeros per edge. AVRL/R01-08 retain masked fields in AVR order.")
    h.add_history("Original REST preserved. No recalibration or resampling.")
    stream = BytesIO()
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(stream)
    return stream.getvalue()


def _verify(obs, data):
    spectrum = FitsSpectrum(BytesIO(data))
    m = obs.metadata
    if not (spectrum.sourcename == m.source and spectrum.isotime == m.utc and spectrum.mjd == m.mjd
            and spectrum.input_axis == obs.axis and np.array_equal(spectrum.lhc_tab, obs.lhc)
            and np.array_equal(spectrum.rhc_tab, obs.rhc)):
        raise AvrError(f"{obs.filename}: FITS round trip changed metadata, calibration or samples")


def avr_fits_bytes(observation: AvrObservation) -> bytes:
    """Serialize one observation and reopen it with the native SALSA reader."""
    try:
        data = _serialize(observation)
        _verify(observation, data)
        return data
    except AvrError:
        raise
    except Exception as exc:
        raise AvrError(f"{observation.filename}: FITS serialization or verification failed ({type(exc).__name__})") from exc


def _publish(obs, target, *, rename=False):
    data = avr_fits_bytes(obs)
    with NamedTemporaryFile(dir=target.parent) as temp:
        temp.write(data)
        temp.flush()
        candidate = target
        suffix = 1
        while True:
            try:
                os.link(temp.name, candidate)  # Atomic, never replaces an existing file.
                return candidate
            except FileExistsError:
                if not rename:
                    raise
                suffix += 1
                candidate = target.with_name(f"{target.stem}-{suffix}.fits")


def convert_avr_to_fits(source, output_path) -> AvrObservation:
    """Publish a verified FITS file without overwriting. Return the parsed input."""
    obs = read_avr(source)
    _publish(obs, Path(output_path))
    return obs


@dataclass(frozen=True)
class AvrResult:
    filename: str
    output: Path | None
    metadata: AvrMetadata | None
    warnings: tuple[str, ...]
    error: str | None


def convert_avr_batch(paths, directory):
    """Yield one result per input path, including failures. Directory must exist."""
    directory = Path(directory)
    for path in paths:
        path = Path(path)
        try:
            obs = read_avr(path)
            target = _publish(obs, directory / (path.stem + ".fits"), rename=True)
            yield AvrResult(path.name, target, obs.metadata, obs.warnings, None)
        except (AvrError, OSError) as exc:
            yield AvrResult(path.name, None, None, (), str(exc))
