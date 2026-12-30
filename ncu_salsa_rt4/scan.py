"""
Class, that holds singular data scan from autocorrelator spectrometer
- and handles its processing
First version creation date: 05.03.2022
Owner: Michał Durjasz (md@astro.umk.pl)
This file is part of the NCU-SALSA-RT4 package
"""

from numpy import exp, int64, sin, cos, asarray, sqrt, mean, pi, radians, zeros, inf, complex128, linspace
from numpy.fft import fft
from math import copysign, isfinite
from cmath import sqrt as math_sqrt
from mpmath import nint
from astropy.time import Time
from astropy.coordinates import SkyCoord, FK5
import astropy.units as u
import numpy as np
from datetime import datetime
from decimal import Decimal
from io import StringIO
from itertools import islice
from os import fspath

from .scientific_contracts import RestFrequencyPolicy, RestFrequencyRecord
from .transitions import TransitionRegistry, _bind_registry
from .tsys import hard_rejection_reason

# Historical RT4 tuning algorithm, including the disputed last entry.
_LEGACY_REST_MHZ = (
    1420.405751, 1612.23101, 1665.40184, 1667.35903, 1720.52998,
    6668.518, 6030.747, 6035.092, 6049.084, 6016.746,
    4765.562, 4592.976, 4593.098, 4829.664, 2178.595,
)


class ScanLoadError(ValueError):
    """A raw scan could not be read or its input could not be parsed."""

    def __init__(self, scan_name, field, reason, archive_name=None):
        self.scan_name = fspath(scan_name)
        self.archive_name = fspath(archive_name) if archive_name is not None else None
        self.field = field
        self.reason = reason
        super().__init__(self.scan_name, self.field, self.reason, self.archive_name)

    def __str__(self):
        location = f"scan {self.scan_name!r}"
        if self.archive_name is not None:
            location = f"archive {self.archive_name!r}, {location}"
        return f"{location}, {self.field}: {self.reason}"


# Common recorder layout: zero-based lag, space, d.dddddddde+0X.
# Check every character including line boundaries before using fixed offsets.
_ACF_ROWS = (10, 90, 900, 9000, 4 * 4097 - 10000)
_MASK_DIGITS = bytes.maketrans(b"0123456789", b"0000000000")
_ACF_LAYOUT = b"".join(
    (b"0" * width + b" 0.00000000e+00\n") * count
    for width, count in enumerate(_ACF_ROWS, 1)
)
_PLACES = np.array([10**8, 0, 10**7, 10**6, 10**5, 10**4, 1000, 100, 10, 1], dtype=np.int32)
_DIVISORS = np.array([10**power for power in range(8, -1, -1)] + [1], dtype=np.float64)


def _fixed_acf(text):
    """Convert the complete recorder layout to float64, or defer to Python float."""
    if len(text) != len(_ACF_LAYOUT) or not text.isascii():
        return None
    data = text.encode("ascii")
    if data.translate(_MASK_DIGITS) != _ACF_LAYOUT:
        return None

    auto = np.empty((4, 4097))
    offset = start = 0
    for width, count in enumerate(_ACF_ROWS, 17):
        rows = np.frombuffer(data, np.uint8, count * width, offset).reshape(count, width)
        values = rows[:, -15:]  # d.dddddddde+XX followed by newline
        if (values[:, 12] != ord("0")).any():
            return None
        # The dot has weight zero. Nine digits fit int32. Scale in float64
        # so even 9.99999999e+09 stays exact and cannot overflow int32.
        digits = values[:, :10].astype(np.int32) - ord("0")
        block = auto.ravel()[start:start + count]
        block[:] = digits @ _PLACES
        # Both integers in the division are exactly representable. Divide
        # once rather than multiplying by a rounded decimal reciprocal.
        exponent = values[:, 13] - ord("0")
        block /= _DIVISORS[exponent]
        block[exponent == 9] *= 10
        offset += count * width
        start += count
    return auto


class Scan:
    @property
    def registry(self) -> TransitionRegistry:
        return self._registry

    @property
    def rest_policy(self) -> RestFrequencyPolicy:
        return self._rest_policy

    def __init__(self, filename, onOFF=False, *,
                 rest_policy: RestFrequencyPolicy = RestFrequencyPolicy.LEGACY_BOUNDED,
                 registry: TransitionRegistry | None = None,
                 scan_index: int = 0, allow_nonfinite_tsys: bool = False):
        self._allow_nonfinite_tsys = allow_nonfinite_tsys
        self._rest_policy = RestFrequencyPolicy(rest_policy)
        self._registry = _bind_registry(registry)
        self.scan_index = scan_index
        self.isOnOff: bool = onOFF
        # constants
        self.c: float = 2.99792458e+5
        self.NN = 8192
        if self.rest_policy.canonical is RestFrequencyPolicy.LEGACY_EXACT:
            self.template_restfreqs = list(_LEGACY_REST_MHZ)
        # read data
        self.fname = filename
        self.read_header_and_data()

    @classmethod
    def _load_compact(cls, *args, **kwargs):
        """Use the ordinary constructor without materializing diagnostic lists."""
        scan = cls.__new__(cls)
        scan._omit_acf_lists = True
        scan.__init__(*args, **kwargs)
        del scan._omit_acf_lists
        return scan

    def _input_error(self, field, reason):
        return ScanLoadError(getattr(self, "fname", "<unknown>"), field, reason)

    def read_header_and_data(self) -> None:
        """Read a scan using a read-only handle scoped to the file read."""
        try:
            with open(self.fname, "r") as source:
                header = list(islice(source, 19))
                body = source.read()
        except OSError as exc:
            raise self._input_error("file", exc.strerror or str(exc)) from exc
        except UnicodeError as exc:
            raise self._input_error("encoding", str(exc)) from exc

        self.read_file_metadata(header)
        auto = _fixed_acf(body)
        if auto is None:
            # Preserve the text reader's row semantics, including opaque trailers.
            self.read_data(StringIO(body).readlines())
        else:
            self.no_of_channels = auto.shape[1]
            self._set_acf(auto)

    def read_data(self, lines):
        self.no_of_channels = 4097
        expected = 4 * self.no_of_channels
        if len(lines) < expected:
            raise self._acf_sample_error(
                len(lines),
                f"expected {expected} sample rows, got {len(lines)}",
            )

        # Parse in file order, including overwritten BBC4 samples. split()
        # also accepts byte rows supplied directly by callers of read_data.
        auto = np.fromiter(self._acf_values(lines, expected), dtype=np.float64, count=expected)
        auto.resize((4, self.no_of_channels))

        # A numeric record immediately following the ACF is another sample row.
        # Keep accepting blank and opaque text trailers.
        for line in lines[expected:]:
            columns = line.split()
            if not columns:
                continue
            if len(columns) >= 2:
                try:
                    float(columns[0])
                    float(columns[1])
                except ValueError:
                    pass
                else:
                    raise self._input_error("ACF", f"expected exactly {expected} sample rows")
            break

        self._set_acf(auto)

    def _set_acf(self, auto):
        auto[3, 1312:1315] = auto[3, 1311]
        self.auto = auto
        if not getattr(self, "_omit_acf_lists", False):
            self.bbc1I, self.bbc2I, self.bbc3I, self.bbc4I = auto.tolist()

    def _acf_sample_error(self, index, reason):
        bbc, sample = divmod(index, self.no_of_channels)
        return self._input_error(f"ACF BBC slot {bbc + 1}, sample {sample + 1}", reason)

    def _acf_values(self, lines, count):
        for index, line in enumerate(islice(lines, count)):
            try:
                value = float(line.split()[1])
            except (IndexError, ValueError) as exc:
                raise self._acf_sample_error(index, "expected a numeric sample in column 2") from exc
            if not isfinite(value):
                raise self._acf_sample_error(index, "sample must be finite")
            yield value

    def _header_fields(self, lines, index, field, count, *, exact=False):
        if index >= len(lines):
            raise self._input_error(field, f"missing header line {index + 1}")
        tokens = lines[index].split()
        if not tokens or tokens[0] != field:
            raise self._input_error(field, f"expected {field} at header line {index + 1}")
        values = tokens[1:]
        if len(values) < count or (exact and len(values) != count):
            amount = "exactly" if exact else "at least"
            raise self._input_error(field, f"expected {amount} {count} values, got {len(values)}")
        return values

    def _number(self, token, field, convert=float, *, allow_nonfinite=False):
        try:
            value = convert(token)
        except ValueError as exc:
            raise self._input_error(field, f"invalid {convert.__name__} value {token!r}") from exc
        if convert is float and not allow_nonfinite and not isfinite(value):
            raise self._input_error(field, f"value must be finite, got {token!r}")
        return value

    def _range(self, value, low, high, field):
        if not low <= value <= high:
            raise self._input_error(field, f"expected {low} through {high}, got {value}")

    def _ra_component(self, token, unit, maximum):
        field = f"RADEC right ascension {unit}"
        # Python int() also accepts digit separators, which are not DAT integers.
        if not token.isascii() or "_" in token:
            raise self._input_error(field, f"invalid int value {token!r}")
        value = self._number(token, field, int)
        self._range(value, 0, maximum, field)
        return value

    def read_file_metadata(self, file_lines: list[str]) -> None:
        """Read required positional metadata and validate values used by reduction."""
        if len(file_lines) < 19:
            raise self._input_error("header", f"expected 19 header lines, got {len(file_lines)}")

        integration, *_ = self._header_fields(file_lines, 0, "INT", 1)
        source = file_lines[0].split("'")
        if len(source) < 3 or not source[1].strip():
            raise self._input_error("INT source name", "expected a nonempty single-quoted source name")
        self.sourcename = source[1].strip()
        self.INT = self._number(integration, "INT integration time")

        ra_h, ra_m, ra_s, dec_d, dec_m, dec_s, epoch, *_ = self._header_fields(
            file_lines, 1, "RADEC", 7,
        )
        self.rah = self._ra_component(ra_h, "hours", 23)
        self.ram = self._ra_component(ra_m, "minutes", 59)
        self.ras = self._ra_component(ra_s, "seconds", 60)
        if self.ras == 60:
            # Historical DAT spelling. Normalize before both astronomy and FITS metadata.
            carry, self.ram = divmod(self.ram + 1, 60)
            self.rah = (self.rah + carry) % 24
            self.ras = 0
        self.RA = float(self.rah) + self.ram / 60.0 + self.ras / 3600.0

        self.decd = self._number(dec_d, "RADEC declination degrees", int)
        self.decm = self._number(dec_m, "RADEC declination minutes", int)
        self.decs = self._number(dec_s, "RADEC declination seconds", int)
        self._range(self.decd, -90, 90, "RADEC declination degrees")
        self._range(self.decm, 0, 59, "RADEC declination minutes")
        self._range(self.decs, 0, 59, "RADEC declination seconds")
        if abs(self.decd) == 90 and (self.decm or self.decs):
            raise self._input_error("RADEC declination", "minutes and seconds must be zero at a pole")
        if dec_d.startswith("-"):
            self.DEC = -1.0 * (-1.0 * float(dec_d) + self.decm / 60.0 + self.decs / 3600.0)
        else:
            self.DEC = float(dec_d) + self.decm / 60.0 + self.decs / 3600.0
        self.epoch = self._number(epoch, "RADEC epoch")

        az, el, *_ = self._header_fields(file_lines, 2, "AZEL", 2)
        self.AZ = self._number(az, "AZEL azimuth")
        self.EL = self._number(el, "AZEL elevation")
        self._range(self.AZ, -360, 360, "AZEL azimuth")
        self._range(self.EL, -90, 90, "AZEL elevation")
        self.azd = int(self.AZ)
        self.azm = int(60 * (self.AZ % 1))
        self.eld = int(self.EL)
        self.elm = int(60 * (self.EL % 1))

        self._read_timestamp(file_lines)
        self._fill_frequency_tables(file_lines)

    def _read_timestamp(self, file_lines):
        ut_h, ut_m, ut_s, st_h, st_m, st_s, *_ = self._header_fields(file_lines, 4, "UTST", 6)
        self.UTh = self._number(ut_h, "UTST UTC hours")
        self.UTm = self._number(ut_m, "UTST UTC minutes")
        self.UTs = self._number(ut_s, "UTST UTC seconds")
        self.STh = self._number(st_h, "UTST sidereal hours", int)
        self.STm = self._number(st_m, "UTST sidereal minutes", int)
        self.STs = self._number(st_s, "UTST sidereal seconds", int)

        for value, high, field in (
            (self.UTh, 23, "UTST UTC hours"), (self.UTm, 59, "UTST UTC minutes"),
            (self.STh, 23, "UTST sidereal hours"), (self.STm, 59, "UTST sidereal minutes"),
            (self.STs, 59, "UTST sidereal seconds"),
        ):
            self._range(value, 0, high, field)
            if value != int(value):
                raise self._input_error(field, f"expected a whole number, got {value}")
        if not 0 <= self.UTs < 60:
            raise self._input_error("UTST UTC seconds", f"expected 0 up to 60 (exclusive), got {self.UTs}")

        second, day_of_year, _, month, day, _, year, *_ = self._header_fields(file_lines, 5, "DATE", 7)
        self.lsec = self._number(second, "DATE Unix seconds")
        self.dayn = self._number(day_of_year, "DATE day of year")
        if len(year) != 4 or not year.isascii() or not year.isdigit():
            raise self._input_error("DATE year", "expected a four-digit year")
        self.year = self._number(year, "DATE year")
        self.day = self._number(day, "DATE day")
        self.monthname = month
        self.monthtab = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        if month not in self.monthtab:
            raise self._input_error("DATE month", f"unknown month {month!r}")
        self.month = float(self.monthtab.index(month)) + 1
        for value, low, high, field in (
            (self.year, 1, 9999, "DATE year"), (self.day, 1, 31, "DATE day"),
        ):
            self._range(value, low, high, field)
            if value != int(value):
                raise self._input_error(field, f"expected a whole number, got {value}")

        try:
            stamp = self._utc_datetime(ut_s)
        except ValueError as exc:
            raise self._input_error("DATE calendar date", str(exc)) from exc

        if self.dayn != stamp.timetuple().tm_yday:
            raise self._input_error("DATE day of year", "inconsistent with calendar date")
        self.isotime = stamp.isoformat()
        self.time_of_observation = Time(self.isotime, format="isot", scale="utc")
        self.decimalyear = self.time_of_observation.decimalyear
        self.jd = self.time_of_observation.jd
        self.mjd = self.time_of_observation.mjd
        self.datestring = self._create_datestring()

    def _fill_frequency_tables(self, file_lines: list[str]) -> None:
        tables = (
            ("FREQ", "freq", float), ("FREQA", "freqa", float), ("REST", "rest", float),
            ("BBCFR", "bbcfr", float), ("BBC", "bbcnr", int), ("BW", "bw", float),
            ("POL", "polnames", str), ("VLSR", "vlsr", float), ("LO", "lo", float),
            ("TSYS", "tsys", float),
        )
        for index, (field, attribute, convert) in enumerate(tables, start=6):
            tokens = self._header_fields(file_lines, index, field, 4, exact=True)
            if convert is str:
                values = tokens
            else:
                values = []
                for slot, token in enumerate(tokens, start=1):
                    label = f"{field} BBC slot {slot}"
                    value = self._number(token, label, convert, allow_nonfinite=(
                        field == "TSYS" and getattr(self, "_allow_nonfinite_tsys", False)))
                    if field in ("REST", "BW") and value == 0:
                        raise self._input_error(label, "must be nonzero for Doppler tuning")
                    values.append(value)
            setattr(self, attribute, asarray(values))
            if field == "REST":
                self.rest_tokens = tuple(tokens)
                self.declared_rest_mhz = tuple(values)
                self.rest_frequencies: tuple[RestFrequencyRecord, ...] = ()
            elif field == "LO":
                self.declared_lo_mhz = tuple(values)

    def _create_datestring(self) -> str:
        """
        (OBSOLETE) Create datestring in new format (DDMMYY) for saving in file name
        :return: datestring
        """
        datestring = ""
        if len(str(int(self.day))) == 1:
            datestring = datestring + "0" + str(int(self.day))
        else:
            datestring = datestring + str(int(self.day))

        if len(str(int(self.month))) == 1:
            datestring = datestring + "0" + str(int(self.month))
        else:
            datestring = datestring + str(int(self.month))
        datestring = datestring + str(int(self.year - 2000))
        return datestring


    def _format_time_to_iso_8601(self) -> str:
        """
        Based on the avaliable information creates
        time string in the ISO8601 format
        :return: string in ISO8601 format
        """
        isotime = str(int(self.year)) + "-"
        if len(str(int(self.month))) == 1:
            isotime = isotime + "0" + str(int(self.month)) + "-"
        else:
            isotime = isotime + str(int(self.month)) + "-"
        if len(str(int(self.day))) == 1:
            isotime = isotime + "0" + str(int(self.day)) + "T"
        else:
            isotime = isotime + str(int(self.day)) + "T"
        if len(str(int(self.UTh))) == 1:
            isotime = isotime + "0" + str(int(self.UTh)) + ":"
        else:
            isotime = isotime + str(int(self.UTh)) + ":"
        if len(str(int(self.UTm))) == 1:
            isotime = isotime + "0" + str(int(self.UTm)) + ":"
        else:
            isotime = isotime + str(int(self.UTm)) + ":"
        if len(str(int(self.UTs))) == 1:
            isotime = isotime + "0" + str(int(self.UTs))
        else:
            isotime = isotime + str(int(self.UTs))
        return isotime

    def _utc_datetime(self, seconds: str) -> datetime:
        # Truncate the original decimal field at datetime precision. Binary
        # subtraction of whole seconds can lose the final microsecond.
        microsecond = int(Decimal(seconds) * 1_000_000) % 1_000_000
        return datetime(
            int(self.year),
            int(self.month),
            int(self.day),
            int(self.UTh),
            int(self.UTm),
            int(self.UTs),
            microsecond
        )

    def correct_auto(self) -> None:
        """
        This method is responsible for correcting the autocorrelation function
        This place takes significant amount of time (~ 1/3 of the overall processing time)
        :return: None
        """
        # -- declarations --
        self.average = zeros(4)
        self.auto0tab = zeros(4)
        self.multiple = zeros(4, dtype=int64)
        self.Nmax = zeros(4, dtype=int64)
        self.bias0 = zeros(4)
        self.zero_lag_auto = zeros(4)
        self.r0 = zeros(4)

        # -- loop for ACF correction --
        for i in range(len(self.auto)):
            # average last 240 channels - crucial for statistical estimations
            self.average[i] = mean(self.auto[i][3857:])

            # table with first values
            # in loaded data, first value is not part
            # of the ACF function
            self.auto0tab[i] = self.auto[i][0]

            # calculate real amount of "samples accumulated"
            if self.average[i] == 0.0: # 0 division failsafe
                self.multiple[i] = 0
            else:
                self.multiple[i] = int(nint(self.auto0tab[i] / self.average[i]))

            # calculate Nmax - the maximum number of samples that could be accumulated in the ACF function
            if self.multiple[i] == 0: # 0 division failsafe
                self.Nmax[i] = 0
            else:
                self.Nmax[i] = int(self.auto0tab[i] / self.multiple[i])

            # calculate bias
            if self.Nmax[i] == 0: # 0 division failsafe
                self.bias0[i] = 0.0
            else:
                self.bias0[i] = self.average[i] / self.Nmax[i] - 1

            # subtract the bias from the ACF function
            self.auto[i] -= self.Nmax[i]

            # gather << zero_lag_acf >> - value of the ACF function for tau = 0 (zero delay,
            # should be the highest point of the ACF function)
            self.zero_lag_auto[i] = self.auto[i][1]

            # calculate r0
            if self.Nmax[i] == 0: # 0 division failsafe
                self.r0[i] = 0.0
            else:
                self.r0[i] = self.zero_lag_auto[i] / self.Nmax[i]

            # normalize the ACF function to zero lag value
            if self.zero_lag_auto[i] == 0.0:
                self.auto[i] = zeros(len(self.auto[i])) # 0 division failsafe
            else:
                self.auto[i] = self.auto[i] / self.zero_lag_auto[i]

            for j in range(len(self.auto[i])):
                # to avoid nans and infs, we check the value of the correction before applying it
                tmp_number = self.__correctACF(self.auto[i][j], self.r0[i], self.bias0[i])
                if tmp_number is None:
                    self.auto[i][j] = 0.0
                else:
                    self.auto[i][j] = tmp_number

    def correct_auto_optimized(self) -> None:
        """
        Preprocesses the loaded ACF function for fourier transform
        This is optimized version of the previous utility: correct_auto
        :return:
        """
        # Convert self.auto to a 2D numpy array if it isn't already
        # Shape is (4, channels)
        auto_arr = np.array(self.auto)

        # 1. Batch Mean Calculation (last 240 channels)
        self.average = np.mean(auto_arr[:, 3857:], axis=1)

        # 2. Extract the accumulation count and zero-lag sample
        self.auto0tab = auto_arr[:, 0]
        self.zero_lag_auto_raw = auto_arr[:, 1]  # Temporary raw values

        # Select before dividing or converting. np.where evaluates both branches.
        self.multiple = np.zeros(self.average.shape, dtype=np.int64)
        valid = (self.average != 0) & np.isfinite(self.average) & np.isfinite(self.auto0tab)
        self.multiple[valid] = np.round(self.auto0tab[valid] / self.average[valid]).astype(np.int64)

        self.Nmax = np.zeros_like(self.multiple)
        valid = self.multiple != 0
        self.Nmax[valid] = (self.auto0tab[valid] / self.multiple[valid]).astype(np.int64)

        self.bias0 = np.zeros(self.average.shape, dtype=np.float64)
        valid = self.Nmax != 0
        self.bias0[valid] = self.average[valid] / self.Nmax[valid] - 1

        # 4. Batch Bias Subtraction
        auto_arr -= self.Nmax[:, np.newaxis]

        # 5. Get corrected zero_lag_auto and r0
        self.zero_lag_auto = auto_arr[:, 1]
        self.r0 = np.zeros_like(self.bias0)
        np.divide(self.zero_lag_auto, self.Nmax, out=self.r0, where=valid)

        # 6. Normalization
        nonzero_mask = (self.zero_lag_auto != 0) & np.isfinite(self.zero_lag_auto)
        # Create an output array of zeros
        norm_auto = np.zeros_like(auto_arr, dtype=np.float64)
        # Only divide where zero_lag_auto is non-zero
        norm_auto[nonzero_mask] = auto_arr[nonzero_mask] / self.zero_lag_auto[nonzero_mask, np.newaxis]

        self.auto = norm_auto  # Convert back to list if required by your class

        # 7. Van vleck correction
        self.__correct_acf_new()

    def hanning_smooth(self):
        """
        Applies Hanning smoothing to the ACF function
        """
        auto_arr = np.array(self.auto)
        num_cols = auto_arr.shape[1]
        j = np.arange(1, num_cols)
        cosine_window = np.cos(np.pi * (j - 1) / self.NN) ** 2.0
        auto_arr[:, 1:] *= cosine_window
        self.auto = auto_arr

    def doppset(
            self,
            source_ra_now_deg: float,
            source_dec_now_deg: float,
            observatory_lattitude: float,
            observatory_longitude: float,
            observatory_height_m_asl: float) -> None:
        """
        This method calculates doppler shift and rotates the spectrum accordingly
        :param source_ra_now_deg: right-ascension (after precession corretions applied!) - decimal degrees
        :param source_dec_now_deg: declination (after precession corrections applied!) - decimal degrees
        :param observatory_lattitude: observatory lattitude (degrees, float)
        :param observatory_longitude: observatory longitude
        :param observatory_height_m_asl: observatory height above sea level
        :return: None
        """
        self.__calculate_velocities(
            source_ra_now_deg,
            source_dec_now_deg,
            observatory_lattitude,
            observatory_longitude,
            observatory_height_m_asl)

        self.__match_rest_frequencies()

        self.__correct_doppler_shift()

    def _doppset_with_lsr(
            self,
            lsr_velocity: float,
            observatory_lattitude: float,
            observatory_longitude: float,
            observatory_height_m_asl: float,
            *, barycentric_velocity: float | None = None) -> None:
        """Observation-local reduction with a previously projected LSR scalar."""
        self.__calculate_velocities(
            None, None, observatory_lattitude, observatory_longitude,
            observatory_height_m_asl, lsr_velocity=lsr_velocity,
            barycentric_velocity=barycentric_velocity,
        )
        self.__match_rest_frequencies()
        self.__correct_doppler_shift()

    def __calculate_velocities(
            self,
            source_ra_now_deg: float | None,
            source_dec_now_deg: float | None,
            observatory_lattitude: float,
            observatory_longitude: float,
            observatory_height_m_asl: float,
            *,
            lsr_velocity: float | None = None,
            barycentric_velocity: float | None = None) -> None:
        if barycentric_velocity is None:
            # Keep barycorrpy's astronomy setup on the raw reduction path.
            from .astronomy import _check_iers_coverage, _ephemeris_options

            _check_iers_coverage([self.time_of_observation.utc.mjd])
            import barycorrpy

            # -- barycentric velocity of the observatory (variable with time) --
            # NOTE: we use nominal coordinates here, because barycorrpy performs precession on its own
            # A one-element Time array skips barycorrpy's scalar format-detection path.
            bar = barycorrpy.get_BC_vel(
                self.time_of_observation.reshape(1),
                ra=self.RA * 15,
                dec=self.DEC,
                lat=observatory_lattitude,
                longi=observatory_longitude,
                alt=observatory_height_m_asl,
                epoch=2000,
                **_ephemeris_options())
            self.baryvel = bar[0][0] / 1000.0
        else:
            self.baryvel = barycentric_velocity
        # -- velocity in the local standard of the rest - projected into the observation direction --
        # (depedent only on the observation direction)
        self.lsrvel = (
            self.__lsr_motion(source_ra_now_deg, source_dec_now_deg, self.decimalyear)
            if lsr_velocity is None else lsr_velocity
        )
        # -- final velocity for doppler shift calculation --
        self.Vdop = self.baryvel + self.lsrvel

    def __match_rest_frequencies(self):
        """Resolve once per parsed scan, before either path computes the sky frequency."""
        if not hasattr(self, "rest_tokens") or self.rest_frequencies:
            return
        self.rest[:] = self.declared_rest_mhz
        if self.rest_policy.canonical is RestFrequencyPolicy.LEGACY_EXACT:
            rest_ints = self.rest.astype(int)
            for tmp in self.template_restfreqs:
                mask = rest_ints == int(tmp)
                self.rest[mask] = tmp
        self.rest_frequencies = tuple(
            RestFrequencyRecord._resolve(self.scan_index, i + 1, token, self.declared_rest_mhz[i],
                                         float(self.rest[i]), self.rest_policy, self.registry)
            for i, token in enumerate(self.rest_tokens)
        )
        self.rest[:] = [record.effective_mhz for record in self.rest_frequencies]

    def __correct_doppler_shift(self):
        # -- doppler shift correction --
        # -- or so called rotating the spectrum --
        # declare tables
        self.fvideo = zeros(4)
        self.kanalf = zeros(4, dtype=int64)
        self.q = zeros(4)
        self.kanalv = zeros(4)

        # --- rotowanie oryginalnego widma ---
        # move the emission line to 1 / 4 of the bandwidth
        self.lo[0] = self.lo[0] - (self.bw[0] / 4)
        # real observed frequency of the line (after doppler shift)
        self.fsky = self.rest - self.rest * (-self.Vdop + self.vlsr) / self.c
        # frequency of the line in the intermediate frequency (IF) domain
        self.f_IF = self.fsky - self.lo[0]

        # miscellaneous parameters
        self.NNch = len(self.auto[0]) - 1  # faktyczna ilość kanałów
        for i in range(len(self.auto)):  # po BBC
            # fvideo
            self.fvideo[i] = self.f_IF[i] - copysign(self.bbcfr[i], self.f_IF[i])
            # kanalf (line in frequency domain)
            self.kanalf[i] = int(self.NNch * abs(self.fvideo[i]) / self.bw[i] + 1)
            # q (line position in the spectrum, in channels, with sign)
            if self.fvideo[i] < 0.0:
                self.kanalf[i] = self.NNch - self.kanalf[i] + 1
                self.q[i] = (-self.fvideo[i] / self.bw[i])
            else:
                self.q[i] = 1.0 - self.fvideo[i] / self.bw[i] - 1.0 / self.NNch

        # kanalv (line in velocity domain)
        self.kanalv = self.NNch - self.kanalf + 1
        # line velocity in frequency domain (???)
        targetChan = self.NNch // 4
        self.v1024f = self.vlsr + (targetChan - self.kanalf) * (-self.c * self.bw) / (self.rest * self.NNch)
        # velocity in 1024 channel in velocity domain
        self.v1024v = self.vlsr + (targetChan - self.kanalv) * (self.c * self.bw) / (self.rest * self.NNch)

        # no of channels to rotate
        self.fc = self.q * self.NNch - targetChan
        self.fcBBC = self.fc

        # -- fft preparation --
        # rt4-rotation-v2. A2S takes bins K+1..2K (wrapped) for USB
        # and 0..K-1 for LSB. NumPy starts USB at K, so only that
        # half needs one extra bin of modulation. Keep fc as the
        # historical diagnostic. At DC the images coincide at bin 0.
        rotation = np.where(self.fvideo > 0, self.fc + 1, self.fc)
        rotation[self.fvideo == 0] = -targetChan
        self.rotation_convention = "rt4-rotation-v2"
        self.rotation_bins = rotation
        self.fr = -rotation * 2.0 * pi / self.NN

        # -- FFT table - declare a table to hold data after fourier transform --
        self.auto_prepared_to_fft = zeros((4, self.NN), dtype=complex128)  # docelowa

        # -- spectrum rotation and FFT preparation --
        # -- rotation is done by multiplying the ACF function by exp(sqrt(-1) * self.fr) --
        for w in range(len(self.auto)):  # iteruje po BBC
            # calculate phases and rotate spectrum
            phases = linspace(0, int(self.NN / 2) - 1, int(self.NN / 2)) * self.fr[w]  # fazy
            shift_coeffs = exp(math_sqrt(-1) * phases)
            tmpwp = self.auto[w][1:] * shift_coeffs
            # prepare the table for fft
            # non-mirror part
            self.auto_prepared_to_fft[w][:int(self.NN / 2)] = tmpwp
            # mirror part
            self.auto_prepared_to_fft[w][int(self.NN / 2) + 1:] = tmpwp[::-1][
                :-1].conjugate()  # odwracamy znakiem część zespoloną
            # last sample
            self.auto_prepared_to_fft[w][self.NNch] = (0 + 0j)
        # --------------

    def do_statistics(self) -> None:
        """
        Miscelanneous statistics to calculate, not included in other procedures
        :return: None
        """
        self.rMean = self.bias0 * 100.0
        self.ACF0 = self.r0
        self.V_sigma = zeros(4)
        for i in range(len(self.auto)):
            self.V_sigma[i] = self.__clip_level(self.r0[i])

    def scale_tsys_to_mK(self) -> None:
        """
        Scale system temperature to mK, and apply a failsafe for negative values (set them to 1000 K)
        :return: None
        """
        self.original_tsys_k = tuple(map(float, self.tsys))
        self.tsys_substituted = tuple(value < 0 for value in self.original_tsys_k)
        # Capture the decision before the historical mK conversion loses the sign.
        self.tsys_hard_reasons = tuple(
            hard_rejection_reason(k, replaced)
            for k, replaced in zip(self.original_tsys_k, self.tsys_substituted, strict=True)
        )
        for i in range(len(self.auto)):
            self.tsys[i] = self.tsys[i] * 1000.0
            if self.tsys_substituted[i]:
                self.tsys[i] = 1000.0 * 1000.0

    def perform_fourier_transform(self) -> None:
        """
        Performs fourier transform on the ACF function, and prepares the final spectrum for further processing
        """
        # declare tables to save some time
        self.spectr_bbc = zeros((4, self.NN))
        self.spectr_bbc_final = zeros((4, int(self.NN / 2)))
        # iterate through BBC
        for i in range(len(self.auto)):
            self.spectr_bbc[i] = fft(self.auto_prepared_to_fft[i]).real
            # DC uses the first half, without assigning a physical sideband.
            if self.fvideo[i] > 0:
                self.spectr_bbc_final[i] = self.spectr_bbc[i][int(self.NN / 2):]
            else:
                self.spectr_bbc_final[i] = self.spectr_bbc[i][:int(self.NN / 2)]

    def calibrate_in_tsys(self) -> None:
        """
        Calibrate specturm in system temperature units
        """
        for i in range(len(self.auto)):
            self.spectr_bbc_final[i] = self.spectr_bbc_final[i] * self.tsys[i]


    def extended_print(self):
        """
        Extended spectrum information - normally disabled, but useful for debugging and checking the results of doppler shift correction
        """
        print('f(LSR)/MHz   f(sky)      LO1(RF)    LO2(BBC)   fvideo   v(Dopp) [km/s] V(LSR)')
        # print(tab[i].rest[0], tab[i].fsky[0], tab[i].lo[0], tab[i].bbcfr[0], tab[i].fvideo[0], -Vdop, tab[i].vlsr)
        print('%.3f    %.3f    %.3f    %.3f    %.3f    %.3f       %.3f' % (self.rest[0], self.fsky[0], self.lo[0],
                                                                           self.bbcfr[0], self.fvideo[0], -self.Vdop,
                                                                           self.vlsr[0]))
        print('====> Frequency domain: line is in', self.kanalf[0], '=', round(self.v1024f[0], 3), 'km/s')
        print('====> Velocity domain: line is in', self.kanalv[0], '=', round(self.v1024v[0], 3), 'km/s')
        print('BBC1 ACF modulation in FFT bins:', round(self.rotation_bins[0], 3))
        if self.fvideo[0] > 0:
            date6 = ' (USBeff)'
        elif self.fvideo[0] < 0:
            date6 = ' (LSBeff)'
        else:
            date6 = ' (DC)'
        print('ACFs', date6, 'Nmax =', int(self.Nmax[3]), '    BBC1   ', '  BBC2   ', '   BBC3   ', '  BBC4')
        print("r0 =                                %.4f    %.4f    %.4f    %.4f" % (self.ACF0[0], self.ACF0[1],
                                                                                    self.ACF0[2], self.ACF0[3]))
        print("rmean (bias of 0) =                 %.4f    %.4f    %.4f    %.4f" % (self.rMean[0], self.rMean[1],
                                                                                    self.rMean[2], self.rMean[3]))
        print("Threshold (u=V/rms) =               %.4f    %.4f    %.4f    %.4f" % (self.V_sigma[0], self.V_sigma[1],
                                                                                    self.V_sigma[2], self.V_sigma[3]))

    def __lsr_motion(
            self,
            target_ra_deg: float,
            target_dec_deg: float,
            decimalyear: float) -> float:
        """
        Calculates sun velocity relative to the local standard of rest, projected into the direction of the source
        :param target_ra_deg: right ascension of the source (after precession corrections applied!) - in degrees
        :param target_dec_deg: declination of the source (after precession corrections applied!) - in degrees
        :param decimalyear: decimal year of the observation (after precession corrections applied!)
        :return: velocity of the sun relative to the local standard of rest, projected into the direction of the source (in km/s)
        """
        v_sun_0 = 20.0
        # -- sun apex coordinates in the year 1900 (in radians) --
        ras = 18.0 * pi / 12.0
        decs = 30.0 * pi / 180.0
        # An explicit format avoids retaining tracebacks from failed format probes.
        sunc = SkyCoord(
            ras * u.rad, decs * u.rad, frame=FK5, equinox=Time("B1900", format="byear_str")
        )

        # -- actual observation epoch FK5 frame --
        sunc_now = FK5(equinox=Time("J" + str(decimalyear), format="jyear_str"))
        sunc_new = sunc.transform_to(sunc_now) # transformation from 1900 to obs. epoch
        sun_dec_now_rad = radians((sunc_new.dec * u.degree).value)
        sun_ra_now_rad = radians((sunc_new.ra * u.degree).value)

        # -- prepare some values to simplify final formula --
        target_ra_rad = radians(target_ra_deg)
        target_dec_rad = radians(target_dec_deg)
        cdec = cos(target_dec_rad)
        sdec = sin(target_dec_rad)

        # -- final calculation --
        v_sun = v_sun_0 * (sin(sun_dec_now_rad) * sdec + cos(sun_dec_now_rad) * cdec * cos(target_ra_rad - sun_ra_now_rad))
        return v_sun


    def __correctACF(
            self,
            autof: float,
            r0: float,
            r_mean: float) -> float:
        """
        Calculate correction to the autocorrelation function for several cases of 3- and 2-level autocorrelator
        This method is 1 to 1 ported from K. Borkowski's A2S program, which is written in Fortran77
        :param autof: acf. function point
        :param r0: correlation coefficient for zero delay
        :param r_mean: mean coefficient for the tail of the acf function (higher delays)
        :return: corrected acf function point
        """

        if r_mean <= 1e-5:
            r = min([1.0, abs(autof)])
            if r0 > 0 and r0 < 0.3:
                r = r * 0.0574331
                rho = r * (60.50861 + r * (-1711.23607 + r * (26305.13517 - r * 167213.89458))) / 0.99462695104383
                correct_auto = copysign(rho, autof)
                return correct_auto
            elif r0 > 0.3 and r0 < 0.9:
                r = r * 0.548506
                rho = (r * (2.214 + r * (0.85701 + r * (-7.67838 + r * (22.42186 - r * 24.896))))) / 0.998609598617374
                correct_auto = copysign(rho, autof)
                return correct_auto
            elif r0 > 0.9:
                rho = sin(1.570796326794897 * r)
                correct_auto = copysign(rho, autof)
                return correct_auto
        else:
            autof2 = autof ** 2.0
            if (abs(autof)) < 0.5:
                fac = 4.167810515925 - r0 * 7.8518131881775
                a = -0.0007292201019684441 - 0.0005671518541787936 * fac
                b = 1.2358980680949918 + 0.03931789097196692 * fac
                c = -0.11565632506887912 + 0.08747950965746415 * fac
                d = 0.01573239969731158 - 0.06572872697836053 * fac
                correct_auto = a + (b + (c + d * autof2) * autof2) * autof
                return correct_auto
            elif autof > 0.5:
                correct_auto = -1.1568973833585783 + 10.27012449073475 * autof - 27.537554958512125 * autof2 + 40.54762923890069 * autof ** 3 - 28.758995213769058 * autof2 ** 2 + 7.635693826008257 * autof ** 5 + 0.218044850 * (
                            0.53080867 - r0) * cos(3.12416 * (autof - 0.49721))
                return correct_auto
            else:
                correct_auto = -0.0007466171982634772 + autof * (1.2660000881004778 + autof2 * (
                            -0.4237089538779861 + autof2 * (1.0910718879007775 + autof2 * (
                                -1.452946181286572 + autof2 * 0.520334578982730)))) + 0.22613222 * (
                                           0.53080867 - r0) * cos(3.11635 * (autof - 0.49595))
                return correct_auto

    def __correct_acf_new(self) -> None:
        # Normalization already owns the input. All writes go to a fresh result.
        auto_arr = np.asarray(self.auto)

        # Initialize output
        result = np.zeros_like(auto_arr)

        # --- BRANCH A: Low r_mean (r_mean <= 1e-5) ---
        # We create a mask for the rows that meet the r_mean condition
        row_mask_a = (self.bias0 <= 1e-5)
        if np.any(row_mask_a):
            # Slice only the rows needed
            a_autof = auto_arr[row_mask_a]
            a_res = np.zeros_like(a_autof)

            r = np.clip(np.abs(a_autof), 0, 1.0)
            sgn = np.sign(a_autof)

            # Sub-branch 1: 0 < r0 < 0.3
            m1 = (self.r0[row_mask_a] > 0) & (self.r0[row_mask_a] < 0.3)
            if np.any(m1):
                rs = r[m1] * 0.0574331
                rho = rs * (60.50861 + rs * (-1711.23607 + rs * (26305.13517 - rs * 167213.89458))) / 0.99462695104383
                a_res[m1] = sgn[m1] * rho

            # Sub-branch 2: 0.3 <= r0 < 0.9
            m2 = (self.r0[row_mask_a] >= 0.3) & (self.r0[row_mask_a] < 0.9)
            if np.any(m2):
                rs = r[m2] * 0.548506
                rho = (rs * (2.214 + rs * (
                            0.85701 + rs * (-7.67838 + rs * (22.42186 - rs * 24.896))))) / 0.998609598617374
                a_res[m2] = sgn[m2] * rho

            # Sub-branch 3: r0 >= 0.9
            m3 = (self.r0[row_mask_a] >= 0.9)
            if np.any(m3):
                a_res[m3] = sgn[m3] * np.sin(1.570796326794897 * r[m3])

            result[row_mask_a] = a_res

        # --- BRANCH B: High r_mean (r_mean > 1e-5) ---
        row_mask_b = (self.bias0 > 1e-5)
        if np.any(row_mask_b):
            b_autof = auto_arr[row_mask_b]
            b_r0 = self.r0[row_mask_b][:, np.newaxis]
            b_autof2 = b_autof ** 2
            b_res = np.zeros_like(b_autof)

            # Mask 1: abs < 0.5
            m_small = np.abs(b_autof) < 0.5
            fac = 4.167810515925 - b_r0 * 7.8518131881775
            # Pre-calculating constants for the row
            a = -0.0007292201019684441 - 0.0005671518541787936 * fac
            b = 1.2358980680949918 + 0.03931789097196692 * fac
            c = -0.11565632506887912 + 0.08747950965746415 * fac
            d = 0.01573239969731158 - 0.06572872697836053 * fac
            b_res[m_small] = (a + (b + (c + d * b_autof2) * b_autof2) * b_autof)[m_small]

            # Select before evaluating the two outer polynomials. The broadcast
            # view pairs each selected sample with its own BBC's coefficient.
            coefficients = np.broadcast_to(b_r0, b_autof.shape)
            m_pos = b_autof >= 0.5
            if np.any(m_pos):
                x = b_autof[m_pos]
                x2 = b_autof2[m_pos]
                b_res[m_pos] = (
                    -1.1568973833585783 + 10.27012449073475 * x - 27.537554958512125 * x2
                    + 40.54762923890069 * x ** 3 - 28.758995213769058 * x2 ** 2
                    + 7.635693826008257 * x ** 5
                    + 0.218044850 * (0.53080867 - coefficients[m_pos]) * np.cos(3.12416 * (x - 0.49721))
                )

            m_neg = b_autof <= -0.5
            if np.any(m_neg):
                x = b_autof[m_neg]
                x2 = b_autof2[m_neg]
                b_res[m_neg] = (
                    -0.0007466171982634772 + x * (1.2660000881004778 + x2 * (
                        -0.4237089538779861 + x2 * (
                            1.0910718879007775 + x2 * (-1.452946181286572 + x2 * 0.520334578982730))))
                    + 0.22613222 * (0.53080867 - coefficients[m_neg]) * np.cos(3.11635 * (x - 0.49595))
                )

            result[row_mask_b] = b_res

        # Final cleanup and store
        self.auto = np.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def __clip_level(
            self,
            ratio: float) -> float | None:
        """
        Clip_level method
        copied from original A2S program
        :param ratio:  ???
        :return: corrected clip level
        """
        err = 1 - ratio
        x = 0
        for i in range(100):
            dE = self.__erf(x + 0.01) - self.__erf(x)
            if dE == 0.0:
                return inf
            x = x + (err - self.__erf(x)) * 0.01 / dE
            if abs(err - self.__erf(x)) < 0.0001:
                return sqrt(2.0) * x
            else:
                continue
        return None


    def __erf(
            self,
            x: float) -> float:
        """
        clip_level helper method
        :param x:
        :return:
        """
        t = 1.0 / (1 + 0.3275911 * x)
        erf = 1.0 - t * (
                    0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * exp(
            -x ** 2)
        return erf
