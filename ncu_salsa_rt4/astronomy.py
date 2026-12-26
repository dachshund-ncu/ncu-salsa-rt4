"""Optional, offline initialization of astronomy resources for RAW workers."""

from dataclasses import dataclass
from hashlib import file_digest
from os import PathLike, getpid
from pathlib import Path
from threading import Lock
from warnings import catch_warnings, simplefilter, warn

_DE430_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de430.bsp"
_DE430_SHA256 = "6e1b277c5f07135a84950604b83e56b736be696a7f3560bcddb1d4aeb944fca1"

PathInput = str | PathLike[str]


class AstronomyInitializationError(RuntimeError):
    """The RAW worker's explicit astronomy initialization failed."""

    def __init__(self, resource: str, reason: str):
        self.resource = resource
        self.reason = reason
        super().__init__(resource, reason)

    def __str__(self):
        return f"RAW astronomy initialization ({self.resource}): {self.reason}"


@dataclass(frozen=True)
class AstronomyDiagnostics:
    """Installed paths and table coverage, reported without changing reduction policy."""

    initialized_pid: int
    iers_a: Path
    iers_b: Path
    ut1_iers_b: Path
    leap_seconds: Path
    de430: Path
    ut1_mjd: tuple[float, float]
    polar_motion_mjd: tuple[float, float]
    ut1_predictive_start_mjd: float
    iers_auto_max_age_days: float | None
    leap_seconds_expires: str
    de430_tdb_jd: tuple[float, float]


_lock = Lock()
_diagnostics: AstronomyDiagnostics | None = None
_requested: tuple[Path | None, ...] | None = None


def _local_resource(label, explicit, cache, url):
    value = explicit if explicit is not None else cache.get(url)
    if value is None:
        raise AstronomyInitializationError(label, f"missing cached URL {url!r}; prepare it or supply a local file")
    path = Path(value)
    if not path.is_file():
        raise AstronomyInitializationError(label, f"local file is missing or is not a regular file: {path}")
    return path


def _read(label, path, reader):
    try:
        return reader(path)
    except Exception as exc:
        raise AstronomyInitializationError(label, f"cannot read or validate {path}: {exc}") from exc


def _iers_coverage(table, columns):
    import numpy as np

    dates = table["MJD"].value
    if len(dates) < 2 or not (np.diff(dates) > 0).all():
        raise ValueError("expected at least two strictly ordered MJD records")
    if not np.isfinite(dates).all() or any(not np.isfinite(table[name].value).all() for name in columns):
        raise ValueError("nonfinite Earth-orientation records")
    return float(dates[0]), float(dates[-1])


def _de430_coverage(path):
    from jplephem.spk import SPK

    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != _DE430_SHA256:
            raise ValueError("SHA-256 does not match the official NAIF DE430 kernel")
    with SPK.open(path) as kernel:
        segments = [kernel[key] for key in ((0, 3), (3, 399), (0, 10), (0, 5), (0, 6))]
        return max(s.start_jd for s in segments), min(s.end_jd for s in segments)


def initialize_astronomy(
    *,
    iers_a: PathInput | None = None,
    iers_b: PathInput | None = None,
    leap_seconds: PathInput | None = None,
    de430: PathInput | None = None,
    ut1_iers_b: PathInput | None = None,
) -> AstronomyDiagnostics:
    """Initialize an offline RAW worker once, before reductions or worker threads start.

    Omitted resources use their exact Astropy cache keys. By default IERS B
    supplies both PINT polar motion and Astropy's IERS-A merge. Specify
    ut1_iers_b to reproduce a deployment that uses different B files.
    """
    global _diagnostics, _requested

    request = tuple(None if path is None else Path(path).resolve()
                    for path in (iers_a, iers_b, leap_seconds, de430, ut1_iers_b))
    with _lock:
        if _diagnostics is not None:
            if request != _requested:
                raise AstronomyInitializationError("configuration", "already initialized; use a new worker to change resources")
            return _diagnostics

        from astropy.utils import data, iers

        a, b, leap, kernel, merge_b = request
        try:
            cache = data.cache_contents() if None in (a, b, leap, kernel) else {}
        except (OSError, ValueError) as exc:
            raise AstronomyInitializationError("Astropy cache", f"cannot inspect cache: {exc}") from exc
        a = _local_resource("IERS A", a, cache, iers.conf.iers_auto_url)
        b = _local_resource("IERS B", b, cache, iers.IERS_B_URL)
        leap = _local_resource("leap seconds", leap, cache, iers.conf.iers_leap_second_auto_url)
        kernel = _local_resource("DE430", kernel, cache, _DE430_URL)
        merge_b = b if merge_b is None else _local_resource("UT1 merge IERS B", merge_b, {}, "")
        diagnostics = _initialize(a, b, leap, kernel, merge_b)
        _requested = request
        _diagnostics = diagnostics
        return diagnostics


def _initialize(a, b, leap, kernel, merge_b):
    import erfa
    import numpy as np
    from astropy.time import Time
    from astropy.utils import data, iers

    def read_b(path):
        table = iers.IERS_B.read(path)
        coverage = _iers_coverage(table, ("UT1_UTC", "PM_x", "PM_y", "dX_2000A", "dY_2000A"))
        return table, coverage

    polar, polar_coverage = _read("IERS B", b, read_b)
    merge_table = polar if merge_b == b else _read("UT1 merge IERS B", merge_b, read_b)[0]

    def read_a(path):
        previous = iers.IERS_B.iers_table
        try:
            # IERS_Auto uses IERS_B.open() for the final-value merge.
            iers.IERS_B.iers_table = merge_table
            table = iers.IERS_Auto.read(file=path)
            return table, _iers_coverage(table, ("UT1_UTC",))
        finally:
            iers.IERS_B.iers_table = previous

    ut1, ut1_coverage = _read("IERS A", a, read_a)
    kernel_coverage = _read("DE430", kernel, _de430_coverage)

    def read_leaps(path):
        table = iers.LeapSeconds.open(str(path))
        entries, _ = erfa.leap_seconds.validate(table)
        if not len(entries) or table.expires is None or not np.isfinite(entries["tai_utc"]).all():
            raise ValueError("expected finite leap-second entries and an expiration date")
        previous = erfa.leap_seconds.get()
        # The distributed files generally start in 1972. Retain the earlier offsets.
        before = (previous["year"] * 12 + previous["month"]) < (entries[0]["year"] * 12 + entries[0]["month"])
        merged = iers.LeapSeconds(np.concatenate((previous[before], entries)))
        merged._expires = table.expires
        erfa.leap_seconds.validate(merged)
        return merged

    leaps = _read("leap seconds", leap, read_leaps)

    from barycorrpy import PINT_erfautils

    if not hasattr(PINT_erfautils, "_iers_tab"):
        raise AstronomyInitializationError("barycorrpy", "the pinned fork's IERS table slot is unavailable")
    if PINT_erfautils._iers_tab is not None:
        raise AstronomyInitializationError("IERS B", "barycorrpy already initialized; configure a fresh worker before RAW reductions")

    previous_leaps = erfa.leap_seconds.get()
    try:
        # Complete Astropy's one-time UTC check offline before installing the
        # exact table so it cannot later be replaced by its automatic selection.
        with data.conf.set_temp("allow_internet", False), iers.conf.set_temp("auto_download", False):
            with catch_warnings():
                simplefilter("ignore", iers.IERSStaleWarning)
                Time("2000-01-01", format="iso", scale="utc").tai
            erfa.leap_seconds.set(leaps)
    except Exception as exc:
        erfa.leap_seconds.set(previous_leaps)
        raise AstronomyInitializationError("leap seconds", f"could not install {leap}: {exc}") from exc

    data.conf.allow_internet = False
    iers.conf.auto_download = False
    iers.earth_orientation_table.set(ut1)
    iers.IERS_B.iers_table = polar
    iers.IERS.iers_table = polar
    PINT_erfautils._iers_tab = polar
    return AstronomyDiagnostics(
        getpid(), a, b, merge_b, leap, kernel, ut1_coverage, polar_coverage,
        float(ut1.meta["predictive_mjd"]), iers.conf.auto_max_age, leaps.expires.isot,
        kernel_coverage,
    )


def _ephemeris_options():
    # Keep the fork's default call intact for non-initialized clients.
    return {} if _diagnostics is None else {"ephemeris": str(_diagnostics.de430)}


def configured_astronomy() -> AstronomyDiagnostics | None:
    """Report explicit initialization only; do not inspect or open resources."""
    return _diagnostics


def close_astronomy_kernel() -> None:
    """Release the worker's resident DE430 handle without changing readiness.

    Safe between requests (or while other callers evaluate, serialized by
    the owner). Later explicitly initialized RAW loads reopen lazily.
    The automatic and FITS paths do not acquire a resident kernel.
    """
    from sys import modules

    if "ncu_salsa_rt4._de430" in modules:
        # Import locking also covers a concurrent first import. Do not load
        # the resource module in a worker that has never used a resident SPK.
        from ._de430 import close_kernel

        close_kernel()


def _check_iers_coverage(epochs):
    """Require UT1 coverage and flag the historical PINT endpoint fallback."""
    diagnostics = configured_astronomy()
    if diagnostics is None:
        from barycorrpy import PINT_erfautils
        from astropy.utils import iers

        polar = PINT_erfautils.get_iers_tab()["MJD"].value
        ut1 = iers.earth_orientation_table.get()["MJD"].value
    else:
        polar = diagnostics.polar_motion_mjd
        ut1 = diagnostics.ut1_mjd
    for mjd in epochs:
        if not ut1[0] <= mjd <= ut1[-1]:
            raise ArithmeticError(
                f"Outside IERS coverage at UTC MJD {mjd:.9f}. "
                f"UT1 covers {ut1[0]}–{ut1[-1]}, polar motion {polar[0]}–{polar[-1]}. "
                "Check the observation date and supply IERS tables covering every scan."
            )
    if any(not polar[0] <= mjd <= polar[-1] for mjd in epochs):
        warn(f"Outside IERS B polar motion coverage {polar[0]}–{polar[-1]} MJD. "
             "PINT uses endpoint values for those scans. Verify the correction with updated IERS B.",
             RuntimeWarning, stacklevel=2)
