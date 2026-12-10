"""Historical SALSA solar motion, in FK5 J2000 (RAW reduction only)."""

from math import pi
from threading import Lock

import astropy.units as u
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time
import numpy as np

# Exactly one immutable, observation-independent vector per process. No
# coordinates or per-observation projections are cached here.
_solar_velocity: tuple[float, float, float] | None = None
_solar_velocity_lock = Lock()


def _solar_velocity_j2000() -> tuple[float, float, float]:
    """Derive the historical FK5/B1900 20 km/s vector lazily, without I/O."""
    global _solar_velocity
    with _solar_velocity_lock:
        if _solar_velocity is None:
            apex = SkyCoord(
                18.0 * pi / 12.0 * u.rad, 30.0 * pi / 180.0 * u.rad,
                frame=FK5, equinox=Time("B1900", format="byear_str"),
            )
            j2000 = FK5(equinox=Time("J2000", format="jyear_str"))
            v = 20.0 * apex.transform_to(j2000).cartesian.xyz.value
            _solar_velocity = (float(v[0]), float(v[1]), float(v[2]))
        return _solar_velocity


def _project_solar_lsr(source_j2000: SkyCoord) -> np.float64:
    """Project onto the first RAW pointing, already expressed in FK5 J2000."""
    return np.dot(_solar_velocity_j2000(), source_j2000.cartesian.xyz.value)
