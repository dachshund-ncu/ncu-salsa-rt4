"""Observation-local stellar barycentric correction.

Equation-based implementation of the SALSA specialization of Wright &
Eastman (2014), PASP 126, 838, equations 14–17 and 27–28, with constants,
body order, time and rounding conventions checked against the pinned
barycorrpy 0.5.0 fork. Only SALSA's explicit RA/DEC, epoch=2000 and
zero motion/parallax/RV/redshift defaults are supported here. The
historical general BCPy routine remains the standalone and independent
reference. No external source is vendored.

Use Astropy for time scales and the existing PINT routine for batched
station states, retaining its separate IERS B interpolation. The
automatic path retains the dependency's first scalar initialization and
Astropy's default explicit DE430 lookup. Only an explicitly configured,
checksum-verified worker can acquire a resident SPK.
"""

import numpy as np
from astropy.coordinates import EarthLocation, get_body_barycentric, get_body_barycentric_posvel
from astropy.time import Time

from .astronomy import configured_astronomy, _ephemeris_options

# Bound intermediate allocation regardless of archive size.
_BATCH_SIZE = 64


def _scalar(scan, latitude, longitude, height):
    import barycorrpy

    return barycorrpy.get_BC_vel(
        scan.time_of_observation.reshape(1), ra=scan.RA * 15, dec=scan.DEC,
        lat=latitude, longi=longitude, alt=height, epoch=2000,
        **_ephemeris_options(),
    )[0][0] / 1000.0


def _planet_states(tdb, diagnostics):
    if diagnostics is not None:
        from ._de430 import _owner
        return _owner.states(diagnostics.de430, tdb)

    # Historical automatic resource lookup, with four opens per batch
    # rather than four per occurrence. Keep both JD components in Time.
    p, v = get_body_barycentric_posvel("earth", tdb, ephemeris="de430")
    others = [get_body_barycentric(body, tdb, ephemeris="de430").xyz.value
              for body in ("sun", "jupiter", "saturn")]
    return np.stack((p.xyz.value, v.xyz.value, *others)).transpose(2, 0, 1)


def _stellar_terms(ra_degrees, dec_degrees, tdb):
    """Direction in the reference's nominal coordinate convention.

    Preserve the historical zero-motion evaluation (including epoch
    arithmetic). No FK5 precession to the observation's LSR pointing.
    """
    from barycorrpy.PhysicalConstants import pctoau, kmstoauyr

    ra = ra_degrees * np.pi / 180.
    dec = dec_degrees * np.pi / 180.
    r0 = np.column_stack((np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)))
    east = np.cross((0., 0., 1.), r0)
    east /= np.sqrt(np.sum(east * east, axis=1))[:, None]
    north = np.cross(r0, east)
    # Proper motions (mas/year), parallax (mas) and RV (m/s) are
    # exactly the historical zero defaults, not inferred from metadata.
    mu = (0. * east + 0. * north) / pctoau / 1000.
    elapsed = (2000. + (tdb.jd - 2451545.) / 365.25) - (2000. + (2000. - 2451545.) / 365.25)
    radial = 0. / 1.e3 * kmstoauyr * (0. / 1.e3 / pctoau)
    direction = r0 + (mu + radial * r0) * elapsed[:, None]
    direction /= np.sqrt(np.sum(direction * direction, axis=1))[:, None]
    return r0, direction, mu, elapsed


def _relativistic_terms(station, states, direction):
    """Observer velocity, gravitational and Shapiro redshifts, Eq. 27–28."""
    from barycorrpy.PhysicalConstants import c, GM

    position, velocity = station
    earth = states[:, 0] * 1000.
    speed = states[:, 1] * 1000. / 86400.
    observer = position + earth
    combined = (velocity + speed) / (1. + np.sum(velocity * speed, axis=1) / c**2)[:, None]
    beta = combined / c

    # Preserve reference body order and masses, including Earth.
    potential = np.zeros(len(direction))
    shapiro = np.zeros(len(direction))
    for body, body_position in (("Sun", states[:, 2] * 1000.),
                                ("Earth", earth), ("Jupiter", states[:, 3] * 1000.),
                                ("Saturn", states[:, 4] * 1000.)):
        relative = observer - body_position
        distance = np.sqrt(np.sum(relative * relative, axis=1))
        unit = relative / distance[:, None]
        # Match BCPy's three-component np.dot reductions. Rounding the
        # products separately can change whether 1 + along is exactly zero.
        along = np.vecdot(unit, direction)
        transverse = np.vecdot(direction - along[:, None] * unit, beta)
        shapiro += -2. * GM[body] * transverse / ((c*c) * distance * (1. + along))
        term = np.zeros_like(distance)
        np.divide(GM[body], distance, out=term, where=distance != 0)
        potential += term

    gravity = 1. / (1. + potential / (c*c)) - 1.
    gamma = 1. / np.sqrt(1. - np.sum(beta**2, axis=1))
    return observer, combined, beta, potential, shapiro, gravity, gamma


def _batch(utc, ra, dec, location, diagnostics):
    from barycorrpy import PINT_erfautils
    from barycorrpy.PhysicalConstants import c

    tdb, tt = utc.tdb, utc.tt
    station = PINT_erfautils.gcrs_posvel_from_itrf(location, utc, tt)
    states = _planet_states(tdb, diagnostics)
    r0, direction, mu, elapsed = _stellar_terms(ra, dec, tdb)
    observer, velocity, beta, potential, shapiro, gravity, gamma = _relativistic_terms(station, states, direction)
    # Zero parallax selects rhohat=rhat, BetaStar=0 and zlighttravel=0.
    # Retain non-predictive measured redshift=0 and the final subtraction
    # rather than simplifying z_b algebraically (rounding is material).
    redshift = -1. - shapiro - 0. + gamma * (1. + np.vecdot(beta, direction)) / (1. + gravity)
    return c * ((1. + redshift) * (1. + 0.) - 1.) / 1000.


def _observation_barycentric(scans, latitude, longitude, height):
    """One velocity per scan occurrence, in original order, in km/s."""
    if not scans:
        return np.empty(0, dtype=np.float64)
    diagnostics = configured_astronomy()
    result = np.empty(len(scans), dtype=np.float64)
    # Preserve automatic resource initialization ordering and failure
    # semantics. A non-RAW Time supplied to a reprocessing caller uses
    # the general historical scalar path instead of losing its location.
    if any(s.time_of_observation.location is not None or s.time_of_observation.scale != "utc"
           for s in scans):
        return np.array([_scalar(s, latitude, longitude, height) for s in scans])
    start = 0
    if diagnostics is None:
        result[0] = _scalar(scans[0], latitude, longitude, height)
        start = 1
    location = EarthLocation.from_geodetic(longitude, latitude, height=height)
    for i in range(start, len(scans), _BATCH_SIZE):
        block = scans[i:i + _BATCH_SIZE]
        utc = Time([s.time_of_observation.jd1 for s in block],
                   [s.time_of_observation.jd2 for s in block], format="jd", scale="utc")
        ra = np.array([s.RA * 15 for s in block])
        dec = np.array([s.DEC for s in block])
        result[i:i + len(block)] = _batch(utc, ra, dec, location, diagnostics)
    return result
