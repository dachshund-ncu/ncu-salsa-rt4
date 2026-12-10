"""Independent historical reference, extracted from accepted S.4 source.

See S.5B AGENTS.md for revision and source hashes. The scalar solar
projection and source transform below retain the original operation order.
"""
from numpy import pi, radians, cos, sin

import astropy.units as u
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time


def historical_lsr(source_j2000, decimalyear):
    frame_now = FK5(equinox=Time(f"J{decimalyear}", format="jyear_str"))
    source_JNOW = source_j2000.transform_to(frame_now)
    return historical_solar_projection(source_JNOW.ra.degree, source_JNOW.dec.degree, decimalyear)


def historical_solar_projection(target_ra_deg, target_dec_deg, decimalyear):
    v_sun_0 = 20.0
    ras = 18.0 * pi / 12.0
    decs = 30.0 * pi / 180.0
    sunc = SkyCoord(
        ras * u.rad, decs * u.rad, frame=FK5, equinox=Time("B1900", format="byear_str")
    )
    sunc_now = FK5(equinox=Time("J" + str(decimalyear), format="jyear_str"))
    sunc_new = sunc.transform_to(sunc_now)
    sun_dec_now_rad = radians((sunc_new.dec * u.degree).value)
    sun_ra_now_rad = radians((sunc_new.ra * u.degree).value)
    target_ra_rad = radians(target_ra_deg)
    target_dec_rad = radians(target_dec_deg)
    cdec = cos(target_dec_rad)
    sdec = sin(target_dec_rad)
    return v_sun_0 * (sin(sun_dec_now_rad) * sdec + cos(sun_dec_now_rad) * cdec * cos(target_ra_rad - sun_ra_now_rad))
