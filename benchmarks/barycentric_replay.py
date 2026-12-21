"""Offline diagnostic for the 131 occurrences and 176 conjunctions in S.T2.2.

Run once per dispatch and revision. Record actual BCPy locals and compare
each stage to the batch. No production instrumentation or reference updates.
"""

import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from astropy.coordinates import EarthLocation
from astropy.time import Time
import mpmath as mp
import numpy as np

from ncu_salsa_rt4 import _barycentric as batch
from tests.regression.environment import load_manifest, reference_astronomy
from tests.regression.test_barycentric import SITE, historical

BODIES = {"Sun": 2, "Earth": 0, "Jupiter": 3, "Saturn": 4}
OFFSETS = (0., 1e-10, -1e-10, 1e-8, -1e-8, 1e-6, -1e-6, 1e-4, -1e-4, .01, -.01)
SIZES = (1, 2, 4, 8, 16, 32, 63, 64, 65, 127, 128, 129, 131)


def configuration():
    """Query the loaded ILP64 backend in the audited Linux NumPy wheel."""
    path = next((Path(np.__file__).resolve().parents[1] / "numpy.libs").glob("libscipy_openblas*"))
    lib = ctypes.CDLL(str(path))
    name = lib.scipy_openblas_get_corename64_
    name.restype = ctypes.c_char_p
    return dict(blas=str(path), core=name().decode(), threads=lib.scipy_openblas_get_num_threads64_(),
                env={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                     "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES", "SALSA_DE430_FILE")},
                numpy=np.lib.introspect.opt_func_info(func_name="^(sin|cos|add|multiply|sqrt|arctan2)$",
                                                       signature="float64"))


def conjunctions(loc):
    from barycorrpy import PINT_erfautils

    dates = Time(["1973-07-01", "1999-12-31", "2016-12-31", "2026-02-26"], scale="utc")
    station = PINT_erfautils.gcrs_posvel_from_itrf(loc, dates, dates.tt)
    planets = batch._planet_states(dates.tdb, None)
    observer = station[0] + planets[:, 0] * 1000.
    rows = []
    for i, t in enumerate(dates):
        for body in BODIES.values():
            relative = planets[i, body] * 1000. - observer[i]
            ra = np.degrees(np.arctan2(relative[1], relative[0])) % 360
            dec = np.degrees(np.arctan2(relative[2], np.hypot(*relative[:2])))
            rows.extend((t.jd1, t.jd2, ra+d, dec+d) for d in OFFSETS)
    return np.array(rows)


def parts(t):
    return np.stack([np.stack((s.jd1, s.jd2), axis=-1)
                     for s in (t.utc, t.tt, t.tdb, t.ut1)], axis=-2)


def scalar(t, ra, dec):
    """Observe the dependency without substituting a reimplementation."""
    from barycorrpy.barycorrpy import BCPy, CalculatePositionVector

    bodies = []
    state = {}

    def record(frame, event, result):
        if event != "return":
            return
        if frame.f_code is CalculatePositionVector.__code__:
            bodies.append((frame.f_locals["r2"], *result))
        if frame.f_code is BCPy.__code__:
            state.update(frame.f_locals)

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        value = historical(t, ra, dec)
    finally:
        sys.setprofile(previous)
    d = state
    result = dict(jd=parts(d["JDUTC"]), station=[d["r_eci"], d["v_eci"]],
                  earth=[d["r_geo"], d["v_geo"]], bodies=[b[0] for b in bodies],
                  observer=d["PosVector_EarthSSB"], velocity=d["VelVector_EarthSSB"],
                  beta=d["BetaEarth"], r0=d["r0hat"], mu=d["mu"], elapsed=d["T"],
                  direction=d["rhohat"])
    for name, (_, relative, distance, unit) in zip(BODIES, bodies, strict=True):
        along = np.dot(unit, d["rhohat"])
        transverse = np.dot(d["rhohat"] - along * unit, d["BetaEarth"])
        add_body(result, name, relative, distance, unit, along, transverse)
    result.update(potential=d["Sum_GR"], shapiro=d["zshapiro"], gravity=d["zgravity"],
                  gamma=d["GammaEarth"], projection=np.dot(d["BetaEarth"], d["rhohat"]),
                  redshift=d["zb"], kms=value)
    return result


def add_body(out, name, relative, distance, unit, along, transverse):
    from barycorrpy.PhysicalConstants import c, GM

    denominator = (c*c) * distance * (1. + along)
    term = -2. * GM[name] * transverse / denominator
    for field, value in dict(relative=relative, distance=distance, unit=unit, along=along,
                             transverse=transverse, factor=1.+along, denominator=denominator,
                             term=term).items():
        out[f"{name}.{field}"] = value


def vector(t, ra, dec, loc):
    """Read each iteration of the actual four-body loop and the final redshift."""
    out = {}
    state = {}
    previous_projection = None

    def observe(frame, event, arg):
        nonlocal previous_projection
        if frame.f_code is batch._batch.__code__ and event == "return":
            state.update(frame.f_locals)
        if frame.f_code is batch._relativistic_terms.__code__ and event == "line":
            d = frame.f_locals
            # Each iteration assigns a fresh transverse projection.
            if d.get("transverse") is not previous_projection:
                previous_projection = d["transverse"]
                add_body(out, d["body"], d["relative"], d["distance"], d["unit"],
                         d["along"], d["transverse"])
        return observe if frame.f_code in (batch._batch.__code__, batch._relativistic_terms.__code__) else None

    previous = sys.gettrace()
    try:
        sys.settrace(observe)
        value = batch._batch(t, ra, dec, loc, None)
    finally:
        sys.settrace(previous)
    d = state
    p = d["states"]
    result = dict(jd=parts(t), station=np.stack(d["station"], axis=1),
                  earth=np.stack((p[:, 0]*1000., p[:, 1]*1000./86400.), axis=1),
                  bodies=p[:, list(BODIES.values())]*1000.)
    for field in ("observer", "velocity", "beta", "r0", "mu", "elapsed", "direction"):
        result[field] = d[field]
    result.update(out)
    for field in ("potential", "shapiro", "gravity", "gamma", "redshift"):
        result[field] = d[field]
    a, b = d["beta"], d["direction"]
    result["projection"] = np.vecdot(a, b) if "vecdot" in batch._batch.__code__.co_names else np.sum(a*b, axis=1)
    result["kms"] = value
    return result


def classification(x):
    if np.isfinite(x):
        return "finite"
    return "NaN" if np.isnan(x) else ("+inf" if x > 0 else "-inf")


def geometry(relative, ra, dec):
    """Re-evaluate geometry only, treating binary64 inputs as given."""
    with mp.workdps(80):
        a, d = mp.radians(float(ra)), mp.radians(float(dec))
        direction = [mp.cos(a)*mp.cos(d), mp.sin(a)*mp.cos(d), mp.sin(d)]
        r = list(map(mp.mpf, relative))
        return mp.nstr(1 + mp.fdot(r, direction)/mp.norm(r), 30)


def unequal(x, y):
    return ((x != y) & ~(np.isnan(x) & np.isnan(y))).reshape(len(x), -1).any(axis=1)


def compare_reductions(values):
    """Keep scalar operands fixed while varying contraction, stride and alignment."""
    fma = ctypes.CDLL("libm.so.6").fma
    fma.argtypes = [ctypes.c_double] * 3
    fma.restype = ctypes.c_double
    direction = values["direction"]
    left, right = [values["beta"]], [direction]
    for body in BODIES:
        unit = values[body+".unit"]
        left.extend((unit, direction - values[body+".along"][:, None] * unit))
        right.extend((direction, values["beta"]))
    x, y = np.concatenate(left), np.concatenate(right)
    pairs = list(zip(x, y, strict=True))
    dot = np.array([np.dot(a, b) for a, b in pairs])
    fused = [fma(a[2], b[2], fma(a[1], b[1], a[0]*b[0])) for a, b in pairs]
    errors = dict(fused=int(np.count_nonzero(dot != fused)),
                  separate=int(np.count_nonzero(dot != np.sum(x*y, axis=1))))
    def layout(a, stride, offset):
        buf = np.empty(a.size * stride + 8)
        start = (offset - buf.ctypes.data // 8) % 8
        view = buf[start:start + a.size * stride:stride].reshape(a.shape)
        view[:] = a
        return view

    for stride in (1, 2):
        for offset in range(8):
            actual = np.vecdot(layout(x, stride, offset), layout(y, stride, offset))
            errors[f"vecdot_stride_{stride}_offset_{offset}"] = int(np.count_nonzero(dot != actual))
    return dict(products=len(dot), disagreements_with_dot=errors)


def inspect_case(path, rows, loc):
    t = Time(rows[:, 0], rows[:, 1], format="jd", scale="utc", precision=6)
    ra, dec = rows[:, 2], rows[:, 3]
    samples = [scalar(q, r, d) for q, r, d in zip(t, ra, dec, strict=True)]
    ref = {k: np.array([s[k] for s in samples]) for k in samples[0]}
    actual = vector(t, ra, dec, loc)
    arrays = {}
    for kind, values in (("scalar", ref), ("batch", actual)):
        np.testing.assert_array_equal(sum(values[b+".term"] for b in BODIES), values["shapiro"])
        np.testing.assert_array_equal(-1.-values["shapiro"] + values["gamma"]*(1.+values["projection"])
                                      / (1.+values["gravity"]), values["redshift"])
        arrays.update({kind+"."+k: v for k, v in values.items()})
    np.savez_compressed(path, rows=rows, **arrays)
    different = {k: unequal(ref[k], actual[k]) for k in ref}
    report = dict(stages={k: int(v.sum()) for k, v in different.items()}, reductions=compare_reductions(ref),
                  scalar=Counter(map(classification, ref["kms"])),
                  batch=Counter(map(classification, actual["kms"])), changes=[])
    for i in np.flatnonzero(different["kms"]):
        x, y = ref["kms"][i], actual["kms"][i]
        fields = [k for k in ref if different[k][i]]
        row = dict(index=int(i), utc=t[i].isot, ra_deg=ra[i], dec_deg=dec[i],
                   first=fields[0], changed=fields, scalar=classification(x), batch=classification(y))
        if path.stem != "directions":
            body = list(BODIES)[i//len(OFFSETS) % len(BODIES)]
            row.update(body=body, offset_deg=OFFSETS[i % len(OFFSETS)],
                       geometric_factor_80dps=geometry(ref[body+".relative"][i], ra[i], dec[i]))
        if np.isfinite(x) and np.isfinite(y):
            def ordered(v):
                bits = int(v.view(np.int64))
                return -(bits + 2**63) if bits < 0 else bits
            row.update(signed=y-x, absolute=abs(y-x), relative=abs((y-x)/x) if x else None,
                       ulps=abs(ordered(x)-ordered(y)))
        for kind, values in (("scalar_values", ref), ("batch_values", actual)):
            row[kind] = {k: v[i].tolist() if np.isfinite(v[i]).all() else classification(v[i])
                         for k, v in values.items()}
        report["changes"].append(row)
    return report, ref["kms"], actual["kms"]


def blocks(rows, reference, vectorized):
    result = {}
    indices = np.arange(len(rows))
    for label, order in (("original", indices), ("reverse", indices[::-1]),
                         ("sensitive_first", np.roll(indices, -124)),
                         ("permuted", np.random.default_rng(42).permutation(indices))):
        for size in SIZES:
            with patch.object(batch, "_BATCH_SIZE", size):
                values = batch._observation_barycentric([rows[i] for i in order], *SITE)
            restored = values[np.argsort(order)]
            expected = vectorized.copy()
            expected[order[0]] = reference[order[0]]  # automatic worker setup
            np.testing.assert_array_equal(restored, expected)
            result[f"{label}.{size}"] = np.flatnonzero(restored != reference).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed", type=Path, help="another run's conjunction.npz")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    manifest = load_manifest()
    report = dict(dispatch=configuration(), resources=manifest["astronomy"]["resources"])
    with reference_astronomy(manifest), np.errstate(divide="ignore", invalid="ignore"):
        loc = EarthLocation.from_geodetic(SITE[1], SITE[0], height=SITE[2])
        t = Time("2026-02-26T00:00:00.123456", scale="utc")
        scans = [SimpleNamespace(time_of_observation=t, RA=i*24/131, DEC=-90.+180*i/130)
                 for i in range(131)]
        rows = np.array([(t.jd1, t.jd2, s.RA*15, s.DEC) for s in scans])
        report["directions"], ref, actual = inspect_case(args.output/"directions.npz", rows, loc)
        report["blocks"] = blocks(scans, ref, actual)
        rows = conjunctions(loc)
        report["conjunction"] = inspect_case(args.output/"conjunction.npz", rows, loc)[0]
        if args.fixed:
            with np.load(args.fixed) as original:
                report["fixed"] = inspect_case(args.output/"fixed.npz", original["rows"], loc)[0]
    (args.output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
