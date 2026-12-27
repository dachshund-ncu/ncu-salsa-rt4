"""Comparison policy for reference arrays; units are documented in AGENTS.md."""

import numpy as np

from .environment import REFERENCES

EXACT_FLOAT_FIELDS = {
    "scan_kanalv", "raw_acf", "scan_raw_rest", "scan_raw_lo", "scan_raw_tsys", "site",
    "scan_tsys", "pair_tsys_mK", "samples", "r0", "bias",
}
VELOCITY_FIELDS = {"scan_baryvel", "scan_lsrvel", "scan_Vdop", "scan_vlsr", "scan_v1024f", "scan_v1024v",
                   "fits_velocity_table"}
FREQUENCY_FIELDS = {"scan_freq", "scan_freqa", "scan_rest", "scan_bbcfr", "scan_bw", "scan_lo", "scan_fsky",
                    "scan_f_IF", "scan_fvideo"}


def tolerance(name):
    """Return relative and absolute tolerances by quantity."""
    if name in VELOCITY_FIELDS or name.endswith("_km_s"):
        return 0, 1e-9
    if name in FREQUENCY_FIELDS or name.endswith("_MHz"):
        return 0, 1e-10
    if name in {"mjd", "scan_jd"} or name.endswith("_mjd"):
        return 0, 5e-10
    if name == "scan_decimalyear":
        return 0, 5e-12
    if name.endswith("_hours"):
        return 0, 1.2e-8
    if name.endswith("_deg"):
        return 0, 1e-11
    if name in {"scan_q", "scan_fc", "scan_fcBBC", "scan_fr"}:
        # A 1e-10 MHz absolute tolerance is about 1e-7 channel at 4 MHz / 4096.
        return 0, {"scan_q": 3e-11, "scan_fr": 1e-10}.get(name, 1.3e-7)
    if name == "scan_calibrated_mK":
        return 3e-12, 2e-6
    if name in {"pair_spectra_K", "residual_K", "stack_K"}:
        return 3e-12, 2e-9
    if name in {"full_fft", "selected_fft"}:
        return 3e-12, 2e-12
    if name.startswith(("fits_", "cube_")):
        return 3e-7, 2e-8
    return 3e-13, 2e-14


def rt4_reference(snapshot):
    """Project the immutable historical fixture onto the PI calibration.

    All 15 frozen inputs have DOPP_VTO=0 and the cube uses the first 13.
    Restore the two historically masked bins from the verified original inputs.
    """
    from .environment import load_manifest

    ref = dict(snapshot)
    c = 299792.458
    rest = ref["fits_header_frequency_MHz"][:, None]
    beta = ref["fits_header_velocity_km_s"][:, None] / c
    n = ref["fits_velocity_table"].shape[1]
    step = ref["fits_header_bandwidth_MHz"][:, None] / n
    freq = rest * np.sqrt((1 - beta) / (1 + beta)) + (n // 2 - np.arange(n)) * step
    axis = c * (1 - freq / rest)
    ref["fits_frequency_MHz"] = freq
    ref["fits_velocity_table"] = axis
    ref["cube_velocity_km_s"] = ref["cube_mean_velocity_km_s"] = axis[0]
    settings = load_manifest()["fits"]
    channel = np.argmin(abs(axis[0] - settings["light_curve_velocity_km_s"]))
    from .environment import input_path
    import fitsio
    from statistics import median

    def reference_noise(row):
        ss = df = 0
        for region in (row[25:300], row[-300:-25]):
            values = list(map(float, region))
            for _ in range(5):
                center = median(values)
                limit = 3 * (1.482602218505602 * median(abs(x-center) for x in values))
                values = [x for x in values if abs(x-center) <= limit]
            mean = sum(values) / len(values)
            ss += sum((x-mean)**2 for x in values)
            df += len(values)-1
        return (ss/df)**.5

    edges = [24, n-25]
    for i, path in enumerate(settings["paths"]):
        table = fitsio.read(str(input_path(path)), ext=1)
        l, r = (table[name][::-1][edges] for name in ("Pol 1", "Pol 2"))
        for pol, values in zip(("i", "v", "lhc", "rhc"), ((l+r)/2, (r-l)/2, l, r)):
            ref["fits_"+pol+"_tab"][i, edges] = values
    lo, hi = settings["channel_bounds_exclusive"]  # frozen key, now closed
    sl = slice(lo-1, hi)
    ref["fits_rms"] = ref["fits_rms"].astype(float)
    for col, pol in enumerate(("I", "V", "LHC", "RHC")):
        rows = ref["fits_"+pol.lower()+"_tab"]
        ref["fits_rms"][:, col] = [reference_noise(row) for row in rows]
        ref["cube_matrix_"+pol][edges] = rows[:13, edges].T
        ref["cube_mean"][edges, col] = rows[:13].mean(axis=0)[edges]
        ref["cube_light_curve"][:, 2*col] = rows[:13, channel]
        ref["cube_light_curve"][:, 2*col+1] = ref["fits_rms"][:13, col]
        areas = np.trapezoid(rows[:, sl].astype(float), axis[:, sl])
        ref["fits_integrated"][:, col] = areas
        ref["cube_integrated"][:, col] = areas[:13]
    return ref


def assert_snapshot(name, actual):
    with np.load(REFERENCES / f"{name}.npz", allow_pickle=False) as expected:
        assert actual.keys() == set(expected.files)
        if name == "fits":
            expected = rt4_reference(expected)
        for field, a in actual.items():
            e = expected[field]
            label = f"{name}/{field}"
            assert a.shape == e.shape, label
            assert a.dtype == e.dtype, label
            if a.dtype.kind not in "fc" or field in EXACT_FLOAT_FIELDS:
                np.testing.assert_array_equal(a, e, err_msg=label)
                continue
            # Compare invalid-value positions and signs independently of numeric tolerances.
            parts = [(a.real, e.real), (a.imag, e.imag)] if np.iscomplexobj(a) else [(a, e)]
            rtol, atol = tolerance(field)
            for actual_part, expected_part in parts:
                finite = np.isfinite(expected_part)
                for mask in (np.isnan, np.isposinf, np.isneginf):
                    np.testing.assert_array_equal(mask(actual_part), mask(expected_part), err_msg=label)
                np.testing.assert_allclose(
                    actual_part[finite], expected_part[finite], rtol=rtol, atol=atol, err_msg=label,
                )
