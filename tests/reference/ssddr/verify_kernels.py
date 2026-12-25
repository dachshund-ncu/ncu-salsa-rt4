"""Check the S.6B kernels against frozen SSDDR artifacts or a complete SSDDR replay."""

import argparse
from hashlib import sha256
import json
import warnings
from pathlib import Path

import numpy as np

from ncu_salsa_rt4 import reduction as kernels


REFERENCE = Path(__file__).parent
MANIFEST = json.loads((REFERENCE / "manifest.json").read_text())
CASES = json.loads((REFERENCE / "cases.json").read_text())
POLS = ("LHC", "RHC")


def compare_case(name, replay=None, *, same_environment_only=False):
    """Return exact comparison keys and separate authorized Stokes V evidence."""
    spec = CASES[name]
    recorded = json.loads((REFERENCE / "decisions" / f"{name}.json").read_text())
    reference = MANIFEST["case_arrays"][name]
    base = REFERENCE / "products" if replay is None else replay
    compared = set()

    def compare(key, value):
        value = np.asarray(value)
        meta = reference[key]
        assert list(value.shape) == meta["shape"], (name, key, "shape")
        assert value.dtype.str == meta["dtype"], (name, key, "dtype")
        if same_environment_only:
            expected = arrays[key]
            assert value.dtype == expected.dtype and value.tobytes() == expected.tobytes(), (name, key, "values")
        else:
            assert sha256(value.tobytes()).hexdigest() == meta["sha256"], (name, key, "values")
        compared.add(key)

    def verify_fit(prefix, axis, spectrum, fit):
        for attr, key in (("coefficients", "coefficients"), ("baseline", "baseline"), ("mask", "fit_mask"),
                          ("least_squares_residuals", "lstsq_residuals"), ("rank", "rank"),
                          ("singular_values", "singular_values"), ("rcond", "rcond")):
            compare(f"{prefix}.{key}", getattr(fit, attr))
        compare(f"{prefix}.fit_x", axis[fit.mask])
        compare(f"{prefix}.fit_y", spectrum[fit.mask])

    with np.load(base / f"{name}.npz", allow_pickle=False) as arrays:
        pairs = arrays["input.pairs"] if "input.pairs" in arrays else arrays["input.example_pairs"]
        indices = range(len(pairs)) if "input.pairs" in arrays else arrays["input.example_pairs_indices"]
        by_index = dict(zip(indices, pairs, strict=True))
        divisor = 1 if spec["on_off"] else 2
        grids = [
            kernels.baseline_grid(rest, bandwidth / divisor, velocity, pairs.shape[-1] // divisor)
            for rest, bandwidth, velocity in zip(arrays["input.raw_rest_mhz"][0],
                                                 arrays["input.raw_bandwidth_mhz"][0],
                                                 arrays["input.raw_systemic_kms"][0], strict=True)
        ]
        compare("observation.freqTab", np.stack([grid.frequency_mhz for grid in grids]))
        compare("observation.velTab", np.stack([grid.velocity_kms for grid in grids]))
        lhc_grid, rhc_grid = (grids[bbc - 1] for bbc in spec["bbcs"])
        differences = kernels.grid_differences(lhc_grid, rhc_grid)
        assert (list(differences) if differences else None) == recorded["grid_differences"]

        for pol in POLS:
            plan = recorded["effective"][pol]
            bbc = plan["bbc"] - 1
            grid = grids[bbc].velocity_kms
            selected = []
            for i, decision in enumerate(plan["scans"]):
                prefix = f"{pol}.scan.{i}"
                removal = kernels.channel_mask(pairs.shape[-1], decision["rfi"], offset=1)
                compare(f"{prefix}.edit_mask", removal)
                if i not in by_index:
                    continue
                edited = kernels.interpolate_channels(by_index[i][bbc], removal)
                if removal.any():
                    compare(f"{prefix}.after_interpolation", edited)
                if not decision["accepted"]:
                    continue
                baseline = decision["baseline"]
                result = kernels.fit_scan_residual(edited, baseline["bounds"], baseline["order"],
                                                   on_off=spec["on_off"], edge_fraction=baseline["edge_fraction"])
                verify_fit(prefix, result.channels, edited, result.fit)
                if f"{prefix}.diagnostic_axis" in reference:
                    compare(f"{prefix}.diagnostic_axis", result.channels)
                if not spec["on_off"]:
                    compare(f"{prefix}.unfolded_residual", result.fit.residual)
                compare(f"{prefix}.preview_fit_rms", kernels.fit_rms(result.fit.residual))
                compare(f"{prefix}.residual_rms", kernels.fit_rms(result.contribution))
                selected.append((i, result.contribution))

            # On the compact fixtures, supply frozen contributions for rows
            # whose input pair is omitted. Full replay recomputes every row.
            recomputed = dict(selected)
            order = plan["acceptance_order_zero_based"]
            rows = [
                recomputed.get(i, frozen) for i, frozen in zip(order, arrays[f"{pol}.stack.residuals"], strict=True)
            ]
            if len(recomputed) == len(order):
                compare(f"{pol}.stack.residuals", np.stack(rows))
            else:
                for i, actual in selected:
                    expected = arrays[f"{pol}.stack.residuals"][order.index(i)]
                    assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
            mean = kernels.stack_mean(rows, channel_count=grid.size)
            compare(f"{pol}.stack.mean", mean)
            compare(f"{pol}.stack.edge_rms", kernels.edge_rms(mean))
            decision = plan["final"]
            mask = kernels.channel_mask(mean.size, decision["rfi"])
            compare(f"{pol}.final.edit_mask", mask)
            edited = kernels.interpolate_channels(mean, mask)
            compare(f"{pol}.final.after_interpolation", edited)
            config = decision["baseline"]
            baseline = None if config is None else kernels.FinalBaseline(
                config["order"], tuple(map(tuple, config["bounds"])), config["edge_fraction"],
            )
            result = kernels.finalize_spectrum(grid, mean, rfi_ranges=decision["rfi"], baseline=baseline)
            if result.fit is not None:
                verify_fit(f"{pol}.final", grid, edited, result.fit)
            compare(f"{pol}.final.unscaled", result.spectrum)

            # Use frozen calibrated inputs for diagnostics. Calibration itself
            # belongs to S.6C and is deliberately absent from the candidate.
            final = arrays[f"{pol}.final.calibrated_or_original"]
            if decision["coefficient"] is None:
                compare(f"{pol}.final.calibrated_or_original", result.spectrum)
            compare(f"{pol}.final.rms", kernels.edge_rms(final))
            compare(f"{pol}.final.snr", kernels.peak_snr(final))

        left, right = (arrays[f"{pol}.final.calibrated_or_original"] for pol in POLS)
        stokes = kernels.stokes_from_circular(left, right)
        compare("final.stokes_i", stokes.i)
        legacy_v = arrays["final.stokes_v_writer_convention"]
        # Exact independent scaling of the archived subtraction by 2^-1.
        expected = np.ldexp(legacy_v, -1)
        assert stokes.v.dtype == expected.dtype and stokes.v.tobytes() == expected.tobytes()
        return compared, {
            "convention": stokes.convention,
            "changed_samples": int(np.count_nonzero(stokes.v != legacy_v)),
            "channels": stokes.v.size,
            "maximum_absolute_change": float(np.max(np.abs(stokes.v - legacy_v))),
        }


def compare_boundaries():
    expected = MANIFEST["case_arrays"]["boundaries"]
    errors = json.loads((REFERENCE / "decisions" / "boundaries.json").read_text())
    with np.load(REFERENCE / "products" / "boundaries.npz", allow_pickle=False) as data:
        x = data["x"]
        values = data["values"]
        edited_mask = kernels.channel_mask(len(values), ((8, 6), (0, 2), (9, 9)))
        arrays = {
            "edit_mask": edited_mask,
            "edited": kernels.interpolate_channels(values, edited_mask),
            "edge_membership": kernels.effective_fit_mask(np.ones(1000), np.ones(1000, dtype=bool), .029),
            "fit_rms": np.asarray([kernels.fit_rms(values[1:5]), kernels.fit_rms(values[2:6])]),
            "edge_rms": np.asarray([kernels.edge_rms(np.ones(1023)), kernels.edge_rms(np.ones(1024)),
                                    kernels.edge_rms(np.zeros(1024))]),
        }
        failures = {
            "no_anchor": lambda: kernels.interpolate_channels(values, np.ones(len(values), dtype=bool)),
            "edge_only": lambda: kernels.fit_baseline(x, x, kernels.channel_mask(len(x), ((0, 0), (9, 9))), 1),
            "duplicate_fit_support": lambda: kernels.fit_baseline(
                np.ones(20), np.arange(20.), np.ones(20, dtype=bool), 1,
            ),
            "rank_deficient": lambda: kernels.fit_baseline(
                1 + np.arange(20.) * np.finfo(float).eps, np.arange(20.), np.ones(20, dtype=bool), 4,
            ),
            "outside_channel": lambda: kernels.channel_mask(len(x), ((0, 99),)),
            "noninteger_channel": lambda: kernels.channel_mask(len(x), ((0, 2.1),)),
            "invalid_edge_fraction": lambda: kernels.effective_fit_mask(x, np.ones(len(x), dtype=bool), .5),
        }
        for key, actual in arrays.items():
            meta = expected[key]
            assert list(actual.shape) == meta["shape"] and actual.dtype.str == meta["dtype"], key
            assert sha256(actual.tobytes()).hexdigest() == meta["sha256"], key
        for key, operation in failures.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    operation()
                except ValueError as exc:
                    expected_error = errors[key]
                    assert type(exc).__name__ == expected_error["exception"], key
                    assert str(exc) == expected_error["message"], key
                    assert [[w.category.__name__, str(w.message)] for w in caught] == expected_error["warnings"], key
                else:
                    raise AssertionError(f"Expected failure: {key}")
    return set(arrays), set(failures)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--full-replay", type=Path, help="Directory of independently replayed SSDDR captures")
    parser.add_argument("--same-environment-only", action="store_true",
                        help="Use a complete, independent SSDDR replay for a dispatch differential")
    args = parser.parse_args()
    if args.same_environment_only and args.full_replay is None:
        parser.error("--same-environment-only requires --full-replay")
    checks = {}
    for case in CASES:
        compared, v = compare_case(case, args.full_replay, same_environment_only=args.same_environment_only)
        checks[case] = {
            "exact": len(compared), "historical_keys_covered": sorted(compared),
            "other_reference_keys": sorted(MANIFEST["case_arrays"][case].keys() - compared),
            "corrected_polarization": v,
        }
    arrays, errors = compare_boundaries()
    checks["boundaries"] = {
        "exact": len(arrays), "historical_keys_covered": sorted(arrays), "matching_failures": sorted(errors),
        "other_reference_keys": sorted(MANIFEST["case_arrays"]["boundaries"].keys() - arrays),
    }
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
