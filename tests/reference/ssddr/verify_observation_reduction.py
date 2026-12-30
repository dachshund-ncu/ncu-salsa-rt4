"""Verify current RAW-to-FITS reduction against a full independent SSDDR replay."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

from astropy.config.paths import set_temp_cache, set_temp_config
from astropy.io import fits
import numpy as np

from ncu_salsa_rt4 import NativeSpectrum, ScanSet, SpectralDataset
from ncu_salsa_rt4.calibration import manual_calibration, no_calibration, parse_calibration_snapshot
from ncu_salsa_rt4.programmatic import (
    FinalDecision, PolarizationPlan, ReductionPlan, ScanBaseline, ScanDecision, TableCalibration,
    observation_diagnostics, prepare_observation, reduce_observation,
)
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
from ncu_salsa_rt4.reduction import FinalBaseline, baseline_grid
from tests.reference.ssddr.capture import HERE, read_json, setup_astronomy, synthetic_observation
from tests.reference.ssddr.test_calibration_products import CASES, POLS, compare_records, exact, supplied_snapshot


def frozen_plan(case, metadata, bands):
    plans = []
    for pol in POLS:
        settings = metadata["effective"][pol]
        scans = []
        for ordinal, scan in enumerate(settings["scans"]):
            baseline = scan["baseline"]
            if baseline is not None:
                baseline = ScanBaseline(baseline["order"], baseline["bounds"], baseline["edge_fraction"])
            scans.append(ScanDecision(ordinal, baseline, scan["rfi"]))
        final = settings["final"]
        baseline = final["baseline"]
        if baseline is not None:
            baseline = FinalBaseline(baseline["order"], baseline["bounds"], baseline["edge_fraction"])
        mode = CASES[case]["calibration"]
        if mode.startswith("table"):
            calibration = TableCalibration(bands, use_nearest=mode == "table_endpoint")
        elif mode == "manual":
            calibration = manual_calibration(final["coefficient"])
        else:
            calibration = no_calibration()
        plans.append(PolarizationPlan(settings["bbc"], tuple(scans), settings["acceptance_order_zero_based"],
                                      FinalDecision(baseline, final["rfi"]), calibration))
    return ReductionPlan(*plans, allow_grid_mismatch=metadata["grid_differences"] is not None)


def compare_fits(actual, expected, raw_lsr, reference_lsr, *, temperatures=None):
    def cards(header):
        return [(card.keyword, type(card.value), card.value, card.comment) for card in header.cards]

    axis_cards = {"RT4AXIS", "RT4REF", "FRQ_BEG", "FRQ_MID", "FRQ_END", "FRQ_RANG",
                  "VEL_BEG", "VEL_END", *(f"{name}{i}" for name in
                  ("FRQ_MIN", "FRQ_MAX", "VEL_MIN", "VEL_MAX") for i in (1, 2))}
    ignored = axis_cards | {"DOPP_VSU"}
    with fits.open(actual) as candidate, fits.open(expected) as legacy:
        candidate.verify("exception")
        assert len(candidate) == len(legacy) == 2
        assert cards(candidate[0].header) == cards(legacy[0].header)
        found, wanted = candidate[1].header, legacy[1].header
        if temperatures is not None:
            for hand, (first, mean) in enumerate(temperatures, 1):
                key = f"TSYS{hand}"
                assert wanted[key] == first
                assert found[key] == mean and "accepted RAW scans" in found.comments[key]
                ignored.add(key)
        assert [c for c in cards(found) if c[0] not in ignored] == [c for c in cards(wanted) if c[0] not in ignored]
        assert found["DOPP_VSU"] == raw_lsr and wanted["DOPP_VSU"] == reference_lsr
        if raw_lsr != reference_lsr:
            np.testing.assert_allclose(raw_lsr, reference_lsr, atol=1e-9, rtol=0)
        n = found["NAXIS2"]
        assert found["RT4AXIS"] == "rt4-full-band-v2" and found["RT4REF"] == n - n // 2
        np.testing.assert_allclose(found["FRQ_RANG"], wanted["FRQ_RANG"], atol=1e-9, rtol=0)
        for start, end in (("FRQ_BEG", "FRQ_END"), ("VEL_END", "VEL_BEG"),
                           ("FRQ_MIN1","FRQ_MAX1"), ("VEL_MIN1","VEL_MAX1"),
                           ("FRQ_MIN2","FRQ_MAX2"), ("VEL_MIN2","VEL_MAX2")):
            np.testing.assert_allclose(found[end] - found[start], (wanted[end]-wanted[start])*(n-1)/n,
                                       rtol=0, atol=1e-9)
        exact(candidate[1].data, legacy[1].data)
    new = SpectralDataset.from_fits([actual])[0]
    old = NativeSpectrum.from_fits(expected)
    def clean(record):
        kept = tuple(card for card in record.metadata.header_cards if card.keyword not in ignored)
        return replace(record, metadata=replace(record.metadata, header_cards=kept))
    if temperatures is not None:
        # Check the two different contracts before comparing all remaining fields.
        for record, (lhc, rhc) in zip((old, new), zip(*temperatures), strict=True):
            assert record.metadata.tsys_lhc_k == lhc and record.metadata.tsys_rhc_k == rhc
            assert record.metadata.system_temperature_k == (lhc + rhc) / 2
        old = replace(old, metadata=replace(old.metadata, tsys_lhc_k=new.metadata.tsys_lhc_k,
                                            tsys_rhc_k=new.metadata.tsys_rhc_k,
                                            system_temperature_k=new.metadata.system_temperature_k))
    compare_records(clean(new), clean(old))
    return dict(byte_identical=actual.read_bytes() == expected.read_bytes(), axis=found["RT4AXIS"],
                lsr_card_current_then_historical_kms=[raw_lsr, reference_lsr])


def verify_case(case, raw, replay, output, bands, warning_events):
    metadata = read_json(replay / f"{case}.json")
    observation = prepare_observation(raw)
    plan = frozen_plan(case, metadata, bands)
    result = reduce_observation(observation, plan, retain_intermediates=True)
    diagnostics = observation_diagnostics(observation)
    assert observation.metadata.first_utc == metadata["raw_first_iso"]
    assert observation.metadata.source == metadata["source"]
    assert observation.metadata.observation_mjd == metadata["observation_mjd"]
    assert len(observation.scans) == metadata["raw_scan_count"]
    assert [scan.filename for scan in observation.scans] == metadata["raw_member_basenames"]
    assert observation.on_off is metadata["on_off"]
    assert result.raw_provenance is observation.raw_provenance
    assert (list(result.product.grid_differences) if result.product.grid_differences is not None else None
            ) == metadata["grid_differences"]
    compared = set()
    deviations = {}
    reference_lsr = None
    with np.load(replay / f"{case}.npz") as arrays:
        def compare(key, value):
            if key not in arrays:
                return
            try:
                exact(value, arrays[key])
            except AssertionError as exc:
                raise AssertionError(f"{case}: {key}") from exc
            compared.add(key)

        def compare_fit(prefix, axis, edited, baseline):
            for name in ("coefficients", "baseline", "rank", "singular_values", "rcond"):
                compare(f"{prefix}.{name}", getattr(baseline, name))
            compare(f"{prefix}.lstsq_residuals", baseline.least_squares_residuals)
            compare(f"{prefix}.fit_mask", baseline.mask)
            compare(f"{prefix}.fit_x", axis[baseline.mask])
            compare(f"{prefix}.fit_y", edited[baseline.mask])

        pairs = np.stack([np.stack([pair.row(i) for i in range(1, 5)]) for pair in observation.pairs])
        compare("input.pairs", pairs)
        # The checked-in subset retains the first few pairs of each RAW case.
        if "input.example_pairs" in arrays:
            count = len(arrays["input.example_pairs"])
            compare("input.example_pairs_indices", np.arange(count))
            compare("input.example_pairs", pairs[:count])
        compare("input.pair_mjd", [pair.mjd for pair in observation.pairs])
        compare("input.pair_members_zero_based", [[scan.index for scan in pair.members] for pair in observation.pairs])
        for attr, key in (
            ("mjd", "scan_mjd"), ("rest_mhz", "raw_rest_mhz"), ("bandwidth_mhz", "raw_bandwidth_mhz"),
            ("systemic_kms", "raw_systemic_kms"), ("hardware_ids", "raw_bbc_ids"),
            ("barycentric_kms", "raw_baryvel_kms"),
        ):
            compare(f"input.{key}", [getattr(scan, attr) for scan in observation.scans])
        key = "input.raw_lsrvel_kms"
        if key in arrays:
            current = np.asarray([scan.lsr_kms for scan in observation.scans])
            reference_lsr = float(arrays[key][0])
            if current.tobytes() == arrays[key].tobytes():
                compare(key, current)
            else:
                np.testing.assert_allclose(current, arrays[key], atol=1e-9, rtol=0)
                deviations[key] = float(np.max(np.abs(current - arrays[key])))
        historical = [baseline_grid(bbc.rest_mhz, bbc.nominal_bandwidth_mhz, bbc.systemic_kms,
                                    bbc.grid.velocity_kms.size) for bbc in observation.bbcs]
        for key, actual in (
            ("zTab", diagnostics.zenith_deg), ("tsysTab", diagnostics.system_temperature_k),
            ("totalFluxTab", diagnostics.total_amplitude), ("timeTab", diagnostics.scan_hours),
            ("mergedTimeTab", diagnostics.pair_hours),
            ("freqTab", np.stack([g.frequency_mhz for g in historical])),
            ("velTab", np.stack([g.velocity_kms for g in historical])),
        ):
            compare(f"observation.{key}", actual)

        for pol, trace, row in zip(POLS, result.traces, (result.product.lhc, result.product.rhc), strict=True):
            contribution_by_index = {}
            for scan in trace.scans:
                prefix = f"{pol}.scan.{scan.pair.index}"
                compare(f"{prefix}.edit_mask", scan.edit_mask)
                compare(f"{prefix}.after_interpolation", scan.interpolated)
                if scan.fit is None:
                    continue
                compare_fit(prefix, scan.fit.channels, scan.interpolated, scan.fit.fit)
                compare(f"{prefix}.diagnostic_axis", scan.fit.channels)
                compare(f"{prefix}.unfolded_residual", scan.fit.fit.residual)
                compare(f"{prefix}.preview_fit_rms", scan.preview_rms)
                compare(f"{prefix}.residual_rms", scan.contribution_rms)
                contribution_by_index[scan.pair.index] = scan.contribution.samples
            stack = trace.stack
            compare(f"{pol}.stack.accepted", stack.accepted)
            compare(f"{pol}.stack.weights", np.full(len(stack.accepted), 1.0 / len(stack.accepted)))
            compare(f"{pol}.stack.residuals", np.stack([contribution_by_index[i] for i in stack.accepted]))
            compare(f"{pol}.stack.mean", stack.mean)
            compare(f"{pol}.stack.edge_rms", stack.rms)
            final = trace.final
            prefix = f"{pol}.final"
            compare(f"{prefix}.edit_mask", final.edit_mask)
            compare(f"{prefix}.after_interpolation", final.interpolated)
            if final.baseline_fit is not None:
                compare_fit(prefix, final.bbc.fit_velocity_kms, final.interpolated, final.baseline_fit)
            compare(f"{prefix}.unscaled", final.unscaled.samples)
            compare(f"{prefix}.calibrated_or_original", row.spectrum.samples)
            compare(f"{prefix}.rms", row.legacy_rms)
            compare(f"{prefix}.snr", row.legacy_snr)
            effective = metadata["effective"][pol]
            calibration = row.spectrum.calibration
            assert calibration.factor == effective["final"]["coefficient"]
            source = calibration.table
            if source is not None:
                assert effective["calibration"] == dict(
                    method=calibration.method, table=source.curve.identity, checksum=source.curve.checksum,
                    generation=source.band.generation, epochs=list(source.epochs),
                    observation_mjd=source.observation_mjd, coverage=list(source.curve.coverage_mjd),
                )
            elif effective["calibration"] is None:
                assert calibration.method == "NONE"
            else:
                assert effective["calibration"]["method"] == calibration.method == "MANUAL"
        compare("final.stokes_i", result.product.stokes.i)
        legacy_v = arrays["final.stokes_v_writer_convention"]
        exact(result.product.stokes.v, np.ldexp(legacy_v, -1))
        remaining = sorted(set(arrays.files) - compared - deviations.keys() - {"final.stokes_v_writer_convention"})

    # The complete verifier intentionally has no inference or generated application trace.
    assert all(key.endswith(".labels") for key in remaining), remaining
    version = next(value for key, value, _ in metadata["fits_headers"][0] if key == "VERSION")
    target = output / f"{case}.fits"
    write_reduced_fits(result.product, target, producer_release=version, label_policy="legacy", historical_layout=True)
    temperatures = None
    if observation.raw_provenance is not None:
        temperatures = []
        for hand in (plan.lhc, plan.rhc):
            slot = hand.bbc_slot - 1
            readings = [raw.scans[2 * pair + phase].original_tsys_k[slot]
                        for pair in hand.accepted for phase in (0, 1)]
            temperatures.append((raw.scans[0].tsys[slot] / 1000, np.mean(readings, dtype=np.float64)))
    return {
        "exact_array_count": len(compared), "historical_keys_covered": sorted(compared),
        "raw_lsr_tolerance_max_difference_kms": deviations, "corrected_v_samples": len(legacy_v),
        "application_arrays": remaining,
        "fits": compare_fits(target, replay / target.name, observation.metadata.lsr_kms, reference_lsr,
                             temperatures=temperatures),
        "current_raw_warnings": warning_events, "historical_raw_warnings": metadata["warning_events"],
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--raw-only", action="store_true", help="Verify only the four RAW-backed products")
    parser.add_argument("--ssddr-archives", type=Path, required=True, help="Local archive inputs from the SSDDR pin")
    parser.add_argument("--de430", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True, help="Independent complete SSDDR replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    bands = parse_calibration_snapshot(supplied_snapshot())
    manifest = read_json(HERE / "manifest.json")
    reports = {}
    raw_cache = {}
    with TemporaryDirectory(dir=args.output) as directory, set_temp_cache(directory), set_temp_config(directory):
        setup_astronomy(Path(directory), args.de430, manifest)
        for case, spec in CASES.items():
            location = spec.get("archive")
            if location is None:
                if args.raw_only:
                    continue
                raw = synthetic_observation()
                raw.isOnOff = spec["on_off"]
                events = []
            else:
                if location not in raw_cache:
                    path = args.ssddr_archives / location
                    with path.open("rb") as source:
                        assert file_digest(source, "sha256").hexdigest() == spec["sha256"]
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        raw = ScanSet(path, spec["on_off"], compact_memory=True, rest_policy="legacy")
                    raw_cache[location] = raw, [[w.category.__name__, str(w.message)] for w in caught]
                raw, events = raw_cache[location]
            reports[case] = verify_case(case, raw, args.replay, args.output, bands, events)
    assert not any(name.partition(".")[0] in ("simpleSingleDishDataReductor", "PyQt6", "onnxruntime")
                   for name in sys.modules)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
