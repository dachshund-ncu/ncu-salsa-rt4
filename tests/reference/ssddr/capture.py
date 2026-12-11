"""Replay the frozen SSDDR source into a new directory. No SALSA migration code is imported."""
import argparse
from dataclasses import asdict, fields
import gzip
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
POLS = ("LHC", "RHC")
SSDDR = "421f70b80b619b5427fa7eeb2994cce332c99934"
RAW = "9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_scalar) + "\n", encoding="utf-8")


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def verify_sources(manifest, ssddr, raw):
    for group, directory, revision in (("ssddr", ssddr, SSDDR), ("raw_reader", raw, RAW)):
        entry = manifest[group]
        if entry["commit"] != revision:
            raise ValueError(f"Unexpected {group} revision")
        for name, signature in entry["source_sha256"].items():
            if digest(directory / name) != signature:
                raise ValueError(f"Unexpected source bytes: {group}/{name}")


def setup_astronomy(directory, kernel, manifest):
    from ncu_salsa_rt4 import initialize_astronomy

    resources = manifest["astronomy"]
    arguments = {"de430": kernel}
    with kernel.open("rb") as stream:
        from hashlib import file_digest
        if file_digest(stream, "sha256").hexdigest() != resources["DE430"]["sha256"]:
            raise ValueError("DE430 checksum mismatch")
    for key, option in (("IERS_A", "iers_a"), ("IERS_B", "iers_b"), ("leap_seconds", "leap_seconds"),
                        ("IERS_B_bundled", "ut1_iers_b")):
        row = resources[key]
        source = ROOT / "tests/data/regression/astronomy" / row["snapshot"]
        payload = gzip.decompress(source.read_bytes())
        if sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Astronomy checksum mismatch: {key}")
        target = directory / source.stem
        target.write_bytes(payload)
        arguments[option] = target
    return initialize_astronomy(**arguments)


def load_tables():
    from simpleSingleDishDataReductor.data.calibration_cache import _parse_dataset

    root = HERE / "calibration"
    fixture = read_json(root / "manifest.json")
    for band in fixture["bands"]:
        for table in band["tables"]:
            table["text"] = gzip.decompress((root / table["snapshot"]).read_bytes()).decode("utf-8")
    return _parse_dataset(fixture)


def synthetic_observation():
    """Deterministic small observation adapter input with two emission components."""
    x = np.arange(128, dtype=np.float64)
    first = SimpleNamespace(
        sourcename="S6A_SYNTHETIC", isotime="2023-02-25T00:00:00", mjd=60000.,
        NNch=len(x), rest=np.array([6668.518, 6668.518, 6668.518, 6668.518]),
        bw=np.array([4., 8., 4., 4.]), vlsr=np.array([2., 2.7, 2., 2.]),
        bbcnr=np.array([71, 23, 42, 84]), tsys=np.array([23500., np.nan, 23000., 24000.]),
        AZ=1.125, EL=63.25, rah=1, ram=2, ras=3, decd="-0", decm=5, decs=6,
    )
    pairs = []
    scans = []
    for i in range(5):
        rows = np.stack([
            3. + .005 * x + (2.3 + i / 4) * np.exp(-((x - 26) / 2.5) ** 2)
            + (.15 + bbc / 12) * np.exp(-((x - 42) / 3.) ** 2) + .01 * np.cos(x + i + bbc)
            for bbc in range(4)
        ])
        rows[:, 13] = -11.0
        pairs.append(SimpleNamespace(pols=rows, backupPols=rows.copy(), mjd=60000. + (2*i+1)/86400))
        scans.extend([SimpleNamespace(**(vars(first) | {"mjd": 60000. + (2*i+j)/86400})) for j in (0, 1)])
    return SimpleNamespace(scans=scans, mergedScans=pairs, mjd=float(np.mean([s.mjd for s in scans])))


def baseline_data(value):
    return None if value is None else asdict(value)


def describe_provenance(value):
    if value is None:
        return None
    return {f.name: getattr(value, f.name) for f in fields(value) if f.name != "table_samples"}


def describe_plan(item):
    return {
        "baseline": baseline_data(item.baseline), "rfi": item.rfi,
        "reason": item.reason, "model": None if item.model is None else asdict(item.model),
        "has_labels": item.labels is not None,
        **({"accepted": item.accepted} if hasattr(item, "accepted") else
           {"coefficient": item.coefficient, "calibration": describe_provenance(item.calibration)}),
    }


def restore_plans(decisions, arrays):
    from simpleSingleDishDataReductor.data.caltabClass import CalibrationProvenance
    from simpleSingleDishDataReductor.data.programmatic import PolarizationPlan
    from simpleSingleDishDataReductor.data.review import BaselineSettings, FinalProposal, ModelIdentity, ScanProposal

    def options(item, key):
        data = item.copy()
        del data["has_labels"]
        baseline = data["baseline"]
        if baseline is not None:
            data["baseline"] = BaselineSettings(baseline["order"], tuple(map(tuple, baseline["bounds"])),
                                                baseline["edge_fraction"])
        data["rfi"] = tuple(map(tuple, data["rfi"]))
        model = data["model"]
        data["model"] = None if model is None else ModelIdentity(**model)
        data["labels"] = tuple(arrays[key]) if item["has_labels"] else None
        if "calibration" in data and data["calibration"] is not None:
            cal = data["calibration"].copy()
            for field in ("epochs", "coverage"):
                if cal[field] is not None:
                    cal[field] = tuple(cal[field])
            data["calibration"] = CalibrationProvenance(**cal)
        return data

    return tuple(
        PolarizationPlan(
            tuple(ScanProposal(**options(item, f"{pol}.scan.{i}.labels"))
                  for i, item in enumerate(decisions[pol]["scans"])),
            FinalProposal(**options(decisions[pol]["final"], f"{pol}.final.labels")),
        )
        for pol in POLS
    )


def audit_plans(session, case, tables):
    from simpleSingleDishDataReductor.data.programmatic import PolarizationPlan
    from simpleSingleDishDataReductor.data.review import BaselineSettings, FinalProposal, ScanProposal

    session.replace_calibration_tables(tables)
    n = session.obs.scans[0].NNch
    plans = []
    for j, pol in enumerate(POLS):
        rows = []
        for i in range(len(session.obs.mergedScans)):
            accepted = i % (3 + j) != j
            bounds = ((2, n//5), (n//3, n//2), (3*n//4, n-2))
            fit = BaselineSettings(case["scan_order"][j] + int(i == 2), bounds, case["edge_fraction"])
            rfi = ((13, 15), (n//2, n//2)) if i % 4 == 2 else ()
            rows.append(ScanProposal(accepted, fit if accepted else None, rfi,
                                     "" if accepted else "Explicit audit rejection"))
        channels = session.velTab[case["bbcs"][j]-1].size
        final = BaselineSettings(case["final_order"][j], ((2, channels//4), (channels*3//4, channels-2)),
                                 case["edge_fraction"])
        factor = source = None
        mode = case["calibration"]
        if mode.startswith("table"):
            table, factor = session.findCalCoefficients(j == 0, use_nearest=mode == "table_endpoint",
                                                        bbc=case["bbcs"][j])
            source = table.provenance(session.obs.mjd, j == 0)
        elif mode == "manual":
            factor = case["factors"][j]
        plans.append(PolarizationPlan(tuple(rows), FinalProposal(final, ((6, 8),), factor, source)))
    return tuple(plans)


def header_cards(path):
    with fits.open(path, memmap=False) as hdus:
        hdus.verify("exception")
        return [[(card.keyword, None if isinstance(card.value, fits.card.Undefined) else card.value,
                  card.comment) for card in hdu.header.cards] for hdu in hdus]


def capture_case(name, case, ssddr, output, tables, infer=False):
    from simpleSingleDishDataReductor.data import dataClass, numerics
    from simpleSingleDishDataReductor.data.automation import DecisionProvider
    from simpleSingleDishDataReductor.data.programmatic import load_session, prepare_reduction

    archive = ssddr / case["archive"] if "archive" in case else Path("synthetic.tar.bz2")
    if "archive" in case and digest(archive) != case["sha256"]:
        raise ValueError(f"Archive checksum mismatch: {archive}")
    arrays = {}
    context = {"stage": None}
    numpy_fit = np.polyfit
    original_fit = dataClass.fit_scan_residual
    original_final = dataClass.dataContainter.apply_final_proposal
    original_scan = dataClass.dataContainter.apply_scan_proposal
    original_interpolate = dataClass.interpolate_channels

    def observe_coefficients(x, y, *args, **kwargs):
        fit = numpy_fit(x, y, *args, **kwargs)
        key = context["stage"]
        if key is not None:
            assert kwargs["full"]
            coeff, residuals, rank, singular, rcond = fit
            for field, a in (("coefficients", coeff), ("fit_x", x), ("fit_y", y), ("lstsq_residuals", residuals),
                             ("rank", rank), ("singular_values", singular), ("rcond", rcond)):
                arrays[f"{key}.{field}"] = np.asarray(a).copy()
        return fit

    def observe_scan(s, i, proposal):
        context["stage"] = f"{s.selection.polarization}.scan.{i}"
        try:
            return original_scan(s, i, proposal)
        finally:
            context["stage"] = None

    def observe_final(s, proposal):
        context["stage"] = f"{s.selection.polarization}.final"
        try:
            return original_final(s, proposal)
        finally:
            context["stage"] = None

    def observe_interpolation(spectrum, mask):
        edited = original_interpolate(spectrum, mask)
        key = context["stage"]
        if key is not None:
            arrays[f"{key}.edit_mask"] = mask.copy()
            if mask.any() or key.endswith(".final"):
                arrays[f"{key}.after_interpolation"] = edited.copy()
        return edited

    def observe_fit(spectrum, ranges, order, *, on_off, edge_fraction):
        axis, baseline, contribution = original_fit(spectrum, ranges, order, on_off=on_off, edge_fraction=edge_fraction)
        key = context["stage"]
        arrays[f"{key}.fit_mask"] = numerics.effective_fit_mask(
            spectrum, numerics.channel_mask(spectrum.size, ranges, offset=1), edge_fraction)
        arrays[f"{key}.baseline"] = baseline.copy()
        unfolded = spectrum - baseline
        if not on_off:
            arrays[f"{key}.unfolded_residual"] = unfolded
        arrays[f"{key}.preview_fit_rms"] = np.asarray(numerics.fit_rms(unfolded))
        if "synthetic" in name:
            arrays[f"{key}.diagnostic_axis"] = axis.copy()
        arrays[f"{key}.residual_rms"] = np.asarray(numerics.fit_rms(contribution))
        return axis, baseline, contribution

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if "archive" in case:
            session = load_session(archive, case["on_off"], False, tuple(case["bbcs"]))
        else:
            with patch.object(dataClass, "load_observation", return_value=synthetic_observation()):
                session = load_session(archive, case["on_off"], False, tuple(case["bbcs"]))
        obs = session.obs
        arrays["input.pairs"] = np.stack([s.pols for s in obs.mergedScans])
        arrays["input.pair_mjd"] = np.array([s.mjd for s in obs.mergedScans])
        arrays["input.pair_members_zero_based"] = np.arange(len(obs.scans), dtype=np.int64).reshape(-1, 2)
        arrays["input.scan_mjd"] = np.array([s.mjd for s in obs.scans])
        arrays["input.raw_rest_mhz"] = np.asarray([s.rest for s in obs.scans])
        arrays["input.raw_systemic_kms"] = np.asarray([s.vlsr for s in obs.scans])
        arrays["input.raw_bandwidth_mhz"] = np.asarray([s.bw for s in obs.scans])
        arrays["input.raw_bbc_ids"] = np.asarray([s.bbcnr for s in obs.scans])
        for attr in ("baryvel", "lsrvel"):
            if hasattr(obs.scans[0], attr):
                arrays[f"input.raw_{attr}_kms"] = np.asarray([getattr(s, attr) for s in obs.scans])
        for key in ("zTab", "tsysTab", "totalFluxTab", "timeTab", "mergedTimeTab", "freqTab", "velTab"):
            arrays[f"observation.{key}"] = np.asarray(getattr(session, key)).copy()

        with (patch.object(np, "polyfit", observe_coefficients),
              patch.object(dataClass, "fit_scan_residual", observe_fit),
              patch.object(dataClass, "interpolate_channels", observe_interpolation),
              patch.object(dataClass.dataContainter, "apply_scan_proposal", observe_scan),
              patch.object(dataClass.dataContainter, "apply_final_proposal", observe_final)):
            options = {"allow_grid_mismatch": case.get("allow_grid_mismatch", False)}
            if case.get("capture_factory_decisions") and infer:
                options["provider"] = DecisionProvider()
            elif (HERE / "decisions" / f"{name}.json").exists():
                frozen = read_json(HERE / "decisions" / f"{name}.json")
                with np.load(HERE / "products" / f"{name}.npz", allow_pickle=False) as expected:
                    options["plans"] = restore_plans(frozen["effective"], expected)
                mode = case["calibration"]
                if mode.startswith("table"):
                    session.replace_calibration_tables(tables)
                    for j, plan in enumerate(options["plans"]):
                        table, factor = session.findCalCoefficients(j == 0, use_nearest=mode == "table_endpoint",
                                                                    bbc=case["bbcs"][j])
                        assert factor == plan.final.coefficient
                        assert table.provenance(obs.mjd, j == 0) == plan.final.calibration
            else:
                options["plans"] = audit_plans(session, case, tables)
            mismatch = prepare_reduction(session, **options)
        session.clearStack("RHC")
        destination = output / f"{name}.fits"
        session.saveReducedDataToFits(destination=destination, overwrite=False)

    stored = {}
    for pol in POLS:
        review = session.polarization_reviews[pol]
        stored[pol] = {
            "bbc": review.bbc, "acceptance_order_zero_based": review.accepted, "statuses": review.decisions,
            "scans": [describe_plan(review.scan_proposals[i]) for i in range(len(obs.mergedScans))],
            "final": describe_plan(review.final_proposal),
            "calibration": describe_provenance(session.saved_calibration[pol][1]),
        }
        for i, item in review.scan_proposals.items():
            if item.labels is not None:
                arrays[f"{pol}.scan.{i}.labels"] = np.array(item.labels, dtype=np.uint8)
        if review.final_proposal.labels is not None:
            arrays[f"{pol}.final.labels"] = np.array(review.final_proposal.labels, dtype=np.uint8)
        arrays[f"{pol}.stack.accepted"] = np.array(review.accepted, dtype=np.int64)
        arrays[f"{pol}.stack.weights"] = np.full(len(review.accepted), 1.0/len(review.accepted))
        arrays[f"{pol}.stack.residuals"] = np.stack(review.residuals)
        arrays[f"{pol}.stack.mean"] = review.mean
        arrays[f"{pol}.stack.edge_rms"] = np.asarray(numerics.edge_rms(review.mean))
        arrays[f"{pol}.final.unscaled"] = review.final_unscaled
        final = np.asarray(getattr(session, f"final{pol}"))
        arrays[f"{pol}.final.calibrated_or_original"] = final
        arrays[f"{pol}.final.rms"] = np.asarray(numerics.edge_rms(final))
        arrays[f"{pol}.final.snr"] = np.asarray(session.calculateSNR(final))
        if review.final_fit_trace is not None:
            arrays[f"{pol}.final.fit_mask"] = review.final_fit_trace.mask
            arrays[f"{pol}.final.baseline"] = review.final_fit_trace.polynomial
    i, v, _, _ = session.getFinalPols()
    arrays["final.stokes_i"] = i
    arrays["final.stokes_v_writer_convention"] = v
    write_json(output / f"{name}.json", {
        "source": obs.scans[0].sourcename, "observation_mjd": obs.mjd, "raw_first_iso": obs.scans[0].isotime,
        "observation_is_synthetic": "archive" not in case, "on_off": case["on_off"],
        "raw_scan_count": len(obs.scans),
        "raw_member_basenames": [Path(s.fname).name if hasattr(s, "fname") else None for s in obs.scans],
        "channel_count": session.velTab.shape[1], "grid_differences": mismatch,
        "effective": stored, "fits_headers": header_cards(destination),
        "warning_events": [[w.category.__name__, str(w.message)] for w in caught],
    })
    np.savez_compressed(output / f"{name}.npz", **arrays)
    print(f"{name}: {len(obs.scans)} scans, {session.velTab.shape[1]} channels, "
          f"{[len(stored[p]['acceptance_order_zero_based']) for p in POLS]} accepted", flush=True)


def boundaries(output, tables):
    from simpleSingleDishDataReductor.data import numerics as n
    from simpleSingleDishDataReductor.data.caltabClass import caltab
    from simpleSingleDishDataReductor.data.dataClass import dataContainter

    session = dataContainter(None, load_calibration=False)
    session.obs = synthetic_observation()
    session.replace_calibration_tables(tables)
    session.obs.scans[0].rest[0] = 22235.080
    x = np.arange(10, dtype=float)
    values = np.array([np.nan, -0.0, 6., 1., 5., np.inf, -9., 7., 2., 1.])
    mask = n.channel_mask(len(values), ((8, 6), (0, 2), (9, 9)))
    arrays = {"x": x, "values": values, "edit_mask": mask, "edited": n.interpolate_channels(values, mask),
              "edge_membership": n.effective_fit_mask(np.ones(1000), np.ones(1000, dtype=bool), .029),
              "fit_rms": np.asarray([n.fit_rms(values[1:5]), n.fit_rms(values[2:6])]),
              "edge_rms": np.asarray([n.edge_rms(np.ones(1023)), n.edge_rms(np.ones(1024)),
                                      n.edge_rms(np.zeros(1024))])}
    fixture = caltab.from_text("synthetic", (5.9,7), [
        {"text": "102 3\n100 1\n100 2 # last wins\n", "name": "L", "url": None, "sha256": "synthetic-l"},
        {"text": "101 4\n103 8\n", "name": "R", "url": None, "sha256": "synthetic-r"},
    ], "synthetic-test")
    for k, table in enumerate((*tables, fixture)):
        for lhc in (True, False):
            pol = POLS[not lhc]
            a, b = table.samples(lhc)
            arrays[f"{k}.{pol}.mjd"], arrays[f"{k}.{pol}.factors"] = a, b
            dates = [a[0]-1, a[0], (a[0]+a[1])/2, a[-1], a[-1]+1]
            arrays[f"{k}.{pol}.queries"] = np.array(dates)
            arrays[f"{k}.{pol}.evaluated"] = np.array([table.coefficient(t, lhc, use_nearest=True) for t in dates])
    cases = {
        "no_anchor": lambda: n.interpolate_channels(values, np.ones(len(values), dtype=bool)),
        "edge_only": lambda: n.polynomial_baseline(x, x, n.channel_mask(len(x), ((0,0),(9,9))), 1),
        "duplicate_fit_support": lambda: n.polynomial_baseline(np.full(20, 1.), np.arange(20.), np.ones(20, bool), 1),
        "rank_deficient": lambda: n.polynomial_baseline(1+np.arange(20.)*np.finfo(float).eps, np.arange(20.),
                                                         np.ones(20, bool), 4),
        "outside_channel": lambda: n.channel_mask(len(x), ((0,99),)),
        "noninteger_channel": lambda: n.channel_mask(len(x), ((0,2.1),)),
        "invalid_edge_fraction": lambda: n.validate_edge_fraction(.5),
        "missing_epoch": lambda: fixture.coefficient(50100., False),
        "missing_band": lambda: session.findCalCoefficients(bbc=1),
        "strict_epoch_endpoint_disabled": lambda: tables[0].coefficient(57000., True),
        "nonfinite_epoch": lambda: fixture.coefficient(np.nan, True),
        "nonpositive_factor": lambda: caltab._load_polarization("100 0", "synthetic"),
        "nonfinite_factor": lambda: caltab._load_polarization("100 inf", "synthetic"),
        "invalid_epoch_row": lambda: caltab._load_polarization("nan 1", "synthetic"),
        "empty_calibration": lambda: caltab._load_polarization("# no data", "synthetic"),
        "bad_calibration_token": lambda: caltab._load_polarization("100 wrong", "synthetic"),
        "invalid_manual_factor": lambda: dataContainter._validate_calibration_factor(0.),
        "factor_scaling_overflow": lambda: dataContainter._scaled_spectrum(np.array([1e308]), 10.),
    }
    errors = {}
    for name, fn in cases.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fn()
            except ValueError as exc:
                errors[name] = {"exception": type(exc).__name__, "message": str(exc),
                                "warnings": [[w.category.__name__, str(w.message)] for w in caught]}
            else:
                raise AssertionError(f"Expected failure: {name}")
    write_json(output / "boundaries.json", errors)
    np.savez_compressed(output / "boundaries.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--ssddr", type=Path, required=True)
    parser.add_argument("--raw-reader", type=Path, required=True)
    parser.add_argument("--de430", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--infer", action="store_true", help="Repeat the original factory-model decision capture")
    parser.add_argument("--case", action="append", help="Limit the reference replay")
    args = parser.parse_args()
    args.ssddr = args.ssddr.resolve()
    args.raw_reader = args.raw_reader.resolve()
    args.output = args.output.resolve()
    manifest = read_json(HERE / "manifest.json")
    verify_sources(manifest, args.ssddr, args.raw_reader)
    sys.path[0:0] = [str(args.ssddr / "src"), str(args.raw_reader)]
    import barycorrpy
    import ncu_salsa_rt4
    import simpleSingleDishDataReductor as ssddr

    assert Path(ncu_salsa_rt4.__file__).is_relative_to(args.raw_reader)
    assert Path(ssddr.__file__).is_relative_to(args.ssddr)
    assert barycorrpy.__version__ == "0.5.0"
    barycorrpy_root = Path(barycorrpy.__file__).parent
    for name, signature in manifest["barycorrpy_source_files_sha256"].items():
        if digest(barycorrpy_root / name) != signature:
            raise ValueError(f"Unexpected barycorrpy source bytes: {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = read_json(HERE / "cases.json")
    from astropy.config.paths import set_temp_cache, set_temp_config
    with TemporaryDirectory(dir=args.output, prefix="astronomy-") as directory, set_temp_cache(directory), set_temp_config(directory):
        setup_astronomy(Path(directory), args.de430, manifest)
        tables = load_tables()
        for name in args.case or cases:
            capture_case(name, cases[name], args.ssddr, args.output, tables, infer=args.infer)
        boundaries(args.output, tables)
    write_json(args.output / "environment.json", {"python": sys.version, "packages": {
        key: importlib.metadata.version(key) for key in ("numpy", "astropy", "pyerfa", "fitsio", "jplephem",
                                                        "barycorrpy", "onnxruntime", "simpleSingleDishDataReductor")
    }})


if __name__ == "__main__":
    main()
