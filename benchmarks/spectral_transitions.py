"""Run from outside the checkout with PYTHONPATH set to one revision at a time."""
from argparse import ArgumentParser
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time
import tracemalloc

import numpy as np
from astropy.io import fits

import ncu_salsa_rt4 as salsa
from ncu_salsa_rt4.calibration import no_calibration, parse_calibration_snapshot
from ncu_salsa_rt4.programmatic import (
    FinalDecision, PolarizationPlan, ReductionPlan, ScanBaseline, ScanDecision, TableCalibration,
    reduce_observation,
)
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
from ncu_salsa_rt4.reduction import final_spectrum_noise
from tests.reference.ssddr.test_calibration_products import supplied_snapshot
from tests.regression.environment import FIXTURES, load_manifest, reference_astronomy, sha256


class NoReplacement(salsa.ScanSet):
    """Audited implementation with only historical template substitution disabled."""

    def read_scans_from_filenames(self, paths):
        scans = super().read_scans_from_filenames(paths)
        for scan in scans:
            scan.template_restfreqs = []
        return scans


def capture(path, output, mode, baseline, bands):
    k_band = path.parent.name == "sample_data_k"
    loader = NoReplacement if baseline and mode == "native" else salsa.ScanSet
    options = {} if baseline or mode == "legacy_bounded" else {"rest_policy": mode}
    export = {"label_policy": "legacy"} if mode == "legacy_exact" else {}
    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    raw = loader(str(path), on_off=k_band, **options)
    ids = tuple(range(len(raw.mergedScans)))
    decisions = tuple(ScanDecision(i, ScanBaseline(1, ((1, 4096),), .01)) for i in ids)

    def plan(slot, calibration):
        return PolarizationPlan(slot, decisions, ids, FinalDecision(None), calibration)

    def product(calibration, name):
        settings = ReductionPlan(plan(3, calibration), plan(2, calibration))
        result = reduce_observation(raw, settings).product
        write_reduced_fits(result, output / f"{name}.fits", producer_release="audit", **export)
        return result

    p = product(no_calibration(), "unscaled")
    calibrated = None if k_band else product(TableCalibration(bands, True), "calibrated")
    elapsed = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    digest = hashlib.sha256()

    def update(values):
        array = np.asarray(values)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())

    for scan in raw.scans:
        for field in ("rest", "Vdop", "lsrvel", "baryvel", "fsky", "fvideo", "fc", "fr",
                      "kanalf", "kanalv", "v1024f", "v1024v", "spectr_bbc_final"):
            update(getattr(scan, field))
    for pair in raw.mergedScans:
        update(pair.pols)
    for result in (p, calibrated):
        if result is not None:
            for hand in (result.lhc, result.rhc):
                for values in (hand.grid.frequency_mhz, hand.grid.velocity_kms,
                               hand.spectrum.samples, hand.rms, hand.snr):
                    update(values)
    grid = p.lhc.grid
    scan = raw.scans[0]
    beta = scan.vlsr[2] / 299792.458
    center = grid.rest_mhz * np.sqrt((1 - beta) / (1 + beta))
    half = scan.bw[2] / (2 if k_band else 4)
    freq = grid.frequency_mhz
    vel = grid.velocity_kms
    np.testing.assert_allclose(freq[[0, -1]], [center-half, center+half], atol=1e-10, rtol=0)
    np.testing.assert_allclose(vel, 299792.458 * (1 - freq[::-1] / grid.rest_mhz), atol=1e-9, rtol=0)
    h = fits.getheader(output / "unscaled.fits", 1)
    assert h["FREQ"] == h["RESTFRQ"] == h["FREQ1"] == h["FREQ2"] == grid.rest_mhz * 1e6
    # Keep the original S.T1 timing, memory and digest comparable. Capture additional
    # traces outside that timed interval and compare their exact bytes separately.
    science = digest.hexdigest()
    digest = hashlib.sha256()
    for member in raw.scans:
        for field in ("auto", "auto_prepared_to_fft", "spectr_bbc", "f_IF", "q", "tsys",
                      "auto0tab", "average", "multiple", "Nmax", "bias0", "r0", "V_sigma"):
            update(getattr(member, field))
    data = {field: np.array([getattr(s, field) for s in raw.scans])
            for field in ("kanalf", "kanalv", "fc", "fr", "rest", "fsky", "fvideo")}
    data["rotation_fraction"], data["rotation_integer"] = np.modf(data["fc"])
    data["rotation_integer"] = data["rotation_integer"].astype("int64")
    settings = ReductionPlan(plan(3, no_calibration()), plan(2, no_calibration()))
    replay = reduce_observation(raw, settings, retain_intermediates=True)
    for key, trace in zip(("LHC", "RHC"), replay.traces, strict=True):
        data[f"{key}_stack"] = trace.stack.mean
        data[f"{key}_edit_mask"] = np.stack([r.edit_mask for r in trace.scans])
        data[f"{key}_fit_mask"] = np.stack([r.fit.fit.mask for r in trace.scans])
        for r in trace.scans:
            update(r.fit.fit.residual)
            update(r.contribution.samples)
    metrics = {}
    for variant, result in (("unscaled", p), ("calibrated", calibrated)):
        if result is None:
            continue
        spectra = {"LHC": result.lhc.spectrum.samples, "RHC": result.rhc.spectrum.samples,
                   "I": result.stokes.i, "V": result.stokes.v}
        metrics[variant] = {}
        for key, samples in spectra.items():
            pos = int(np.argmax(samples))
            data[f"{variant}_{key}"] = samples
            data[f"{variant}_{key}_finite"] = np.isfinite(samples)
            metrics[variant][key] = dict(channel=pos+1, peak=samples[pos], velocity_kms=vel[pos],
                                         integral=np.trapezoid(samples, vel), noise=final_spectrum_noise(samples))
    for key, hand in (("LHC", p.lhc), ("RHC", p.rhc)):
        data[f"{key}_velocity"] = hand.grid.velocity_kms
        data[f"{key}_frequency"] = hand.grid.frequency_mhz
        assert data[f"{key}_stack"].tobytes() == hand.spectrum.samples.tobytes()
    for values in data.values():
        update(values)
    np.savez_compressed(output / "diagnostics.npz", **data)
    np.savez(output / "rows.npz", l=p.lhc.spectrum.samples, r=p.rhc.spectrum.samples, v=vel)
    decisions = Counter()
    if not baseline:
        assert raw.rest_policy.value == mode
        for member in raw.scans:
            decisions.update(record.decision.value for record in member.rest_frequencies)
        (output / "declarations.json").write_text(json.dumps([
            [dict(scan=r.scan_index, slot=r.bbc_slot, token=r.token, declared=r.declared_mhz,
                  effective=r.effective_mhz, decision=r.decision, correction_hz=r.correction_hz,
                  transition=r.transition_id, match=r.identification.kind)
             for r in member.rest_frequencies] for member in raw.scans], indent=1))
    return dict(input=sha256(path), science=science, stages=digest.hexdigest(), scans=len(raw.scans),
                decisions=decisions, metrics=metrics, pairs=len(ids), policy=mode,
                seconds=elapsed, peak_mib=peak / 2**20, rest=grid.rest_mhz, rotation=scan.fc[2],
                frequency=freq[[0, -1]].tolist(), velocity=vel[[0, -1]].tolist(),
                rms=[p.lhc.rms, p.rhc.rms], label=h["MOLECULE"],
                factors=None if calibrated is None else [
                    hand.spectrum.calibration.factor for hand in (calibrated.lhc, calibrated.rhc)])


def compare_files(folder, reference, *, exact=False, ignore=()):
    for file in folder.glob("*.fits"):
        old = reference / file.name
        if exact:
            assert old.read_bytes() == file.read_bytes(), file
        assert fits.getdata(old).tobytes() == fits.getdata(file).tobytes(), file
        header = fits.getheader(file, 1)
        for key, value in fits.getheader(old, 1).items():
            if key not in ignore:
                assert header[key] == value, (file, key)


def main():
    parser = ArgumentParser()
    parser.add_argument("desktop", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--baseline", type=Path, help="f4bac30 control output")
    parser.add_argument("--native-baseline", type=Path, help="S.T1/S.T2 benchmark output")
    args = parser.parse_args()
    print(salsa.__file__, flush=True)
    inputs = sorted((FIXTURES / "archives").glob("*.tar.bz2"))
    inputs += sorted((args.desktop / "tests/sample_data_k").glob("*.tar.bz2"))
    assert len({sha256(p) for p in inputs}) == len(inputs) == 18
    bands = parse_calibration_snapshot(supplied_snapshot())
    modes = ("legacy_exact", "native", "legacy_bounded") if args.baseline else ("legacy", "native")
    observations = []
    with reference_astronomy(load_manifest()):
        for path in inputs:
            name = path.name.split(".")[0]
            current = args.destination / name
            results = {}
            for mode in modes:
                folder = current / mode
                folder.mkdir(parents=True)
                record = capture(path, folder, mode, args.baseline is None, bands)
                (folder / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
                results[mode] = record
                if args.baseline:
                    control = "native" if mode == "native" else "legacy"
                    reference = args.baseline / name / control
                    prior = json.loads((reference / "metrics.json").read_text())
                    for key in ("input", "science", "factors", "stages", "metrics"):
                        assert prior[key] == record[key], (name, mode, key)
                    compare_files(folder, reference, exact=mode == "legacy_exact",
                                  ignore=("MOLECULE",) if mode == "native" else ())
                    if args.native_baseline and mode == "native":
                        original = args.native_baseline / name / mode
                        old = json.loads((original / "metrics.json").read_text())
                        for key in ("input", "science", "factors"):
                            assert old[key] == record[key], (name, key)
                        compare_files(folder, original, ignore=("TRNSHA", "TRNVER"))
            historical = modes[0]
            for mode in modes[1:]:
                with np.load(current / mode / "diagnostics.npz") as a, np.load(
                        current / historical / "diagnostics.npz") as b:
                    same = np.array_equal(a["rest"], b["rest"])
                    if same:
                        for key in ("science", "stages", "metrics", "factors"):
                            assert results[mode][key] == results[historical][key], (name, mode, key)
                        compare_files(current / mode, current / historical)
                    for key in a:
                        if key.endswith(("_mask", "_finite")):
                            assert np.array_equal(a[key], b[key]), (name, mode, key)
                    results[mode]["max_delta_from_historical"] = {
                        key: float(np.max(np.abs(a[key] - b[key]))) for key in a
                        if a[key].dtype.kind == "f"}
            observations.append(dict(name=name, **results))
            (current / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
            print(name, results["native"]["max_delta_from_historical"]["unscaled_LHC"], flush=True)
    assert sum(o["native"]["scans"] for o in observations) == 560
    assert sum(o["native"]["pairs"] for o in observations) == 280
    (args.destination / "comparison.json").write_text(json.dumps(observations, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
