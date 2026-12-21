"""Run from outside the checkout with PYTHONPATH set to one revision at a time."""
from argparse import ArgumentParser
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
    options = {} if baseline or mode == "native" else {"rest_policy": "legacy"}
    export = {} if baseline or mode == "native" else {"label_policy": "legacy"}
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
    np.savez(output / "rows.npz", l=p.lhc.spectrum.samples, r=p.rhc.spectrum.samples, v=vel)
    return dict(input=sha256(path), science=digest.hexdigest(), scans=len(raw.scans),
                seconds=elapsed, peak_mib=peak / 2**20, rest=grid.rest_mhz, rotation=scan.fc[2],
                frequency=freq[[0, -1]].tolist(), velocity=vel[[0, -1]].tolist(),
                rms=[p.lhc.rms, p.rhc.rms], label=h["MOLECULE"],
                factors=None if calibrated is None else [
                    hand.spectrum.calibration.factor for hand in (calibrated.lhc, calibrated.rhc)])


def main():
    parser = ArgumentParser()
    parser.add_argument("desktop", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    print(salsa.__file__, flush=True)
    inputs = sorted((FIXTURES / "archives").glob("*.tar.bz2"))
    inputs += sorted((args.desktop / "tests/sample_data_k").glob("*.tar.bz2"))
    assert len({sha256(p) for p in inputs}) == len(inputs) == 18
    bands = parse_calibration_snapshot(supplied_snapshot())
    with reference_astronomy(load_manifest()):
        for path in inputs:
            name = path.name.split(".")[0]
            current = args.destination / name
            results = {}
            for mode in ("legacy", "native"):
                folder = current / mode
                folder.mkdir(parents=True)
                record = capture(path, folder, mode, args.baseline is None, bands)
                (folder / "metrics.json").write_text(json.dumps(record))
                if args.baseline:
                    reference = args.baseline / name / mode
                    prior = json.loads((reference / "metrics.json").read_text())
                    for key in ("input", "science", "factors"):
                        assert prior[key] == record[key], (name, mode, key)
                    for file in folder.glob("*.fits"):
                        old = reference / file.name
                        if mode == "legacy":
                            assert old.read_bytes() == file.read_bytes()
                        else:
                            assert fits.getdata(old).tobytes() == fits.getdata(file).tobytes()
                            header = fits.getheader(file, 1)
                            for key, value in fits.getheader(old, 1).items():
                                if key != "MOLECULE":
                                    assert header[key] == value, (name, key)
                results[mode] = record
            if results["legacy"]["rest"] == results["native"]["rest"]:
                assert results["legacy"]["science"] == results["native"]["science"]
            with np.load(current / "native/rows.npz") as a, np.load(current / "legacy/rows.npz") as b:
                results["max_delta"] = {key: float(np.max(np.abs(a[key]-b[key]))) for key in a}
            (current / "summary.json").write_text(json.dumps(results, indent=2))
            print(name, results["max_delta"], flush=True)


if __name__ == "__main__":
    main()
