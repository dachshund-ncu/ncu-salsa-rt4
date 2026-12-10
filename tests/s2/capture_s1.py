"""Compare numerical fingerprints against an independently imported S.1 tree.

Run with PYTHONPATH pointing first to the desired source tree, then to SALSA
(for the common tests and fixtures). Write only to a new output path.
"""
import hashlib
import json
import sys

import numpy as np

from ncu_salsa_rt4 import SpectralDataset
from tests.regression.capture import capture_fits, load_raw, ssddr_boundary, van_vleck_edges
from tests.regression.environment import input_path, load_manifest, reference_astronomy


def fingerprint(values):
    a = np.asarray(values)
    return {"shape": list(a.shape), "dtype": a.dtype.str,
            "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def capture():
    m = load_manifest()
    result = {}
    with reference_astronomy(m):
        for case, definition in m["raw_cases"].items():
            for mode in ("scalar", "optimized"):
                observation, arrays = load_raw(m, case, mode)
                result[case + "_" + mode] = {k: fingerprint(v) for k, v in arrays.items()}
                if mode == "optimized" and definition["ssddr_reference"]:
                    boundary = ssddr_boundary(observation, m, definition["on_off"])
                    result[case + "_ssddr"] = {k: fingerprint(v) for k, v in boundary.items()}
        result["van_vleck_edges"] = {k: fingerprint(v) for k, v in van_vleck_edges().items()}
    for kind in ("path", "bytesio", "file_storage"):
        result["fits_" + kind] = {k: fingerprint(v) for k, v in capture_fits(m, kind).items()}
    paths = [input_path(p) for p in m["fits"]["paths"]]
    # Duplicate path, native heterogeneous axes. Identity UUIDs deliberately
    # differ by load; compare stable ordinal, MJD, sample bytes and aggregates.
    d = SpectralDataset.from_fits([*paths, paths[0]])
    native = []
    for record in d:
        adapter = record.to_fits_spectrum(writable=False)
        native.append({
            "input_index": record.identity.input_index,
            "name": record.identity.filename,
            "mjd": fingerprint(record.metadata.mjd),
            "axis": fingerprint(record.velocity),
            "samples": {pol: fingerprint(record.samples(pol)) for pol in ("I", "V", "LHC", "RHC")},
            "rms": fingerprint([record.rms.i, record.rms.v, record.rms.lhc, record.rms.rhc]),
            "integrated": fingerprint(adapter.get_integrated_flux_density(*m["fits"]["channel_bounds_exclusive"])),
        })
    result["native"] = {"records": native, "array_nbytes": d.array_nbytes,
                        "unique_axes": d.unique_axis_count}
    return result


if __name__ == "__main__":
    with open(sys.argv[1], "x") as destination:
        json.dump(capture(), destination, indent=2, sort_keys=True)
        destination.write("\n")
