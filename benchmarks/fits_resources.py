"""Measure live FITS cube resources with the repeated Cep A benchmark inputs."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from werkzeug.datastructures import FileStorage

from benchmarks.metrics import process_metrics, reset_peak
from tests.regression.environment import input_path, load_manifest, verify_file


def measure(kind, count):
    from ncu_salsa_rt4 import FitsCube, FitsSpectrum

    manifest = load_manifest()
    paths = [verify_file(input_path(name), manifest["input_sha256"][name])
             for name in manifest["fits"]["paths"] if name.endswith("_AVR.fits")]
    selected = [paths[i % len(paths)] for i in range(count)]
    payloads = {path: path.read_bytes() for path in set(selected)}

    def input_for(path):
        if kind == "path":
            return str(path)
        stream = BytesIO(payloads[path])
        stream.name = path.name
        return FileStorage(stream, filename=path.name) if kind == "file_storage" else stream

    inputs = [input_for(path) for path in selected]
    read = FitsSpectrum.read_data_from_header
    with tempfile.TemporaryDirectory(prefix="salsa-fits-resource-") as directory:
        def snapshot():
            files = [path.stat() for path in Path(directory).rglob("*.fits")]
            return {
                **process_metrics(),
                "temporary_files": len(files),
                "temporary_logical_bytes": sum(info.st_size for info in files),
                "temporary_allocated_bytes": sum(info.st_blocks * 512 for info in files),
            }

        during = {}

        def observe(spectrum, hdu):
            for name, value in snapshot().items():
                during[name] = max(during.get(name, 0), value)
            return read(spectrum, hdu)

        with patch.object(tempfile, "tempdir", directory), patch.object(FitsSpectrum, "read_data_from_header", observe):
            before = snapshot()
            peak_reset = reset_peak()
            cube = FitsCube(cat_with_source=str(paths[0].parent), fits_files=inputs)
            retained = snapshot()
        assert len(cube.spectra) == count
        del cube
        return {"before": before, "during_max": during, "retained": retained,
                "after_discard": snapshot(), "peak_reset": peak_reset}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=130)
    parser.add_argument("--worker", choices=("path", "bytes", "file_storage"))
    args = parser.parse_args()
    if args.worker:
        result = measure(args.worker, args.count)
    else:
        result = {
            kind: json.loads(subprocess.check_output(
                [sys.executable, "-m", "benchmarks.fits_resources", "--count", str(args.count), "--worker", kind],
                text=True,
            ))
            for kind in ("path", "bytes", "file_storage")
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
