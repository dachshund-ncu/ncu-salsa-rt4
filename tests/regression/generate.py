"""Explicit capture command. Test execution never writes reference outputs."""

import argparse
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .capture import capture_fits, load_raw, ssddr_boundary, van_vleck_edges
from .environment import ROOT, SSDDR, input_path, load_manifest, reference_astronomy, verify_file


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def verify_reference_environment(manifest):
    if git(ROOT, "rev-parse", "HEAD") != manifest["salsa_revision"] or git(
        ROOT, "status", "--porcelain", "--", "ncu_salsa_rt4", "pyproject.toml",
    ):
        raise SystemExit("Capture requires the clean SALSA production files at the recorded reference revision.")
    if git(SSDDR, "rev-parse", "HEAD") != manifest["ssddr_revision"]:
        raise SystemExit("Capture requires the recorded SSDDR revision.")
    if platform.python_version() != manifest["python"] or platform.python_implementation() != manifest[
        "python_implementation"
    ]:
        raise SystemExit(f"Capture requires {manifest['python_implementation']} {manifest['python']}.")
    for package, expected in manifest["dependencies"].items():
        actual = version(package)
        if actual != expected:
            raise SystemExit(f"Capture requires {package}=={expected}. Installed version is {actual}.")
    for relative_path, digest in manifest["input_sha256"].items():
        verify_file(input_path(relative_path), digest)


def generate_references(output, manifest):
    verify_reference_environment(manifest)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Capture requires a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    def save(name, arrays):
        path = output / f"{name}.npz"
        with path.open("xb") as target:
            np.savez_compressed(target, **arrays)
        print(f"{path.name}  {path.stat().st_size:,} bytes", flush=True)

    with reference_astronomy(manifest):
        for case_name, case in manifest["raw_cases"].items():
            for mode in manifest["processing_modes"]:
                observation, arrays = load_raw(manifest, case_name, mode)
                save(f"{case_name}_{mode}", arrays)
                if mode == "optimized" and case["ssddr_reference"]:
                    save(f"{case_name}_ssddr", ssddr_boundary(observation, manifest, case["on_off"]))
        save("fits", capture_fits(manifest, "path"))
        save("van_vleck_edges", van_vleck_edges())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new or empty directory for candidate NPZ files")
    args = parser.parse_args()
    generate_references(args.output, load_manifest())


if __name__ == "__main__":
    main()
