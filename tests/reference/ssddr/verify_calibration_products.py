"""Generate and validate S.6C FITS against frozen or independently replayed SSDDR products."""

import argparse
from hashlib import sha256
from pathlib import Path

from test_calibration_products import CASES, compare_fits_and_readers, supplied_snapshot
from ncu_salsa_rt4.calibration import parse_calibration_snapshot


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--replay", type=Path, help="Optional same-environment, independent SSDDR replay")
    parser.add_argument("--output", type=Path, required=True, help="New directory for generated FITS files")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    bands = parse_calibration_snapshot(supplied_snapshot())
    for case in CASES:
        compare_fits_and_readers(case, bands, args.output, args.replay)
        path = args.output / f"{case}.fits"
        print(f"{case}: {path.stat().st_size} bytes, SHA-256 {sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
