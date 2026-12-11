"""Check an independent whole-case SSDDR replay against its frozen fingerprints."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from capture import HERE, read_json


def compare(replay, *, allow_producer_version_difference=False):
    manifest = read_json(HERE / "manifest.json")
    arrays_checked = fits_checked = 0

    def product_metadata(meta):
        if allow_producer_version_difference and "fits_headers" in meta:
            # VERSION reads installed distribution metadata. Every other
            # primary/extension card remains checked, including comments.
            meta["fits_headers"][0] = [row for row in meta["fits_headers"][0] if row[0] != "VERSION"]
        return meta

    for case, expected in manifest["case_arrays"].items():
        with np.load(replay / f"{case}.npz", allow_pickle=False) as captured:
            assert set(captured.files) == expected.keys(), case
            for key, row in expected.items():
                values = captured[key]
                assert list(values.shape) == row["shape"], (case, key, "shape")
                assert values.dtype.str == row["dtype"], (case, key, "dtype")
                assert sha256(values.tobytes()).hexdigest() == row["sha256"], (case, key, "values")
                arrays_checked += 1
        left = product_metadata(read_json(replay / f"{case}.json"))
        right = product_metadata(read_json(HERE / "decisions" / f"{case}.json"))
        assert left == right, (case, "metadata, decisions or warnings")
        if "fits_headers" in left:
            actual = replay / f"{case}.fits"
            expected_path = HERE / "products" / actual.name
            if allow_producer_version_difference:
                from astropy.io import fits

                with fits.open(expected_path, memmap=False) as source, fits.open(actual, memmap=False) as dest:
                    for original, candidate in zip(source, dest, strict=True):
                        assert (original.data is None) is (candidate.data is None)
                        if original.data is not None:
                            assert original.data.dtype == candidate.data.dtype
                            assert original.data.tobytes() == candidate.data.tobytes()
            else:
                assert actual.read_bytes() == expected_path.read_bytes(), case
            fits_checked += 1
    return arrays_checked, fits_checked


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--allow-producer-version-difference", action="store_true")
    args = parser.parse_args()
    arrays, products = compare(args.replay, allow_producer_version_difference=args.allow_producer_version_difference)
    print(f"{arrays} exact array fingerprints, six metadata records and {products} matching FITS products")


if __name__ == "__main__":
    main()
