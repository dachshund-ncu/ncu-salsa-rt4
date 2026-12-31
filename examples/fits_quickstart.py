"""Run with the public rt4-online/sample_data directory from the RT4-058 S7 audit."""

import argparse
from pathlib import Path

from ncu_salsa_rt4 import FitsLoadError, SpectralDataset

S7 = (
    "cepa_58739554_AVR.fits",
    "cepa_5934189_AVR.fits",
    "cepa_59386675_AVR.fits",
    "cepa_5965361.fits",
    "cepa_59701919.fits",
)


def validate_interval(cube, first, last):
    """Check a closed, one-based interval on every native grid before integration."""
    if not cube.spectra:
        raise ValueError("Integration requires at least one observation")
    if any(isinstance(n, bool) or not isinstance(n, int) for n in (first, last)):
        raise ValueError("Channel numbers must be integers")
    if not 1 <= first <= last:
        raise ValueError("Channels start at 1 and must be in increasing order")
    if any(last > len(s.i_tab) for s in cube.spectra):
        raise ValueError("Interval exceeds the available channels")
    if first == last:
        raise ValueError("One sample has no interval for trapezoidal integration")
    return last - first + 1


def analyze(label, dataset, expected):
    info = dataset.load_diagnostics
    cube = dataset.to_fits_cube(strict=True, writable=False)
    print(label, info)
    print("Selected", [(s.fits_original_fname, float(s.mjd)) for s in cube.spectra])
    if info.loaded_count != expected:
        raise ValueError(f"{label} expected {expected} observations, loaded {info.loaded_count}")
    first, last = 1238, 1253
    print("Channels", first, last, "inclusive, count", validate_interval(cube, first, last))
    print("Velocity in km/s, native amplitude unit", cube.unit_diagnostics.label)
    mean = cube.get_mean_spectrum()
    mean.index = range(1, len(mean) + 1)  # Display the same one-based channel numbers.
    print("Mean spectrum", mean.shape, mean.loc[first:last], sep="\n")
    print("MJD in days, area in native amplitude times km/s")
    print(cube.get_integrated_flux_density(first, last, df=True))


def run(directory):
    if not directory.is_dir():
        raise ValueError(f"Expected a sample_data directory at {directory}")
    files = [directory / name for name in S7]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise ValueError(f"Missing S7 FITS files in {directory} — {', '.join(missing)}")
    if sum(p.name.lower().endswith(".fits") for p in directory.iterdir()) != len(S7):
        raise ValueError("Use the original sample_data directory with exactly five FITS files")

    analyze("Archive", SpectralDataset.from_directory(directory), 5)
    analyze("Explicit list", SpectralDataset.from_fits(files), 5)
    analyze("Explicit exclusion", SpectralDataset.from_fits(files, flagged_names=[S7[0]]), 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        run(parser.parse_args().directory)
    except (ValueError, OSError, FitsLoadError) as error:
        parser.error(str(error))
