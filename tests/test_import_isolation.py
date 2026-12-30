"""Fresh-process checks for the package's independent RAW and FITS entry points."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.concurrency_cases import prepared_cache
from .regression.environment import FIXTURES, ROOT


def run_python(source, *arguments, **environment):
    result = subprocess.run(
        [sys.executable, "-c", source, *map(str, arguments)], cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **environment},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_package_import_and_discovery_leave_both_features_unloaded():
    run_python("""
import sys
import ncu_salsa_rt4 as salsa

assert {"ScanSet", "FitsSpectrum", "FitsCube"} <= set(dir(salsa))
assert {name for name in sys.modules if name.startswith("ncu_salsa_rt4")} == {"ncu_salsa_rt4"}
assert not {"numpy", "astropy", "fitsio", "pandas", "mpmath", "barycorrpy"} & sys.modules.keys()
try:
    salsa.not_a_public_symbol
except AttributeError:
    pass
else:
    raise AssertionError("Unexpected package attribute")
""")


@pytest.mark.parametrize("top_level_first", [False, True])
def test_raw_imports_preserve_class_identity_without_loading_fits(top_level_first):
    run_python("""
import pickle
import sys

if sys.argv[1] == "True":
    from ncu_salsa_rt4 import ScanSet, ScanLoadError
    from ncu_salsa_rt4 import ArchiveLimitError, ArchiveLimits
import ncu_salsa_rt4 as salsa
from ncu_salsa_rt4.scan_set import ScanSet
from ncu_salsa_rt4.scan import ScanLoadError
from ncu_salsa_rt4._raw_archive import ArchiveLimitError, ArchiveLimits

for export in (ScanSet, ScanLoadError, ArchiveLimits, ArchiveLimitError):
    assert getattr(salsa, export.__name__) is pickle.loads(pickle.dumps(export)) is export
assert not {
    "ncu_salsa_rt4.fits_spectrum", "ncu_salsa_rt4.fits_cube", "fitsio",
    "pandas", "werkzeug", "barycorrpy",
} & sys.modules.keys()
from ncu_salsa_rt4 import _solar_lsr
assert _solar_lsr._solar_velocity is None
""", top_level_first)


@pytest.mark.parametrize("top_level_first", [False, True])
def test_fits_import_and_read_are_isolated_offline(top_level_first, tmp_path):
    run_python("""
from pathlib import Path
import sys

def network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(f"Unexpected network access {event}")

sys.addaudithook(network)
if sys.argv[1] == "True":
    from ncu_salsa_rt4 import FitsSpectrum, FitsCube
import ncu_salsa_rt4 as salsa
from ncu_salsa_rt4.fits_spectrum import FitsSpectrum, FitsLoadError
from ncu_salsa_rt4.fits_cube import FitsCube, SpectralGridError, SpectralGridWarning

for export in (FitsSpectrum, FitsCube, FitsLoadError, SpectralGridError, SpectralGridWarning):
    assert getattr(salsa, export.__name__) is export
spectrum = FitsSpectrum(sys.argv[2])
cube = FitsCube(sys.argv[3], fits_files=[sys.argv[2]])
assert spectrum.i_tab.size == 2048 and cube.get2_ddata_array().shape == (2048, 1)
assert not {
    "ncu_salsa_rt4.scan", "ncu_salsa_rt4.scan_set", "ncu_salsa_rt4.scan_merged",
    "indexed_bzip2", "ncu_salsa_rt4._raw_decoder", "ncu_salsa_rt4._raw_archive", "ncu_salsa_rt4._solar_lsr", "mpmath", "barycorrpy",
} & sys.modules.keys()
assert not any(item.is_file() for item in Path(sys.argv[3]).rglob("*"))
""", top_level_first, FIXTURES / "fits_files/cepa_58341422_AVR.fits", tmp_path,
        XDG_CACHE_HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "config"))


@pytest.mark.parametrize("first", ["raw", "fits"])
def test_raw_and_fits_can_run_in_either_order(first, tmp_path):
    with prepared_cache(tmp_path / "prepared", ("astronomy",)) as plan:
        root = Path(plan["root"])
        run_python("""
import sys
import warnings

from benchmarks.import_isolation import worker
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)
first, raw, fits, resources = sys.argv[1:]
worker(first, raw if first == "raw" else fits, Path(resources))
if first == "raw":
    assert "barycorrpy" in sys.modules
    assert "ncu_salsa_rt4.fits_spectrum" not in sys.modules
    assert "fitsio" not in sys.modules
    from ncu_salsa_rt4 import FitsSpectrum
    assert FitsSpectrum(fits).i_tab.shape == (2048,)
else:
    assert "barycorrpy" not in sys.modules
    assert "ncu_salsa_rt4.scan" not in sys.modules
    worker("raw", raw, Path(resources))
assert {"ncu_salsa_rt4.scan", "ncu_salsa_rt4.fits_spectrum"} <= sys.modules.keys()
""", first, plan["raw"]["astronomy"][0], next(iter(plan["fits"].values())), root,
            XDG_CACHE_HOME=str(root / "cache"), XDG_CONFIG_HOME=str(root / "config"))
