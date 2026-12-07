"""Public entry points for RAW reduction and reduced FITS observations."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .astronomy import (
        AstronomyDiagnostics as AstronomyDiagnostics,
        AstronomyInitializationError as AstronomyInitializationError,
        initialize_astronomy as initialize_astronomy,
    )
    from ._raw_archive import ArchiveLimitError as ArchiveLimitError, ArchiveLimits as ArchiveLimits
    from .scan import ScanLoadError as ScanLoadError
    from .scan_set import ScanSet as ScanSet
    from .fits_spectrum import FitsLoadError as FitsLoadError, FitsSpectrum as FitsSpectrum
    from .fits_cube import (
        FitsCube as FitsCube,
        SpectralGridError as SpectralGridError,
        SpectralGridWarning as SpectralGridWarning,
    )

_EXPORTS = {
    "AstronomyDiagnostics": "astronomy",
    "AstronomyInitializationError": "astronomy",
    "initialize_astronomy": "astronomy",
    "ArchiveLimitError": "_raw_archive",
    "ArchiveLimits": "_raw_archive",
    "ScanLoadError": "scan",
    "ScanSet": "scan_set",
    "FitsLoadError": "fits_spectrum",
    "FitsSpectrum": "fits_spectrum",
    "FitsCube": "fits_cube",
    "SpectralGridError": "fits_cube",
    "SpectralGridWarning": "fits_cube",
}
_SUBMODULES = ("scan", "scan_set", "scan_merged", "fits_spectrum", "fits_cube")
__all__ = [*_EXPORTS, *_SUBMODULES]


def __getattr__(name):
    if name in _EXPORTS:
        module = _import_module(f".{_EXPORTS[name]}", __name__)
        value = getattr(module, name)
    elif name in _SUBMODULES:
        value = _import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
