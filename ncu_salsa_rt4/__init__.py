"""Public entry points for RAW reduction and reduced FITS observations."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .integration_noise import IntegrationModel as IntegrationModel, Taper as Taper
    from .astronomy import (
        AstronomyDiagnostics as AstronomyDiagnostics,
        AstronomyInitializationError as AstronomyInitializationError,
        initialize_astronomy as initialize_astronomy,
    )
    from ._raw_decoder import (
        ArchiveDecoder as ArchiveDecoder, ArchiveDecoderError as ArchiveDecoderError,
        DecoderDiagnostics as DecoderDiagnostics,
    )
    from ._raw_archive import (
        ArchiveLimitError as ArchiveLimitError, ArchiveLimits as ArchiveLimits,
        UnpairedScanWarning as UnpairedScanWarning,
    )
    from .scan import ScanLoadError as ScanLoadError
    from .scan_set import ScanSet as ScanSet
    from .fits_spectrum import FitsLoadError as FitsLoadError, FitsSpectrum as FitsSpectrum
    from .fits_spectrum import FitsSpectrumBatch as FitsSpectrumBatch
    from .fits_cube import (
        FitsCube as FitsCube,
        AmplitudeUnitWarning as AmplitudeUnitWarning,
        SpectralGridError as SpectralGridError,
        SpectralGridWarning as SpectralGridWarning,
    )
    from .observation import (
        ObservationIdentity as ObservationIdentity, ObservationMetadata as ObservationMetadata,
        HeaderCard as HeaderCard, UnitDeclaration as UnitDeclaration,
        AmplitudeUnitDiagnostics as AmplitudeUnitDiagnostics, PolarizationRms as PolarizationRms,
        NativeVelocityAxis as NativeVelocityAxis, NativeSpectrum as NativeSpectrum,
    )
    from ._process_fits import FitsIngestionPool as FitsIngestionPool
    from .dataset import SpectralDataset as SpectralDataset
    from ._fits_selection import (
        ExcludedObservation as ExcludedObservation, FitsLoadDiagnostics as FitsLoadDiagnostics,
    )
    from .transitions import (
        LaboratoryReference as LaboratoryReference,
        MatchKind as MatchKind,
        Transition as Transition,
        TransitionLabelPolicy as TransitionLabelPolicy,
        TransitionMatch as TransitionMatch,
        TransitionRegistry as TransitionRegistry,
        load_transition_registry as load_transition_registry,
    )
    from .spectral_axis import SpectralAxis as SpectralAxis
    from .scientific_contracts import (
        RT4_FULL_BAND as RT4_FULL_BAND, RT4_EXPLICIT as RT4_EXPLICIT, RT4_ROW_CENTRES as RT4_ROW_CENTRES,
        RestDecision as RestDecision,
        SALSA_RAW_BOUNDED as SALSA_RAW_BOUNDED,
        RestFrequencyPolicy as RestFrequencyPolicy,
        RestFrequencyRecord as RestFrequencyRecord,
        SALSA_RAW_NATIVE as SALSA_RAW_NATIVE,
        Evidence as Evidence,
        ProfileId as ProfileId,
        SpacingRule as SpacingRule,
        BandwidthMeaning as BandwidthMeaning,
        IntegrationBounds as IntegrationBounds,
        CoordinateConvention as CoordinateConvention,
        RmsConvention as RmsConvention,
        ScientificProfile as ScientificProfile,
        NativeGridGeometry as NativeGridGeometry,
        FitsUpstreamProvenance as FitsUpstreamProvenance,
        RawMode as RawMode,
        RawReductionProvenance as RawReductionProvenance,
        SCIENTIFIC_PROFILES as SCIENTIFIC_PROFILES,
        SALSA_RAW as SALSA_RAW,
        SALSA_FITS as SALSA_FITS,
        DESKTOP as DESKTOP,
        SSDDR as SSDDR,
    )

_EXPORTS = {
    "LaboratoryReference": "transitions",
    "RestDecision": "scientific_contracts",
    "SALSA_RAW_BOUNDED": "scientific_contracts",
    "RestFrequencyPolicy": "scientific_contracts",
    "RestFrequencyRecord": "scientific_contracts",
    "SALSA_RAW_NATIVE": "scientific_contracts",
    "Transition": "transitions",
    "TransitionRegistry": "transitions",
    "TransitionMatch": "transitions",
    "TransitionLabelPolicy": "transitions",
    "MatchKind": "transitions",
    "load_transition_registry": "transitions",
    "Evidence": "scientific_contracts",
    "ProfileId": "scientific_contracts",
    "SpacingRule": "scientific_contracts",
    "BandwidthMeaning": "scientific_contracts",
    "IntegrationBounds": "scientific_contracts",
    "CoordinateConvention": "scientific_contracts",
    "RmsConvention": "scientific_contracts",
    "ScientificProfile": "scientific_contracts",
    "NativeGridGeometry": "scientific_contracts",
    "FitsUpstreamProvenance": "scientific_contracts",
    "RawMode": "scientific_contracts",
    "IntegrationModel": "integration_noise", "Taper": "integration_noise",
    "RawReductionProvenance": "scientific_contracts",
    "SCIENTIFIC_PROFILES": "scientific_contracts",
    "SALSA_RAW": "scientific_contracts",
    "SpectralAxis": "spectral_axis",
    "RT4_EXPLICIT": "scientific_contracts",
    "RT4_FULL_BAND": "scientific_contracts",
    "RT4_ROW_CENTRES": "scientific_contracts",
    "SALSA_FITS": "scientific_contracts",
    "DESKTOP": "scientific_contracts",
    "SSDDR": "scientific_contracts",

    "AstronomyDiagnostics": "astronomy",
    "AstronomyInitializationError": "astronomy",
    "initialize_astronomy": "astronomy",
    "ArchiveDecoder": "_raw_decoder",
    "ArchiveDecoderError": "_raw_decoder",
    "DecoderDiagnostics": "_raw_decoder",
    "ArchiveLimitError": "_raw_archive",
    "ArchiveLimits": "_raw_archive",
    "UnpairedScanWarning": "_raw_archive",
    "ScanLoadError": "scan",
    "ScanSet": "scan_set",
    "FitsLoadError": "fits_spectrum",
    "FitsSpectrum": "fits_spectrum",
    "FitsSpectrumBatch": "fits_spectrum",
    "FitsCube": "fits_cube",
    "FitsLoadDiagnostics": "_fits_selection",
    "SpectralGridError": "fits_cube",
    "SpectralGridWarning": "fits_cube",
    "AmplitudeUnitWarning": "fits_cube",
    "ObservationIdentity": "observation",
    "ObservationMetadata": "observation",
    "HeaderCard": "observation",
    "UnitDeclaration": "observation",
    "AmplitudeUnitDiagnostics": "observation",
    "PolarizationRms": "observation",
    "NativeVelocityAxis": "observation",
    "NativeSpectrum": "observation",
    "SpectralDataset": "dataset",
    "FitsIngestionPool": "_process_fits",
    "ExcludedObservation": "_fits_selection",
}
_SUBMODULES = ("scan", "scan_set", "scan_merged", "fits_spectrum", "fits_cube",
               "spectral_analysis", "scientific_exports", "time_series_analysis", "reduction",
               "calibration", "reduced_product", "reduced_fits", "programmatic", "noise", "transitions")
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
