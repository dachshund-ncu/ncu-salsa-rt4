"""Versioned descriptions of existing science, not calculation strategies.

Evidence concerns the implementation or provenance, not physical correctness.
Profiles are deliberately not accepted as algorithm-selection arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import TYPE_CHECKING

from .spectral_axis import FULL_BAND, ROW_CENTRES, EXPLICIT
from .transitions import TransitionMatch, TransitionRegistry

if TYPE_CHECKING:
    from .astronomy import AstronomyDiagnostics


class Evidence(StrEnum):
    VERIFIED_IMPLEMENTATION = "verified_implementation"
    HISTORICAL = "historical"
    ASSUMED = "assumed"
    UNKNOWN = "unknown"
    UNVERIFIED = "unverified"
    NOT_APPLICABLE = "not_applicable"


class ProfileId(StrEnum):
    SALSA_RAW = "legacy_salsa_raw_v1"
    SALSA_RAW_NATIVE = "salsa_raw_native_v1"
    SALSA_RAW_BOUNDED = "salsa_raw_legacy_bounded_v1"
    RT4_FULL_BAND = FULL_BAND
    RT4_EXPLICIT = EXPLICIT
    RT4_ROW_CENTRES = ROW_CENTRES
    SALSA_FITS = "legacy_salsa_fits_v1"
    DESKTOP = "rt4svpp_desktop_2.10"
    SSDDR = "ssddr_reduction_export_v1"


class SpacingRule(StrEnum):
    TABULATED = "tabulated"
    NOMINAL_OVER_N = "nominal_bandwidth_over_n"
    DECLARED_RANGE_OVER_N = "declared_range_over_n"
    DECLARED_RANGE_OVER_N_MINUS_ONE = "declared_range_over_n_minus_one"
    REDUCTION_WIDTH_OVER_N_MINUS_ONE = "reduction_width_over_n_minus_one"


class BandwidthMeaning(StrEnum):
    RAW_NOMINAL = "raw_nominal_bandwidth"
    RECONSTRUCTED_CENTER_SPAN = "reader_interprets_as_center_span"
    RECONSTRUCTED_NOMINAL_WIDTH = "reader_interprets_as_nominal_width"
    EXPORTED_CENTER_SPAN = "writer_exports_center_span"


class IntegrationBounds(StrEnum):
    EXCLUSIVE_ONE_BASED = "exclusive_one_based_channels"
    INCLUSIVE_ONE_BASED_AND_NATIVE = "inclusive_one_based_or_native_centers"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class CoordinateConvention:
    reconstruction: str
    spacing: SpacingRule
    bandwidth_meaning: BandwidthMeaning
    bandwidth_interpretation: str
    frequency_frame: str
    frame_evidence: Evidence
    velocity_definition: str
    orientation: str
    reference_channel: str
    reference_evidence: Evidence
    physical_anchor_evidence: Evidence = Evidence.UNVERIFIED


@dataclass(frozen=True, slots=True)
class RmsConvention:
    estimator: str
    windows: tuple[tuple[int, int], ...]
    bounds: str
    denominator: int | None
    details: str


@dataclass(frozen=True, slots=True)
class ScientificProfile:
    id: ProfileId
    source_revision: str
    coordinates: CoordinateConvention
    polarization_i: str | None
    polarization_v: str | None
    edge_zero_channels: int | None
    rms: RmsConvention | None
    precision: str
    integration_bounds: IntegrationBounds
    timestamps: str
    taper: str
    taper_evidence: Evidence
    astronomy: str
    implementation_evidence: Evidence = Evidence.VERIFIED_IMPLEMENTATION
    amplitude_policy: str = "informational_only"
    integration_method: str | None = None
    edge_policy: str = "not_applicable"
    response_provenance: str = "measured spectral response unknown"


SALSA_RAW = ScientificProfile(
    ProfileId.SALSA_RAW, "48821cc2ab1952332dce51253f2effc6df334909",
    CoordinateConvention(
        "radio topocentric tracking; matched rest templates, shared LO[0]-BW[0]/4; "
        "8192-bin FFT, 4096 selected bins per BBC; no authoritative physical axis",
        SpacingRule.NOMINAL_OVER_N, BandwidthMeaning.RAW_NOMINAL, "raw BW is nominal selected-half width; center span differs",
        "topocentric tracking with barycentric and solar LSR terms",
        Evidence.VERIFIED_IMPLEMENTATION, "radio tracking",
        "upper FFT half if fvideo>0, otherwise lower; decreasing RF in conditional interior model",
        "targetChan=1024; fr=-(fc+1)*2*pi/NN; conditional target j=1024 positive, "
        "1023 negative, undefined at zero (zero-based selected index)",
        Evidence.HISTORICAL,
    ),
    None, None, None, None,
    "float64 ACF/calibration/pairs; complex128 FFT input; int64 discrete statistics; "
    "scalar and optimized Van Vleck kept distinct",
    IntegrationBounds.NOT_APPLICABLE,
    "UTC header truncated to integer microseconds; Astropy JD/MJD/decimalyear; "
    "pair second scan MJD; observation mean of raw MJDs",
    "cosine-squared lag-domain Hann before rotation and FFT; no second taper",
    Evidence.VERIFIED_IMPLEMENTATION,
    "barycorrpy DE430, IERS polar motion and UT1, ERFA leaps; FK5 solar LSR projection",
    response_provenance="ideal Hann full periodic FFT convolution (1/4,1/2,1/4) verified in S.0.1; "
    "actual instrument response and post-fold noise covariance unverified",
)

SALSA_FITS = ScientificProfile(
    ProfileId.SALSA_FITS, "48821cc2ab1952332dce51253f2effc6df334909",
    CoordinateConvention(
        "relativistic center from VSYS+DOPP_VTO; FREQ rest Hz; FRQ_RANG MHz; "
        "inclusive linspace; explicit endpoint/reference cards not authoritative",
        SpacingRule.DECLARED_RANGE_OVER_N_MINUS_ONE, BandwidthMeaning.RECONSTRUCTED_CENTER_SPAN,
        "reader treats declared FRQ_RANG as center span; actual historical meaning unknown",
        "LSR interpretation", Evidence.ASSUMED, "radio c*(1-f/rest)",
        "reverse FITS rows; increasing radio velocity",
        "even-length reconstructed center between middle channels; physical reference unknown",
        Evidence.VERIFIED_IMPLEMENTATION,
    ),
    "(LHC+RHC)/2", "(RHC-LHC)/2", 25,
    RmsConvention("sqrt(sum of squares / denominator), about zero",
                  ((25, 300), (-300, -25)), "zero_based_python_slices", 549,
                  "fixed denominator even when short windows overlap; RMS retained on slicing"),
    "decoded native dtype/byte order; native Stokes and RMS intermediate arithmetic; "
    "float64 velocity; retain historical overflow and operation order",
    IntegrationBounds.EXCLUSIVE_ONE_BASED,
    "DATE-OBS UTC via Astropy isot MJD; acquisition/aggregation role unknown; no decimal-year output",
    "upstream taper unknown; decode only reverses and zeros edges", Evidence.UNKNOWN,
    "no new barycentric or LSR calculation; upstream resources unknown",
    integration_method="np.trapezoid on selected native radio velocity centers; no uncertainty output",
    edge_policy="zero decoded circular rows before deriving Stokes",
)

DESKTOP = ScientificProfile(
    ProfileId.DESKTOP, "ef979aec254ad3bb1f7ef3a2a93d9dc50507891f",
    CoordinateConvention(
        "FITS relativistic center from VSYS+DOPP_VTO; start=center-range/2, N steps; "
        "FRQ_BEG/END retained, not used as authority",
        SpacingRule.DECLARED_RANGE_OVER_N, BandwidthMeaning.RECONSTRUCTED_NOMINAL_WIDTH,
        "FRQ_RANG used as nominal width; historical producer meaning unknown",
        "LSR interpretation", Evidence.ASSUMED, "radio c*(1-f/rest)",
        "FITS reverse rows; increasing radio velocity; native analysis supports either ordered direction",
        "even-length reconstructed center at zero-based j=N/2-1; physical reference unknown",
        Evidence.VERIFIED_IMPLEMENTATION,
    ),
    "(LHC+RHC)/2", "(RHC-LHC)/2", 24,
    RmsConvention("about-zero root sum squares", ((100, 400), (1648, 1948)),
                  "one_based_inclusive", 601,
                  "default for shortest width >=1948, otherwise scaled windows; configurable; count-1"),
    "lossless compact float32 circular FITS where possible; double derived/science; AVR independent I/V",
    IntegrationBounds.INCLUSIVE_ONE_BASED_AND_NATIVE,
    "DATE-OBS calendar JD/MJD; decimal year uses fractional day including one-based day "
    "divided by 365.25 or 366.25; stable duplicate MJD",
    "upstream taper unknown; no decode taper", Evidence.UNKNOWN,
    "historical header corrections retained; no new astronomy correction",
    integration_method="sum trapezoids using absolute native velocity differences; independent noise weights",
    edge_policy="zero 24 FITS edge channels; AVR pads 2000 samples to 2048",
)

SSDDR = ScientificProfile(
    ProfileId.SSDDR, "f03d0649b7ab2f425179beec6e2b130ee2a1b05d",
    CoordinateConvention(
        "per-BBC relativistic center from VLSR; inclusive linspace; reverse grid for radio velocity; "
        "frequency switch residual=(first half-second half)/2; on-off full residual",
        SpacingRule.REDUCTION_WIDTH_OVER_N_MINUS_ONE, BandwidthMeaning.EXPORTED_CENTER_SPAN,
        "half raw nominal width for folding, full for on-off; writer FRQ_RANG=end-begin",
        "LSR interpretation", Evidence.ASSUMED, "radio c*(1-f/rest)",
        "working increasing velocity; FITS increasing frequency with reversed Float32 circular rows",
        "geometric center between middle channels on even grids, not actual rotated bin anchor",
        Evidence.VERIFIED_IMPLEMENTATION,
    ),
    "LHC/2+RHC/2", "RHC-LHC", None,
    RmsConvention("about-zero root mean square", ((20, 400), (-400, -20)),
                  "zero_based_python_slices", 760,
                  "edge estimator returns -1 for N<1024; fit RMS uses entire residual / N; "
                  "baseline fit excludes edge fraction"),
    "float64 reduction, scalar Float32 FITS circular columns",
    IntegrationBounds.NOT_APPLICABLE,
    "DATE-OBS first raw scan ISO; filename observation mean MJD; no decimal-year export",
    "inherits SALSA lag taper; no additional taper in fold", Evidence.VERIFIED_IMPLEMENTATION,
    "inherits RAW correction; DOPP_VSU/VOB first scan, DOPP_VTO=0 residual",
    amplitude_policy="existing SSDDR calibration/admission rules; not a SALSA policy",
    edge_policy="baseline exclusion uses edge fraction; export does not apply reader zero mask",
)

SALSA_RAW_NATIVE = replace(
    SALSA_RAW, id=ProfileId.SALSA_RAW_NATIVE, source_revision="0.3.0",
    coordinates=replace(
        SALSA_RAW.coordinates,
        reconstruction="radio topocentric tracking with declared REST, shared LO[0]-BW[0]/4, "
                       "8192-bin FFT, 4096 selected bins per BBC, no authoritative physical axis",
    ),
)
SALSA_RAW_BOUNDED = replace(
    SALSA_RAW_NATIVE, id=ProfileId.SALSA_RAW_BOUNDED,
    coordinates=replace(
        SALSA_RAW_NATIVE.coordinates,
        reconstruction="radio topocentric tracking with interval-authorized REST normalization, "
                       "shared LO[0]-BW[0]/4, 8192-bin FFT, 4096 selected bins per BBC, "
                       "no authoritative physical axis",
    ),
)
# Keep the coordinate identifiers and the historical SALSA_FITS contract.
# The estimator is per record, including explicitly selected historical RMS.
_REDUCED_READER = replace(
    SALSA_FITS, source_revision="RT4-014/063/064", edge_zero_channels=24,
    rms=RmsConvention("per-record PolarizationRms.estimator", ((25, 300), (-300, -25)),
                      "zero_based_python_slices", None,
                      "default regional MAD clipping and pooled variance on retained samples"),
    precision="native decoded samples and Stokes arithmetic, float64 clipped noise and trapezoids",
    integration_bounds=IntegrationBounds.INCLUSIVE_ONE_BASED_AND_NATIVE,
    integration_method="signed native trapezoids with positive widths, undefined below two centers",
)
RT4_FULL_BAND = replace(
    _REDUCED_READER, id=ProfileId.RT4_FULL_BAND,
    coordinates=CoordinateConvention(
        "relativistic tuning from VSYS+DOPP_VTO", SpacingRule.DECLARED_RANGE_OVER_N,
        BandwidthMeaning.RECONSTRUCTED_NOMINAL_WIDTH, "FRQ_RANG nominal MHz",
        "LSR interpretation", Evidence.ASSUMED, "radio c*(1-f/rest)",
        "reverse FITS rows; increasing radio velocity", "floor(N/2) zero based",
        Evidence.VERIFIED_IMPLEMENTATION,
    ),
)
RT4_ROW_CENTRES = replace(
    _REDUCED_READER, id=ProfileId.RT4_ROW_CENTRES,
    coordinates=CoordinateConvention(
        "validated LHC first and last row centres", SpacingRule.DECLARED_RANGE_OVER_N_MINUS_ONE,
        BandwidthMeaning.EXPORTED_CENTER_SPAN, "FRQ_RANG centre span MHz",
        "LSR interpretation", Evidence.ASSUMED, "radio c*(1-f/rest)",
        "reverse FITS rows; increasing radio velocity", "(N-1)/2 zero based",
        Evidence.VERIFIED_IMPLEMENTATION,
    ),
)
RT4_EXPLICIT = replace(
    RT4_ROW_CENTRES, id=ProfileId.RT4_EXPLICIT,
    coordinates=replace(RT4_ROW_CENTRES.coordinates, reconstruction="RT4VEL1 table [km/s]",
                        spacing=SpacingRule.TABULATED, reference_channel="tabulated per row"),
)
SCIENTIFIC_PROFILES = (
    RT4_FULL_BAND, RT4_ROW_CENTRES, SALSA_RAW, SALSA_FITS, DESKTOP, SSDDR, SALSA_RAW_NATIVE,
    SALSA_RAW_BOUNDED, RT4_EXPLICIT,
)


@dataclass(frozen=True, slots=True)
class NativeGridGeometry:
    """Scalars measured from the actual stored velocity axis, not a new grid.

    Spacing extrema avoid claiming an exactly uniform step; empty/singleton
    axes have no spacing. The nominal frequency bandwidth is not inferred.
    """
    channel_count: int
    first_kms: float | None
    last_kms: float | None
    center_span_kms: float | None
    min_spacing_kms: float | None
    max_spacing_kms: float | None
    nominal_bandwidth_mhz: float | None = None
    nominal_bandwidth_evidence: Evidence = Evidence.UNKNOWN
    orientation: str = "increasing_velocity"


@dataclass(frozen=True, slots=True)
class FitsUpstreamProvenance:
    """No inference of producer, mode, taper or astronomy from legacy cards."""
    producer_evidence: Evidence = Evidence.UNKNOWN
    acquisition_mode_evidence: Evidence = Evidence.UNKNOWN
    taper_evidence: Evidence = Evidence.UNKNOWN
    astronomy_resource_evidence: Evidence = Evidence.UNKNOWN
    nominal_bandwidth_evidence: Evidence = Evidence.UNKNOWN
    timestamp_role_evidence: Evidence = Evidence.UNKNOWN


UNKNOWN_FITS_UPSTREAM = FitsUpstreamProvenance()


class RestFrequencyPolicy(StrEnum):
    """Select the scientific REST input before RAW tuning."""

    LEGACY_BOUNDED = "legacy_bounded"
    NATIVE = "native"
    LEGACY_EXACT = "legacy_exact"
    LEGACY = "legacy"

    @property
    def canonical(self) -> RestFrequencyPolicy:
        """Keep the caller's spelling in provenance, compare aliases by semantics."""
        return self.LEGACY_EXACT if self is self.LEGACY else self


class RestDecision(StrEnum):
    ALREADY_AT_REFERENCE = "already_at_reference"
    NORMALIZED = "normalized"
    OUTSIDE_CORRECTION_RANGE = "outside_correction_range"
    CORRECTION_NOT_CONFIGURED = "correction_not_configured"
    UNIDENTIFIED = "unidentified"
    NATIVE = "native"
    LEGACY_EXACT = "legacy_exact"


def _token_hz(token: str) -> Decimal:
    # Shift the decimal point without binary rounding or dependence on the caller's Decimal precision.
    sign, digits, exponent = Decimal(token).as_tuple()
    return Decimal((sign, digits, exponent + 6))


@dataclass(frozen=True, slots=True)
class RestFrequencyRecord:
    """One zero-based scan occurrence and one-based BBC in file order."""

    scan_index: int
    bbc_slot: int
    token: str
    declared_mhz: float
    effective_mhz: float
    policy: RestFrequencyPolicy
    decision: RestDecision
    identification: TransitionMatch
    registry_version: str
    registry_digest: str
    _effective_match: TransitionMatch = field(repr=False)

    @classmethod
    def _resolve(cls, scan_index: int, bbc_slot: int, token: str, declared_mhz: float,
                 legacy_mhz: float, policy: RestFrequencyPolicy, registry: TransitionRegistry):
        hz = _token_hz(token)
        match = registry.identify(hz)
        line = match.transition
        effective = declared_mhz
        if policy is RestFrequencyPolicy.NATIVE:
            decision = RestDecision.NATIVE
        elif policy.canonical is RestFrequencyPolicy.LEGACY_EXACT:
            decision = RestDecision.LEGACY_EXACT
            effective = legacy_mhz
        elif line is None:
            decision = RestDecision.UNIDENTIFIED
        elif line.correction_range_hz is None:
            decision = RestDecision.CORRECTION_NOT_CONFIGURED
        elif not line.correction_range_hz[0] <= hz <= line.correction_range_hz[1]:
            decision = RestDecision.OUTSIDE_CORRECTION_RANGE
        else:
            effective = line.reduction_frequency_hz / 1_000_000
            decision = (RestDecision.ALREADY_AT_REFERENCE if effective == declared_mhz
                        else RestDecision.NORMALIZED)
        effective_match = registry.identify(_token_hz(str(effective))) if effective != declared_mhz else match
        return cls(scan_index, bbc_slot, token, declared_mhz, effective, policy, decision,
                   match, registry.registry_version, registry.digest, effective_match)

    @property
    def transition_id(self) -> str | None:
        line = self.identification.transition
        return line.id if line else None

    @property
    def reduction_frequency_hz(self) -> int | None:
        line = self.identification.transition
        return line.reduction_frequency_hz if line else None

    @property
    def laboratory_frequency_hz(self) -> int | float | None:
        line = self.identification.transition
        return line.laboratory_frequency_hz if line else None

    @property
    def correction_hz(self) -> float:
        """Signed change in Hz. Preserve sub-Hz differences without MHz cancellation."""
        if not self.replaced:
            return 0.0
        return float(Fraction(_token_hz(str(self.effective_mhz))) - Fraction(_token_hz(self.token)))

    @property
    def replaced(self) -> bool:
        return self.declared_mhz != self.effective_mhz

    def identify(self, registry: TransitionRegistry | None = None) -> TransitionMatch:
        """Return the effective setting's identification under the tuning snapshot."""
        if registry is not None and registry.digest != self.registry_digest:
            raise ValueError("Registry differs from the original tuning snapshot.")
        return self._effective_match


class RawMode(StrEnum):
    FREQUENCY_SWITCH = "frequency_switch"
    ON_OFF = "on_off"


@dataclass(frozen=True, slots=True)
class MixerSetting:
    """One realized scan/slot, before any selection. All frequencies in MHz."""

    hardware_id: int
    lo1_raw: float
    lo1_effective: float
    bbcfr: float
    sky: float
    video: float
    rest: float
    bandwidth: float
    rotation_bins: float

    @property
    def side(self) -> str:
        if self.video == 0:
            return "ZERO"
        return "USB" if self.video > 0 else "LSB"


@dataclass(frozen=True, slots=True)
class RawReductionProvenance:
    """Constructor choices, not proof of physical acquisition phase or mode."""
    requested_mode: RawMode
    optimized_van_vleck: bool
    configured_astronomy: "AstronomyDiagnostics | None"
    acquisition_mode_evidence: Evidence = Evidence.UNVERIFIED
    resource_use_evidence: Evidence = Evidence.UNVERIFIED
    fft_length: int = 8192
    channels_per_bbc: int = 4096
    bbc_count: int = 4
    pairing: str = "adjacent archive members; (first_mK/1000-second_mK/1000)/2"
    folding_applied: bool = False
    rest_policy: RestFrequencyPolicy = RestFrequencyPolicy.LEGACY_BOUNDED
    rest_frequencies: tuple[tuple[RestFrequencyRecord, ...], ...] = ()
    registry: TransitionRegistry | None = field(default=None, repr=False)
    mixer_settings: tuple[tuple[MixerSetting, ...], ...] = field(default=(), repr=False)
    rotation_convention: str | None = None
    single_hanning_full_rate: bool = False
    original_tsys_k: tuple[tuple[float, ...], ...] = field(default=(), repr=False)
    tsys_substituted: tuple[tuple[bool, ...], ...] = field(default=(), repr=False)

    @property
    def registry_digest(self) -> str | None:
        return self.registry.digest if self.registry else None

    @property
    def registry_version(self) -> str | None:
        return self.registry.registry_version if self.registry else None

    @property
    def profile(self) -> ScientificProfile:
        """Historical REST profile. See rotation_convention for the actual ACF modulation."""
        if self.rest_policy is RestFrequencyPolicy.LEGACY_BOUNDED:
            return SALSA_RAW_BOUNDED
        return SALSA_RAW_NATIVE if self.rest_policy is RestFrequencyPolicy.NATIVE else SALSA_RAW
