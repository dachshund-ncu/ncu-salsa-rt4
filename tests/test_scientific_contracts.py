"""S.2 descriptions must not become computational policy or duplicated payloads."""
from dataclasses import FrozenInstanceError, asdict
import json

import numpy as np
import pytest

from ncu_salsa_rt4.noise import LEGACY_SALSA_FITS_RMS
from ncu_salsa_rt4 import (
    DESKTOP, SALSA_FITS, RT4_FULL_BAND, SALSA_RAW, SALSA_RAW_NATIVE, SSDDR, SCIENTIFIC_PROFILES, Evidence, BandwidthMeaning,
    IntegrationBounds, NativeVelocityAxis, RawMode, SpectralDataset,
    SpacingRule, FitsSpectrum,
)
from .test_native_dataset import fixture, assert_legacy_rows
from .regression.capture import load_raw
from .regression.environment import load_manifest, reference_astronomy


def test_profiles_are_versioned_frozen_and_serializable():
    profiles = json.loads(json.dumps([asdict(profile) for profile in SCIENTIFIC_PROFILES]))
    assert len({row["id"] for row in profiles}) == 9
    assert "declared REST" in SALSA_RAW_NATIVE.coordinates.reconstruction
    assert "matched rest templates" in SALSA_RAW.coordinates.reconstruction
    assert SALSA_FITS.coordinates.spacing is SpacingRule.DECLARED_RANGE_OVER_N_MINUS_ONE
    assert DESKTOP.coordinates.spacing is SpacingRule.DECLARED_RANGE_OVER_N
    assert SALSA_RAW.coordinates.spacing is SpacingRule.NOMINAL_OVER_N
    assert SSDDR.coordinates.spacing is SpacingRule.REDUCTION_WIDTH_OVER_N_MINUS_ONE
    assert SALSA_FITS.coordinates.bandwidth_meaning is BandwidthMeaning.RECONSTRUCTED_CENTER_SPAN
    assert DESKTOP.coordinates.bandwidth_meaning is BandwidthMeaning.RECONSTRUCTED_NOMINAL_WIDTH
    assert SALSA_RAW.coordinates.bandwidth_meaning is BandwidthMeaning.RAW_NOMINAL
    assert SSDDR.coordinates.bandwidth_meaning is BandwidthMeaning.EXPORTED_CENTER_SPAN
    assert SALSA_FITS.rms.denominator == 549
    assert DESKTOP.rms.denominator == 601
    assert SSDDR.rms.denominator == 760
    assert SALSA_FITS.edge_zero_channels == 25
    assert DESKTOP.edge_zero_channels == 24
    assert SSDDR.polarization_v == "RHC-LHC"
    assert SALSA_FITS.integration_bounds is IntegrationBounds.EXCLUSIVE_ONE_BASED
    assert DESKTOP.integration_bounds is IntegrationBounds.INCLUSIVE_ONE_BASED_AND_NATIVE
    assert SALSA_RAW.coordinates.reference_evidence is Evidence.HISTORICAL
    assert "fc+1" in SALSA_RAW.coordinates.reference_channel
    assert all(p.coordinates.physical_anchor_evidence is Evidence.UNVERIFIED for p in SCIENTIFIC_PROFILES)
    with pytest.raises(FrozenInstanceError):
        SALSA_FITS.coordinates.reference_channel = "corrected"
    with pytest.raises(FrozenInstanceError):
        DESKTOP.edge_zero_channels = 25


def test_geometry_describes_actual_values_without_assuming_uniformity():
    for values, expected in [
        ([], (0, None, None, None, None, None)),
        ([7], (1, 7., 7., 0., None, None)),
        ([-2, 0, 5], (3, -2., 5., 7., 2., 5.)),
    ]:
        axis = NativeVelocityAxis.from_values(np.asarray(values, dtype=np.float64))
        geom = axis.geometry
        assert (geom.channel_count, geom.first_kms, geom.last_kms, geom.center_span_kms,
                geom.min_spacing_kms, geom.max_spacing_kms) == expected
        assert geom.nominal_bandwidth_mhz is None
        assert geom.nominal_bandwidth_evidence is Evidence.UNKNOWN
        assert axis.nbytes == 8 * len(values)
        with pytest.raises(FrozenInstanceError):
            geom.channel_count = 100


def test_descriptions_preserve_native_and_adapter_values(tmp_path):
    paths = [fixture(tmp_path / "a.fits", 1024, unit="Jy", right="K"),
             fixture(tmp_path / "b.fits", 2048, shift=1, dtype="D")]
    dataset = SpectralDataset.from_fits([paths[0], paths[1], paths[0]], noise_estimator=LEGACY_SALSA_FITS_RMS)
    assert len(dataset) == 3
    assert dataset.unique_axis_count == 2
    assert len({r.identity.observation_id for r in dataset}) == 3
    before_nbytes = dataset.array_nbytes
    for record in dataset:
        legacy = FitsSpectrum(record.identity.source_path, noise_estimator=LEGACY_SALSA_FITS_RMS)
        assert record.scientific_profile is RT4_FULL_BAND
        assert record.metadata.upstream_provenance.acquisition_mode_evidence is Evidence.UNKNOWN
        assert record.metadata.upstream_provenance.astronomy_resource_evidence is Evidence.UNKNOWN
        assert record.metadata.coordinate_policy == "rt4-full-band-v2"
        assert record.metadata.taper_provenance == ("rt4_native_pi_hanning_v1" if record.channel_count == 2048 else "unknown")
        assert record.metadata.declared_range_mhz == record.metadata.header_value("FRQ_RANG")
        assert record.axis.geometry.channel_count == record.channel_count
        assert record.axis.geometry.nominal_bandwidth_mhz is None
        assert_legacy_rows(legacy, record)
        for writable in (False, True):
            adapter = record.to_fits_spectrum(writable=writable)
            assert_legacy_rows(adapter, record)
            np.testing.assert_array_equal(adapter.get_integrated_flux_density(100, 300),
                                          legacy.get_integrated_flux_density(100, 300))
            restored = adapter.to_record()
            assert restored.scientific_profile is record.scientific_profile
            assert restored.metadata.upstream_provenance is record.metadata.upstream_provenance
            assert restored.identity == record.identity
            if not writable:
                assert np.shares_memory(restored.velocity, record.velocity)
                assert np.shares_memory(restored.stokes_i, record.stokes_i)
        sliced = record.to_fits_spectrum().make_slice(np.array([100, 102, 104])).to_record()
        assert sliced.axis.geometry.channel_count == 3
        assert sliced.rms == record.rms  # original RMS semantics
        assert sliced.metadata.declared_range_mhz == record.metadata.declared_range_mhz
    assert dataset.array_nbytes == before_nbytes
    assert dataset.unit_diagnostics.conflicting


@pytest.mark.parametrize("case,mode,requested", [
    ("frequency_switch", "optimized", RawMode.FREQUENCY_SWITCH),
    ("on_off", "scalar", RawMode.ON_OFF),
])
def test_raw_provenance_describes_requested_mode_not_instrument(case, mode, requested):
    from .regression.environment import input_path
    manifest = load_manifest()
    if not input_path(manifest["raw_cases"][case]["archive"]).is_file():
        pytest.skip("SSDDR on-off fixture unavailable")
    with reference_astronomy(manifest):
        observation, captured = load_raw(manifest, case, mode)
    provenance = observation.reduction_provenance
    assert provenance.profile is SALSA_RAW
    assert provenance.requested_mode is requested
    assert provenance.optimized_van_vleck == (mode == "optimized")
    assert provenance.acquisition_mode_evidence is Evidence.UNVERIFIED
    assert provenance.resource_use_evidence is Evidence.UNVERIFIED
    assert not provenance.folding_applied
    assert provenance.channels_per_bbc == captured["pair_spectra_K"].shape[-1]
    assert provenance.fft_length == observation.scans[0].NN
    with pytest.raises(FrozenInstanceError):
        provenance.requested_mode = RawMode.ON_OFF


def test_explicit_astronomy_configuration_is_captured_without_claiming_verified_use(tmp_path):
    from benchmarks.concurrency_cases import prepared_cache
    from .test_astronomy_initialization import run_prepared, OFFLINE
    with prepared_cache(tmp_path / "prepared", ("astronomy",)) as plan:
        run_prepared(plan, OFFLINE + """
from ncu_salsa_rt4 import Evidence, ScanSet, initialize_astronomy
report = initialize_astronomy()
observation = ScanSet(archive, compact_memory=True)
provenance = observation.reduction_provenance
assert provenance.configured_astronomy is report
assert provenance.resource_use_evidence is Evidence.UNVERIFIED
assert provenance.configured_astronomy.polar_motion_mjd[1] == 61031.
assert initialize_astronomy() is report
""")
