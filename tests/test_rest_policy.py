"""Scientific policy tests with synthetic headers and the genuine G32 observation."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from io import BytesIO
from math import inf, nextafter
import tarfile

import numpy as np
import pytest
from astropy.io import fits

from ncu_salsa_rt4 import (
    FitsSpectrum, RestFrequencyPolicy, SALSA_RAW, SALSA_RAW_NATIVE, ScanSet,
    load_transition_registry, programmatic as api,
)
from ncu_salsa_rt4.calibration import ImportedCalibration, no_calibration, parse_calibration_snapshot
from ncu_salsa_rt4.reduced_fits import FitsSerializationProfile, build_reduced_fits, write_reduced_fits
from ncu_salsa_rt4.reduced_product import ReducedProduct, SuppliedPolarization, SuppliedSpectralProduct
from ncu_salsa_rt4.scan import Scan
from .reference.ssddr.test_calibration_products import supplied_snapshot
from .regression.environment import FIXTURES, load_manifest, reference_astronomy


LEGACY = (1420.405751, 1612.23101, 1665.40184, 1667.35903, 1720.52998,
          6668.518, 6030.747, 6035.092, 6049.084, 6016.746, 4765.562,
          4592.976, 4593.098, 4829.664, 2178.595)
G32 = FIXTURES / "archives/g32p74_20260226.tar.bz2"


def plan(count, *, left=3, right=2, **kwargs):
    ids = tuple(range(count))
    fit = api.ScanBaseline(1, ((1, 4096),), .01)
    decisions = tuple(api.ScanDecision(i, fit) for i in ids)

    def hand(slot):
        return api.PolarizationPlan(slot, decisions, ids, api.FinalDecision(None), no_calibration())

    return api.ReductionPlan(hand(left), hand(right), **kwargs)


@pytest.fixture(scope="module")
def records():
    with tarfile.open(G32) as source:
        return [source.extractfile(member).read().decode().splitlines(True) for member in source.getmembers()[:4]]


def synthetic_archive(path, records, changes):
    with tarfile.open(path, "w:bz2") as stream:
        for i, record in enumerate(records):
            lines = record.copy()
            for field, value in changes.get(i, {}).items():
                lines[field] = value + "\n"
            data = "".join(lines).encode()
            info = tarfile.TarInfo(f"member-{i}.DAT")
            info.size = len(data)
            stream.addfile(info, BytesIO(data))
    return path


def test_all_legacy_buckets_unrounded_native_and_exact_order(tmp_path, records):
    path = tmp_path / "input.dat"
    path.write_text("".join(records[0]))
    native = Scan(path, rest_policy="native")
    legacy = Scan(path, rest_policy=RestFrequencyPolicy.LEGACY)
    assert tuple(legacy.template_restfreqs) == LEGACY
    for template in LEGACY:
        low = int(template)
        for value in (nextafter(low, -inf), low, template, nextafter(template, inf), template + .0001,
                      nextafter(low + 1, -inf), low + 1):
            lines = records[0].copy()
            lines[8] = "REST " + " ".join([str(value)] * 4)
            for scan in (native, legacy):
                scan._fill_frequency_tables(lines)
                scan._Scan__match_rest_frequencies()
                expected = value if scan is native else next((t for t in LEGACY if int(t) == int(value)), value)
                np.testing.assert_array_equal(scan.rest, [expected] * 4)
                for slot, info in enumerate(scan.rest_frequencies, 1):
                    assert info.bbc_slot == slot and info.token == str(value)
                    assert info.declared_mhz == value and info.effective_mhz == expected
                    assert info.replaced == (value != expected)
    with pytest.raises(ValueError, match="RestFrequencyPolicy"):
        ScanSet("does-not-exist", rest_policy="guess")


@pytest.mark.parametrize("policy, effective", [
    ("native", 6668.519), ("legacy", 6668.518), ("legacy_exact", 6668.518), ("legacy_bounded", 6668.518),
])
def test_direct_reference_and_optimized_tuning(tmp_path, records, policy, effective, monkeypatch):
    path = tmp_path / "sample.dat"
    path.write_text("".join(records[0]))

    def velocities(scan, *args, **kwargs):
        scan.Vdop = 39.081613272

    monkeypatch.setattr(Scan, "_Scan__calculate_velocities", velocities)
    direct, optimized = (Scan(path, rest_policy=policy) for _ in range(2))
    direct.doppset(0, 0, 0, 0, 0)
    optimized._doppset_with_lsr(0, 0, 0, 0, barycentric_velocity=0.)
    assert all(record.effective_mhz == effective for record in direct.rest_frequencies)
    for name in ("rest", "fsky", "kanalf", "fc", "v1024v", "auto_prepared_to_fft"):
        assert getattr(direct, name).tobytes() == getattr(optimized, name).tobytes()


class NoReplacement(ScanSet):
    def read_scans_from_filenames(self, paths):
        scans = super().read_scans_from_filenames(paths)
        for scan in scans:
            scan.template_restfreqs = []
        return scans


def test_g32_native_control_legacy_and_cache_identity():
    with reference_astronomy(load_manifest()), np.errstate(divide="ignore", invalid="ignore"):
        native = ScanSet(G32, rest_policy="native")
        control = NoReplacement(G32, rest_policy="legacy")
        legacy = ScanSet(G32, rest_policy="legacy", use_multithreaded_utils=True, compact_memory=True)
    assert native.reduction_provenance.profile is SALSA_RAW_NATIVE
    assert legacy.reduction_provenance.profile is SALSA_RAW
    for i, (new, old, baseline) in enumerate(zip(native.scans, legacy.scans, control.scans, strict=True)):
        for scan, expected in ((new, 6668.519), (old, 6668.518)):
            for slot, record in enumerate(scan.rest_frequencies, 1):
                assert record.scan_index == i and record.bbc_slot == slot
                assert record.token == "6668.519" and record.declared_mhz == 6668.519
                assert record.effective_mhz == expected and record.replaced is (scan is old)
                assert record.identify().fits_label == "CH3OH 6668"
                assert record.policy is scan.rest_policy
            assert scan.Vdop == new.Vdop
            np.testing.assert_allclose(scan.fsky, expected * (1-(scan.vlsr-scan.Vdop)/299792.458),
                                       rtol=0, atol=1e-10)
        for field in ("rest", "fc", "kanalf", "v1024v", "spectr_bbc_final"):
            assert getattr(new, field).tobytes() == getattr(baseline, field).tobytes()
    with pytest.raises(FrozenInstanceError):
        record.effective_mhz = 0
    assert native.scans[0].fc[2] - legacy.scans[0].fc[2] == pytest.approx(-1.024013942, abs=1e-8)
    a, b = api.prepare_observation(native), api.prepare_observation(legacy, rest_policy="legacy")
    assert a.tuning_diagnostics(3) == b.tuning_diagnostics(3) == ()
    settings = plan(len(a.pairs))
    with pytest.raises(ValueError, match="REST policy"):
        api.prepare_observation(native, rest_policy="legacy")
    with pytest.raises(ValueError, match="REST policy"):
        api.reduce_observation(b, replace(settings, rest_policy="native"))
    stale = api.reduce_scan(b, 3, settings.lhc.scans[0])
    with pytest.raises(ValueError, match="different observation"):
        api.stack_scans(a, 3, [stale.contribution])
    current = api.reduce_observation(a, replace(settings, rest_policy=RestFrequencyPolicy.NATIVE)).product
    prior = api.reduce_observation(b, settings).product
    check = api.reduce_observation(control, settings).product
    with pytest.raises(ValueError, match="different observation"):
        ReducedProduct(a.metadata, prior.lhc, prior.rhc)
    for hand, delta in (("lhc", .745730943), ("rhc", .729536478)):
        row = getattr(current, hand)
        assert row.spectrum.samples.tobytes() == getattr(check, hand).spectrum.samples.tobytes()
        assert np.max(np.abs(row.spectrum.samples - getattr(prior, hand).spectrum.samples)) == pytest.approx(delta, abs=1e-7)
        assert row.selection.rest_policy is RestFrequencyPolicy.NATIVE
        np.testing.assert_allclose(row.grid.velocity_kms, 299792.458 * (1-row.grid.frequency_mhz[::-1]/6668.519),
                                   atol=1e-9, rtol=0)
    for product, policy, hz in ((current, "native", 6668519000), (prior, "legacy", 6668518000)):
        with build_reduced_fits(product, producer_release=None) as hdus:
            h = hdus[1].header
            assert h["RESTPOL"] == policy and h["MOLECULE"] == "CH3OH 6668"
            assert h["RDECL1"] == h["RDECL2"] == 6668519000 and h["FREQ"] == hz
            assert h["RCHANG1"] is h["RCHANG2"] is (policy == "legacy")
            assert h["TUNDIFF1"] == 0 and h["TUNGRID1"]
        with build_reduced_fits(product, producer_release=None, label_policy="legacy") as hdus:
            assert hdus[1].header["MOLECULE"] == ("UNKNOWN" if policy == "native" else "CH3OH 6668")


def test_cross_scan_diagnostics_respect_accepted_members_and_selected_bbc(tmp_path, records):
    archive = synthetic_archive(tmp_path / "probes.tar.bz2", records, {
        1: {6: "FREQ 6000 6000 6000 6000"},
        2: {8: "REST 6668.519 6668.519 12178.595 6668.519", 10: "BBC 1 2 7 4"},
        3: {8: "REST 6668.519 6668.519 6668.518 6668.519"},
    })
    with reference_astronomy(load_manifest()), np.errstate(divide="ignore", invalid="ignore"):
        raw = ScanSet(archive, use_optimized_methods=False, rest_policy="native")
        old = ScanSet(archive, rest_policy="legacy")
    prepared = api.prepare_observation(raw)
    phase, changed, other = prepared.tuning_diagnostics(3)
    assert phase.possible_switch_phase and phase.grid_compatible and phase.fields == ("observing_mhz",)
    assert changed.scan_index == 2 and changed.bbc_slot == 3 and not changed.grid_compatible
    assert {"rest_mhz", "declared_rest_mhz", "transition", "hardware_ids"} <= set(changed.fields)
    assert (changed.reference_transition_id, changed.transition_id) == ("ch3oh_6668", "ch3oh_12178")
    assert not other.grid_compatible and "transition" not in other.fields
    assert prepared.tuning_diagnostics(2, (1,)) == ()
    assert prepared.tuning_diagnostics(3, (0,)) == (phase,)
    historical = api.prepare_observation(old).tuning_diagnostics(3)[-1]
    assert historical.fields == ("declared_rest_mhz",) and historical.grid_compatible
    with pytest.warns(api.TuningWarning, match="BBC 3"):
        result = api.reduce_observation(prepared, plan(2), retain_intermediates=True)
    assert result.product.lhc.selection.differences == (phase, changed, other)
    assert result.product.lhc.selection.accepted == (0, 1)
    assert result.traces[0].stack.selection is result.product.lhc.selection
    with build_reduced_fits(result.product, producer_release=None) as hdus:
        h = hdus[1].header
        assert h["GRIDMATCH"] and not h["TUNGRID1"] and h["TUNGRID2"]
        assert h["TUNDIFF1"] == 3 and h["TUNDIFF2"] == 1


def test_synthetic_x_through_real_raw_and_compact_reduction(tmp_path, records):
    # G32 lags with synthetic X declarations. These do not validate line identity.
    changes = {i: {8: "REST " + " ".join(["12178.595"] * 4),
                   14: "LO 11410.152 -1 11410.152 -1"} for i in range(4)}
    archive = synthetic_archive(tmp_path / "synthetic-x.tar.bz2", records, changes)
    with reference_astronomy(load_manifest()), np.errstate(divide="ignore", invalid="ignore"):
        raw = ScanSet(archive, compact_memory=True, use_multithreaded_utils=True, rest_policy="native")
    product = api.reduce_observation(raw, plan(2)).product
    assert product.lhc.grid.rest_mhz == product.rhc.grid.rest_mhz == 12178.595
    with build_reduced_fits(product, producer_release=None) as hdus:
        h = hdus[1].header
        assert h["MOLECULE"] == "CH3OH 12178" and h["RESTPOL"] == "native"
        assert h["TRNID1"] == h["TRNID2"] == "ch3oh_12178"
        assert h["FREQ"] == h["RESTFRQ"] == h["FREQ1"] == h["FREQ2"] == 12178595000
        assert h["RDECL1"] == h["RDECL2"] == 12178595000


@pytest.fixture
def tune(tmp_path, records):
    path = tmp_path / "header.dat"
    path.write_text("".join(records[0]))

    def run(token, **options):
        lines = records[0].copy()
        lines[8] = "REST " + " ".join([str(token)] * 4)
        scan = Scan(path, **options)
        scan._fill_frequency_tables(lines)
        scan._Scan__match_rest_frequencies()
        original = scan.rest_frequencies
        scan._Scan__match_rest_frequencies()
        assert scan.rest_frequencies is original
        assert scan.rest.tolist() == [r.effective_mhz for r in original]
        return original[0]

    return run


@pytest.mark.parametrize("token,expected", [
    ("6668.515999", 6668.515999), ("6668.516000", 6668.518),
    ("6668.518000", 6668.518), ("6668.518070", 6668.518),
    ("6668.519000", 6668.518), ("6668.519200", 6668.518),
    ("6668.520000", 6668.518), ("6668.520001", 6668.520001),
    ("6668.525000", 6668.525), ("6668.999000", 6668.999),
    ("6.668516e3", 6668.518), ("6668.515999999999999999999999999999", 6668.516),
    ("6668.520000000000000000000000000001", 6668.520),
])
def test_three_policies_on_original_declaration(tune, token, expected):
    result = tune(token)
    assert result.token == token and result.declared_mhz == float(token)
    assert result.policy is RestFrequencyPolicy.LEGACY_BOUNDED and result.effective_mhz == expected
    assert result.transition_id == "ch3oh_6668"
    assert result.laboratory_frequency_hz == 6668519200
    assert result.reduction_frequency_hz == 6668518000
    assert result.identification.transition.laboratory_uncertainty_hz == 800
    assert result.identification.transition.laboratory_reference.year == 1995
    assert result.replaced == (expected != float(token))
    if result.replaced:
        assert result.decision == "normalized"
        assert result.correction_hz == 6668518000 - float(token) * 1e6
    else:
        assert result.correction_hz == 0
        assert result.decision == ("already_at_reference" if expected == 6668.518 else "outside_correction_range")
    for mode in ("native", "legacy", "legacy_exact"):
        record = tune(token, rest_policy=mode)
        assert record.transition_id == result.transition_id
        assert record.decision == ("native" if mode == "native" else "legacy_exact")
        assert record.effective_mhz == (float(token) if mode == "native" else 6668.518)


@pytest.mark.parametrize("boundary,direction", [(6668.516, -1), (6668.520, 1)])
def test_adjacent_mhz(tune, boundary, direction):
    outside = nextafter(boundary, direction * inf)
    assert tune(outside).effective_mhz == outside
    assert tune(nextafter(boundary, -direction * inf)).effective_mhz == 6668.518


def test_exact_alias_and_non_authorized_template_buckets(tune):
    for template in LEGACY:
        value = int(template) + .75
        assert tune(value, rest_policy="legacy_exact").effective_mhz == template
        assert tune(value, rest_policy="legacy").effective_mhz == template
        assert tune(value).effective_mhz == value
    assert tune("2178.595").decision == "unidentified"
    assert tune("12178.594730").decision == "correction_not_configured"
    assert tune("22235.081").decision == "correction_not_configured"
    assert tune("6035.092").decision == "correction_not_configured"


def test_v1_and_independent_v2_fields(tmp_path, tune):
    from .test_transitions import CONFIG, V2

    def snapshot(text):
        path = tmp_path / "lines.yaml"
        path.write_text(text)
        return load_transition_registry(path)

    v1 = snapshot(CONFIG)
    assert tune("6668.518001", registry=v1).decision == "correction_not_configured"
    a = snapshot(V2)
    b = snapshot(V2.replace("6668518100", "6669000000"))
    c = snapshot(V2.replace("6668519200", "6668523000"))
    assert len({r.digest for r in (a, b, c)}) == 3
    for r in (a, b, c):
        for hz in (-2, -1, 0, 1, 2, 3, 4):
            value = (6668518000 + hz) / 1e6
            assert tune(value, registry=r).effective_mhz == (6668.518 if -1 <= hz <= 3 else value)
        assert tune(6668.519, registry=r).effective_mhz == 6668.519
    assert tune(6668.519, registry=a).decision == "unidentified"
    assert tune(6668.519, registry=b).decision == "outside_correction_range"


def test_bound_snapshots_and_parallel_loads(tmp_path, records):
    from concurrent.futures import ThreadPoolExecutor
    from ncu_salsa_rt4 import SALSA_RAW_BOUNDED
    from .test_transitions import V2

    path = tmp_path / "rules.yaml"
    path.write_text(V2)
    custom, default = load_transition_registry(path), load_transition_registry()
    archive = synthetic_archive(tmp_path / "four.tar.bz2", records, {})

    def load(registry):
        return ScanSet(archive, registry=registry, use_multithreaded_utils=True, compact_memory=True)

    with reference_astronomy(load_manifest()), ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(load, (custom, None))
        alias = ScanSet(archive, rest_policy="legacy")
    assert a.scans[0].rest[2] == 6668.519 and b.scans[0].rest[2] == 6668.518
    assert b.reduction_provenance.profile is SALSA_RAW_BOUNDED
    assert api.prepare_observation(alias, rest_policy="legacy_exact").rest_policy == "legacy"
    api.reduce_observation(alias, plan(2, rest_policy="legacy_exact"))
    prepared = api.prepare_observation(a)
    assert all(scan.registry is custom for scan in a.scans)
    assert prepared.registry is a.registry is prepared.raw_provenance.registry is custom
    path.write_text(V2.replace("TEST LINE", "NEW LABEL"))
    other = load_transition_registry(path)
    with pytest.raises(ValueError, match="Registry differs"):
        api.prepare_observation(a, registry=other)
    with pytest.raises(ValueError, match="Registry differs"):
        api.reduce_observation(prepared, plan(2, registry=other))
    with pytest.raises(ValueError, match="different observation"):
        api.stack_scans(api.prepare_observation(b), 3, [api.reduce_scan(prepared, 3, plan(2).lhc.scans[0]).contribution])
    product = api.reduce_observation(prepared, plan(2, registry=custom)).product
    assert product.lhc.selection.registry_digest == custom.digest
    for registry in (default, other):
        with pytest.raises(ValueError, match="Registry differs"):
            build_reduced_fits(product, producer_release=None, registry=registry)
        with pytest.raises(ValueError, match="Registry differs"):
            replace(product.observation, registry=registry)
    with build_reduced_fits(product, producer_release=None) as hdus:
        h = hdus[1].header
        assert h["TRNSHA"] == custom.digest
        assert h["RESTPOL"] == "legacy_bounded" and h["RDECIS1"] == "unidentified"
        assert h["MOLECULE"] == "UNKNOWN" and not h["RCHANG1"]


def test_bounded_scan_hand_diagnostics_and_export(tmp_path, records):
    archive = synthetic_archive(tmp_path / "mixed.tar.bz2", records, {
        0: {8: "REST 6668.519 6668.519000 6668.518070 6668.519"},
        1: {8: "REST 6668.519 6668.519000 6668.516 6668.519"},
        2: {8: "REST 6668.519 6668.519000 6668.999 6668.519"},
        3: {8: "REST 6668.519 6668.519000 12178.595 6668.519"},
    })
    with reference_astronomy(load_manifest()):
        prepared = api.prepare_observation(ScanSet(archive, use_optimized_methods=False))
    merged, outside, different = prepared.tuning_diagnostics(3)
    assert merged.same_effective_rest and merged.grid_compatible and not merged.possible_switch_phase
    assert not outside.grid_compatible and outside.transition_id == outside.reference_transition_id
    assert prepared.scans[2].rest_frequencies[2].decision == "outside_correction_range"
    assert different.transition_id == "ch3oh_12178" and not different.grid_compatible
    with pytest.warns(api.TuningWarning):
        product = api.reduce_observation(prepared, plan(2)).product
    for labels in ("registry", "legacy"):
        with build_reduced_fits(product, producer_release=None, label_policy=labels) as hdus:
            h = hdus[1].header
            assert h["RESTPOL"] == "legacy_bounded" and h["RHDIFF"] == 4
            assert h["RDECIS1"] == "normalized" and h["RCORR1"] == -70 and h["RCORR2"] == -1000
            assert h["RCHANG1"] and h["RCHANG2"] and h["GRIDMATCH"] and not h["TUNGRID1"]
            assert h["RDECL1"] == 6668518070 and h["RDECL2"] == 6668519000
            assert h["FREQ"] == h["FREQ1"] == h["FREQ2"] == h["RESTFRQ"] == 6668518000
            assert h["MOLECULE"] == "CH3OH 6668" and h["TRNSHA"] == prepared.registry.digest


def test_genuine_default_matches_exact_and_preserves_declarations():
    with reference_astronomy(load_manifest()), np.errstate(divide="ignore", invalid="ignore"):
        bounded = ScanSet(G32)
        exact = ScanSet(G32, rest_policy="legacy_exact")
    assert bounded.rest_policy.value == "legacy_bounded"
    records = bounded.reduction_provenance.rest_frequencies
    assert len(records) == 20
    for i, (new, old) in enumerate(zip(bounded.scans, exact.scans, strict=True)):
        for slot, r in enumerate(records[i], 1):
            assert (r.scan_index, r.bbc_slot, r.token, r.decision) == (i, slot, "6668.519", "normalized")
            assert r.correction_hz == -1000 and r.registry_digest == bounded.registry.digest
        for field in ("rest", "fc", "fr", "kanalf", "fsky", "spectr_bbc_final"):
            assert getattr(new, field).tobytes() == getattr(old, field).tobytes()
    for new, old in zip(bounded.mergedScans, exact.mergedScans, strict=True):
        assert new.pols.tobytes() == old.pols.tobytes()
    settings = plan(len(bounded.mergedScans))
    current = api.reduce_observation(bounded, settings).product
    prior = api.reduce_observation(exact, settings).product
    with (build_reduced_fits(current, producer_release="audit") as result,
          build_reduced_fits(prior, producer_release="audit", label_policy="legacy") as historical):
        header = result[1].header
        assert "RESTPOL" not in historical[1].header
        assert header["RESTPOL"] == "legacy_bounded" and header["MOLECULE"] == "CH3OH 6668"
        assert header["FREQ"] == header["RESTFRQ"] == header["FREQ1"] == header["FREQ2"] == 6668518000
        assert header["RDECL1"] == header["RDECL2"] == 6668519000
        assert header["RCHANG1"] and header["RCHANG2"] and header["RHDIFF"] == 0
        assert result[1].data.tobytes() == historical[1].data.tobytes()
        for key, value in historical[1].header.items():
            assert header[key] == value


@pytest.mark.parametrize("token,identifier,bounded", [
    ("6035.100", "exoh_6035", 6035.100),
    ("6030.800", "exoh_6031", 6030.800),
    ("1665.450", "oh_1665", 1665.450),
    ("4593.100", "h213co_4593", 4593.100),
    ("6668.519", "ch3oh_6668", 6668.518),
    ("6668.600", "ch3oh_6668", 6668.600),
    ("12178.594730", "ch3oh_12178", 12178.594730),
    ("2178.595", None, 2178.595),
])
def test_identification_does_not_authorize_correction(tune, token, identifier, bounded):
    for policy, expected in (("native", float(token)), ("legacy_bounded", bounded)):
        record = tune(token, rest_policy=policy)
        assert record.token == token and record.declared_mhz == float(token)
        assert record.transition_id == identifier and record.effective_mhz == expected
        assert record.correction_hz == (-1000 if expected != float(token) else 0)


def test_decimal_raw_tokens_straddle_every_closed_boundary(tune):
    for line in load_transition_registry().transitions:
        for edge, sign in zip(line.bounds_hz, (-1, 1), strict=True):
            delta = sign * Decimal("1e-12")
            inside = tune(str((edge - delta).scaleb(-6)))
            outside = tune(str((edge + delta).scaleb(-6)))
            assert inside.declared_mhz == outside.declared_mhz
            assert inside.identify().transition is line and inside.identify().kind == "range"
            assert outside.identify().kind == "unknown"
            assert inside.correction_hz == outside.correction_hz == 0


@pytest.fixture(scope="module")
def registry_20():
    # Reverse only the identification changes and require the complete archived digest.
    current = load_transition_registry()
    unchanged = {"ch3oh_6668", "ch3oh_12178", "h2o_22235"}
    lines = tuple(line if line.id in unchanged else replace(line, frequency_range_hz=None)
                  for line in current.transitions if line.id in unchanged or line.reduction_frequency_hz)
    previous = replace(current, registry_version="2.0", transitions=lines)
    assert previous.digest == "5a541eab82dc74e6bd6f41eb9180f887a15b0fb2b53a02d4056eea34cfc3468e"
    return previous


def as_supplied(product):
    def project(row):
        grid, spectrum = row.grid, row.spectrum
        cal = spectrum.calibration
        return SuppliedPolarization(
            spectrum.samples, grid.frequency_mhz, grid.velocity_kms, rest_mhz=grid.rest_mhz,
            bbc_slot=row.bbc_slot, hardware_id=row.hardware_id, systemic_kms=row.systemic_kms,
            first_tsys_mk=row.first_tsys_mk, amplitude_unit=spectrum.amplitude_unit,
            calibration=ImportedCalibration(cal.factor, cal.method),
        )

    return SuppliedSpectralProduct(product.observation, project(product.lhc), project(product.rhc))


def assert_same_science(before, after):
    for old, new in zip(before.scans, after.scans, strict=True):
        assert old.rest_tokens == new.rest_tokens and old.declared_rest_mhz == new.declared_rest_mhz
        for field in ("rest", "Vdop", "lsrvel", "baryvel", "fsky", "fvideo", "kanalf", "kanalv",
                      "fc", "fr", "auto_prepared_to_fft", "spectr_bbc", "tsys", "spectr_bbc_final"):
            assert np.asarray(getattr(old, field)).tobytes() == np.asarray(getattr(new, field)).tobytes()
    for old, new in zip(before.mergedScans, after.mergedScans, strict=True):
        assert old.mjd == new.mjd and old.pols.tobytes() == new.pols.tobytes()


def export_and_read(path, product, profile, labels):
    write_reduced_fits(product, path, producer_release="audit", profile=profile, label_policy=labels)
    with fits.open(path) as hdus:
        table = hdus[1]
        for n, row in enumerate((product.lhc, product.rhc), 1):
            values = row.spectrum.samples if isinstance(product, ReducedProduct) else row.samples
            assert table.data[f"Pol {n}"].tobytes() == values[::-1].astype(">f4").tobytes()
        return table.header, table.data.tobytes(), FitsSpectrum(str(path))


def assert_identification(h, profile, labels, left, right, id1, id2, label):
    same_grid = float(left) == float(right)
    assert h["FREQ"] == h["RESTFRQ"] == h["FREQ1"] == float(left) * 1e6
    assert h["FREQ2"] == float(right) * 1e6 and h["GRIDMATCH"] is same_grid
    assert h["RESTPOL"] == "legacy_bounded" and h["RHDIFF"] == (0 if same_grid else 4)
    assert h["TRNVER"] == "2.1" and h["TRNSHA"] == load_transition_registry().digest
    assert h["MOLECULE"] == (label if labels == "registry" else "UNKNOWN")
    if labels == "registry":
        assert h["TRNCONF"] is (id1 != id2)
    else:
        assert "TRNCONF" not in h
    for n, identifier in enumerate((id1, id2), 1):
        assert h[f"RDECL{n}"] == h[f"FREQ{n}"]
        assert not h[f"RCHANG{n}"] and h[f"RCORR{n}"] == 0
        assert h[f"RDECIS{n}"] == ("unidentified" if identifier == "UNKNOWN" else "correction_not_configured")
        if labels == "registry":
            assert h[f"TRNID{n}"] == identifier
            assert h[f"TRNMAT{n}"] == ("unknown" if identifier == "UNKNOWN" else "range")
        if profile is FitsSerializationProfile.STRICT:
            assert h[f"TUNGRID{n}"] and h[f"TUNDIFF{n}"] == 0


def assert_same_scientific_cards(control, h):
    if "TRNCONF" in h:
        assert control["TRNID1"] == control["TRNID2"] == "UNKNOWN"
        if h["TRNCONF"]:
            assert "transition identifications differ" in h["HISTORY"][-1]
            del h["HISTORY", len(h["HISTORY"]) - 1]
    # Keep even the numerical card formatting and non-transition history identical.
    for header in (control, h):
        for key in ("MOLECULE", "TRNVER", "TRNSHA", "TRNCONF", "TRNID1", "TRNID2",
                    "TRNMAT1", "TRNMAT2", "RDECIS1", "RDECIS2"):
            header.remove(key, ignore_missing=True)
    assert h.tostring() == control.tostring()


@pytest.mark.parametrize("left,right,id1,id2,label", [
    ("6035.100", "6035.100", "exoh_6035", "exoh_6035", "exOH 6035"),
    ("6030.800", "6030.801", "exoh_6031", "exoh_6031", "exOH 6031"),
    ("4592.977", "4593.100", "h213co_4592", "h213co_4593", "UNKNOWN"),
    ("4829.665", "4828.600", "h2co_4829", "UNKNOWN", "H2CO 4829.664"),
    ("1665.950", "1665.450", "UNKNOWN", "oh_1665", "UNKNOWN"),
    ("2178.595", "2178.595", "UNKNOWN", "UNKNOWN", "UNKNOWN"),
    ("1420.406", "1612.230", "hi_1420", "oh_1612", "UNKNOWN"),
    ("1667.360", "1720.530", "oh_1667", "oh_1720", "UNKNOWN"),
    ("4765.563", "6016.745", "exoh_4765", "exoh_6017", "UNKNOWN"),
    ("6049.085", "6049.085", "exoh_6049", "exoh_6049", "exOH 6049"),
    ("4593.026000000000000001", "4593.026", "UNKNOWN", "h213co_4592", "UNKNOWN"),
])
def test_synthetic_identification_only_replay(tmp_path, records, registry_20, left, right, id1, id2, label):
    # Perturbed G32 ACFs exercise the parser and arithmetic, without implying a physical tuning.
    changes = {i: {8: f"REST {left} {right} {left} {right}"} for i in range(4)}
    path = synthetic_archive(tmp_path / "synthetic.tar.bz2", records, changes)
    with reference_astronomy(load_manifest()):
        before = ScanSet(path, registry=registry_20, use_optimized_methods=False)
        after = ScanSet(path, use_optimized_methods=False)
    assert_same_science(before, after)
    same_grid = float(left) == float(right)
    settings = plan(2)
    if not same_grid:
        with pytest.raises(ValueError, match="grids differ"):
            api.reduce_observation(after, settings)
        settings = replace(settings, allow_grid_mismatch=True)
    if left == "6035.100":
        cal = api.TableCalibration(parse_calibration_snapshot(supplied_snapshot()), use_nearest=True)
        settings = replace(settings, lhc=replace(settings.lhc, calibration=cal),
                           rhc=replace(settings.rhc, calibration=cal))
    old, new = (api.reduce_observation(raw, settings, retain_intermediates=True) for raw in (before, after))
    for a, b in zip(old.traces, new.traces, strict=True):
        assert a.stack.mean.tobytes() == b.stack.mean.tobytes()
        for x, y in zip(a.scans, b.scans, strict=True):
            assert x.contribution.samples.tobytes() == y.contribution.samples.tobytes()
    for hand in ("lhc", "rhc"):
        a, b = getattr(old.product, hand), getattr(new.product, hand)
        assert a.spectrum.samples.tobytes() == b.spectrum.samples.tobytes()
        assert a.spectrum.calibration == b.spectrum.calibration
        assert a.grid.velocity_kms.tobytes() == b.grid.velocity_kms.tobytes()
        assert a.grid.frequency_mhz.tobytes() == b.grid.frequency_mhz.tobytes()

    for profile in FitsSerializationProfile:
        products = (old.product, new.product)
        if profile is FitsSerializationProfile.SSDDR_SUPPLIED:
            products = tuple(map(as_supplied, products))
        for labels in ("registry", "legacy"):
            (control, data, a), (h, payload, b) = (
                export_and_read(tmp_path / f"{profile.value}-{labels}-{i}.fits", product, profile, labels)
                for i, product in enumerate(products)
            )
            assert data == payload
            for field in ("velocity_table", "lhc_tab", "rhc_tab", "i_tab", "v_tab"):
                assert getattr(a, field).tobytes() == getattr(b, field).tobytes()
            assert h["MOLECULE"] == b.to_record().metadata.molecule
            assert_identification(h, profile, labels, left, right, id1, id2, label)
            assert_same_scientific_cards(control, h)


def test_replay_preserves_integer_buckets_even_across_identities(tmp_path, records, registry_20):
    # The first isotope interval crosses integer MHz. Exact replay can change identity.
    changes = {i: {8: "REST 6030.800 4593.010 2178.596 2178.595"} for i in range(4)}
    path = synthetic_archive(tmp_path / "replay.tar.bz2", records, changes)
    with reference_astronomy(load_manifest()):
        before = ScanSet(path, rest_policy="legacy", registry=registry_20, use_optimized_methods=False)
        after = ScanSet(path, rest_policy="legacy_exact", use_optimized_methods=False)
    assert_same_science(before, after)
    first, isotope, bucket, exact = after.scans[0].rest_frequencies
    assert first.effective_mhz == 6030.747
    assert isotope.transition_id == "h213co_4592" and isotope.effective_mhz == 4593.098
    assert isotope.identify().transition.id == "h213co_4593"
    for record in (bucket, exact):
        assert record.transition_id is None and record.effective_mhz == 2178.595
        assert record.identify().kind == "unknown"
    assert bucket.correction_hz == -1000 and not exact.replaced
    settings = plan(2, allow_grid_mismatch=True)
    for profile in FitsSerializationProfile:
        paths = []
        for raw in (before, after):
            product = api.reduce_observation(raw, settings).product
            if profile is FitsSerializationProfile.SSDDR_SUPPLIED:
                product = as_supplied(product)
            target = tmp_path / f"{profile.value}-{raw.rest_policy}.fits"
            header, _, spectrum = export_and_read(target, product, profile, "legacy")
            assert "RESTPOL" not in header and "TRNVER" not in header
            assert header["FREQ"] == 2178595000 and header["FREQ2"] == 4593098000
            assert header["MOLECULE"] == spectrum.to_record().metadata.molecule == "UNKNOWN"
            paths.append(target)
        assert paths[0].read_bytes() == paths[1].read_bytes()
        with build_reduced_fits(product, profile=profile, producer_release="audit") as hdus:
            h = hdus[1].header
            assert h["TRNID1"] == "UNKNOWN" and h["TRNID2"] == "h213co_4593"
            assert h["TRNCONF"] and h["TRNMAT2"] == "exact"
            assert h["RDECL2"] == 4593010000 and h["RCORR2"] == 88000
