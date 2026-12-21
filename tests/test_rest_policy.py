"""Scientific policy tests with synthetic headers and the genuine G32 observation."""

from dataclasses import FrozenInstanceError, replace
from io import BytesIO
from math import inf, nextafter
import tarfile

import numpy as np
import pytest

from ncu_salsa_rt4 import (
    RestFrequencyPolicy, SALSA_RAW, SALSA_RAW_NATIVE, ScanSet, programmatic as api,
)
from ncu_salsa_rt4.calibration import no_calibration
from ncu_salsa_rt4.reduced_fits import build_reduced_fits
from ncu_salsa_rt4.reduced_product import ReducedProduct
from ncu_salsa_rt4.scan import Scan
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
    native = Scan(path)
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


@pytest.mark.parametrize("policy, effective", [("native", 6668.519), ("legacy", 6668.518)])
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
        native = ScanSet(G32)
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
        raw = ScanSet(archive, use_optimized_methods=False)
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
        raw = ScanSet(archive, compact_memory=True, use_multithreaded_utils=True)
    product = api.reduce_observation(raw, plan(2)).product
    assert product.lhc.grid.rest_mhz == product.rhc.grid.rest_mhz == 12178.595
    with build_reduced_fits(product, producer_release=None) as hdus:
        h = hdus[1].header
        assert h["MOLECULE"] == "CH3OH 12178" and h["RESTPOL"] == "native"
        assert h["TRNID1"] == h["TRNID2"] == "ch3oh_12178"
        assert h["FREQ"] == h["RESTFRQ"] == h["FREQ1"] == h["FREQ2"] == 12178595000
        assert h["RDECL1"] == h["RDECL2"] == 12178595000
