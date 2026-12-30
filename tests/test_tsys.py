"""RT4-101. Validate raw occurrences before stacking, irrespective of how a plan was obtained."""

from dataclasses import replace
from math import inf, nan, nextafter

import numpy as np
import pytest
from astropy.io import fits

from ncu_salsa_rt4 import FitsSpectrum, ScanSet, programmatic as api
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
from ncu_salsa_rt4.reduced_product import ReducedProduct
from ncu_salsa_rt4.tsys import TsysReading, maximum_override, rejection_reason
from .regression.environment import FIXTURES, load_manifest, reference_astronomy
from . import test_rest_policy
from .test_rest_policy import plan, synthetic_archive

records = test_rest_policy.records


@pytest.mark.parametrize("line,limit", [
    ("ch3oh_6668", 70), ("exoh_6035", 300), ("ch3oh_12178", 300),
    ("h2o_22235", 300), (None, 300),
])
def test_limits(line, limit):
    def at(value):
        return TsysReading(1, 4, value, False, line)

    assert not at(nextafter(limit, 0)).check().reason
    assert not at(limit).check(0).reason
    assert at(nextafter(limit, inf)).check().reason
    assert at(limit).check(limit - 1).origin == "manual"
    assert at(limit).check(limit - 1).reason
    assert not at(limit + 1).check(limit + 1).reason
    assert at(limit + 1).check(None).origin == "automatic"
    assert at(limit + 1).check(None).reason


@pytest.mark.parametrize("value", [nan, inf, -inf, 0, -1])
def test_fundamental_checks(value):
    assert TsysReading(0, 1, value, False, None).check(1e12).reason
    assert TsysReading(0, 1, 1000, True, None).check(1000).reason
    assert not TsysReading(0, 1, 1000, False, None).check(1000).reason
    if value != 0:
        with pytest.raises(ValueError):
            maximum_override(value)


def prepare(path):
    with reference_astronomy(load_manifest()):
        return api.prepare_observation(ScanSet(path, False, allow_nonfinite_tsys=True))


def test_per_member_registry_and_slot(tmp_path, records):
    path = synthetic_archive(tmp_path / "mixed.tar.bz2", records, {
        0: {8: "REST 6668.518 6035.092 12178.595 22235.080", 15: "TSYS 71 300 300 300"},
        1: {8: "REST 6035.092 6668.518 8000 22235.080", 15: "TSYS 71 71 300 300"},
        2: {15: "TSYS -7 0 nan 20"},
        3: {15: "TSYS 30 30 inf 20"},
    })
    view = prepare(path)
    for slot, ids, failures in (
        (1, ["ch3oh_6668", "exoh_6035"], [True, False]),
        (2, ["exoh_6035", "ch3oh_6668"], [False, True]),
        (3, ["ch3oh_12178", None], [False, False]),
        (4, ["h2o_22235"] * 2, [False, False]),
    ):
        checks = view.check_tsys(0, slot)
        assert [c.reading.transition_id for c in checks] == ids
        assert [bool(c.reason) for c in checks] == failures
        assert not rejection_reason(view.check_tsys(0, slot, max_tsys_k=300))
    assert view.scans[2].tsys_mk[0] == 1_000_000
    assert view.raw_tsys_k[0, 2] == -7
    for slot, reason in enumerate(("substituted", "nonpositive", "nonfinite"), 1):
        with pytest.raises(ValueError, match=reason):
            view.require_tsys(1, slot, max_tsys_k=1e10)
    bad = view.check_tsys(1, 1)[0].reading
    assert bad.measured_k == -7 and bad.substituted
    view.require_tsys(1, 4)


def test_plan_and_staged_stack(tmp_path, records):
    path = synthetic_archive(tmp_path / "high.tar.bz2", records, {1: {15: "TSYS 71 20 20 20"}})
    view = prepare(path)
    recipe = plan(2, left=1)
    with pytest.raises(ValueError, match="Scan 2, BBC slot 1, Tsys 71 K, limit 70 K"):
        api.reduce_observation(view, recipe)
    one = api.reduce_scan(view, 1, recipe.lhc.scans[0]).contribution
    with pytest.raises(ValueError, match="exceeds limit"):
        api.stack_scans(view, 1, [one])
    assert api.stack_scans(view, 1, [one], max_tsys_k=71).accepted == (0,)
    approved = replace(recipe, lhc=replace(recipe.lhc, max_tsys_k=71))
    assert api.reduce_observation(view, approved).product.lhc.selection.accepted == (0, 1)
    with pytest.raises(ValueError, match="exceeds limit"):
        api.reduce_observation(view, recipe)


def test_g23_unusable_slot_does_not_block_others(tmp_path):
    view = prepare(FIXTURES / "archives/g23p207_20180120.tar.bz2")
    series = view.raw_tsys_k[2]
    assert [sum(series == 1e9), sum(series == 0), sum(series < 0)] == [19, 4, 7]
    assert sum(scan.tsys_substituted[2] for scan in view.scans) == 7
    for slot in range(1, 5):
        usable = [not rejection_reason(view.check_tsys(i, slot)) for i in range(15)]
        assert sum(usable) == (0 if slot == 3 else 15)
    with pytest.raises(ValueError, match="BBC slot 3"):
        api.reduce_observation(view, plan(15, left=3, right=4))
    valid = api.reduce_observation(view, plan(15, left=1, right=4, allow_grid_mismatch=True))
    destination = tmp_path / "valid.fits"
    write_reduced_fits(valid.product, destination, producer_release=None)
    assert FitsSpectrum(str(destination)).tsys > 0


@pytest.mark.parametrize("member", [0, 1], ids=["first", "second"])
@pytest.mark.parametrize("value,reason", [
    ("-7", "nonpositive, substituted"), ("nan", "nonfinite"), ("0", "nonpositive"),
    ("inf", "nonfinite"), ("-inf", "nonfinite, substituted"),
])
def test_raw_hard_rejection_precedes_override_and_plan(tmp_path, records, member, value, reason):
    path = synthetic_archive(tmp_path / "input.tar.bz2", records, {
        member: {15: f"TSYS {value} 20 1000 20"},
        1 - member: {15: "TSYS 20 20 20 20"},
    })
    with reference_astronomy(load_manifest()):
        raw = ScanSet(path, False, allow_nonfinite_tsys=True)
    view = api.prepare_observation(raw)
    scan = raw.scans[member]
    assert scan.tsys_hard_reasons[0] == f"hard rejection ({reason})"
    assert not scan.tsys_hard_reasons[2]
    if value.startswith("-"):
        assert scan.tsys[0] == scan.tsys[2] == 1_000_000
        assert scan.tsys_substituted == (True, False, False, False)
    recipe = plan(2, left=1)
    for maximum in (None, 2000):
        checks = view.check_tsys(0, 1, max_tsys_k=maximum)
        failed = checks[member]
        assert failed.hard_reason == failed.reason == scan.tsys_hard_reasons[0]
        assert f"Scan {member + 1}, BBC slot 1, Tsys {value} K" in failed.summary
        assert not checks[1 - member].reason
        with pytest.raises(ValueError, match="hard rejection"):
            api.reduce_observation(view, replace(recipe, lhc=replace(recipe.lhc, max_tsys_k=maximum)))
        view.require_tsys(0, 2, max_tsys_k=maximum)
        view.require_tsys(1, 1, max_tsys_k=maximum)

    # A finite fitted row cannot resurrect an invalid pair at stack admission.
    valid = api.reduce_scan(view, 1, recipe.lhc.scans[1]).contribution
    with pytest.raises(ValueError, match="hard rejection"):
        api.stack_scans(view, 1, [replace(valid, pair_index=0)], max_tsys_k=2000)
    assert view.check_tsys(0, 3)[member].reason == "exceeds limit"
    view.require_tsys(0, 3, max_tsys_k=2000)


def test_second_hard_failure_takes_priority_over_first_threshold_failure():
    first = TsysReading(0, 1, 71, False, "ch3oh_6668").check()
    second = TsysReading(1, 1, -7, True, "ch3oh_6668").check()
    assert not first.hard_reason
    assert rejection_reason((first, second)) == second.summary


def test_excluded_first_temperature_does_not_change_fits(tmp_path, records):
    recipe = plan(2, left=1, right=2, allow_grid_mismatch=True)
    recipe = replace(recipe, lhc=replace(recipe.lhc, accepted=(1,)))
    outputs = []
    for value in ("30", "-7", "1e9", "nan"):
        path = synthetic_archive(tmp_path / f"{value}.tar.bz2", records, {
            i: {15: f"TSYS {t} 20 20 20"} for i, t in enumerate((value, 25, 34, 46))
        })
        product = api.reduce_observation(prepare(path), recipe).product
        dest = tmp_path / f"{value}.fits"
        write_reduced_fits(product, dest, producer_release=None)
        outputs.append(FitsSpectrum(str(dest)))
    for row in outputs[1:]:
        for name in ("i_tab", "v_tab", "lhc_tab", "rhc_tab", "velocity_table",
                     "rmsIhc", "rmsVhc", "rmsLhc", "rmsRhc"):
            np.testing.assert_array_equal(getattr(row, name), getattr(outputs[0], name), strict=True)
    assert [row.tsys for row in outputs] == [30.] * 4
    for dest in tmp_path.glob("*.fits"):
        header = fits.getheader(dest, 1)
        assert (header["TSYS1"], header["TSYS2"]) == (40., 20.)


@pytest.mark.parametrize("on_off", [False, True])
def test_accepted_raw_tsys_by_hand_and_membership(tmp_path, records, on_off):
    # The true 1000 K reading requires an override. The negative reading on the
    # same BBC has an identical processed value and belongs to a discarded pair.
    temperatures = [(21, 1000), (23, 24), (25, -7), (29, 35), (30, 30), (32, 46)]
    path = synthetic_archive(tmp_path / "slots.tar.bz2", records + records[:2], {
        i: {15: f"TSYS 20 {right} {left} 20"} for i, (right, left) in enumerate(temperatures)
    })
    with reference_astronomy(load_manifest()):
        prepared = api.prepare_observation(ScanSet(path, on_off))
    recipe = plan(3, left=3, right=2, allow_grid_mismatch=True)
    recipe = replace(recipe, lhc=replace(recipe.lhc, accepted=(2, 0), max_tsys_k=1000),
                     rhc=replace(recipe.rhc, accepted=(1,)))
    direct = api.reduce_observation(prepared, recipe).product
    rows = []
    for pol, hand in (("LHC", recipe.lhc), ("RHC", recipe.rhc)):
        contributions = [api.reduce_scan(prepared, hand.bbc_slot, hand.scans[i]).contribution
                         for i in hand.accepted]
        stack = api.stack_scans(prepared, hand.bbc_slot, contributions, max_tsys_k=hand.max_tsys_k)
        rows.append(api.calibrate_final(api.finish_stack(stack, hand.final), pol, hand.calibration))
    staged = ReducedProduct(prepared.metadata, *rows, allow_grid_mismatch=True)
    assert direct.lhc.first_tsys_mk == 1_000_000
    for name, result in (("direct", direct), ("staged", staged)):
        dest = tmp_path / f"{name}.fits"
        write_reduced_fits(result, dest, producer_release=None)
        h = fits.getheader(dest, 1)
        assert (h["TSYS1"], h["TSYS2"]) == (275., 27.)
        assert "accepted" in h.comments["TSYS1"] and "accepted" in h.comments["TSYS2"]
        assert FitsSpectrum(str(dest)).tsys == 151.



def test_raw_writer_requires_verified_measurements(tmp_path, records):
    path = synthetic_archive(tmp_path / "input.tar.bz2", records, {
        i: {15: "TSYS 20 30 40 50"} for i in range(4)
    })
    product = api.reduce_observation(prepare(path), plan(2)).product
    obs = product.observation
    raw = obs.raw_provenance
    for provenance in (
        replace(raw, original_tsys_k=()),
        replace(raw, tsys_substituted=()),
        replace(raw, tsys_substituted=((False, False, True, False), *raw.tsys_substituted[1:])),
        replace(raw, original_tsys_k=((20., 30., nan, 50.), *raw.original_tsys_k[1:])),
    ):
        invalid = ReducedProduct(replace(obs, raw_provenance=provenance), product.lhc, product.rhc)
        with pytest.raises(ValueError, match="Tsys"):
            write_reduced_fits(invalid, tmp_path / "invalid.fits", producer_release=None)
        assert not (tmp_path / "invalid.fits").exists()

    left = product.lhc
    unbound = type(left)(left.spectrum, left.grid, bbc_slot=left.bbc_slot,
                         systemic_kms=left.systemic_kms, first_tsys_mk=left.first_tsys_mk)
    with pytest.raises(ValueError, match="accepted pair membership"):
        write_reduced_fits(ReducedProduct(obs, unbound, product.rhc),
                           tmp_path / "missing.fits", producer_release=None)
    assert not (tmp_path / "missing.fits").exists()
