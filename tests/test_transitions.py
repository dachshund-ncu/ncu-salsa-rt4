"""Registry validation and numerical independence of FITS identification."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from math import inf, nextafter

import pytest
from astropy.io import fits

from ncu_salsa_rt4 import FitsSpectrum, MatchKind, load_transition_registry
from ncu_salsa_rt4.reduced_fits import FitsSerializationProfile, build_reduced_fits, write_reduced_fits
from ncu_salsa_rt4.reduced_product import (
    ProductPolarization, ReducedProduct, SuppliedPolarization, SuppliedSpectralProduct,
)
from ncu_salsa_rt4.reduction import reduction_grid
from .reference.ssddr.test_calibration_products import sample_product


# Independent PI acceptance values, in Hz. Keep the two rounded exOH labels.
@pytest.mark.parametrize("identifier,label,nominal,lower,upper", [
    ("hi_1420", "HI 1420", 1420405751, 1419405751, 1421405751),
    ("oh_1612", "OH 1612", 1612231010, 1611231010, 1613231010),
    ("oh_1665", "OH 1665", 1665401840, 1664901840, 1665901840),
    ("oh_1667", "OH 1667", 1667359030, 1666859030, 1667859030),
    ("oh_1720", "OH 1720", 1720529980, 1719529980, 1721529980),
    ("h213co_4592", "H213CO 4592.976", 4592976000, 4592926000, 4593026000),
    ("h213co_4593", "H213CO 4593.098", 4593098000, 4593048000, 4593148000),
    ("exoh_4765", "exOH 4765", 4765562000, 4764562000, 4766562000),
    ("h2co_4829", "H2CO 4829.664", 4829664000, 4828664000, 4830664000),
    ("exoh_6017", "exOH 6017", 6016746000, 6015746000, 6017746000),
    ("exoh_6031", "exOH 6031", 6030747000, 6029747000, 6031747000),
    ("exoh_6035", "exOH 6035", 6035092000, 6034092000, 6036092000),
    ("exoh_6049", "exOH 6049", 6049084000, 6048084000, 6050084000),
    ("ch3oh_6668", "CH3OH 6668", 6668518000, 6652518000, 6684518000),
    ("ch3oh_12178", "CH3OH 12178", 12178595000, 12162595000, 12194595000),
    ("h2o_22235", "H2O 22235", 22235080000, 22219080000, 22251080000),
])
def test_identification_boundaries(identifier, label, nominal, lower, upper):
    registry = load_transition_registry()
    line = registry[identifier]
    assert registry.by_label(label) is line and line.bounds_hz == (lower, upper)
    match = registry.identify(nominal)
    assert match.kind is MatchKind.EXACT and match.transition is line
    assert match.nominal_hz == nominal and match.offset_hz == 0 and match.fits_label == label
    for endpoint, direction in ((lower, -1), (upper, 1)):
        # This sub-Hz difference disappears if converted to binary64 first.
        delta = Decimal("1e-12") * direction
        for hz in (endpoint, (nominal + endpoint) / 2, endpoint - delta):
            inside = registry.identify(hz)
            assert inside.transition is line and inside.kind is MatchKind.RANGE
            assert inside.offset_hz == float(hz) - nominal and inside.fits_label == label
        for hz in (endpoint + direction, nextafter(endpoint, direction * inf), endpoint + delta):
            missing = registry.identify(hz)
            assert missing.kind is MatchKind.UNKNOWN and missing.fits_label == "UNKNOWN"
            assert missing.offset_hz is missing.nominal_hz is missing.transition is None
            assert missing.frequency_hz == float(hz)


CONFIG = """schema_version: 1
registry_version: "test"
transitions:
  demo:
    molecule: TEST
    fits_label: TEST LINE
    rest_frequency_hz: 6668518000
    frequency_range_hz: [6668517999, 6668518001]
    aliases: [OLD]
    references: [lab]
    description: Test line
"""


@pytest.mark.parametrize("old,new,problem", [
    ("schema_version: 1", "schema_version: true", "schema_version"),
    ("schema_version: 1", "schema_version: 3", "schema_version"),
    ("demo:", "Bad-ID:", "ID"),
    ("demo:", "demo: {}\n  demo:", "Duplicate"),
    ("molecule: TEST", "molecule: A\n    molecule: B", "Duplicate"),
    ("molecule: TEST", "extra: TEST", "extra"),
    ("TEST LINE", "μ", "FITS"),
    ("TEST LINE", "UNKNOWN", "reserved"),
    ("6668518000", "true", "integer"),
    ("6668518000", "1.5", "integer"),
    ("6668518000", "0", "integer"),
    ("6668518000", ".nan", "integer"),
    ("6668517999, 6668518001", "3, 1", "contain"),
    ("6668517999, 6668518001", "1, 2", "contain"),
    ("6668517999, 6668518001", "1", "endpoints"),
    ("[OLD]", "[TEST LINE]", "duplicate"),
    ("[OLD]", "OLD", "list"),
    ("description: Test line", """description: test
  more: {molecule: TEST, fits_label: Line, rest_frequency_hz: 6668518001}""", "overlap"),
    ("description: Test line", """description: test
  more: {molecule: TEST, fits_label: OLD, rest_frequency_hz: 99}""", "duplicate"),
])
def test_invalid_registry(tmp_path, old, new, problem):
    path = tmp_path / "bad.yaml"
    path.write_text(CONFIG.replace(old, new))
    with pytest.raises(ValueError, match="bad.yaml.*" + problem):
        load_transition_registry(path)


def product_at(left, right, supplied):
    base = sample_product()
    rows = []
    for slot, (row, rest) in enumerate(((base.lhc, left), (base.rhc, right)), 1):
        grid = reduction_grid(rest, 4., 0., 64, on_off=True)
        if supplied:
            rows.append(SuppliedPolarization(row.spectrum.samples, grid.frequency_mhz, grid.velocity_kms,
                                              rest_mhz=rest, bbc_slot=slot, systemic_kms=0., amplitude_unit="K"))
        else:
            rows.append(ProductPolarization(row.spectrum, grid, bbc_slot=slot, systemic_kms=0.))
    if supplied:
        return SuppliedSpectralProduct(base.observation, *rows), FitsSerializationProfile.SSDDR_SUPPLIED
    return ReducedProduct(base.observation, *rows, allow_grid_mismatch=True), FitsSerializationProfile.STRICT


def test_explicit_snapshot_is_immutable_and_does_not_change_default(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(CONFIG)
    registry = load_transition_registry(path)
    path.write_text("# comment\n" + CONFIG)
    assert load_transition_registry(path).digest == registry.digest
    path.write_text(CONFIG.replace("TEST LINE", "ALTERNATE"))
    other = load_transition_registry(path)
    assert other.digest != registry.digest and len(registry.digest) == 64
    assert registry.by_label("OLD") == registry["demo"]
    assert registry.by_label("old") is None
    with pytest.raises(FrozenInstanceError):
        registry["demo"].molecule = "other"
    with pytest.raises(KeyError):
        registry["ch3oh_6668"]
    with pytest.raises(ValueError, match="finite"):
        registry.identify(float("nan"))
    product, _ = product_at(6668.518001, 6668.518001, False)
    path.unlink()
    for snapshot, label in ((registry, "TEST LINE"), (other, "ALTERNATE"), (None, "CH3OH 6668")):
        with build_reduced_fits(product, producer_release=None, registry=snapshot) as hdus:
            header = hdus[1].header
            assert header["MOLECULE"] == label
            assert header["FREQ"] == 6668518001
            assert header["TRNSHA"] == (snapshot or load_transition_registry()).digest
    with pytest.raises(ValueError, match="settings.yaml"):
        load_transition_registry(path)
    bound = replace(product.observation, registry=registry)
    with pytest.raises(ValueError, match="Registry differs"):
        build_reduced_fits(ReducedProduct(bound, product.lhc, product.rhc), producer_release=None, registry=other)


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("rest,label,legacy", [
    (6668.518, "CH3OH 6668", "CH3OH 6668"),
    (6668.518070, "CH3OH 6668", "UNKNOWN"),
    (6668.519, "CH3OH 6668", "UNKNOWN"),
    (12178.594730, "CH3OH 12178", "UNKNOWN"),
    (12178.595, "CH3OH 12178", "UNKNOWN"),
    (12178.596, "CH3OH 12178", "UNKNOWN"),
    (22235.080, "H2O 22235", "H2O 22235"),
    (6030.747, "exOH 6031", "exOH 6031"),
    (6035.092, "exOH 6035", "exOH 6035"),
    (nextafter(6035.092, inf), "exOH 6035", "UNKNOWN"),
    (6030.800, "exOH 6031", "UNKNOWN"),
    (4592.976, "H213CO 4592.976", "UNKNOWN"),
    (4593.100, "H213CO 4593.098", "UNKNOWN"),
    (4829.664, "H2CO 4829.664", "UNKNOWN"),
    (nextafter(6668.518, inf), "CH3OH 6668", "UNKNOWN"),
    (2178.595, "UNKNOWN", "UNKNOWN"),
    (8888.125, "UNKNOWN", "UNKNOWN"),
])
def test_both_writer_profiles(tmp_path, supplied, rest, label, legacy):
    product, profile = product_at(rest, rest, supplied)
    paths = [tmp_path / "registry.fits", tmp_path / "legacy.fits"]
    write_reduced_fits(product, paths[0], producer_release=None, profile=profile)
    write_reduced_fits(product, paths[1], producer_release=None, profile=profile, label_policy="legacy")
    with fits.open(paths[0]) as new, fits.open(paths[1]) as old:
        new.verify("exception")
        h = new[1].header
        assert h["MOLECULE"] == label and old[1].header["MOLECULE"] == legacy
        assert h["RESTPOL"] == "unknown"
        assert not any(key.startswith(("RDECL", "RDECIS", "RCORR", "RCHANG", "RHDIFF")) for key in h)
        assert "RESTPOL" not in old[1].header and "TRNVER" not in old[1].header
        assert h["FREQ"] == h["FREQ1"] == h["FREQ2"] == h["RESTFRQ"] == rest * 1e6
        assert h["TRNCONF"] is False
        for key, value in old[1].header.items():
            if key != "MOLECULE":
                assert h[key] == value
        assert new[1].data.tobytes() == old[1].data.tobytes()
    a, b = [FitsSpectrum(str(path)) for path in paths]
    for field in ("velocity_table", "lhc_tab", "rhc_tab", "i_tab", "v_tab"):
        assert getattr(a, field).tobytes() == getattr(b, field).tobytes()


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("right,conflict", [(12178.595, True), (8888.125, True), (6668.519, False)])
def test_mixed_hands(supplied, right, conflict):
    product, profile = product_at(6668.518, right, supplied)
    with build_reduced_fits(product, producer_release=None, profile=profile) as hdus:
        h = hdus[1].header
        assert h["FREQ"] == h["FREQ1"] == 6668518000 and h["FREQ2"] == right * 1e6
        assert h["TRNCONF"] is conflict and h["GRIDMATCH"] is False
        assert h["MOLECULE"] == ("UNKNOWN" if right == 12178.595 else "CH3OH 6668")
        assert h["TRNID1"] == "ch3oh_6668"
        assert (h["TRNID2"] != h["TRNID1"]) is conflict
        if right == 8888.125:
            assert "LHC only" in h.comments["MOLECULE"]
        if conflict:
            assert "identifications differ" in str(h["HISTORY"])


def test_unidentified_lhc_cannot_inherit_rhc_label():
    product, _ = product_at(2178.595, 12178.595, False)
    with build_reduced_fits(product, producer_release=None) as hdus:
        h = hdus[1].header
        assert h["MOLECULE"] == h["TRNID1"] == "UNKNOWN"
        assert h["TRNCONF"] and h["TRNID2"] == "ch3oh_12178"
        assert h["FREQ"] == 2178595000


def test_overlapping_exports_keep_registry_snapshots_isolated(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "custom.yaml"
    path.write_text(CONFIG)
    custom = load_transition_registry(path)
    default = load_transition_registry()
    product, _ = product_at(6668.518, 6668.518, False)

    def label(registry):
        with build_reduced_fits(product, producer_release=None, registry=registry) as hdus:
            return hdus[1].header["MOLECULE"], hdus[1].header["TRNSHA"]

    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(executor.map(label, [custom, default] * 8))
    assert outputs == [("TEST LINE", custom.digest), ("CH3OH 6668", default.digest)] * 8


V2 = """schema_version: 2
registry_version: "test"
transitions:
  demo:
    molecule: TEST
    fits_label: TEST LINE
    reduction_frequency_hz: 6668518000
    identification_range_hz: [6668517900, 6668518100]
    correction_range_hz: [6668517999, 6668518003]
    laboratory_frequency_hz: 6668519200
    laboratory_uncertainty_hz: 800
    laboratory_reference: {authors: Test, year: 2000}
"""


@pytest.mark.parametrize("old,new", [
    ("schema_version: 2", "schema_version: 1"),
    ("schema_version: 2", "schema_version: 9"),
    ("TEST LINE", "UNKNOWN"),
    ("demo:", "demo: {}\n  demo:"),
    ("6668518000", ".inf"),
    ("6668519200", ".nan"),
    ("6668519200", "false"),
    ("800\n", "-1\n"),
    ("800\n", ".inf\n"),
    ("year: 2000", "extra: 1"),
    ("year: 2000", "year: 2001, year: 2000"),
    ("6668517999, 6668518003", "6668518001, 6668518003"),
    ("6668517999, 6668518003", "6668518003, 6668517999"),
    ("6668517999, 6668518003", "6668517800, 6668518003"),
    ("6668517999, 6668518003", "6668517999, 6668518200"),
    ("6668517999, 6668518003", "6668517999, .nan"),
    ("correction_range_hz", "typo"),
    ("reduction_frequency_hz", "identification_frequency_hz"),
    ("[6668517999, 6668518003]", "["),
    ("[6668517999, 6668518003]", "!!python/tuple [6668517999, 6668518003]"),
    ("demo:", """second:
    molecule: X
    fits_label: Other
    reduction_frequency_hz: 6668518004
    identification_range_hz: [6668518003, 6668518004]
    correction_range_hz: [6668518003, 6668518004]
  demo:"""),
])
def test_malformed_v2(tmp_path, old, new):
    path = tmp_path / "invalid.yaml"
    path.write_text(V2.replace(old, new))
    with pytest.raises(ValueError):
        load_transition_registry(path)


def test_packaged_snapshot_permissions_order_and_gaps():
    registry = load_transition_registry()
    assert registry is load_transition_registry()
    assert (registry.schema_version, registry.registry_version) == (2, "2.1")
    lines = registry.transitions
    assert len(lines) == 16
    assert [(t.id, t.correction_range_hz, t.reduction_frequency_hz)
            for t in lines if t.correction_range_hz] == [("ch3oh_6668", (6668516000, 6668520000), 6668518000)]
    reordered = replace(registry, transitions=tuple(reversed(lines)))
    assert reordered.digest == registry.digest
    for left, right in zip(lines, lines[1:]):
        low, high = left.bounds_hz[1], right.bounds_hz[0]
        assert low < high
        for hz in (low, low + 1, (low + high) / 2, high - 1, high):
            assert reordered.identify(hz) == registry.identify(hz)
            if low < hz < high:
                assert registry.identify(hz).kind is MatchKind.UNKNOWN


@pytest.mark.parametrize("lower,upper", [
    (6668518100, 6668518200),  # shared inclusive endpoint
    (6668518099, 6668518300),  # overlapping intervals
    (6668518050, None),        # exact-only entry inside an interval
])
def test_v2_identification_collisions(tmp_path, lower, upper):
    path = tmp_path / "overlap.yaml"
    extra = f"""  other:
    molecule: X
    fits_label: OTHER
    identification_frequency_hz: {lower}
"""
    if upper is not None:
        extra += f"    identification_range_hz: [{lower}, {upper}]\n"
    path.write_text(V2 + extra)
    with pytest.raises(ValueError, match="overlap for demo and other"):
        load_transition_registry(path)


def test_v1_cannot_grant_correction_permission(tmp_path):
    path = tmp_path / "v1.yaml"
    path.write_text(CONFIG + "    correction_range_hz: [6668517999, 6668518001]\n")
    with pytest.raises(ValueError, match="schema_version 1"):
        load_transition_registry(path)


def test_same_effective_settings_with_different_registry_cannot_share_bound_rows(tmp_path):
    from ncu_salsa_rt4.reduced_product import SelectionProvenance
    from ncu_salsa_rt4.scientific_contracts import RawMode, RawReductionProvenance

    path = tmp_path / "other.yaml"
    path.write_text(V2)
    a, b = load_transition_registry(), load_transition_registry(path)
    product = sample_product()
    raw = RawReductionProvenance(RawMode.ON_OFF, True, None, registry=a)
    observation = replace(product.observation, observation_id="test", raw_provenance=raw)
    selection = SelectionProvenance("test", 1, raw.rest_policy, (), (), b.digest)
    row = ProductPolarization(product.lhc.spectrum, product.lhc.grid, bbc_slot=1,
                              systemic_kms=product.lhc.systemic_kms, selection=selection)
    with pytest.raises(ValueError, match="registry"):
        ReducedProduct(observation, row, product.rhc)
