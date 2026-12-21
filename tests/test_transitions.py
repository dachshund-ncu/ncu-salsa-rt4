"""Registry validation and numerical independence of FITS identification."""

from dataclasses import FrozenInstanceError, replace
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


@pytest.mark.parametrize("identifier, nominal, radius", [
    ("ch3oh_6668", 6668518000, 16000000),
    ("ch3oh_12178", 12178595000, 16000000),
    ("h2o_22235", 22235080000, 16000000),
    ("exoh_6031", 6030747000, 0),
    ("exoh_6035", 6035092000, 0),
])
def test_identification_boundaries(identifier, nominal, radius):
    registry = load_transition_registry()
    assert registry is load_transition_registry()
    assert len(registry.transitions) == 5
    match = registry.identify(nominal)
    assert match.kind is MatchKind.EXACT and match.transition is registry[identifier]
    assert match.nominal_hz == nominal and match.offset_hz == 0
    for direction in (-1, 1):
        endpoint = nominal + direction * radius
        edge = registry.identify(endpoint)
        assert edge.transition is match.transition and edge.offset_hz == direction * radius
        assert edge.kind is (MatchKind.RANGE if radius else MatchKind.EXACT)
        for outside in (endpoint + direction, nextafter(endpoint, direction * inf)):
            missing = registry.identify(outside)
            assert missing.kind is MatchKind.UNKNOWN and missing.fits_label == "UNKNOWN"
            assert missing.offset_hz is missing.nominal_hz is None
            assert missing.frequency_hz == outside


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
    ("schema_version: 1", "schema_version: 2", "schema_version"),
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
    (nextafter(6035.092, inf), "UNKNOWN", "UNKNOWN"),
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
        assert h["RESTPOL"] == "unknown" and "RDECL1" not in h
        assert h["FREQ"] == h["FREQ1"] == h["FREQ2"] == h["RESTFRQ"] == rest * 1e6
        assert h["TRNCONF"] is False
        for key, value in old[1].header.items():
            if key != "MOLECULE":
                assert h[key] == value
        assert new[1].data.tobytes() == old[1].data.tobytes()
    a, b = [FitsSpectrum(str(path)) for path in paths]
    assert a.velocity_table.tobytes() == b.velocity_table.tobytes()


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
