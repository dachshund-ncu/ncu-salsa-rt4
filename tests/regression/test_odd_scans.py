"""Only complete pairs can enter any RAW scientific stage (RT4-104)."""

import tarfile
import warnings

import numpy as np
import pytest

from ncu_salsa_rt4 import (
    ArchiveDecoder, ArchiveLimitError, ArchiveLimits, RawMode, ScanLoadError,
    ScanSet, UnpairedScanWarning, programmatic as api,
)
from ncu_salsa_rt4._raw_archive import unpack_with_diagnostics
from ncu_salsa_rt4.observing_mode import (
    ModeOrigin, ModeRequest, detect_observing_mode, resolve_observing_mode,
)
from tests.test_input_validation import make_archive
from .odd import SOURCE, prefixes
from .switching import verify_product


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    return prefixes(tmp_path_factory.mktemp("prefixes"))


def opened(path, count, backend, compact, on):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UnpairedScanWarning)
        raw = ScanSet(path, decoder=ArchiveDecoder(backend), compact_memory=compact, on_off=on)
    info = raw.archive_diagnostics
    assert info.backend == backend
    assert info.original_scan_count == count
    assert info.retained_scan_count == raw.noOfScans == len(raw.scans) == count - count % 2
    assert len(raw.mergedScans) == count // 2
    messages = [w.message for w in caught if w.category is UnpairedScanWarning]
    if count % 2:
        assert [w.diagnostics for w in messages] == [info]
        assert info.discarded_scan_position == count
        assert info.discarded_scan_name == f"scans/{31-count:02d}.DAT"
        assert info.discarded_scan_name in str(messages[0]) and str(path.parent) not in str(messages[0])
    else:
        assert not messages and info.discarded_scan_position is info.discarded_scan_name is None
    return raw


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("count", (3, 29, 30))
@pytest.mark.parametrize("backend", ("stdlib", "indexed"))
@pytest.mark.parametrize("compact", (False, True))
@pytest.mark.parametrize("mode", list(ModeRequest))
def test_complete_prefix(archives, tmp_path, count, backend, compact, mode):
    if backend == "indexed":
        pytest.importorskip("indexed_bzip2")
    n = count // 2
    control = SOURCE if count == 30 else archives[2*n]
    expected = opened(control, 2*n, "stdlib", False, mode == ModeRequest.ON_OFF)
    actual = opened(archives[count], count, backend, compact, mode == ModeRequest.ON_OFF)
    assert actual.mjd == expected.mjd
    for a, b in zip(expected.scans, actual.scans, strict=True):
        assert a.isotime == b.isotime and a.mjd == b.mjd
        for key in ("baryvel", "lsrvel", "Vdop", "rotation_bins", "fsky", "fvideo",
                    "original_tsys_k", "tsys_substituted", "spectr_bbc_final"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    left, right = map(api.prepare_observation, (expected, actual))
    detection = detect_observing_mode(left)
    assert detection == detect_observing_mode(right)
    decision = resolve_observing_mode(mode, detection)
    if mode == ModeRequest.AUTO and n == 1:
        assert decision.origin == ModeOrigin.FALLBACK and decision.effective == RawMode.FREQUENCY_SWITCH
    assert (decision.effective == RawMode.ON_OFF) == left.on_off == right.on_off
    for slot in range(1, 5):
        for i in range(n):
            np.testing.assert_array_equal(left.pair(i).row(slot), right.pair(i).row(slot))
            assert left.check_tsys(i, slot) == right.check_tsys(i, slot)
    # Different final hand membership also tests the independent TSYS and RT4TUNE rows.
    accepted = tuple(range(n)), tuple(range(0, n, 2))
    products = []
    for tag, raw, obs in (("control", expected, left), ("candidate", actual, right)):
        out = tmp_path / (tag + ".fits")
        product, record = verify_product(raw, obs, accepted, out)
        products.append((product, record, out.read_bytes()))
    (p, x, first), (q, y, second) = products
    assert first == second and x.rms == y.rms
    for a, b in ((p.lhc, q.lhc), (p.rhc, q.rhc)):
        np.testing.assert_array_equal(a.spectrum.samples, b.spectrum.samples)
        np.testing.assert_array_equal(a.grid.frequency_mhz, b.grid.frequency_mhz)
        np.testing.assert_array_equal(a.grid.velocity_kms, b.grid.velocity_kms)


@pytest.mark.usefixtures("astronomy")
def test_only_final_dat_can_be_invalid(archives, tmp_path):
    with tarfile.open(archives[2]) as src:
        pair = [(m.name, src.extractfile(m).read()) for m in src if m.isfile()]
    bad = ("scans/invalid", b"malformed")
    with pytest.warns(UnpairedScanWarning):
        raw = ScanSet(make_archive(tmp_path / "last", [*pair, bad]))
    assert len(raw.mergedScans) == 1
    with pytest.raises(ValueError, match="odd number"):
        raw.merge_scans(raw.scans[:1])
    with pytest.warns(UnpairedScanWarning) as caught, pytest.raises(ScanLoadError) as error:
        ScanSet(make_archive(tmp_path / "inside", [pair[0], bad, pair[1]]))
    assert error.value.scan_name == bad[0]
    assert caught[0].message.diagnostics.discarded_scan_name == pair[1][0]


@pytest.mark.parametrize("damage", ["unsafe", "duplicate", "limit", "truncated", "crc", "tar"])
def test_discarded_member_still_validated(damage, tmp_path, recwarn):
    import bz2

    name = {"unsafe": "../last", "duplicate": "first"}.get(damage, "last")
    archive = make_archive(tmp_path / "input", [("first", b"a"), ("second", b"b"), (name, b"c")])
    data = archive.read_bytes()
    if damage == "truncated":
        archive.write_bytes(data[:-8])
    if damage == "crc":
        archive.write_bytes(data[:-3] + bytes([data[-3] ^ 1]) + data[-2:])
    if damage == "tar":
        archive.write_bytes(bz2.compress(bz2.decompress(data) + b"bad padding"))
    limits = ArchiveLimits(max_scans=2 if damage == "limit" else None)
    error = {"limit": ArchiveLimitError, "duplicate": ValueError, "unsafe": ValueError}
    root = tmp_path / "out"
    root.mkdir()
    with pytest.raises(error.get(damage, tarfile.ReadError)):
        unpack_with_diagnostics(archive, root, limits)
    assert not list(root.iterdir())
    assert not any(w.category is UnpairedScanWarning for w in recwarn)
