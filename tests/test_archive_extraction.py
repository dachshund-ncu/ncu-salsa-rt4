"""Path, budget and stream validation without astronomy setup."""

import bz2
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile

import pytest

from ncu_salsa_rt4 import ArchiveDecoderError, ArchiveLimitError, ArchiveLimits, ScanSet
from .test_input_validation import make_archive


@pytest.fixture(params=["auto", "stdlib", "indexed"])
def policy(request, monkeypatch):
    if request.param == "indexed":
        pytest.importorskip("indexed_bzip2")
    monkeypatch.setenv("SALSA_RAW_DECODER", request.param)
    return request.param


@pytest.fixture
def capture_parser(tmp_path, monkeypatch, policy):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    captured = []

    def read_scans(reader, paths):
        files = [Path(path) for path in paths]
        roots = {file.relative_to(scratch).parts[0] for file in files}
        assert len(roots) == 1
        root = scratch / roots.pop()
        captured.append([(file.relative_to(root), file.read_bytes()) for file in files])
        assert all(Path(path).is_file() for path in paths)
        return []  # No parsed scans in this extraction-only stub.

    # Stop at the parser boundary. The reduction and parser are covered by the science suite.
    monkeypatch.setattr(ScanSet, "read_scans_from_filenames", read_scans)
    monkeypatch.setattr(ScanSet, "_ScanSet__make_initial_settings", lambda reader: None)
    monkeypatch.setattr(ScanSet, "_ScanSet__process_data", lambda reader: None)
    yield captured
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("name", ["/absolute", "../sentinel", "nested/../scan", "C:/scan",
                                  r"C:\scan", r"nested\..\scan", r"\absolute"])
def test_unsafe_path_after_valid_members(tmp_path, capture_parser, name):
    sentinel = tmp_path / "sentinel"
    sentinel.write_bytes(b"untouched")
    path = make_archive(tmp_path / "bad.tar.bz2", [("one", b"1"), ("two", b"2"), (name, b"3")])
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        ScanSet(path)
    assert capture_parser == []
    assert sentinel.read_bytes() == b"untouched"


@pytest.mark.parametrize("names", [("nested/scan", "./nested//scan"),
                                   ("scan", "scan/child"), ("scan/child", "scan")])
def test_canonical_destination_collisions(tmp_path, capture_parser, names):
    path = make_archive(tmp_path / "bad.tar.bz2", [(name, b"sample") for name in names])
    with pytest.raises(ValueError, match="destination collision"):
        ScanSet(path)
    assert capture_parser == []


def test_parser_receives_normalized_paths_in_member_order(tmp_path, capture_parser):
    path = make_archive(tmp_path / "good.tar.bz2", [("./nested//second", b"2"), ("first/", b"1")])
    ScanSet(path)
    assert capture_parser == [[(Path("nested/second"), b"2"), (Path("first"), b"1")]]


def test_pax_path_override_is_validated(tmp_path, capture_parser):
    member = tarfile.TarInfo("safe")
    member.pax_headers = {"path": "../escaped"}
    path = make_archive(tmp_path / "bad.tar.bz2", [("one", b"1"), ("safe", member)])
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        ScanSet(path)
    assert capture_parser == []


@pytest.fixture
def budget_case(tmp_path):
    link = tarfile.TarInfo("ignored")
    link.type, link.linkname = tarfile.SYMTYPE, "second"
    path = make_archive(tmp_path / "budget.tar.bz2",
                        [("second", b"22"), ("ignored", link), ("first", b"1")])
    limits = ArchiveLimits(max_compressed_bytes=path.stat().st_size,
                           max_expanded_bytes=len(bz2.decompress(path.read_bytes())),
                           max_member_bytes=2, max_members=3, max_scans=2)
    return path, limits


@pytest.mark.parametrize("field", list(ArchiveLimits.__dataclass_fields__))
def test_budget_boundaries_and_same_process_recovery(budget_case, capture_parser, field):
    path, limits = budget_case
    restrictive = replace(limits, **{field: getattr(limits, field) - 1})
    with pytest.raises(ArchiveLimitError, match=field):
        ScanSet(path, archive_limits=restrictive)
    assert capture_parser == []
    ScanSet(path, archive_limits=limits)
    assert capture_parser == [[(Path("second"), b"22"), (Path("first"), b"1")]]


def test_size_and_count_checks_precede_extraction(tmp_path, monkeypatch, capture_parser):
    extracted = []
    original = tarfile.TarFile.extract

    def track(archive, member, *args, **kwargs):
        extracted.append(member.name)
        return original(archive, member, *args, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "extract", track)
    path = make_archive(tmp_path / "limits.tar.bz2", [("first", b"1"), ("large", b"22")])
    for limits in (ArchiveLimits(max_member_bytes=1), ArchiveLimits(max_members=1),
                   ArchiveLimits(max_scans=1)):
        with pytest.raises(ArchiveLimitError):
            ScanSet(path, archive_limits=limits)
        assert extracted == ["first"]
        extracted.clear()
    assert capture_parser == []


def test_limits_count_pax_extension_headers(tmp_path, capture_parser):
    name = "long" * 30
    path = make_archive(tmp_path / "pax.tar.bz2", [(name, b"1"), ("second", b"2")])
    with pytest.raises(ArchiveLimitError, match="max_members"):
        ScanSet(path, archive_limits=ArchiveLimits(max_members=2))
    with pytest.raises(ArchiveLimitError, match="max_member_bytes"):
        ScanSet(path, archive_limits=ArchiveLimits(max_member_bytes=10))
    ScanSet(path, archive_limits=ArchiveLimits(max_members=3))
    assert capture_parser == [[(Path(name), b"1"), (Path("second"), b"2")]]


def test_sparse_scans_are_bounded_by_logical_size(tmp_path, capture_parser):
    member = tarfile.TarInfo("sparse")
    member.size = 2
    member.pax_headers = {"GNU.sparse.map": "32768,2,32770,0,0,0", "GNU.sparse.realsize": "32770"}
    path = tmp_path / "sparse.tar.bz2"
    with tarfile.open(path, "w:bz2", format=tarfile.PAX_FORMAT) as archive:
        archive.addfile(member, BytesIO(b"ab"))
        archive.addfile(tarfile.TarInfo("second"))

    physical_size = len(bz2.decompress(path.read_bytes()))
    assert physical_size < 32770
    with pytest.raises(ArchiveLimitError, match="max_expanded_bytes"):
        ScanSet(path, archive_limits=ArchiveLimits(max_expanded_bytes=physical_size))
    with pytest.raises(ArchiveLimitError, match="max_member_bytes"):
        ScanSet(path, archive_limits=ArchiveLimits(max_member_bytes=32769))
    assert capture_parser == []
    ScanSet(path, archive_limits=ArchiveLimits(max_expanded_bytes=32770))
    assert capture_parser == [[(Path("sparse"), bytes(32768) + b"ab"), (Path("second"), b"")]]


def test_accepts_concatenated_bzip2_streams(tmp_path, capture_parser, policy):
    path = make_archive(tmp_path / "input.tar.bz2", [("first", b"1"), ("second", b"2")])
    raw = bz2.decompress(path.read_bytes())
    path.write_bytes(bz2.compress(raw[:700]) + bz2.compress(raw[700:]))
    if policy == "indexed":
        with pytest.raises(ArchiveDecoderError, match="concatenated"):
            ScanSet(path)
        assert not capture_parser
        return
    ScanSet(path)
    assert capture_parser == [[(Path("first"), b"1"), (Path("second"), b"2")]]


@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_invalid_limit_configuration(value):
    with pytest.raises(ValueError, match="max_members"):
        ArchiveLimits(max_members=value)


@pytest.mark.parametrize("damage", ["bad_header", "missing_end", "tar_trailer",
                                    "bzip2_trailer", "truncated_bzip2"])
def test_malformed_stream_after_two_scans(tmp_path, capture_parser, damage):
    raw = BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name in ("first", "second"):
            archive.addfile(tarfile.TarInfo(name))
    tar = bytearray(raw.getvalue())
    next_header = 2 * tarfile.BLOCKSIZE
    if damage == "bad_header":
        tar[next_header] = ord("X")
    elif damage == "missing_end":
        del tar[next_header:]
    elif damage == "tar_trailer":
        tar[-1] = ord("X")
    compressed = bz2.compress(tar)
    if damage == "truncated_bzip2":
        compressed = compressed[:-1]
    elif damage == "bzip2_trailer":
        compressed += b"invalid"
    path = tmp_path / "bad.tar.bz2"
    path.write_bytes(compressed)
    with pytest.raises(tarfile.ReadError):
        ScanSet(path)
    assert capture_parser == []


@pytest.mark.parametrize("damage", ["X", "partial_header", "block_crc", "stream_crc",
                                    "first_stream_crc", "second_stream_crc", "block_size"])
def test_strict_bzip2_integrity(tmp_path, capture_parser, damage):
    # Synthetic data large enough to exceed a falsely declared 100 kB block.
    path = make_archive(tmp_path / "input.tar.bz2", [("one", bytes(range(256)) * 600), ("two", b"2")])
    data = bytearray(path.read_bytes())
    if damage == "X":
        data += b"X"
    elif damage == "partial_header":
        data += b"BZh9"
    elif damage == "block_crc":
        data[10] ^= 1  # immediately after the four-byte header and six-byte block marker
    elif damage == "block_size":
        data[3] = ord("1")
    elif damage == "stream_crc":
        data[-2] ^= 1  # before any byte alignment padding
    else:
        raw = bz2.decompress(data)
        parts = [bytearray(bz2.compress(piece)) for piece in (raw[:700], raw[700:])]
        parts[int(damage == "second_stream_crc")][-2] ^= 1
        data = parts[0] + parts[1]
    path.write_bytes(data)
    with pytest.raises(tarfile.ReadError):
        ScanSet(path)
    assert capture_parser == []


def test_empty_streams_and_actual_compressed_bytes(tmp_path, capture_parser, monkeypatch, policy):
    from unittest.mock import Mock
    from ncu_salsa_rt4 import _raw_archive

    path = make_archive(tmp_path / "input.tar.bz2", [("first", b"1"), ("second", b"2")])
    data = bz2.compress(b"") + path.read_bytes() + bz2.compress(b"")
    path.write_bytes(data)
    # A size hint cannot replace the actual input counter.
    with monkeypatch.context() as m:
        fake_os = Mock(wraps=_raw_archive.os)
        fake_os.fstat.return_value.st_size = 1
        m.setattr(_raw_archive, "os", fake_os)
        with pytest.raises(ArchiveLimitError, match="max_compressed_bytes"):
            ScanSet(path, archive_limits=ArchiveLimits(max_compressed_bytes=len(data) - 1))
    if policy == "indexed":
        with pytest.raises(ArchiveDecoderError, match="concatenated"):
            ScanSet(path, archive_limits=ArchiveLimits(max_compressed_bytes=len(data)))
        return
    ScanSet(path, archive_limits=ArchiveLimits(max_compressed_bytes=len(data)))
    assert capture_parser == [[(Path("first"), b"1"), (Path("second"), b"2")]]


def test_interrupted_extraction_releases_scratch(tmp_path, capture_parser, monkeypatch):
    path = make_archive(tmp_path / "input.tar.bz2", [("one", b"1"), ("two", b"2")])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(tarfile.TarFile, "makefile", interrupt)
        with pytest.raises(KeyboardInterrupt):
            ScanSet(path)
    assert capture_parser == []
    assert not list((tmp_path / "scratch").iterdir())
    ScanSet(path)
    assert capture_parser == [[(Path("one"), b"1"), (Path("two"), b"2")]]
