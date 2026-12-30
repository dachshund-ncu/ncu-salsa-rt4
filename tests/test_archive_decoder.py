"""Backend selection, integrity and recovery on disposable archives."""

import bz2
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import tarfile

import pytest

from ncu_salsa_rt4 import ArchiveDecoder, ArchiveDecoderError, ArchiveLimitError, ArchiveLimits
from ncu_salsa_rt4 import _raw_decoder as decoder
from ncu_salsa_rt4._raw_archive import unpack_with_diagnostics as unpack
from .test_input_validation import make_archive


@pytest.fixture
def native():
    return pytest.importorskip("indexed_bzip2")


@pytest.fixture
def sample(tmp_path):
    return make_archive(tmp_path / "input", [("nested/one", b"first"), ("two", b"second")])


def contents(result):
    return [Path(p).read_bytes() for p in result[0]]


@pytest.mark.parametrize("policy,threads", [("unknown", 1), ("auto", True), ("auto", 0),
                                            ("stdlib", -1), ("indexed", 2.5)])
def test_invalid_config(policy, threads):
    with pytest.raises(ValueError):
        ArchiveDecoder(policy, threads)


def test_dependency_absent_or_incompatible(sample, tmp_path, monkeypatch):
    for i, module in enumerate((None, object())):
        monkeypatch.setitem(sys.modules, "indexed_bzip2", module)
        directory = tmp_path / str(i)
        with pytest.raises(ArchiveDecoderError, match="Use auto or stdlib"):
            unpack(sample, directory, ArchiveLimits(), decoder=ArchiveDecoder("indexed"))
        assert not directory.exists()
        result = unpack(sample, directory, ArchiveLimits(), decoder=ArchiveDecoder())
        assert contents(result) == [b"first", b"second"]
        assert result[1].backend == "stdlib" and result[1].fallback_reason


def test_defaults_and_worker_override(native, sample, tmp_path, monkeypatch):
    monkeypatch.delenv("SALSA_RAW_THREADS", raising=False)
    monkeypatch.delenv("SALSA_RAW_DECODER", raising=False)
    assert ArchiveDecoder.from_environment() == ArchiveDecoder("auto", 4)
    monkeypatch.setenv("SALSA_RAW_THREADS", "1")
    assert unpack(sample, tmp_path / "a", ArchiveLimits())[1] == decoder.DecoderDiagnostics(
        "auto", "indexed", 1, original_scan_count=2, retained_scan_count=2
    )
    monkeypatch.setenv("SALSA_RAW_DECODER", "stdlib")
    assert unpack(sample, tmp_path / "b", ArchiveLimits())[1].backend == "stdlib"
    monkeypatch.setenv("SALSA_RAW_THREADS", "invalid")
    with pytest.raises(ValueError, match="SALSA_RAW_THREADS"):
        unpack(sample, tmp_path / "c", ArchiveLimits())
    monkeypatch.setattr(decoder.os, "sched_getaffinity", lambda pid: {0}, raising=False)
    assert unpack(sample, tmp_path / "c", ArchiveLimits(), decoder=ArchiveDecoder("indexed"))[1].threads == 1


@pytest.mark.parametrize("variant", ["randomized", "level", "size", "concat"])
def test_preselection(native, sample, tmp_path, monkeypatch, variant):
    payload = bytearray(sample.read_bytes())
    original = bz2.decompress(payload)
    if variant == "randomized":
        # The short RLE block ends before the first randomisation toggle.
        payload[14] |= 128
    elif variant == "level":
        payload = bz2.compress(original, compresslevel=1)
    elif variant == "size":
        monkeypatch.setattr(decoder, "_BUFFER_LIMIT", 24)
    else:
        payload = bz2.compress(original[:700]) + bz2.compress(original[700:])
    assert bz2.decompress(payload) == original
    sample.write_bytes(payload)
    monkeypatch.setattr(native, "IndexedBzip2FileRaw", lambda *a, **k: pytest.fail("native decode"))
    with pytest.raises(ArchiveDecoderError):
        unpack(sample, tmp_path / "out", ArchiveLimits(), decoder=ArchiveDecoder("indexed"))
    result = unpack(sample, tmp_path / "out", ArchiveLimits(max_compressed_bytes=len(payload)),
                    decoder=ArchiveDecoder())
    assert result[1].backend == "stdlib" and result[1].fallback_reason
    assert contents(result) == [b"first", b"second"]


@pytest.mark.parametrize("count", (2, 3))
def test_retry_discards_partial_output_and_replays_counted_input(native, tmp_path, monkeypatch, count, recwarn):
    from ncu_salsa_rt4 import UnpairedScanWarning

    data = bytes(range(256)) * 2000
    members = [("a/one", b"1"), ("a/two", data), ("a/last", b"bad DAT")]
    sample = make_archive(tmp_path / "input", members[:count])
    limits = ArchiveLimits(sample.stat().st_size, len(bz2.decompress(sample.read_bytes())),
                           len(data), count, count)
    dest = tmp_path / "out"
    dest.mkdir()
    sentinel = dest / "existing"
    sentinel.write_bytes(b"keep")
    original = decoder._IndexedReader.readinto
    readers = []
    calls = []

    def interrupted(reader, buffer):
        if (dest / "a/two").exists():
            assert (dest / "a/one").read_bytes() == b"1"
            readers.append(reader)
            sample.write_bytes(b"replaced on disk")
            raise decoder._RandomizedBlock
        return original(reader, buffer)

    standard = decoder._Bzip2Reader

    def retry(source):
        assert readers[-1].closed
        assert list(dest.iterdir()) == [sentinel]
        calls.append(1)
        return standard(source)

    monkeypatch.setattr(decoder._IndexedReader, "readinto", interrupted)
    monkeypatch.setattr(decoder, "_Bzip2Reader", retry)
    result = unpack(sample, dest, limits, decoder=ArchiveDecoder())
    warnings = [w.message for w in recwarn if w.category is UnpairedScanWarning]
    assert [w.diagnostics for w in warnings] == ([result[1]] if count == 3 else [])
    assert not (dest / "a/last").exists()
    assert contents(result) == [b"1", data] and calls == [1]
    assert result[1].backend == "stdlib" and "randomized" in result[1].fallback_reason
    assert sentinel.read_bytes() == b"keep"


@pytest.mark.parametrize("policy", ["auto", "indexed"])
def test_native_compatibility_signal_and_limits(native, sample, tmp_path, monkeypatch, policy):
    class Historical:
        def __init__(self, source, parallelization):
            pass

        def readinto(self, buffer):
            raise ValueError("[BZip2 block header] deprecated isRandomized bit is not supported")

        def close(self):
            pass

    monkeypatch.setattr(native, "IndexedBzip2FileRaw", Historical)
    limits = ArchiveLimits(max_members=1)
    with pytest.raises(ArchiveDecoderError if policy == "indexed" else ArchiveLimitError):
        unpack(sample, tmp_path / "out", limits, decoder=ArchiveDecoder(policy))


@pytest.mark.parametrize("damage", ["crc", "stream_crc", "trailing", "cut", "tar", "limit",
                                    "cancel", "io", "unexpected"])
def test_no_retry_on_damage_or_interruption(native, tmp_path, sample, monkeypatch, damage):
    original = sample.read_bytes()
    payload = bytearray(original)
    expected = tarfile.ReadError
    limits = ArchiveLimits()
    with monkeypatch.context() as m:
        m.setattr(decoder, "_Bzip2Reader", lambda *a: pytest.fail("unexpected retry"))
        if damage in ("crc", "stream_crc"):
            payload[10 if damage == "crc" else -2] ^= 1
        elif damage == "trailing":
            payload += b"X"
        elif damage == "cut":
            del payload[-1:]
        elif damage == "tar":
            payload = bz2.compress(bz2.decompress(original) + b"unexpected")
        elif damage == "limit":
            limits = replace(limits, max_members=1)
            expected = ArchiveLimitError
        else:
            expected = {"cancel": KeyboardInterrupt, "io": OSError, "unexpected": RuntimeError}[damage]

            def interrupt(*args):
                raise expected("controlled")

            m.setattr(tarfile.TarFile, "makefile", interrupt)
        sample.write_bytes(payload)
        dest = tmp_path / "out"
        dest.mkdir()
        with pytest.raises(expected):
            unpack(sample, dest, limits, decoder=ArchiveDecoder())
        assert not list(dest.iterdir())
    sample.write_bytes(original)
    assert contents(unpack(sample, dest, ArchiveLimits(), decoder=ArchiveDecoder())) == [b"first", b"second"]


def test_concurrent_independent_choices(native, sample, tmp_path):
    def run(i):
        policy = ("auto", "indexed", "stdlib")[i % 3]
        config = ArchiveDecoder(policy, 1 + i % 2)
        result = unpack(sample, tmp_path / str(i), ArchiveLimits(), decoder=config)
        assert contents(result) == [b"first", b"second"]
        info = result[1]
        assert info.policy == policy and info.fallback_reason is None
        assert info.backend == ("stdlib" if policy == "stdlib" else "indexed")
        assert info.threads == (1 if policy == "stdlib" else decoder._parallelism(config.threads))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(16)))


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("case", ["historical", "crc", "cut"])
def test_second_block(native, tmp_path, threads, case):
    from io import BytesIO

    # Leave only a short tail in block two. The historical randomization
    # sequence never toggles a byte in this tail, so its original CRC is valid.
    body = (bytes(range(251)) * 3600)[:899900]
    sample = make_archive(tmp_path / "input", [("one", body), ("two", b"a")])
    data = bytearray(sample.read_bytes())
    with native.open(BytesIO(data), parallelization=1) as reference:
        raw = reference.read()
        _, second, _, _ = sorted(reference.available_block_offsets())
    if case == "cut":
        del data[-8:]
    else:
        bit = second + (80 if case == "historical" else 48)
        data[bit // 8] ^= 128 >> (bit % 8)
    sample.write_bytes(data)
    dest = tmp_path / "out"
    dest.mkdir()
    if case == "historical":
        assert bz2.decompress(data) == raw
        with pytest.raises(ArchiveDecoderError, match="randomized"):
            unpack(sample, dest, ArchiveLimits(), decoder=ArchiveDecoder("indexed", threads))
        assert not list(dest.iterdir())
        result = unpack(sample, dest, ArchiveLimits(), decoder=ArchiveDecoder("auto", threads))
        assert contents(result) == [body, b"a"]
        assert result[1].backend == "stdlib" and "randomized" in result[1].fallback_reason
    else:
        with pytest.raises(tarfile.ReadError):
            unpack(sample, dest, ArchiveLimits(), decoder=ArchiveDecoder("auto", threads))
        assert not list(dest.iterdir())
