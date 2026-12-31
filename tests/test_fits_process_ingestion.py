"""Opt-in process FITS ingestion: scientific identity and transport ownership."""
from concurrent.futures.process import BrokenProcessPool
from dataclasses import fields, is_dataclass
from io import BytesIO
from pathlib import Path
from struct import pack
from unittest.mock import patch
import os
import pickle
import time
import warnings
import weakref

import numpy as np
import pytest
from astropy.io import fits
from werkzeug.datastructures import FileStorage

from ncu_salsa_rt4 import FitsIngestionPool, FitsLoadError, FitsSpectrum, SpectralDataset
from ncu_salsa_rt4 import _process_fits as transport

HISTORICAL = sorted((Path(__file__).resolve().parents[1] / "tests/data/fits_files").glob("*_AVR.fits"))
if not HISTORICAL:  # staged review tree; normal tracked tests take the path above
    HISTORICAL = sorted((Path.cwd() / "tests/data/fits_files").glob("*_AVR.fits"))
REAL = HISTORICAL[0]


def exact(v):
    if isinstance(v, np.generic):
        return type(v), v.dtype.str, v.tobytes()
    if type(v) is float:
        return float, pack("=d", v)
    if type(v) is complex:
        return complex, pack("=dd", v.real, v.imag)
    if isinstance(v, tuple):
        return tuple, tuple(map(exact, v))
    if is_dataclass(v):
        return type(v), tuple((f.name, exact(getattr(v, f.name))) for f in fields(v))
    return type(v), v


def assert_same(expected, candidate):
    assert len(expected) == len(candidate)
    assert expected.excluded == candidate.excluded
    assert expected.flagged_names == candidate.flagged_names
    assert expected.array_nbytes == candidate.array_nbytes
    assert expected.unique_axis_count == candidate.unique_axis_count
    assert len({r.identity.observation_id for r in candidate}) == len(candidate)
    for a, b in zip(expected, candidate, strict=True):
        assert (a.identity.input_index, a.identity.filename, a.identity.source_path) == (
            b.identity.input_index, b.identity.filename, b.identity.source_path
        )
        assert exact(a.metadata) == exact(b.metadata)
        assert exact(a.rms) == exact(b.rms)
        for x, y in zip((a.velocity, a.stokes_i, a.stokes_v, a.lhc, a.rhc),
                        (b.velocity, b.stokes_i, b.stokes_v, b.lhc, b.rhc), strict=True):
            assert x.dtype.str == y.dtype.str and x.shape == y.shape and x.tobytes() == y.tobytes()


def write_fits(path, fmt="E", n=512, date="2020-06-30T12:00:00", warnings_case=False, extra=False, marker=None):
    with fits.open(REAL) as original:
        h = original[1].header.copy()
    h["DATE-OBS"] = date
    h.append(("COMMENT", "first"))
    h.append(("HISTORY", "repeated"))
    h.append(("HISTORY", "repeated"))
    h["SIGNED0"] = -0.0
    h["BOOL"] = True
    h["TUNIT1"] = ""
    h["BUNIT"] = "K"
    if marker is not None:
        h["UNIQUE"] = marker
    dtype = {"E": np.float32, "D": np.float64, "J": np.int32, "I": np.int16}[fmt]
    x = (np.arange(n) % 101 - 50).astype(dtype)
    y = (-x).copy()
    if fmt in ("E", "D"):
        x[100], y[100] = -0.0, 0.0
        if warnings_case:
            x[101] = y[101] = np.finfo(dtype).max
    cols = [fits.Column(name="Pol 1", format=fmt, array=x),
            fits.Column(name="Pol 2", format=fmt, array=y)]
    if fmt == "J":
        h["TSCAL1"] = 0.125
        h["TZERO2"] = 12.0
    if extra:
        cols.append(fits.Column(name="Extra", format="E", array=x))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, header=h)]).writeto(path)
    return path


def warning_events(caught):
    return [(type(x.message), str(x.message), x.filename, x.lineno) for x in caught]


def worker_state():
    import sys
    return os.getpid(), "barycorrpy" in sys.modules, "ncu_salsa_rt4._de430" in sys.modules


def test_explicit_pool_api_order_flags_and_native_ownership(tmp_path):
    first = write_fits(tmp_path / "first.fits")
    second = write_fits(tmp_path / "second.fits", "D", 1024)
    third = write_fits(tmp_path / "scaled.fits", "J", 300)
    fourth = write_fits(tmp_path / "integer.fits", "I", 512)
    flagfile = tmp_path / "flags.txt"
    flagfile.write_text("integer.fits # excluded\n")
    paths = [first, second, first, third, fourth, first] * 16
    old = SpectralDataset.from_fits(paths, flag_file=flagfile)
    pool = FitsIngestionPool(2, chunk_size=8, scratch_dir=tmp_path)
    with pytest.raises(RuntimeError, match="entered"):
        SpectralDataset.from_fits(paths, process_pool=pool)
    with pool:
        with pytest.raises(ValueError, match="combined"):
            SpectralDataset.from_fits(paths, process_pool=pool, max_workers=2)
        ds = SpectralDataset.from_fits(paths, process_pool=pool, flag_file=flagfile)
        assert ds.loading_workers == 2
        assert_same(old, ds)
        assert ds.load_diagnostics == old.load_diagnostics
        repeat = [r for r in ds if r.identity.filename == first.name]
        assert len({id(r.metadata) for r in repeat}) == 1
        assert len({id(r.axis) for r in repeat}) == 1
        assert len({r.identity.observation_id for r in repeat}) == len(repeat)
        assert [r.identity.input_index for r in repeat] == sorted(r.identity.input_index for r in repeat)
        assert repeat[0].metadata is not next(r for r in old if r.identity.filename == first.name).metadata
        histories = [c for c in repeat[0].metadata.header_cards if c.keyword == "HISTORY" and c.value == "repeated"]
        assert len(histories) == 2 and histories[0] is histories[1]
        view = repeat[0].stokes_i
        expected = view.tobytes()
        borrowed = FitsSpectrum.from_record(repeat[0], writable=False)
        editable = FitsSpectrum.from_record(repeat[0], writable=True)
        assert np.shares_memory(view, borrowed.i_tab)
        assert not np.shares_memory(view, editable.i_tab)
        editable.i_tab[:] = 0
        assert view.tobytes() == expected
        with pytest.raises(ValueError):
            view.setflags(write=True)
        refs = [weakref.ref(ds), *(weakref.ref(r) for r in ds)]
        del ds, repeat, borrowed, editable
        assert all(r() is None for r in refs)
        assert view.tobytes() == expected
        pids = tuple(pool._executor._processes)
        assert all(not any(pool._executor.submit(worker_state).result()[1:]) for _ in range(4))
        assert not list(tmp_path.glob("salsa-fits-*"))
        newer = SpectralDataset.from_fits(paths, process_pool=pool, flag_file=flagfile)
        assert_same(old, newer)
    assert not list(tmp_path.glob("salsa-fits-*"))
    assert view.tobytes() == expected
    pool.close()
    with pytest.raises(RuntimeError, match="entered"):
        SpectralDataset.from_fits(paths, process_pool=pool)
    if Path("/proc").is_dir():
        assert all(not Path(f"/proc/{pid}").exists() for pid in pids)


@pytest.mark.parametrize("action", ["always", "ignore", "error", "default", "once"])
def test_warning_order_and_errors_with_original_caller_filters(tmp_path, action):
    good = write_fits(tmp_path / "good.fits")
    overflow = write_fits(tmp_path / "overflow.fits", warnings_case=True)
    dubious = write_fits(tmp_path / "future.fits", date="2100-01-01T00:00:00")
    paths = [good, overflow, dubious, overflow, good, dubious]
    with FitsIngestionPool(2, chunk_size=1, scratch_dir=tmp_path) as pool:
        def call(parallel):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter(action)
                try:
                    data = SpectralDataset.from_fits(paths, process_pool=pool if parallel else None)
                    return data, warning_events(caught), None
                except Warning as exc:
                    return None, warning_events(caught), (type(exc), str(exc))
        a, w, e = call(False)
        b, v, f = call(True)
        assert w == v and e == f
        if a is not None:
            assert_same(a, b)
            assert b.loading_workers == 1
        assert not list(tmp_path.glob("salsa-fits-*"))
        assert_same(SpectralDataset.from_fits([good]*8),
                    SpectralDataset.from_fits([good]*8, process_pool=pool))


def test_stream_and_unsupported_hdu_fallback(tmp_path):
    extra = write_fits(tmp_path / "extra.fits", extra=True)
    oversized = write_fits(tmp_path / "oversized.fits", n=4096)
    with FitsIngestionPool(2, chunk_size=8, chunk_bytes=64*1024, scratch_dir=tmp_path) as pool:
        for path in (extra, oversized):
            a = SpectralDataset.from_fits([path])
            b = SpectralDataset.from_fits([path], process_pool=pool)
            assert_same(a, b)
            assert b.loading_workers == 1
        first = BytesIO(REAL.read_bytes())
        last = BytesIO(REAL.read_bytes()); last.seek(11)
        bad = BytesIO(b"bad")
        with pytest.raises(FitsLoadError):
            SpectralDataset.from_fits([FileStorage(first, filename="first.fits"), bad, last], process_pool=pool)
        assert first.tell() == len(first.getvalue()) and bad.tell() == 3 and last.tell() == 11
        assert not first.closed and not bad.closed and not last.closed
        ds = SpectralDataset.from_fits([last, last], process_pool=pool)
        assert ds.loading_workers == 1 and last.tell() == len(last.getvalue())
        assert not list(tmp_path.glob("salsa-fits-*"))


def test_byte_budget_exhaustion_and_fresh_leap_table(tmp_path):
    import erfa
    a = write_fits(tmp_path / "a.fits", n=2048)
    b = write_fits(tmp_path / "b.fits", "D", 1024)
    paths = [a, b] * 24
    state = erfa.leap_seconds.get().copy()
    # 2 MiB actual cap forces prefix retries within one large ordered chunk.
    with FitsIngestionPool(2, chunk_size=48, chunk_bytes=2*1024**2, scratch_dir=tmp_path) as pool:
        baseline = SpectralDataset.from_fits(paths)
        sizes = []
        original_merge = transport._Merge.admit
        def admit(self, result, target, expected, capacity):
            _, size, metadata, entries = result
            sizes.append((size, sum(map(len, metadata)) + sum(map(len, entries)), len(entries)))
            return original_merge(self, result, target, expected, capacity)
        with patch.object(transport._Merge, "admit", admit):
            actual = SpectralDataset.from_fits(paths, process_pool=pool)
        assert_same(baseline, actual)
        assert len(sizes)>1 and sum(count for _, _, count in sizes)==len(paths)
        assert all(size<=2*1024**2 and metadata<=512*1024 for size, metadata, _ in sizes)
        try:
            erfa.leap_seconds.set(np.concatenate((state, np.array([(2020, 7, 38.)], dtype=state.dtype))))
            changed = SpectralDataset.from_fits(paths)
            new = SpectralDataset.from_fits(paths, process_pool=pool)
            assert_same(changed, new)
            assert changed[0].metadata.mjd != baseline[0].metadata.mjd
        finally:
            erfa.leap_seconds.set(state)
        assert not list(tmp_path.glob("salsa-fits-*"))


def test_parent_pool_exhaustion_preserves_per_occurrence_policy(tmp_path, monkeypatch):
    originals = [write_fits(tmp_path / f"record-{i}.fits", marker="x"*72+str(i)) for i in range(12)]
    paths = originals + originals[::-1]*3
    original = transport._MetadataPool.__init__
    def small(self, **kwargs):
        original(self, byte_budget=4096, entry_limit=32)
    monkeypatch.setattr(transport._MetadataPool, "__init__", small)
    a = SpectralDataset.from_fits(paths)
    with FitsIngestionPool(2, chunk_size=8, scratch_dir=tmp_path) as pool:
        b = SpectralDataset.from_fits(paths, process_pool=pool)
    assert_same(a, b)
    # A parent memo may not evade failed S.5D admission.
    assert len({id(r.metadata) for r in a}) == len({id(r.metadata) for r in b})
    assert len({id(r.metadata.header_cards) for r in a}) == len({id(r.metadata.header_cards) for r in b})


def test_ordered_malformed_and_publication_cancellation(tmp_path, monkeypatch):
    good = write_fits(tmp_path / "good.fits")
    invalid_date = write_fits(tmp_path / "date.fits", date="2024-02-31T00:00:00")
    bad = tmp_path / "bad.fits"; bad.write_bytes(b"bad")
    missing = tmp_path / "missing.fits"
    old = SpectralDataset.from_fits([good]*4)
    view = old[0].stokes_i
    old_bytes = view.tobytes()
    with FitsIngestionPool(2, chunk_size=4, scratch_dir=tmp_path) as pool:
        for invalid in (invalid_date, bad, missing):
            for index in (0, 7, 15):
                paths = [good]*16
                paths[index] = invalid
                with pytest.raises(FitsLoadError) as expected:
                    SpectralDataset.from_fits(paths)
                with pytest.raises(FitsLoadError) as actual:
                    SpectralDataset.from_fits(paths, process_pool=pool)
                assert str(actual.value) == str(expected.value)
                assert not list(tmp_path.glob("salsa-fits-*"))
                assert view.tobytes() == old_bytes
        paths = [good]*63 + [invalid_date, bad] + [good]*63
        with pytest.raises(FitsLoadError) as expected:
            SpectralDataset.from_fits(paths)
        with pytest.raises(FitsLoadError) as actual:
            SpectralDataset.from_fits(paths, process_pool=pool)
        assert str(actual.value) == str(expected.value)
        for failure in (RuntimeError("publication"), KeyboardInterrupt("cancel")):
            def abort(*args):
                raise failure
            with monkeypatch.context() as patcher:
                patcher.setattr(transport._Merge, "admit", abort)
                with pytest.raises(type(failure)):
                    SpectralDataset.from_fits([good]*32, process_pool=pool)
            assert not list(tmp_path.glob("salsa-fits-*"))
            assert_same(old, SpectralDataset.from_fits([good]*4, process_pool=pool))
        with monkeypatch.context() as patcher:
            patcher.setattr(SpectralDataset, "__post_init__", lambda self: (_ for _ in ()).throw(RuntimeError("publish")))
            with pytest.raises(RuntimeError, match="publish"):
                SpectralDataset.from_fits([good]*16, process_pool=pool)
        assert not list(tmp_path.glob("salsa-fits-*"))
        assert view.tobytes() == old_bytes


# Top-level functions are importable in spawn, intentionally terminate the
# worker at the specified stage. No production fault injection API.
def kill_decoding(items, target, capacity, state, noise_estimator):
    def abort(self, hdu):
        os._exit(31)
    transport._WorkerDecode.admit_hdu = abort
    return transport._decode_chunk(items, target, capacity, state, noise_estimator)


def kill_transport(items, target, capacity, state, noise_estimator):
    import builtins
    normal_open = builtins.open
    class PartialWriter:
        def __init__(self, file):
            self.file = file
        def __enter__(self): return self
        def __exit__(self, *_): self.file.close()
        def seek(self, *args): return self.file.seek(*args)
        def write(self, data):
            self.file.write(data[:min(len(data), 32)])
            self.file.flush()
            os._exit(32)
    def open_file(path, mode="r", *args, **kwargs):
        file = normal_open(path, mode, *args, **kwargs)
        return PartialWriter(file) if mode == "xb" else file
    transport.open = open_file
    return transport._decode_chunk(items, target, capacity, state, noise_estimator)


@pytest.mark.parametrize("failure", [kill_decoding, kill_transport])
def test_broken_worker_cleanup_and_new_pool(tmp_path, monkeypatch, failure):
    good = write_fits(tmp_path / "good.fits")
    old = SpectralDataset.from_fits([good]*16)
    with FitsIngestionPool(2, chunk_size=4, scratch_dir=tmp_path) as pool:
        pids = tuple(pool._executor._processes)
        with monkeypatch.context() as patcher:
            patcher.setattr(transport, "_decode_chunk", failure)
            with pytest.raises(BrokenProcessPool):
                SpectralDataset.from_fits([good]*16, process_pool=pool)
        assert not list(tmp_path.glob("salsa-fits-*"))
    if Path("/proc").is_dir():
        assert all(not Path(f"/proc/{pid}").exists() for pid in pids)
    with FitsIngestionPool(2, chunk_size=4, scratch_dir=tmp_path) as new:
        assert_same(old, SpectralDataset.from_fits([good]*16, process_pool=new))


def test_callback_mode_uses_caller_serial_decoder(tmp_path):
    overflow = write_fits(tmp_path / "overflow.fits", warnings_case=True)
    events = []
    def callback(message, flag):
        events.append((message, flag))
    old_call = np.geterrcall()
    old_state = np.seterr(over="call", invalid="call")
    np.seterrcall(callback)
    try:
        expected = SpectralDataset.from_fits([overflow, overflow])
        reference = events[:]
        events.clear()
        with FitsIngestionPool(2, chunk_size=1, scratch_dir=tmp_path) as pool:
            actual = SpectralDataset.from_fits([overflow, overflow], process_pool=pool)
        assert actual.loading_workers == 1 and events == reference and events
        assert_same(expected, actual)
    finally:
        np.seterr(**old_state)
        np.seterrcall(old_call)


_ORIGINAL_DECODE = transport._decode_chunk


def delayed_first_chunk(items, target, capacity, state, noise_estimator):
    if items[0][1].input_index == 0:
        time.sleep(0.1)
    return _ORIGINAL_DECODE(items, target, capacity, state, noise_estimator)


def test_out_of_order_completion_reports_first_input_error(tmp_path, monkeypatch):
    good = write_fits(tmp_path / "good.fits")
    date = write_fits(tmp_path / "date.fits", date="2024-02-31T00:00:00")
    bad = tmp_path / "bad.fits"; bad.write_bytes(b"bad")
    paths = [good]*63+[date,bad]+[good]*63
    with pytest.raises(FitsLoadError) as expected:
        SpectralDataset.from_fits(paths)
    with FitsIngestionPool(2, chunk_size=64, scratch_dir=tmp_path) as pool:
        arrivals = []
        original_submit = pool._executor.submit
        def submit(fn, items, *args):
            future = original_submit(fn, items, *args)
            future.add_done_callback(lambda f: arrivals.append(items[0][1].input_index))
            return future
        with monkeypatch.context() as patcher:
            patcher.setattr(transport, "_decode_chunk", delayed_first_chunk)
            patcher.setattr(pool._executor, "submit", submit)
            with pytest.raises(FitsLoadError) as actual:
                SpectralDataset.from_fits(paths, process_pool=pool)
        assert arrivals == [64, 0]
        assert str(actual.value) == str(expected.value)
        assert not list(tmp_path.glob("salsa-fits-*"))


@pytest.mark.parametrize("overlap", [False, True])
def test_corrupted_transport_offsets_are_rejected(tmp_path, monkeypatch, overlap):
    good = write_fits(tmp_path / "good.fits")
    original = transport._Merge.admit
    def corrupt(self, result, path, batch, cap):
        pid, size, metadata, entries = result
        ordinal, m, rms, axis, refs = pickle.loads(entries[0])
        bad_offset = axis[0] if overlap else size + 8
        refs = ((bad_offset, refs[0][1], refs[0][2]), *refs[1:])
        blob = pickle.dumps((ordinal, m, rms, axis, refs), protocol=5)
        return original(self, (pid, size, metadata, (blob, *entries[1:])), path, batch, cap)
    with FitsIngestionPool(2, chunk_size=4, scratch_dir=tmp_path) as pool:
        with monkeypatch.context() as patcher:
            patcher.setattr(transport._Merge, "admit", corrupt)
            with pytest.raises(ValueError, match="descriptor"):
                SpectralDataset.from_fits([good]*16, process_pool=pool)
        assert not list(tmp_path.glob("salsa-fits-*"))
        assert_same(SpectralDataset.from_fits([good]*16),
                    SpectralDataset.from_fits([good]*16, process_pool=pool))


def fail_warmup():
    raise RuntimeError("startup failure")


def test_startup_failure_closes_workers_and_allows_new_pool(monkeypatch, tmp_path):
    import multiprocessing
    before = {p.pid for p in multiprocessing.active_children()}
    pool = FitsIngestionPool(2, scratch_dir=tmp_path)
    with monkeypatch.context() as patcher:
        patcher.setattr(transport, "_warm_worker", fail_warmup)
        with pytest.raises(RuntimeError, match="startup failure"):
            with pool:
                pytest.fail("pool started after a failed warmup")
    assert {p.pid for p in multiprocessing.active_children()} <= before
    pool.close()
    with FitsIngestionPool(2, scratch_dir=tmp_path) as recovered:
        assert_same(SpectralDataset.from_fits([REAL]),
                    SpectralDataset.from_fits([REAL], process_pool=recovered))
