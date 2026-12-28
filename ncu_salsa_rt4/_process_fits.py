"""Explicitly owned spawned FITS decoding with bounded temporary shards.

Only the existing native decoder prepares scientific data. Shards are
transaction-local numerical transport; published records own immutable
bytes. No process-global pool, storage or astronomy initialization.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from os import getpid, stat, PathLike
from stat import S_ISREG
import pickle
import warnings

import numpy as np

from ._fits_loading import validate_workers
from ._fits_metadata import _MetadataPool, _NativeDecode
from .observation import (
    NativeSpectrum, NativeVelocityAxis, ObservationMetadata, _ArrayStorage,
    _AxisPool,
)

_MIB = 1024**2
_METADATA_FIELDS = tuple(f.name for f in fields(ObservationMetadata)
                         if f.name != "time_scale")
# CFITSIO's ordinary fixed-length real scalar table types. The decoder,
# not this transport admission check, validates their scientific meaning.
_REAL_TYPES = frozenset((11, 12, 20, 21, 30, 31, 40, 41, 42, 80, 81, 82))
_READY = None


class _SerialRequired(Exception):
    """An input or caller configuration needs the original serial path."""


def _integer(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _configuration():
    import erfa
    from astropy.time import conf

    error = np.geterr()
    if any(mode in ("call", "log") for mode in error.values()):
        raise _SerialRequired
    return erfa.leap_seconds.get().copy(), conf.use_fast_parser, error


def _same_config(state):
    try:
        table, parser, error = _configuration()
    except _SerialRequired:
        return False
    return (table.tobytes() == state[0].tobytes() and parser == state[1]
            and error == state[2])


def _apply_configuration(state):
    import erfa
    from astropy.time import conf

    table, parser, error = state
    if erfa.leap_seconds.get().tobytes() != table.tobytes():
        erfa.leap_seconds.set(table)
    conf.use_fast_parser = parser
    np.seterr(**error)


def _initialize(gate):
    global _READY
    _READY = gate
    # Import the same FITS-only decoder once per spawned worker.
    from .fits_spectrum import FitsSpectrum  # noqa: F401


def _warm_worker():
    _READY.wait(timeout=120)
    return getpid()


def _align(offset):
    return (offset + 7) & ~7


def _signature(path, budget, *, check_magic=True):
    """Conservatively admit ordinary, local, uncompressed regular files.

    CFITSIO extended filename syntax, compression and special files remain
    supported by the serial decoder. No new FITS validity/size rejection.
    """
    if not path.lower().endswith(".fits"):
        raise _SerialRequired
    s = stat(path)
    if not S_ISREG(s.st_mode) or s.st_size > budget:
        raise _SerialRequired
    if check_magic:
        with open(path, "rb") as file:
            if file.read(9) != b"SIMPLE  =":
                raise _SerialRequired
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class _WorkerDecode(_NativeDecode):
    """Only admission of transport scratch; never a second FITS decoder."""
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.file_size = 0

    def admit_hdu(self, hdu):
        info = hdu.get_info()
        # Before the authoritative reader materializes either headers or
        # the table: simple two scalar columns, bounded header and rows.
        # Any other shape/representation goes through the unchanged path.
        columns = info.get("colinfo", ())
        if (info.get("hdutype") != 2 or info.get("is_compressed_image")
                or len(columns) != 2
                or any(col.get("repeat") != 1 or col.get("type") not in _REAL_TYPES
                       or col.get("eqtype") not in _REAL_TYPES for col in columns)
                or not 0 <= info["header_start"] <= info["data_start"] <= info["data_end"] <= self.file_size
                or info["data_start"] - info["header_start"] > min(_MIB, self.capacity)
                or not 0 <= info["nrows"] * 40 + 40 <= self.capacity):
            raise _SerialRequired


def _decode_chunk(items, target, capacity, state, noise_estimator):
    """Decode a bounded ordered prefix into one exclusively owned shard.

    The numeric budget includes even repeated axes conservatively. The
    serialized metadata/descriptor budget is separate and bounded before
    appending another result. At most one additional decoded row is
    transient while deciding whether a prefix fits; the HDU guard bounds
    ordinary table/header scratch before reading it. No permanent cache.
    """
    from .fits_spectrum import FitsSpectrum

    context = _WorkerDecode(capacity)
    axis_pool = _AxisPool()
    axis_refs = {}
    metadata_ids = {}
    metadata = []
    encoded_metadata = []
    entries = []
    offset = numeric = descriptor_bytes = 0
    # At most a quarter of the numerical limit, with no accumulated
    # unbounded metadata pickle. The executor envelope adds O(chunk_size).
    descriptor_limit = capacity // 4
    try:
        with open(target, "xb") as file, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _apply_configuration(state)
            if caught:
                return None
            for path, identity in items:
                try:
                    signature = _signature(path, capacity)
                    context.file_size = signature[2]
                    spectrum = FitsSpectrum._for_native(path, context, noise_estimator)
                    record = spectrum._to_record(identity=identity, metadata_pool=context.metadata,
                                                 axis_pool=axis_pool, verified_axis=spectrum._native_axis)
                    del spectrum
                    if caught or _signature(path, capacity, check_magic=False) != signature:
                        return None
                    bound = record.sample_nbytes + record.axis.nbytes + 40
                    if numeric + bound > capacity:
                        if not entries:
                            return None
                        break

                    # Plan byte descriptors before writing; never send row
                    # payloads through IPC. Keep metadata objects alive so
                    # identity keys cannot be reused after object disposal.
                    meta_index = metadata_ids.get(id(record.metadata))
                    new_meta = meta_index is None
                    blob = b""
                    if new_meta:
                        meta_index = len(metadata)
                        blob = pickle.dumps(record.metadata, protocol=5)
                    axis = axis_refs.get(id(record.axis))
                    new_axis = axis is None
                    plan = []
                    end = offset

                    def plan_row(storage):
                        nonlocal end
                        start = _align(end)
                        end = start + len(storage.data)
                        plan.append((start, storage.data))
                        return start, len(storage.data), storage.dtype.str

                    if new_axis:
                        axis = plan_row(record.axis._storage)
                    rows = tuple(plan_row(row) for row in (record._i, record._v, record._lhc, record._rhc))
                    entry = pickle.dumps((identity.input_index, meta_index, record.rms, axis, rows), protocol=5)
                    if end > capacity or descriptor_bytes + len(blob) + len(entry) > descriptor_limit:
                        if not entries:
                            return None
                        break
                    if new_meta:
                        metadata_ids[id(record.metadata)] = meta_index
                        metadata.append(record.metadata)
                        encoded_metadata.append(blob)
                    if new_axis:
                        axis_refs[id(record.axis)] = axis
                    for start, data in plan:
                        file.seek(start)
                        if file.write(data) != len(data):
                            raise OSError("short FITS transport write")
                    offset = end
                    numeric += bound
                    descriptor_bytes += len(blob) + len(entry)
                    entries.append(entry)
                    del record, plan
                except Exception:
                    # Rerun the original serial transaction in the caller
                    # for data/admission errors and all warnings. Do not
                    # reproduce Python warning filters/registries in workers.
                    return None
        if not _same_config(state):
            return None
        return getpid(), offset, tuple(encoded_metadata), tuple(entries)
    finally:
        context.close()
        axis_pool.clear()


class _Merge:
    """Parent-only exact canonicalization, bounded by the S.5D pool policy."""
    def __init__(self):
        self.metadata = _MetadataPool()
        self.axes = _AxisPool()
        self.records = []

    def _canonical_metadata(self, metadata):
        values = {name: getattr(metadata, name) for name in _METADATA_FIELDS}
        cards = self.metadata.cards(
            {"name": c.keyword, "value": c.value, "comment": c.comment} for c in metadata.header_cards
        )
        values["header_cards"] = cards
        result, admitted = self.metadata.metadata(_admission_status=True, **values)
        # A sequence may fail its own admission even if a metadata entry
        # fits. Memoize only when both really belong to the parent pool;
        # otherwise follow per-occurrence admission, including exhaustion.
        shared_cards = self.metadata._sequences.get(tuple(map(id, cards))) is cards
        return result, admitted and shared_cards

    def admit(self, result, target, expected, capacity):
        pid, size, encoded_metadata, entries = result
        if (type(size) is not int or not 0 < size <= capacity
                or not 0 < len(entries) <= len(expected)
                or len(encoded_metadata) > len(entries)
                or sum(map(len, encoded_metadata)) + sum(map(len, entries)) > capacity // 4):
            raise ValueError("invalid FITS transport result")
        metadata = [pickle.loads(blob) for blob in encoded_metadata]
        meta_memo = {}
        axis_memo = {}
        end = 0
        try:
            with open(target, "rb") as file:
                def read(ref):
                    nonlocal end
                    offset, length, dtype_string = ref
                    dtype = np.dtype(dtype_string)
                    if (type(offset) is not int or type(length) is not int
                            or offset != _align(end) or length <= 0 or offset + length > size
                            or dtype.kind not in "iuf" or dtype.itemsize > 8 or length % dtype.itemsize):
                        raise ValueError("invalid FITS transport descriptor")
                    file.seek(offset)
                    data = file.read(length)
                    if len(data) != length:
                        raise ValueError("short FITS transport shard")
                    end = offset + length
                    return _ArrayStorage(dtype, data)

                for i, encoded in enumerate(entries):
                    ordinal, m, rms, axis_ref, row_refs = pickle.loads(encoded)
                    identity = expected[i][1]
                    if ordinal != identity.input_index or type(m) is not int or not 0 <= m < len(metadata) or len(row_refs) != 4:
                        raise ValueError("invalid FITS transport occurrence")
                    canonical = meta_memo.get(m)
                    if canonical is None:
                        canonical, shared = self._canonical_metadata(metadata[m])
                        if shared:
                            meta_memo[m] = canonical
                    axis = axis_memo.get(axis_ref)
                    if axis is None:
                        axis = self.axes.intern(NativeVelocityAxis(read(axis_ref)))
                        axis_memo[axis_ref] = axis
                    rows = tuple(read(ref) for ref in row_refs)
                    from .fits_spectrum import EDGE_CHANNELS
                    self.records.append(NativeSpectrum(identity, canonical, axis, rms, *rows, EDGE_CHANNELS))
                if end != size or file.read(1):
                    raise ValueError("invalid FITS transport size")
        finally:
            metadata.clear()
            meta_memo.clear()
            axis_memo.clear()
            canonical = axis = rows = rms = None
        return pid, len(entries)

    def close(self):
        self.records.clear()
        self.metadata.clear()
        self.axes.clear()


class FitsIngestionPool:
    """Caller-owned opt-in spawned process pool for native FITS ingestion.

    Use as a context manager and supply it as `process_pool` to
    SpectralDataset.from_fits. One active transaction per pool. Close and
    create a new pool after a broken worker. Worker imports are isolated
    from the parent's RAW astronomy state. The caller controls CPU and
    memory admission and native library thread limits; no global executor.

    Ordinary stable local FITS paths use bounded temporary numerical
    shards (default 16 MiB per in-flight chunk plus a descriptor budget).
    Streams, special/oversized input categories, warnings, data errors
    and unsupported caller configurations use the original serial path.
    No scientific correction or persistent prepared storage is introduced.
    """
    def __init__(self, max_workers=2, *, chunk_size=128, chunk_bytes=16 * _MIB,
                 scratch_dir: str | PathLike | None = None):
        validate_workers(max_workers)
        _integer("chunk_size", chunk_size, 1, 256)
        _integer("chunk_bytes", chunk_bytes, 64 * 1024, 64 * _MIB)
        self._workers = max_workers
        self._chunk = chunk_size
        self._capacity = chunk_bytes
        self._scratch_dir = scratch_dir
        self._owner = getpid()
        self._lock = Lock()
        self._executor = None
        self._closed = False

    @property
    def max_workers(self):
        return self._workers

    def _check_owner(self):
        if getpid() != self._owner:
            raise RuntimeError("FITS ingestion pool belongs to a different process")

    def __enter__(self):
        self._check_owner()
        with self._lock:
            if self._executor is not None or self._closed:
                raise RuntimeError("FITS ingestion pool cannot be entered twice")
            ctx = get_context("spawn")
            gate = ctx.Barrier(self._workers)
            executor = ProcessPoolExecutor(max_workers=self._workers, mp_context=ctx,
                                           initializer=_initialize, initargs=(gate,))
            try:
                futures = [executor.submit(_warm_worker) for _ in range(self._workers)]
                if len({f.result(timeout=120) for f in futures}) != self._workers:
                    raise RuntimeError("FITS ingestion workers did not all start")
            except BaseException:
                # Do not leave already-started workers waiting at the
                # startup rendezvous if startup is interrupted.
                gate.abort()
                executor.shutdown(wait=True, cancel_futures=True)
                self._closed = True
                raise
            self._executor = executor
        return self

    def close(self):
        self._check_owner()
        with self._lock:
            if self._executor is not None:
                try:
                    self._executor.shutdown(wait=True, cancel_futures=True)
                finally:
                    self._executor = None
            self._closed = True

    def __exit__(self, *_):
        self.close()

    def _load(self, cls, sources, identities, excluded, flags, noise_estimator):
        self._check_owner()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("FITS ingestion pool already has an active transaction")
        try:
            if self._executor is None or self._closed:
                raise RuntimeError("FITS ingestion pool must be entered before use")
            if not sources or not all(isinstance(source, str) for source in sources):
                return None
            try:
                state = _configuration()
            except _SerialRequired:
                return None
            return self._transaction(cls, sources, identities, excluded, flags, state, noise_estimator)
        finally:
            self._lock.release()

    def _transaction(self, cls, sources, identities, excluded, flags, state, noise_estimator):
        merge = _Merge()
        pending = deque()
        cursor = sequence = 0
        pids = set()
        # Own all paths before submission; no relying on worker destructors
        # for shard removal. No files or mapping survive publication.
        with TemporaryDirectory(prefix="salsa-fits-", dir=self._scratch_dir) as root:
            def submit(batch, front=False):
                nonlocal sequence
                path = Path(root) / f"chunk-{sequence}.bin"
                sequence += 1
                future = self._executor.submit(_decode_chunk, batch, path, self._capacity, state, noise_estimator)
                if front:
                    pending.appendleft((future, path, batch))
                else:
                    pending.append((future, path, batch))

            def fill():
                nonlocal cursor
                while len(pending) < self._workers and cursor < len(sources):
                    end = min(cursor + self._chunk, len(sources))
                    batch = list(zip(sources[cursor:end], identities[cursor:end], strict=True))
                    cursor = end
                    submit(batch)

            try:
                fill()
                while pending:
                    future, path, batch = pending[0]
                    result = future.result()
                    if result is None:
                        return None
                    pid, count = merge.admit(result, path, batch, self._capacity)
                    pids.add(pid)
                    rest = batch[count:]
                    pending.popleft()
                    path.unlink()
                    del result, future
                    if rest:
                        submit(rest, front=True)
                    fill()
                if not _same_config(state):
                    return None
                return cls(tuple(merge.records), tuple(excluded), frozenset(flags), len(pids))
            finally:
                for future, _, _ in pending:
                    future.cancel()
                # Running tasks must no longer own a file when the parent
                # removes its transaction directory, including exceptions.
                for future, _, _ in pending:
                    try:
                        future.result()
                    except BaseException:
                        pass
                pending.clear()
                merge.close()
                future = result = None
