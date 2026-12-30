"""Per-archive bzip2 backend selection. No native imports until a RAW read."""

import bz2
from dataclasses import dataclass
import io
import os
import re
import tarfile


_CHUNK_SIZE = 64 * 1024
_BUFFER_LIMIT = 16 * 1024**2
_STREAM = re.compile(b"BZh[1-9]")
_RANDOMIZED = "[BZip2 block header] deprecated isRandomized bit is not supported"


@dataclass(frozen=True)
class ArchiveDecoder:
    """An explicit per-operation policy and maximum decoder parallelism."""

    policy: str = "auto"
    threads: int = 4

    def __post_init__(self):
        if self.policy not in ("auto", "indexed", "stdlib"):
            raise ValueError("Decoder policy must be auto, indexed or stdlib")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("Decoder threads must be a positive integer")

    @classmethod
    def from_environment(cls):
        try:
            threads = int(os.environ.get("SALSA_RAW_THREADS", "4"))
        except ValueError as exc:
            raise ValueError("SALSA_RAW_THREADS must be a positive integer") from exc
        return cls(os.environ.get("SALSA_RAW_DECODER", "auto"), threads)


@dataclass(frozen=True)
class DecoderDiagnostics:
    """Extraction details. Scan positions count regular files from one."""

    policy: str
    backend: str
    threads: int
    fallback_reason: str | None = None
    original_scan_count: int | None = None
    retained_scan_count: int | None = None
    discarded_scan_position: int | None = None
    discarded_scan_name: str | None = None


class ArchiveDecoderError(tarfile.ReadError):
    """The explicitly requested backend is not available for this archive."""


class _RandomizedBlock(Exception):
    """The native decoder encountered a historical randomized block."""


def _parallelism(requested):
    if requested == 1:
        return 1
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)))
    return min(requested, max(1, available))


class _Bzip2Reader(io.RawIOBase):
    """Decode bounded chunks and verify every bzip2 stream through its checksum."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.decoder = None
        self.pending = b""

    def readable(self):
        return True

    def readinto(self, buffer):
        if not buffer:
            return 0
        while True:
            if self.decoder is None:
                self.pending = self.pending or self.source.read(_CHUNK_SIZE)
                if not self.pending:
                    return 0
                self.decoder = bz2.BZ2Decompressor()
            if self.decoder.needs_input:
                self.pending = self.pending or self.source.read(_CHUNK_SIZE)
                if not self.pending:
                    raise tarfile.ReadError("Truncated bzip2 stream")

            try:
                data = self.decoder.decompress(self.pending, max_length=len(buffer))
            except OSError as exc:
                raise tarfile.ReadError("Invalid bzip2 stream") from exc
            self.pending = b""
            if self.decoder.eof:
                self.pending = self.decoder.unused_data
                self.decoder = None
            if data:
                buffer[:len(data)] = data
                return len(data)


class _Replay:
    """Continue streaming after a classified and already charged prefix."""

    def __init__(self, prefix, source):
        self.prefix = prefix
        self.source = source

    def read(self, size):
        return self.prefix.read(size) or self.source.read(size)


class _IndexedReader(io.RawIOBase):
    def __init__(self, module, payload, threads):
        super().__init__()
        # Keep the counted bytes independent of the extension's cursor and lifetime.
        self.payload = payload
        self.reader = module.IndexedBzip2FileRaw(io.BytesIO(payload), parallelization=threads)

    def readable(self):
        return True

    def readinto(self, buffer):
        if not buffer:
            return 0
        try:
            n = self.reader.readinto(buffer)
            if not n:
                # Native read-ahead can consume trailing garbage. Check the actual
                # 48-bit EOS marker and 32-bit stream CRC boundary with byte padding.
                offsets = sorted(self.reader.bz2reader.available_block_offsets())
                if (len(offsets) < 2 or offsets[-1] != 8 * len(self.payload)
                        or (offsets[-2] + 80 + 7) // 8 != len(self.payload)):
                    raise tarfile.ReadError("Invalid bzip2 stream termination")
            return n
        except (ValueError, RuntimeError, EOFError) as exc:
            if isinstance(exc, ValueError) and str(exc) == _RANDOMIZED:
                raise _RandomizedBlock from exc
            raise tarfile.ReadError(f"Invalid bzip2 stream: {exc}") from exc

    def close(self):
        if not self.closed and hasattr(self, "reader"):
            self.reader.close()
        super().close()


def standard_reader(source, config, reason=None):
    if config.policy == "indexed":
        raise ArchiveDecoderError(f"Cannot use indexed_bzip2: {reason}. Use auto or stdlib.")
    return _Bzip2Reader(source), DecoderDiagnostics(config.policy, "stdlib", 1, reason)


def _unsupported(payload):
    if len(payload) > _BUFFER_LIMIT:
        return "compressed input exceeds 16 MiB indexed buffer"
    if not payload.startswith(b"BZh9"):
        return "indexed decoding requires a BZh9 header"
    if _STREAM.search(payload, 4):
        return "possible concatenated bzip2 streams"
    if payload[4:10] == b"1AY&SY" and len(payload) > 14 and payload[14] & 128:
        return "historical randomized bzip2 block"
    return None


def select_reader(source, config):
    """Choose once before extraction. source is the compressed-byte counter."""
    if config.policy == "stdlib":
        return standard_reader(source, config)
    try:
        import indexed_bzip2
    except ImportError as exc:
        return standard_reader(source, config, f"indexed_bzip2 unavailable ({exc})")
    if getattr(indexed_bzip2, "__version__", None) != "2.1.0":
        return standard_reader(source, config, "install the validated indexed_bzip2 2.1.0")

    # The extension may seek or bypass a Python file via fileno. Never expose
    # the original descriptor. Charge the lookahead byte to the same budget.
    snapshot = io.BytesIO()
    while snapshot.tell() <= _BUFFER_LIMIT:
        part = source.read(min(_CHUNK_SIZE, _BUFFER_LIMIT + 1 - snapshot.tell()))
        if not part:
            break
        snapshot.write(part)
    payload = snapshot.getvalue()
    reason = _unsupported(payload)
    if reason:
        snapshot.seek(0)
        return standard_reader(_Replay(snapshot, source), config, reason)

    threads = _parallelism(config.threads)
    try:
        reader = _IndexedReader(indexed_bzip2, payload, threads)
    except (ValueError, RuntimeError, EOFError) as exc:
        if isinstance(exc, ValueError) and str(exc) == _RANDOMIZED:
            return standard_reader(io.BytesIO(payload), config, "historical randomized bzip2 block")
        raise tarfile.ReadError(f"Invalid bzip2 stream: {exc}") from exc
    return reader, DecoderDiagnostics(config.policy, "indexed", threads)
