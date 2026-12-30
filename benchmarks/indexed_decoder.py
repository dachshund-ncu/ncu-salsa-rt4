"""RT4-095 candidate for isolated benchmarks, never enabled by an application.

The extension can seek or bypass a Python reader via fileno. Give it only a
bounded snapshot charged to the normal compressed-byte counter. All expanded
reads, TAR validation and extraction stay in _raw_archive.unpack_archive.
"""
import io
import re
import tarfile
from contextlib import contextmanager
from importlib.metadata import version
from unittest.mock import patch

from ncu_salsa_rt4 import _raw_archive as archive

_CAP = 16 * 1024**2
_STREAM = re.compile(b"BZh[1-9]")
_STANDARD = archive._Bzip2Reader


class _Replay:
    """Consume already counted bytes before continuing from the original reader."""

    def __init__(self, prefix, source):
        self.prefix = prefix
        self.source = source

    def read(self, size):
        return self.prefix.read(size) or self.source.read(size)


class _IndexedReader(io.RawIOBase):
    def __init__(self, source, decoder, threads):
        super().__init__()
        payload = io.BytesIO()
        while payload.tell() <= _CAP:
            part = source.read(min(archive._CHUNK_SIZE, _CAP + 1 - payload.tell()))
            if not part:
                break
            payload.write(part)
        self.length = payload.tell()
        payload.seek(0)
        # 2.1.0 does not enforce smaller declared block sizes. Its parallel
        # index can omit an empty final stream. Choose before decoding, even
        # on a false positive for a second stream header inside a block.
        data = payload.getvalue()
        self.indexed = (self.length <= _CAP and data.startswith(b"BZh9")
                        and not _STREAM.search(data, 4))
        self.reader = (decoder.IndexedBzip2FileRaw(payload, parallelization=threads)
                       if self.indexed else _STANDARD(_Replay(payload, source)))

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.indexed or not buffer:
            return self.reader.readinto(buffer)
        try:
            n = self.reader.readinto(buffer)
            if not n:
                # tell_compressed() may include bytes inspected AFTER the EOS.
                # Require the end of the actual EOS block, including its CRC
                # and byte padding, to coincide with the counted input length.
                offsets = sorted(self.reader.bz2reader.available_block_offsets())
                if (len(offsets) < 2 or offsets[-1] != 8 * self.length
                        or (offsets[-2] + 80 + 7) // 8 != self.length):
                    raise tarfile.ReadError("Invalid bzip2 stream termination")
            return n
        except (RuntimeError, ValueError, OSError, EOFError) as exc:
            raise tarfile.ReadError("Invalid bzip2 stream") from exc

    def close(self):
        if not self.closed and hasattr(self, "reader"):
            self.reader.close()
        super().close()


@contextmanager
def select(threads):
    """Select in a dedicated benchmark process before starting any jobs."""
    if type(threads) is not int or threads not in (0, 1, 2, 4, 8):
        raise ValueError("Use 0 for stdlib, or 1, 2, 4, 8 decoder threads")
    if threads:
        import indexed_bzip2
        if version("indexed-bzip2") != "2.1.0":
            raise RuntimeError("The audit requires indexed_bzip2 2.1.0")

        def factory(source):
            return _IndexedReader(source, indexed_bzip2, threads)
    else:
        factory = _STANDARD
    with patch.object(archive, "_Bzip2Reader", factory):
        yield
