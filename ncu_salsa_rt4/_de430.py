"""Worker-owned, read-only DE430 evaluation for explicitly initialized RAW.

Only the five type-2, frame-1 segments used by the historical Astropy
body chains are retained. No Astropy ScienceState changes. Access and
lazy mapping are serialized, and results own their storage.
"""

import atexit
from hashlib import file_digest
import os
from pathlib import Path
from threading import Lock
from traceback import clear_frames

import numpy as np

from .astronomy import _DE430_SHA256


class _KernelOwner:
    def __init__(self):
        self._lock = Lock()
        self._kernel = None
        self._segments = None
        self._path = None
        self._identity = None

    @staticmethod
    def _file_identity(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _open(self, path):
        from jplephem.daf import DAF
        from jplephem.spk import SPK

        # Validate the very file descriptor that will be mapped, not a
        # separate open of a potentially replaced pathname.
        source = path.open("rb")
        try:
            identity = self._file_identity(os.fstat(source.fileno()))
            if file_digest(source, "sha256").hexdigest() != _DE430_SHA256:
                raise ValueError("SHA-256 does not match the official NAIF DE430 kernel")
            if identity != self._file_identity(os.fstat(source.fileno())):
                raise ValueError("DE430 changed during verification")
            kernel = SPK(DAF(source))
            segments = tuple(kernel[key] for key in ((0, 3), (3, 399), (0, 10), (0, 5), (0, 6)))
            if any(segment.frame != 1 or segment.data_type != 2 for segment in segments):
                raise ValueError("Unexpected DE430 segment frame or type")
        except BaseException:
            source.close()
            raise
        self._kernel, self._segments, self._path = kernel, segments, path
        self._identity = identity

    def states(self, path, tdb):
        """Return (occurrence, state, xyz) in km and km/day; keep JD parts."""
        path = Path(path)
        with self._lock:
            try:
                identity = self._file_identity(path.stat())
            except OSError:
                self._close_locked()
                raise
            if self._path != path or self._identity != identity:
                self._close_locked()
                self._open(path)
            emb, earth, sun, jupiter, saturn = self._segments
            jd1, jd2 = tdb.jd1, tdb.jd2
            # Earth = SSB -> Earth-Moon barycenter -> Earth. The other
            # bodies use the same single SSB chain as Astropy.
            try:
                p1, v1 = emb.compute_and_differentiate(jd1, jd2)
                p2, v2 = earth.compute_and_differentiate(jd1, jd2)
                return np.stack((p1 + p2, v1 + v2, sun.compute(jd1, jd2),
                                 jupiter.compute(jd1, jd2), saturn.compute(jd1, jd2))).transpose(2, 0, 1)
            except BaseException as exc:
                # A retained jplephem exception can otherwise keep a view of
                # mapped coefficients alive through unwound generator frames,
                # even after SPK.close(). Preserve exception type, message and
                # traceback locations, but release those dead frame locals.
                clear_frames(exc.__traceback__)
                raise

    def _close_locked(self):
        if self._kernel is not None:
            self._kernel.close()
        self._kernel = self._segments = self._path = self._identity = None

    def close(self):
        with self._lock:
            self._close_locked()

    def _before_fork(self):
        # Only single-threaded pre-fork is a supported deployment. Close
        # in the parent BEFORE fork, so neither fd nor mapping is inherited.
        self._lock.acquire()
        try:
            self._close_locked()
        except BaseException:
            self._lock.release()
            raise

    def _after_fork(self):
        self._lock.release()


_owner = _KernelOwner()
atexit.register(_owner.close)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_owner._before_fork,
                        after_in_parent=_owner._after_fork,
                        after_in_child=_owner._after_fork)


def close_kernel():
    """Release the resident kernel; the next explicit RAW load reopens it."""
    _owner.close()
