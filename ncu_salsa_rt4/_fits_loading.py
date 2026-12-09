"""Bounded, ordered FITS decoding and runtime backend safety checks."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import RLock

import fitsio

MAX_FITS_WORKERS = 32
_backend_lock = RLock()


def parallel_fits_supported() -> bool:
    """Query the CFITSIO instance used by fitsio, not a different system library."""
    try:
        return bool(fitsio.cfitsio_is_reentrant())
    except (AttributeError, RuntimeError, NotImplementedError):
        return False


def validate_workers(max_workers: int) -> None:
    if (isinstance(max_workers, bool) or not isinstance(max_workers, int)
            or not 1 <= max_workers <= MAX_FITS_WORKERS):
        raise ValueError(f"max_workers must be an integer in [1, {MAX_FITS_WORKERS}]")


def effective_workers(sources, max_workers: int) -> int:
    validate_workers(max_workers)
    # Streams can share the same mutable seek/read state (even through
    # separate wrappers). Never read them concurrently.
    if max_workers == 1 or not all(isinstance(source, str) for source in sources):
        return 1
    if not parallel_fits_supported():
        return 1
    return max(1, min(max_workers, len(sources)))


def ordered_decode(sources, loader, max_workers: int):
    """Yield in input order with at most max_workers submitted decodes.

    On failure pending work is cancelled and running decoders finish cleanup
    before the original exception propagates. No partial result is published.
    """
    workers = effective_workers(sources, max_workers)
    if workers == 1:
        yield from map(loader, sources)
        return
    iterator = iter(sources)
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="salsa-fits") as executor:
        try:
            for _ in range(workers):
                pending.append(executor.submit(loader, next(iterator)))
            for source in iterator:
                result = pending.popleft().result()
                yield result
                pending.append(executor.submit(loader, source))
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
