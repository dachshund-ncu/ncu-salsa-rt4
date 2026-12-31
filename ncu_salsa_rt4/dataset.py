"""Native heterogeneous, immutable reduced-observation datasets.

Loading resolves paths/flags explicitly, decodes in bounded input order,
then stably sorts complete records. No rectangularization, resampling,
deduplication by MJD, or implicit flag lookup from the working directory.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Iterable, Iterator, TYPE_CHECKING

from ._fits_loading import effective_workers, ordered_decode, validate_workers
from ._fits_selection import ExcludedObservation, FitsLoadDiagnostics, select_inputs
from .noise import CLIPPED_NOISE, validate_fits_estimator
from .observation import AmplitudeUnitDiagnostics, NativeSpectrum, ObservationIdentity, _AxisPool

if TYPE_CHECKING:
    from .fits_cube import FitsCube
    from ._process_fits import FitsIngestionPool


# Two different scalar epochs establish that batching is useful. Leave
# at least two more inputs to amortize vector UTC and clipping setup.
_MIN_BATCH_FILES = 4
_SHORT_BLOCK = 16


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class SpectralDataset:
    """Snapshot of native records, sorted by MJD and preserving equal epochs."""

    records: tuple[NativeSpectrum, ...]
    excluded: tuple[ExcludedObservation, ...] = ()
    flagged_names: frozenset[str] = frozenset()
    loading_workers: int = 1
    _selection: FitsLoadDiagnostics | None = field(default=None, kw_only=True, repr=False)

    @property
    def load_diagnostics(self) -> FitsLoadDiagnostics:
        """Selection and original input indices in the current MJD order."""
        if self._selection is None:
            return FitsLoadDiagnostics.inherited(self.records, self.excluded, self.flagged_names)
        return replace(self._selection, loaded_indices=tuple(r.identity.input_index for r in self.records))

    def __post_init__(self):
        pool = _AxisPool()
        seen = set()
        records = []
        for record in self.records:
            if not isinstance(record, NativeSpectrum):
                raise TypeError("SpectralDataset requires NativeSpectrum records")
            if record.identity.observation_id in seen:
                raise ValueError("Observation IDs must be unique within a dataset")
            seen.add(record.identity.observation_id)
            axis = pool.intern(record.axis)
            records.append(record if axis is record.axis else replace(record, axis=axis))
        records.sort(key=lambda record: record.metadata.mjd)
        object.__setattr__(self, "records", tuple(records))
        object.__setattr__(self, "excluded", tuple(self.excluded))
        object.__setattr__(self, "flagged_names", frozenset(self.flagged_names))

    @classmethod
    def from_fits(cls, sources: Iterable = (), *, flagged_names: Iterable[str] | None = None,
                  flag_file: str | PathLike[str] | None = None, max_workers: int = 1,
                  process_pool: FitsIngestionPool | None = None,
                  noise_estimator: str = CLIPPED_NOISE) -> SpectralDataset:
        """Load paths or seekable streams. Flags explicitly exclude basenames.

        Supply only one of flagged_names and flag_file. None means omitted,
        [] is explicitly empty. Anonymous streams never match. A flagged
        stream sharing its basename with another input raises ValueError.
        No implicit flags file is read. The optional flag file is whitespace
        separated, with '#' comments; a missing explicit file is an error.
        Caller-owned streams remain open at EOF; any stream input disables
        parallelism, avoiding races between aliases. Path inputs may be
        decoded in parallel only with a verified reentrant fitsio backend.
        An explicit, entered FitsIngestionPool opts into spawned decoding
        with temporary bounded shards. It cannot be combined with threaded
        max_workers. Unsupported categories use the original serial path.
        Path contents and caller scientific configuration must remain stable
        for the transaction.
        """
        from .fits_spectrum import FitsSpectrum, _complete_utc, _complete_noise, _UTC_BLOCK
        from ._fits_metadata import _NativeDecode

        validate_workers(max_workers)
        validate_fits_estimator(noise_estimator)
        if process_pool is not None:
            from ._process_fits import FitsIngestionPool
            if not isinstance(process_pool, FitsIngestionPool):
                raise TypeError("process_pool must be a FitsIngestionPool")
            if max_workers != 1:
                raise ValueError("process_pool cannot be combined with threaded max_workers")
        admitted, indices, excluded, flags, info = select_inputs(
            sources, flagged_names, flag_file, absolute=True,
        )
        identities = [
            ObservationIdentity.create(FitsSpectrum._get_original_filename(source),
                                       source if isinstance(source, str) else None, index)
            for source, index in zip(admitted, indices, strict=True)
        ]
        publish = partial(cls, _selection=info)
        if process_pool is not None:
            parallel = process_pool._load(publish, admitted, identities, excluded, flags, noise_estimator)
            if parallel is not None:
                return parallel
        workers = effective_workers(admitted, max_workers)
        pool = _AxisPool()
        records = []
        context = _NativeDecode()
        # Keep the full working block for long series. Cap temporary
        # clipping arrays for the newly eligible short path transactions.
        block_size = _SHORT_BLOCK if len(admitted) < _UTC_BLOCK else _UTC_BLOCK
        allow_batch = workers == 1 and len(admitted) >= _MIN_BATCH_FILES and all(
            isinstance(path, str) for path in admitted
        )
        pending = []
        pending_bytes = 0

        def publish_block():
            if context.batch_utc:
                _complete_utc(pending)
                _complete_noise(pending)
            for spectrum in pending:
                records.append(spectrum._to_record(
                    identity=identities[len(records)], metadata_pool=context.metadata,
                    axis_pool=pool, verified_axis=spectrum._native_axis,
                ))
            pending.clear()

        def load(source):
            return FitsSpectrum._for_native(source, context, noise_estimator)

        try:
            with closing(ordered_decode(admitted, load, workers)) as decoded:
                for spectrum in decoded:
                    pending.append(spectrum)
                    if context.batch_utc:
                        # Bound transient native adapters even for wide tables.
                        pending_bytes += spectrum._decode_bytes
                    if not context.batch_utc or len(pending) == block_size or pending_bytes >= 4 * 1024**2:
                        publish_block()
                        pending_bytes = 0
                        # The scalar cache already handles repeated observations
                        # cheaply. Start batching only once the epoch varies.
                        if (allow_batch and not context.batch_utc and len(admitted) - len(records) >= 2
                                and spectrum.isotime != records[0].metadata.iso_time):
                            context.batch_utc = True
                if pending:
                    publish_block()
            return publish(tuple(records), excluded, flags, workers)
        finally:
            # Publication owns only the immutable record objects, never
            # the temporary sharing tables. Drop partial records even if
            # a caller retains the transaction's failure traceback.
            pending.clear()
            records.clear()
            pool.clear()
            context.close()


    @classmethod
    def from_directory(cls, directory: str | PathLike, *,
                       flagged_names: Iterable[str] | None = None,
                       flag_file: str | PathLike[str] | None = None, **options) -> SpectralDataset:
        """Read FITS in filename order with the explicit flags policy of from_fits.

        The directory supplies FITS only. No flag file is discovered.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        return cls.from_fits(sorted(directory.glob("*.[fF][iI][tT][sS]")),
                             flagged_names=flagged_names, flag_file=flag_file, **options)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[NativeSpectrum]:
        return iter(self.records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return SpectralDataset(self.records[index], self.excluded, self.flagged_names, self.loading_workers)
        return self.records[index]

    @property
    def unit_diagnostics(self) -> AmplitudeUnitDiagnostics:
        return AmplitudeUnitDiagnostics.from_declarations(
            unit for record in self.records for unit in (record.metadata.lhc_unit, record.metadata.rhc_unit)
        )

    @property
    def unique_axis_count(self) -> int:
        return len({id(record.axis) for record in self.records})

    @property
    def array_nbytes(self) -> int:
        """Retained numeric payload bytes, counting each exact shared axis once."""
        axes = {id(record.axis): record.axis for record in self.records}
        return sum(record.sample_nbytes for record in self.records) + sum(axis.nbytes for axis in axes.values())

    def to_fits_cube(self, *, strict: bool = False, writable: bool = True) -> FitsCube:
        """Writable copies or zero-copy read-only compatibility views."""
        from .fits_cube import FitsCube
        return FitsCube.from_dataset(self, strict=strict, writable=writable)
