"""Read-only admission of the paired ScanSet data used by the SSDDR workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index
from os import fspath
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .observation import ObservationIdentity, _ArrayStorage
from .reduced_product import ProductObservation
from .reduction import ReductionGrid, reduction_grid
from .scientific_contracts import RawReductionProvenance

if TYPE_CHECKING:
    from .scan_set import ScanSet


def _borrow(array: np.ndarray) -> np.ndarray:
    return np.asarray(memoryview(array).toreadonly())


@dataclass(frozen=True, slots=True)
class RawScanMetadata:
    """One raw occurrence in archive order. INT preserves the raw header value."""

    index: int
    filename: str | None
    mjd: float
    utc: str
    int_header: float | None
    az_deg: float
    el_deg: float
    tsys_mk: tuple[float, ...]
    rest_mhz: tuple[float, ...]
    bandwidth_mhz: tuple[float, ...]
    systemic_kms: tuple[float, ...]
    hardware_ids: tuple[int, ...]
    lsr_kms: float | None
    barycentric_kms: float | None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedPair:
    """An adjacent-pair occurrence and its borrowed four BBC rows in file order."""

    observation_id: str
    index: int
    mjd: float
    members: tuple[RawScanMetadata, RawScanMetadata]
    _rows: np.ndarray = field(repr=False)

    def row(self, bbc_slot: int) -> np.ndarray:
        """Borrow one row using the one-based BBC slot."""
        slot = _bbc_index(bbc_slot)
        return self._rows[slot]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedBBC:
    """One-based BBC position, first-scan settings and the native working grid."""

    slot: int
    rest_mhz: float
    systemic_kms: float
    first_tsys_mk: float
    hardware_id: int | None
    _frequency: _ArrayStorage = field(repr=False)
    _velocity: _ArrayStorage = field(repr=False)

    @property
    def grid(self) -> ReductionGrid:
        return ReductionGrid(self.rest_mhz, self._frequency.values, self._velocity.values)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedObservation:
    identity: ObservationIdentity
    metadata: ProductObservation
    on_off: bool
    raw_provenance: RawReductionProvenance | None
    scans: tuple[RawScanMetadata, ...]
    pairs: tuple[PreparedPair, ...]
    bbcs: tuple[PreparedBBC, ...]

    def pair(self, pair_index: int) -> PreparedPair:
        pair_index = index(pair_index)
        if not 0 <= pair_index < len(self.pairs):
            raise ValueError("Pair index is outside the prepared observation.")
        return self.pairs[pair_index]

    def bbc(self, slot: int) -> PreparedBBC:
        return self.bbcs[_bbc_index(slot)]


@dataclass(frozen=True, slots=True, eq=False)
class ObservationDiagnostics:
    """Historical SSDDR observation diagnostics computed on request."""

    start_mjd: float
    scan_hours: np.ndarray
    pair_hours: np.ndarray
    zenith_deg: np.ndarray
    system_temperature_k: np.ndarray
    total_amplitude: np.ndarray


def _bbc_index(slot: int) -> int:
    slot = index(slot)
    if not 1 <= slot <= 4:
        raise ValueError("A BBC slot is a one-based index from 1 to 4.")
    return slot - 1


def _scan_metadata(i, scan) -> RawScanMetadata:
    filename = getattr(scan, "fname", None)
    return RawScanMetadata(
        i, Path(filename).name if filename is not None else None, scan.mjd, scan.isotime,
        getattr(scan, "INT", None), scan.AZ, scan.EL, tuple(scan.tsys),
        tuple(scan.rest), tuple(scan.bw), tuple(scan.vlsr), tuple(getattr(scan, "bbcnr", ())),
        getattr(scan, "lsrvel", None), getattr(scan, "baryvel", None),
    )


def prepare_observation(raw: ScanSet, *, integration_seconds: float | None = None) -> PreparedObservation:
    """Capture scalar metadata and borrow existing ScanSet pair rows without reprocessing RAW."""
    if not raw.mergedScans or len(raw.scans) != 2 * len(raw.mergedScans):
        raise ValueError("The observation must contain two raw scans per merged scan.")
    on_off = raw.isOnOff
    first = raw.scans[0]
    channels = first.NNch
    source_path = getattr(raw, "archive_filename", None)
    source_path = fspath(source_path) if source_path is not None else None
    filename = Path(source_path).name if source_path is not None else first.sourcename
    identity = ObservationIdentity.create(filename, source_path)
    scans = tuple(_scan_metadata(i, scan) for i, scan in enumerate(raw.scans))
    metadata = ProductObservation(
        first.sourcename, raw.mjd, first.isotime,
        (first.rah, first.ram, first.ras), (first.decd, first.decm, first.decs),
        first.AZ, first.EL, scans[0].lsr_kms, scans[0].barycentric_kms,
        integration_seconds=integration_seconds, observation_id=identity.observation_id,
    )
    if any(len(values) != 4 for values in (scans[0].rest_mhz, scans[0].bandwidth_mhz,
                                          scans[0].systemic_kms, scans[0].tsys_mk)):
        raise ValueError("The first raw scan must provide tuning and temperatures for all four BBCs.")
    bbcs = []
    for i, (rest, bw, velocity) in enumerate(zip(scans[0].rest_mhz, scans[0].bandwidth_mhz,
                                                 scans[0].systemic_kms, strict=True)):
        grid = reduction_grid(rest, bw, velocity, channels, on_off=on_off)
        hardware = scans[0].hardware_ids
        bbcs.append(PreparedBBC(i + 1, rest, velocity, scans[0].tsys_mk[i],
                                hardware[i] if i < len(hardware) else None,
                                _ArrayStorage.capture(grid.frequency_mhz), _ArrayStorage.capture(grid.velocity_kms)))
    pairs = []
    for i, pair in enumerate(raw.mergedScans):
        rows = np.asarray(pair.pols)
        if rows.shape != (4, channels) or rows.dtype.kind != "f":
            raise ValueError(f"Merged scan {i + 1} needs four floating-point rows of {channels} channels.")
        pairs.append(PreparedPair(identity.observation_id, i, pair.mjd, (scans[2 * i], scans[2 * i + 1]),
                                  _borrow(rows)))
    return PreparedObservation(identity, metadata, on_off, getattr(raw, "reduction_provenance", None),
                               scans, tuple(pairs), tuple(bbcs))


def observation_diagnostics(prepared: PreparedObservation) -> ObservationDiagnostics:
    """Use header times and the historical per-BBC scan amplitude diagnostic."""
    times = np.asarray([scan.mjd for scan in prepared.scans])
    start = times.min()
    pair_hours = np.asarray([pair.mjd for pair in prepared.pairs])
    pair_hours -= start
    pair_hours *= 24
    temperatures = np.asarray([
        [scan.tsys_mk[bbc.slot - 1] / 1000.0 for scan in prepared.scans] for bbc in prepared.bbcs
    ])
    amplitudes = []
    for bbc in prepared.bbcs:
        sums = []
        for pair in prepared.pairs:
            row = pair.row(bbc.slot)
            sums.append(np.sum(np.sqrt(row * row)))
        amplitudes.append(sums)
    return ObservationDiagnostics(
        start, _borrow((times - start) * 24.0), _borrow(pair_hours),
        _borrow(np.asarray([90.0 - scan.el_deg for scan in prepared.scans])),
        _borrow(temperatures), _borrow(np.asarray(amplitudes)),
    )
