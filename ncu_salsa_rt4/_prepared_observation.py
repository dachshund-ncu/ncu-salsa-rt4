"""Read-only admission of the paired ScanSet data used by the SSDDR workflow."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from operator import index
from os import fspath
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .observation import ObservationIdentity, _ArrayStorage
from .reduced_product import ProductObservation, TuningDifference
from .reduction import ReductionGrid, baseline_grid, grid_differences, reduction_grid
from .scientific_contracts import RawReductionProvenance, RestFrequencyPolicy, RestFrequencyRecord
from .transitions import TransitionRegistry, load_transition_registry
from .tsys import TsysCheck, TsysReading, rejection_reason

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
    rest_frequencies: tuple[RestFrequencyRecord, ...] = ()
    observing_mhz: tuple[float, ...] = ()
    freqa_mhz: tuple[float, ...] = ()
    bbcfr_mhz: tuple[float, ...] = ()
    declared_lo_mhz: tuple[float, ...] = ()
    polarizations: tuple[str, ...] = ()
    original_tsys_k: tuple[float, ...] = ()
    tsys_substituted: tuple[bool, ...] = ()

    def transition(self, slot_index: int, registry: TransitionRegistry):
        if self.rest_frequencies:
            return self.rest_frequencies[slot_index].identify(registry).transition
        return registry.identify(self.rest_mhz[slot_index] * 1e6).transition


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
    nominal_bandwidth_mhz: float

    @property
    def grid(self) -> ReductionGrid:
        return ReductionGrid(self.rest_mhz, self._frequency.values, self._velocity.values, self.nominal_bandwidth_mhz)

    @property
    def fit_velocity_kms(self) -> np.ndarray:
        """Historical polynomial coordinates, never for interval selection or display."""
        return baseline_grid(self.rest_mhz, self.nominal_bandwidth_mhz, self.systemic_kms,
                             self._velocity.size).velocity_kms


@dataclass(frozen=True, slots=True, eq=False)
class PreparedObservation:
    identity: ObservationIdentity
    metadata: ProductObservation
    on_off: bool
    raw_provenance: RawReductionProvenance | None
    scans: tuple[RawScanMetadata, ...]
    pairs: tuple[PreparedPair, ...]
    bbcs: tuple[PreparedBBC, ...]

    @property
    def rest_policy(self) -> RestFrequencyPolicy | None:
        return self.raw_provenance.rest_policy if self.raw_provenance else None

    @property
    def registry(self) -> TransitionRegistry | None:
        return self.metadata.registry

    @property
    def raw_tsys_k(self) -> np.ndarray:
        """Original K by slot and scan. Processed-only adapters retain their display values."""
        return _borrow(np.asarray([s.original_tsys_k or tuple(x / 1000 for x in s.tsys_mk)
                                   for s in self.scans]).T)

    def check_tsys(self, pair_index: int, bbc_slot: int, *,
                   max_tsys_k: float | None = None) -> tuple[TsysCheck, TsysCheck]:
        """Evaluate both raw members against their own slot's bound REST identity."""
        i = _bbc_index(bbc_slot)
        registry = self.registry or load_transition_registry()

        def check(scan):
            line = scan.transition(i, registry)
            if scan.original_tsys_k:
                value = scan.original_tsys_k[i]
                substituted = scan.tsys_substituted[i]
            else:
                # Legacy ScanSet adapters only expose processed mK.
                value = float(scan.tsys_mk[i]) / 1000
                substituted = value == 1000
            return TsysReading(scan.index, i + 1, value, substituted,
                               line.id if line else None).check(max_tsys_k)

        first, second = self.pair(pair_index).members
        return check(first), check(second)

    def require_tsys(self, pair_index: int, bbc_slot: int, *, max_tsys_k: float | None = None) -> None:
        # Pre-merged spectra supplied by legacy adapters have display metadata
        # only (including missing FITS Tsys). They are not RAW observations.
        # Never use this path for a ScanSet, even if a measurement is corrupt.
        if (self.raw_provenance is None
                and all(not s.original_tsys_k and np.isnan(s.tsys_mk[_bbc_index(bbc_slot)]) for s in self.scans)):
            import warnings
            warnings.warn("Supplied merged spectra lack RAW Tsys provenance. RAW admission is unavailable.",
                          UserWarning, stacklevel=2)
            return
        checks = self.check_tsys(pair_index, bbc_slot, max_tsys_k=max_tsys_k)
        if reason := rejection_reason(checks):
            raise ValueError(f"Pair {pair_index + 1} rejected. {reason}")

    def tuning_diagnostics(self, bbc_slot: int,
                           accepted: Iterable[int] | None = None) -> tuple[TuningDifference, ...]:
        """Compare selected pair members with scan zero before stacking, without filtering."""
        bbc = self.bbc(bbc_slot)
        pairs = self.pairs if accepted is None else (self.pair(i) for i in accepted)
        changes = []
        for pair in pairs:
            for scan in pair.members:
                difference = _compare_tuning(self, bbc, scan)
                if difference is not None:
                    changes.append(difference)
        return tuple(changes)

    def pair(self, pair_index: int) -> PreparedPair:
        pair_index = index(pair_index)
        if not 0 <= pair_index < len(self.pairs):
            raise ValueError("Pair index is outside the prepared observation.")
        return self.pairs[pair_index]

    def bbc(self, slot: int) -> PreparedBBC:
        return self.bbcs[_bbc_index(slot)]


def _compare_tuning(prepared: PreparedObservation, bbc: PreparedBBC,
                    scan: RawScanMetadata) -> TuningDifference | None:
    first = prepared.scans[0]
    i = bbc.slot - 1
    fields = []
    for name in ("rest_mhz", "bandwidth_mhz", "systemic_kms", "hardware_ids", "polarizations",
                  "observing_mhz", "freqa_mhz", "bbcfr_mhz", "declared_lo_mhz"):
        a, b = getattr(first, name), getattr(scan, name)
        if a[i:i + 1] != b[i:i + 1]:
            fields.append(name)
    # Doppler tuning uses LO and quarter-bandwidth from slot one even for other slots.
    if i and (first.declared_lo_mhz[:1] != scan.declared_lo_mhz[:1]
              or first.bandwidth_mhz[:1] != scan.bandwidth_mhz[:1]):
        fields.append("shared_lo")
    if first.rest_frequencies and scan.rest_frequencies:
        if first.rest_frequencies[i].declared_mhz != scan.rest_frequencies[i].declared_mhz:
            fields.append("declared_rest_mhz")
    if not fields:
        return None

    registry = prepared.metadata.registry or load_transition_registry()
    reference = first.transition(i, registry)
    current = scan.transition(i, registry)
    if current != reference:
        fields.append("transition")
    compatible = True
    if {"rest_mhz", "bandwidth_mhz", "systemic_kms"}.intersection(fields):
        try:
            grid = reduction_grid(scan.rest_mhz[i], scan.bandwidth_mhz[i], scan.systemic_kms[i],
                                  prepared.pairs[0].row(bbc.slot).size, on_off=prepared.on_off)
            compatible = grid_differences(bbc.grid, grid) is None
        except ValueError:
            compatible = None  # The later setting cannot define a working grid.
    possible_phase = (not prepared.on_off and scan.index % 2 == 1
                      and set(fields) <= {"observing_mhz", "freqa_mhz", "bbcfr_mhz",
                                          "declared_lo_mhz", "shared_lo"})
    return TuningDifference(scan.index, bbc.slot, tuple(fields), compatible,
                            reference.id if reference else None, current.id if current else None,
                            possible_phase)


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
        tuple(getattr(scan, "rest_frequencies", ())), tuple(getattr(scan, "freq", ())),
        tuple(getattr(scan, "freqa", ())), tuple(getattr(scan, "bbcfr", ())),
        tuple(getattr(scan, "declared_lo_mhz", ())), tuple(getattr(scan, "polnames", ())),
        tuple(getattr(scan, "original_tsys_k", ())), tuple(getattr(scan, "tsys_substituted", ())),
    )


def prepare_observation(raw: ScanSet, *, integration_seconds: float | None = None,
                        rest_policy: RestFrequencyPolicy | None = None,
                        registry: TransitionRegistry | None = None) -> PreparedObservation:
    """Capture scalar metadata and borrow existing ScanSet pair rows without reprocessing RAW."""
    provenance = getattr(raw, "reduction_provenance", None)
    if rest_policy is not None and (not provenance or
                                    provenance.rest_policy.canonical != RestFrequencyPolicy(rest_policy).canonical):
        raise ValueError("REST policy differs from RAW provenance. Load the archive again with the requested policy.")
    if registry is not None and not isinstance(registry, TransitionRegistry):
        raise TypeError("Supply a validated TransitionRegistry.")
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
    if provenance and provenance.registry is not None:
        if tuple(scan.rest_frequencies for scan in scans) != provenance.rest_frequencies or any(
            record.policy != provenance.rest_policy or record.registry_digest != provenance.registry.digest
            or scan.rest_mhz[record.bbc_slot - 1] != record.effective_mhz
            for scan in scans for record in scan.rest_frequencies
        ):
            raise ValueError("Scan settings differ from the original RAW REST policy or registry.")
    metadata = ProductObservation(
        first.sourcename, raw.mjd, first.isotime,
        (first.rah, first.ram, first.ras), (first.decd, first.decm, first.decs),
        first.AZ, first.EL, scans[0].lsr_kms, scans[0].barycentric_kms,
        integration_seconds=integration_seconds, observation_id=identity.observation_id,
        raw_provenance=provenance, registry=registry,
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
                                _ArrayStorage.capture(grid.frequency_mhz), _ArrayStorage.capture(grid.velocity_kms),
                                grid.nominal_bandwidth_mhz))
    pairs = []
    for i, pair in enumerate(raw.mergedScans):
        rows = np.asarray(pair.pols)
        if rows.shape != (4, channels) or rows.dtype.kind != "f":
            raise ValueError(f"Merged scan {i + 1} needs four floating-point rows of {channels} channels.")
        pairs.append(PreparedPair(identity.observation_id, i, pair.mjd, (scans[2 * i], scans[2 * i + 1]),
                                  _borrow(rows)))
    return PreparedObservation(identity, metadata, on_off, provenance,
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
