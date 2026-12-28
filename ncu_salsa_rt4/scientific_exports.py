"""Explicit CSV/TSV scientific exports for the additive S.3 results.

Core numeric values stay unrounded. Desktop column prefixes and seven
decimal display precision are retained; native selection coordinates use
17 significant digits. Provenance extensions distinguish stored channel
RMS from propagated integration/epoch uncertainty.
"""
from __future__ import annotations

import json
import re
from collections.abc import Generator
from contextlib import closing
from dataclasses import asdict
from enum import StrEnum
from io import StringIO
from numbers import Integral
from os import PathLike

from .noise import CLIPPED_NOISE, POOLED_NOISE
from .observation import AmplitudeUnitDiagnostics, ObservationIdentity, UnitDeclaration
from .spectral_analysis import (
    POLARIZATIONS, ChannelInterval, CurveKind, CurveResult, FullNative,
    NearestVelocity, ObservationInfo, TimeAverageResult, VariabilityResult,
)

from ._export_records import csv_row, scalar_projection
from ._time_series_exports import TimeSeriesExportKind, TIME_SERIES_RESULTS, validate_kind, time_series_records
from .time_series_analysis import PreparedTimeSeries, PeriodogramResult, SpectralWindowResult, FoldedTimeSeries, PeriodicModel

ScientificResult = CurveResult | TimeAverageResult | VariabilityResult | PreparedTimeSeries | PeriodogramResult | SpectralWindowResult | FoldedTimeSeries | PeriodicModel

__all__ = ["VariabilityStatistic", "TimeSeriesExportKind", "serialize_result", "write_result",
           "iter_serialized_result"]

_identity_fields = scalar_projection(ObservationIdentity)
_declaration_fields = scalar_projection(UnitDeclaration)
_diagnostic_fields = scalar_projection(AmplitudeUnitDiagnostics)


class VariabilityStatistic(StrEnum):
    VI = "VI"
    FI = "FI"
    REDUCED_CHI_SQUARED = "chi2red"


def _number(value, *, exact=False) -> str:
    return format(float(value), ".17g" if exact else ".7f")


def _legacy_decimal_year(iso: str) -> float:
    """Desktop 2.10 export-only calendar label; never changes native MJD."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)Z?", iso)
    if match is None:
        return float("nan")
    year, month, day, hour, minute = map(int, match.groups()[:5])
    if not 1 <= month <= 12:
        return float("nan")
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    elapsed = sum(days[:month-1]) + (day + hour/24. + minute/24./60. + float(match[6])/24./3600.)
    return year + elapsed / (366.25 if leap else 365.25)


def _unit_label(d, integrated=False):
    label = d.label
    if label in ("mixed units", "uncertain units", "undeclared"):
        return ""
    return label + (" km/s" if integrated else "")


def _flux_headers(unit: str):
    names = [name for pol in POLARIZATIONS for name in (pol, pol + "_error")]
    return [f"{name} ({unit})" if unit else name for name in names]


def _metadata(info: ObservationInfo, diagnostics):
    m = info.metadata
    return {
        "observation_number": info.ordinal, "identity": _identity_fields(info.identity),
        "mjd": m.mjd, "iso_time": m.iso_time,
        "coordinate_policy": m.coordinate_policy, "time_scale": m.time_scale,
        **({"input_axis": asdict(m.input_axis)} if m.input_axis else {}),
        **({"axis_warning": m.axis_warning} if m.axis_warning else {}),
        "grid_diagnostics": m.polarization_grid_mismatches,
        "lhc_unit": _declaration_fields(m.lhc_unit), "rhc_unit": _declaration_fields(m.rhc_unit),
        "unit_diagnostics": _diagnostic_fields(diagnostics),
        **({"noise_estimator": info.noise_estimator, "noise_region_policy": info.noise_region_policy}
           if info.noise_estimator in (CLIPPED_NOISE, POOLED_NOISE) else {}),
    }


def _row_units(info: ObservationInfo, diagnostics, integrated: bool):
    m = info.metadata
    derived = _unit_label(diagnostics, integrated) or diagnostics.label
    def circular(declaration):
        return (declaration.effective + (" km/s" if integrated else "")
                if declaration.effective is not None else "undeclared")
    return [derived, derived, circular(m.lhc_unit), circular(m.rhc_unit)]


def _mode(selection):
    local = selection.local
    if isinstance(local, ChannelInterval):
        return "legacy_channels"
    if isinstance(local, NearestVelocity):
        return "nearest_velocity"
    if isinstance(local, FullNative):
        return "full_native"
    return "velocity_interval"


def _curve_records(result: CurveResult, delimiter, include_iso, legacy_integral):
    row_text = csv_row(delimiter)
    integrated = result.kind == CurveKind.INTEGRATED
    peak = result.kind == CurveKind.PEAK
    title = (["time_in_isoformat"] if include_iso else []) + ["MJD", "year"]
    if peak:
        title += ["V_central (km/s)"]
    title += _flux_headers(_unit_label(result.unit_diagnostics, integrated))
    if integrated:
        title += ["integration_mode", "requested_lower_km_s", "requested_upper_km_s",
                  "actual_lower_km_s", "actual_upper_km_s", "native_channel_count", "coverage"]
    else:
        title += ["observation_number", "observation_path", "selection_mode", "reference_epoch",
                  "reference_path", "reference_first_channel", "reference_last_channel",
                  "reference_or_requested_min (km/s)", "reference_or_requested_max (km/s)",
                  "native_first_channel", "native_last_channel", "native_channel_count",
                  "sampled_min (km/s)", "sampled_max (km/s)", "sampled_mean (km/s)", "coverage"]
    if integrated:
        title += ["observation_number", "observation_path", "native_first_channel", "native_last_channel"]
    if peak:
        title += ["peak_channels"]
    title += ["I_unit", "V_unit", "LHC_unit", "RHC_unit", "amplitude_unit_status",
              "observation_id", "reference_observation_id", "uncertainty_model",
              "algorithm_profile", "input_provenance"]
    model = result.uncertainty_model
    if integrated and not legacy_integral:
        title += ["requested_model", "effective_model", "smoothing", "model_reason"]
        title += [f"{pol}_{field}" for field in ("channel_rms", "independent_error", "hanning_error")
                  for pol in ("I", "V", "LHC", "RHC")]
    yield row_text(title)
    selection = result.selection
    reference = selection.reference
    channels = selection.reference_channels
    mode = _mode(selection)
    local_integration = isinstance(selection.local, (FullNative, ChannelInterval))
    reference_id = reference.identity.observation_id if reference else ""
    reference_fields = (reference.ordinal if reference else 0,
                        reference.identity.source_path or "" if reference else "",
                        channels.first if channels else 0, channels.last if channels else 0)
    metadata_json = json.JSONEncoder(default=str, ensure_ascii=False, separators=(",", ":")).encode
    last_iso = object()
    for row in result.rows:
        info, chosen = row.observation, row.selected
        iso = info.iso_time
        if iso != last_iso:
            year = _number(_legacy_decimal_year(iso))
            last_iso = iso
        out = ([iso] if include_iso else []) + [_number(info.mjd), year]
        if peak:
            out.append(_number(row.peak_velocity))
        rms = row.channel_rms
        errors = row.integration_uncertainty if integrated else (rms.i, rms.v, rms.lhc, rms.rhc)
        for value, error in zip(row.flux, errors):
            out += [_number(value), _number(error)]
        bounds = selection.physical_bounds or (chosen.minimum, chosen.maximum)
        actual = [_number(v, exact=True) for v in (chosen.minimum, chosen.maximum)]
        requested = [_number(v, exact=True) for v in bounds]
        path = info.identity.source_path or ""
        native = [chosen.first or 0, chosen.last or 0, chosen.count]
        if integrated:
            # Legacy/full selection requested bounds are each epoch's local
            # selected actual centers; explicit physical bounds remain fixed.
            if local_integration:
                requested = actual
            out += [mode, *requested, *actual, chosen.count, chosen.coverage,
                    info.ordinal, path, *native[:2]]
        else:
            out += [info.ordinal, path, mode, *reference_fields,
                    *requested, *native, *actual, _number(chosen.mean, exact=True), chosen.coverage]
        if peak:
            out.append(json.dumps(row.peak_channels))
        diagnostics = row.unit_diagnostics
        out += [*_row_units(info, diagnostics, integrated), diagnostics.label,
                info.identity.observation_id, reference_id,
                model, result.algorithm_profile,
                metadata_json(_metadata(info, diagnostics))]
        if integrated and not legacy_integral:
            choice = row.model_choice
            out += [choice.requested, choice.effective, choice.provenance, choice.reason]
            out += [_number(v, exact=True) for v in (rms.i, rms.v, rms.lhc, rms.rhc,
                    *row.independent_uncertainty, *row.hanning_uncertainty)]
        yield row_text(out)


def _spectrum_records(result: TimeAverageResult | VariabilityResult,
                    delimiter: str, statistic: VariabilityStatistic | None):
    # Desktop-compatible aggregate data columns; provenance is a comment
    # preamble, not a repeated per-channel copy of every input identity.
    meta = {"algorithm_profile": result.algorithm_profile,
            "unit_diagnostics": asdict(result.unit_diagnostics),
            "reference_axis_observation_id": result.observations[0].identity.observation_id}
    if isinstance(result, TimeAverageResult):
        meta["uncertainty_model"] = result.uncertainty_model
    else:
        if statistic is None:
            raise ValueError("Choose VI, FI or chi2red when exporting variability")
        statistic = VariabilityStatistic(statistic)
        meta.update(statistic=statistic, relative_error=result.relative_error,
                    flags="See VariabilityFlag; historical zeros may be invalid")
    yield "# analysis " + json.dumps(meta, ensure_ascii=False) + "\n"
    metadata_json = json.JSONEncoder(default=str, ensure_ascii=False).encode
    for info in result.observations:
        yield "# observation " + metadata_json(_metadata(info, info.unit_diagnostics)) + "\n"
    row_text = csv_row(delimiter)
    if isinstance(result, TimeAverageResult):
        yield row_text(["channel", "V_lsr (km/s)", *_flux_headers(_unit_label(result.unit_diagnostics))])
        rows = [result.flux.samples(p) for p in POLARIZATIONS]
        errors = tuple(map(_number, result.rms))
        for i, velocity in enumerate(result.axis.values):
            values = [x for row, error in zip(rows, errors) for x in (_number(row[i]), error)]
            yield row_text([_number(i+1), _number(velocity), *values])
    else:
        series = {VariabilityStatistic.VI: result.vi, VariabilityStatistic.FI: result.fi,
                  VariabilityStatistic.REDUCED_CHI_SQUARED: result.reduced_chi_squared}[statistic]
        yield row_text(["channel", "V_lsr (km/s)", *POLARIZATIONS,
                         *(p + "_flags" for p in POLARIZATIONS)])
        rows = [series.samples(p) for p in POLARIZATIONS]
        flags = [result.flags.samples(p) for p in POLARIZATIONS]
        for i, velocity in enumerate(result.axis.values):
            yield row_text([_number(i+1), _number(velocity), *(_number(row[i]) for row in rows),
                             *(int(row[i]) for row in flags)])


def _records(result, delimiter, include_iso, statistic, time_series_kind=None, legacy_integral=False):
    if delimiter not in (",", "\t"):
        raise ValueError("Use comma CSV or tab TSV")
    if isinstance(result, TIME_SERIES_RESULTS):
        if statistic is not None:
            raise ValueError("Variability statistic is not applicable to time-series results")
        yield from time_series_records(result, delimiter, include_iso, time_series_kind)
        return
    if time_series_kind is not None:
        raise ValueError("Time-series export kind is not applicable to this result")
    if isinstance(result, CurveResult):
        if statistic is not None:
            raise ValueError("A statistic is only applicable to a variability result")
        yield from _curve_records(result, delimiter, include_iso, legacy_integral)
    elif isinstance(result, (TimeAverageResult, VariabilityResult)):
        if isinstance(result, TimeAverageResult) and statistic is not None:
            raise ValueError("A statistic is only applicable to a variability result")
        yield from _spectrum_records(result, delimiter, statistic)
    else:
        raise TypeError("Unsupported S.3 scientific result type")


def serialize_result(result: ScientificResult, *,
                     delimiter: str = ",", include_iso: bool = True, legacy_integral: bool = False,
                     statistic: VariabilityStatistic | None = None,
                     time_series_kind: TimeSeriesExportKind | None = None) -> str:
    """Return rounded CSV/TSV content; native full-precision results are untouched."""
    _validate_legacy(result, legacy_integral)
    stream = StringIO()
    _write_records(stream, _records(result, delimiter, include_iso, statistic, time_series_kind, legacy_integral))
    return stream.getvalue()


def _write_records(stream, records):
    with closing(records):
        for record in records:
            stream.write(record)


def _validate_legacy(result, legacy):
    if (legacy and isinstance(result, CurveResult) and result.kind == CurveKind.INTEGRATED
            and result.uncertainty_model != "independent_channel_trapezoid_weights"):
        raise ValueError("Legacy integral export requires independent uncertainties")


def _validate_destination_options(result, delimiter, statistic, time_series_kind):
    # Validate options before opening the caller's destination.
    if delimiter not in (",", "\t"):
        raise ValueError("Use comma CSV or tab TSV")
    if isinstance(result, TIME_SERIES_RESULTS):
        if statistic is not None:
            raise ValueError("Variability statistic is not applicable to time-series results")
        time_series_kind = validate_kind(result, time_series_kind)
    elif time_series_kind is not None:
        raise ValueError("Time-series export kind is not applicable to this result")
    elif isinstance(result, VariabilityResult):
        if statistic is None:
            raise ValueError("Choose VI, FI or chi2red when exporting variability")
        statistic = VariabilityStatistic(statistic)
    elif not isinstance(result, (CurveResult, TimeAverageResult)) or statistic is not None:
        raise ValueError("Unsupported result/statistic combination")
    return statistic, time_series_kind


def write_result(result: ScientificResult,
                 destination: str | PathLike, *, delimiter: str = ",",
                 include_iso: bool = True, legacy_integral: bool = False, statistic: VariabilityStatistic | None = None,
                 overwrite: bool = False, time_series_kind: TimeSeriesExportKind | None = None) -> None:
    """Write only to an explicit destination; refuse existing paths by default."""
    _validate_legacy(result, legacy_integral)
    statistic, time_series_kind = _validate_destination_options(result, delimiter, statistic, time_series_kind)
    with open(destination, "w" if overwrite else "x", encoding="utf-8", newline="") as stream:
        _write_records(stream, _records(result, delimiter, include_iso, statistic, time_series_kind, legacy_integral))


def _utf8_chunks(records, chunk_bytes):
    with closing(records):
        # A fixed buffer, plus the delivered chunk and one pending record.
        buffer = memoryview(bytearray(chunk_bytes))
        used = 0
        for record in records:
            encoded = record.encode("utf-8")
            size = len(encoded)
            if used and used + size > chunk_bytes:
                yield bytes(buffer[:used])
                used = 0
            if size > chunk_bytes:
                yield encoded
                continue
            buffer[used:used + size] = encoded
            used += size
            if used == chunk_bytes:
                yield bytes(buffer[:used])
                used = 0
        if used:
            yield bytes(buffer[:used])


def iter_serialized_result(result: ScientificResult, *,
                            delimiter: str = ",", include_iso: bool = True, legacy_integral: bool = False,
                            statistic: VariabilityStatistic | None = None,
                            time_series_kind: TimeSeriesExportKind | None = None,
                            chunk_bytes: int = 64 * 1024) -> Generator[bytes, None, None]:
    """Iterate UTF-8 bytes identical to the existing scientific text export.

    Validate export options and the positive integer chunk budget on call.
    Formatting and encoding errors occur during iteration. Chunks contain
    whole formatted records: a single oversized record is emitted alone,
    untruncated. No character, CSV row or comment record is split.

    Production is synchronous and advances only on iteration. The iterator
    retains the result until exhausted or closed; call its close() (or use
    contextlib.closing) if abandoning it early. The caller owns any destination,
    partial-write handling and flushing. This API opens no file and does not
    provide transactional publication.
    """
    _validate_legacy(result, legacy_integral)
    statistic, time_series_kind = _validate_destination_options(result, delimiter, statistic, time_series_kind)
    if not isinstance(chunk_bytes, Integral) or isinstance(chunk_bytes, bool) or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer")
    return _utf8_chunks(_records(result, delimiter, include_iso, statistic, time_series_kind, legacy_integral),
                        int(chunk_bytes))
