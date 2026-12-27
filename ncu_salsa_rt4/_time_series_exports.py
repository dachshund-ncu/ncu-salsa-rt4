"""Time-series serialization; invoked by the established scientific export API."""
from __future__ import annotations

import json
from math import isfinite
from dataclasses import asdict
from enum import StrEnum

from .noise import CLIPPED_NOISE, POOLED_NOISE
from ._export_records import csv_row, scalar_projection
from .observation import ObservationIdentity, UnitDeclaration
from .spectral_analysis import ChannelInterval, NearestVelocity, FullNative, CurveKind, SelectedChannels
from .time_series_analysis import (
    PreparedTimeSeries, PeriodogramResult, SpectralWindowResult, FoldedTimeSeries,
    PeriodicModel, RejectedObservation, TimeSeriesObservation, TrialStatus,
)


class TimeSeriesExportKind(StrEnum):
    PREPARED = "prepared"
    PERIODOGRAM = "periodogram"
    ORDINARY_WINDOW = "ordinary_window"
    WEIGHTED_WINDOW = "weighted_window"
    PEAKS = "peaks"
    SIGNIFICANCE = "significance"
    FOLDED = "folded"
    MODEL = "model"


TIME_SERIES_RESULTS = (PreparedTimeSeries, PeriodogramResult, SpectralWindowResult,
                       FoldedTimeSeries, PeriodicModel)

_identity_fields = scalar_projection(ObservationIdentity)
_declaration_fields = scalar_projection(UnitDeclaration)
_selection_fields = scalar_projection(SelectedChannels)
_observation_fields = scalar_projection(TimeSeriesObservation)
_rejection_fields = scalar_projection(RejectedObservation)
_TRIAL_NAMES = {int(status): status.name for status in TrialStatus}


def validate_kind(result, kind):
    if isinstance(result, PreparedTimeSeries):
        allowed = (TimeSeriesExportKind.PREPARED,)
    elif isinstance(result, PeriodogramResult):
        allowed = (TimeSeriesExportKind.PERIODOGRAM, TimeSeriesExportKind.ORDINARY_WINDOW,
                   TimeSeriesExportKind.WEIGHTED_WINDOW, TimeSeriesExportKind.PEAKS,
                   TimeSeriesExportKind.SIGNIFICANCE, TimeSeriesExportKind.MODEL)
    elif isinstance(result, SpectralWindowResult):
        allowed = (TimeSeriesExportKind.ORDINARY_WINDOW, TimeSeriesExportKind.WEIGHTED_WINDOW)
    elif isinstance(result, FoldedTimeSeries):
        allowed = (TimeSeriesExportKind.FOLDED,)
    elif isinstance(result, PeriodicModel):
        allowed = (TimeSeriesExportKind.MODEL,)
    else:
        raise TypeError("Unsupported time-series result")
    kind = allowed[0] if kind is None else TimeSeriesExportKind(kind)
    if kind not in allowed:
        raise ValueError("Export kind does not suit the supplied result")
    if (isinstance(result, PeriodogramResult)
            and kind in (TimeSeriesExportKind.ORDINARY_WINDOW, TimeSeriesExportKind.WEIGHTED_WINDOW)
            and result.window is None):
        raise ValueError("Periodogram has no window arrays; evaluate spectral_window separately")
    return kind


def _clean_json(value):
    """Nonfinite scalars in strict JSON provenance are null, not CSV NaN."""
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean_json(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    return value


def _json(value):
    return json.dumps(_clean_json(value), default=str, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def _source_provenance(info):
    if type(info) is TimeSeriesObservation:
        # Preserve field order while expanding only the nested scalar records.
        meta = _observation_fields(info)
        if info.identity is not None:
            meta["identity"] = _identity_fields(info.identity)
        if info.selected is not None:
            meta["selected"] = _selection_fields(info.selected)
        meta["declarations"] = [_declaration_fields(unit) for unit in info.declarations]
        for field in ("lhc_unit", "rhc_unit"):
            if meta[field] is not None:
                meta[field] = _declaration_fields(meta[field])
    else:
        meta = asdict(info)
    if info.channel_rms is None:
        meta.pop("channel_rms")
    if info.noise_estimator not in (CLIPPED_NOISE, POOLED_NOISE):
        meta.pop("noise_estimator", None)
        meta.pop("noise_region_policy", None)
    return meta


def _rejection_lookup(rejected):
    # Preparation supplies increasing, unique source indices. Walk that
    # immutable sequence instead of allocating a dictionary for every
    # rejected observation. Noncanonical caller-built records keep the
    # old last-entry-wins lookup semantics.
    previous = -1
    for row in rejected:
        index = row.source_index
        if type(index) is not int or index <= previous:
            return _bounded_rejection_lookup(rejected)
        previous = index
    remaining = iter(rejected)
    current = next(remaining, None)

    def lookup(index):
        nonlocal current
        if current is not None and current.source_index == index:
            row = current
            current = next(remaining, None)
            return row
        return None

    return lookup


def _bounded_rejection_lookup(rejected):
    """Compatibility path for externally reordered or duplicated rejections."""
    # Revisit the supplied sequence in small source-index spans. Generated
    # results take the linear merge above, not this slower fallback.
    stop = 0
    block = {}

    def lookup(index):
        nonlocal stop, block
        if index >= stop:
            indices = range(index, index + 256)
            stop = indices.stop
            block.clear()
            block = {r.source_index: r for r in rejected if r.source_index in indices}
        return block.get(index)

    return lookup


def _number(x):
    return format(float(x), ".17g")


def _unit(p):
    diag = p.unit_diagnostics
    label = diag.label
    return label + (" km/s" if p.source.source_type == CurveKind.INTEGRATED.value
                    and len(diag.declared)==1 and not diag.conflicting and not diag.undeclared_count
                    and not diag.malformed_count else "")


def _meta(key, value):
    # Preamble values occupy one line even for caller-provided labels/paths.
    return "# " + key + " = " + str(value).replace("\r","\\r").replace("\n","\\n") + "\n"


def _source_type(source):
    if source.spectral_selection is None:
        return source.source_type
    if source.source_type != CurveKind.AOV.value:
        return source.source_type
    local = source.spectral_selection.local
    return ("nearest velocity" if isinstance(local,NearestVelocity) else
            "legacy channels" if isinstance(local,ChannelInterval) else
            "full native AOV" if isinstance(local,FullNative) else "velocity AOV")


def _preamble(p):
    source, stats, sel = p.source, p.statistics, p.selection
    yield _meta("source_curve",source.label)
    yield _meta("polarization",source.polarization)
    yield _meta("unit",_unit(p))
    yield _meta("source_type",_source_type(source))
    yield _meta("source_uncertainty_model",source.uncertainty_model)
    yield _meta("algorithm_profile",p.algorithm_profile)
    if source.spectral_selection is not None:
        selection=source.spectral_selection
        bounds=selection.physical_bounds
        reference=selection.reference
        channels=selection.reference_channels
        yield _meta("requested_lower_km_s",_number(bounds[0]) if bounds else "nan")
        yield _meta("requested_upper_km_s",_number(bounds[1]) if bounds else "nan")
        yield _meta("reference_path",reference.identity.source_path or "" if reference else "")
        yield _meta("reference_epoch",reference.ordinal if reference else 0)
        yield _meta("reference_first_channel",channels.first if channels else 0)
        yield _meta("reference_last_channel",channels.last if channels else 0)
        yield _meta("spectral_selection",_json({"request_type":type(selection.request).__name__,
             "request":asdict(selection.request),"resolved_type":type(selection.local).__name__,
             "resolved":asdict(selection.local),"reference_observation_id":reference.identity.observation_id if reference else None}))
    for k,v in (("epoch_min_MJD",_number(sel.lower_mjd)),("epoch_max_MJD",_number(sel.upper_mjd)),
                ("source_samples",stats.source),("interval_samples",stats.interval),
                ("invalid_or_missing",stats.invalid),("invalid_timestamp",stats.invalid_time),
                ("duplicate_MJD_excluded",stats.duplicates),("valid_before_deduplication",stats.valid),
                ("unique_valid_samples",stats.unique),("baseline_days",_number(stats.baseline)),
                ("duplicate_policy","exact MJD; first valid in stable source order"),
                ("normalization","standard, floating mean, one harmonic"),
                ("weighted",int(sel.weighted)),("relative_calibration_enabled",int(sel.calibration)),
                ("calibration_fraction",_number(sel.calibration_fraction)),
                ("FAP","Baluev alias-free approximation, independent Gaussian noise, conservative 0..fmax; unavailable for N<5")):
        yield _meta(k,v)
    yield _meta("amplitude_unit_diagnostics",_json(asdict(p.unit_diagnostics)))
    if p.unit_diagnostics.messages:
        yield _meta("amplitude_unit_warning","; ".join(p.unit_diagnostics.messages))
    # Membership, identity and native coverage of every original scalar input
    # are available independently of the prepared membership/row output.
    rejection = _rejection_lookup(p.rejected)
    encode = json.JSONEncoder(default=str, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")).encode
    t,y,r,mapping=source.times,source.amplitudes,source.uncertainties,p.original_to_prepared
    for i,info in enumerate(source.observations):
        reason = rejection(i)
        # JSON encoding already escapes CR/LF within strings.
        yield "# source_observation = " + encode(_clean_json({
            "source_index":i,"prepared_index":int(mapping[i]),
            "mjd":float(t[i]),"amplitude":float(y[i]),"input_uncertainty":float(r[i]),
            "provenance":_source_provenance(info),
            "rejection":_rejection_fields(reason) if reason is not None else None,
        })) + "\n"


def _grid_meta(result):
    grid=result.grid
    for k,v in (("frequency_min_day^-1",_number(grid.minimum)),("frequency_max_day^-1",_number(grid.maximum)),
                ("frequency_step_day^-1",_number(grid.step) if grid.step is not None else "explicit"),
                ("frequency_count",grid.count)):
        yield _meta(k,v)
    tags={.1:"FAP_10_percent_power",.01:"FAP_1_percent_power",.001:"FAP_0.1_percent_power"}
    for level in result.significance_levels:
        if level.probability in tags:
            yield _meta(tags[level.probability],_number(level.power))
        yield _meta("FAP_level",_json({"probability":level.probability,"power":level.power}))
    yield _meta("best_period_days",_number(result.best_model.period))
    yield _meta("model_origin_MJD",_number(result.best_model.origin))


def _model_meta(model):
    for k,v in (("model_origin_MJD",model.origin),("model_offset",model.offset),
                ("model_cos",model.cosine),("model_sin",model.sine)):
        yield _meta(k,_number(v))


def _model_records(row_text,model):
    yield row_text(["frequency_day^-1","period_days","origin_MJD","offset","cosine","sine",
                     "amplitude","phase_radians","GLS_standard_power","trial_status"])
    yield row_text([*(_number(v) for v in (model.frequency,model.period,model.origin,
                     model.offset,model.cosine,model.sine,model.amplitude,model.phase_radians,model.power)),
                     model.status.name])


def _sample_records(row_text,p,folded,include_iso):
    source=p.source
    integrated=source.source_type==CurveKind.INTEGRATED.value
    original=("original_integration_uncertainty" if integrated else
              "original_RMS" if source.uncertainty_model=="original_channel_rms_not_mean_uncertainty"
              else "original_uncertainty")
    title=["observation_number","source_snapshot_index","observation_path","MJD"]
    if folded is not None:
        title.append("phase")
    title += ["amplitude",original,"effective_uncertainty","fit_weight"]
    if folded is not None:
        title.append("model_amplitude")
    title += ["sampled_mean_km/s","native_first_channel","native_last_channel","native_channel_count",
              "sampled_min_km/s","sampled_max_km/s","coverage","observation_id"]
    if include_iso:
        title.append("time_in_isoformat")
    title += ["amplitude_unit","amplitude_unit_status"]
    yield row_text(title)
    t,y,r=source.times,source.amplitudes,source.uncertainties
    e,w=p.effective_uncertainties,p.weights
    phases=folded.phases if folded is not None else None
    model=folded.model_values if folded is not None else None
    for i,source_index in enumerate(p.source_indices):
        info=source.observations[source_index]
        identity,chosen=info.identity,info.selected
        out=[info.ordinal if info.ordinal is not None else int(source_index)+1,int(source_index)+1,
             (identity.source_path or "") if identity else "",_number(t[source_index])]
        if phases is not None:
            out.append(_number(phases[i]))
        out += [_number(v) for v in (y[source_index],r[source_index],e[i],w[i])]
        if folded is not None:
            out.append(_number(model[i]) if model is not None else "nan")
        out += [_number(chosen.mean) if chosen else "nan",
                chosen.first or 0 if chosen else 0, chosen.last or 0 if chosen else 0,
                chosen.count if chosen else 0,_number(chosen.minimum) if chosen else "nan",
                _number(chosen.maximum) if chosen else "nan",chosen.coverage if chosen else "unknown",
                identity.observation_id if identity else ""]
        if include_iso:
            out.append(info.iso_time or "")
        diag=info.unit_diagnostics
        unit=diag.label
        if integrated and len(diag.declared)==1 and not diag.conflicting and not diag.undeclared_count and not diag.malformed_count:
            unit+=" km/s"
        out += [unit,diag.label]
        yield row_text(out)


def time_series_records(result,delimiter,include_iso,kind):
    kind=validate_kind(result,kind)
    p=result if isinstance(result,PreparedTimeSeries) else result.prepared
    yield from _preamble(p)
    if isinstance(result,PeriodogramResult):
        yield from _grid_meta(result)
    elif isinstance(result,SpectralWindowResult):
        f=result.frequencies
        yield _meta("frequency_min_day^-1",_number(f.min()))
        yield _meta("frequency_max_day^-1",_number(f.max()))
        yield _meta("frequency_count",len(f))
    row_text=csv_row(delimiter)
    if kind==TimeSeriesExportKind.PREPARED:
        yield from _sample_records(row_text,p,None,include_iso)
    elif kind==TimeSeriesExportKind.FOLDED:
        yield _meta("selected_period_days",_number(result.period))
        yield _meta("reference_MJD",_number(result.reference_mjd))
        if result.model is not None:
            yield from _model_meta(result.model)
        yield from _sample_records(row_text,p,result,include_iso)
    elif kind==TimeSeriesExportKind.MODEL:
        model=result.best_model if isinstance(result,PeriodogramResult) else result
        yield from _model_meta(model)
        yield from _model_records(row_text,model)
    elif kind==TimeSeriesExportKind.PEAKS:
        yield row_text(["frequency_day^-1","period_days","GLS_standard_power","Baluev_FAP","trial_index","rank"])
        for rank,peak in enumerate(result.peaks,1):
            yield row_text([*(_number(v) for v in (peak.frequency,peak.period,peak.power,peak.fap)),peak.index,rank])
    elif kind==TimeSeriesExportKind.SIGNIFICANCE:
        yield row_text(["false_alarm_probability","GLS_standard_power","maximum_frequency_day^-1"])
        for level in result.significance_levels:
            yield row_text([_number(level.probability),_number(level.power),_number(result.grid.maximum)])
    elif kind==TimeSeriesExportKind.PERIODOGRAM:
        yield row_text(["frequency_day^-1","period_days","GLS_standard_power","Baluev_FAP","trial_status"])
        for f,power,fap,status in zip(result.frequencies,result.power,result.fap,result.status):
            # These fields contain only fixed enum names and numeric text;
            # neither accepted delimiter nor a quote can occur in a field.
            name = _TRIAL_NAMES.get(int(status))
            if name is None:
                name = TrialStatus(int(status)).name
            yield (f"{float(f):.17g}{delimiter}{float(1/f):.17g}{delimiter}"
                   f"{float(power):.17g}{delimiter}{float(fap):.17g}{delimiter}{name}\n")
    else:
        window=result.window if isinstance(result,PeriodogramResult) else result
        weighted=kind==TimeSeriesExportKind.WEIGHTED_WINDOW
        yield _meta("window_mode","effective fitting weights" if weighted else "ordinary sampling")
        yield row_text(["frequency_day^-1","period_days","window_power"])
        for f,value in zip(window.frequencies,window.weighted if weighted else window.ordinary):
            period = _number(1/f) if f>0 else "inf"
            yield f"{float(f):.17g}{delimiter}{period}{delimiter}{float(value):.17g}\n"
