"""Time-series serialization; invoked by the established scientific export API."""
from __future__ import annotations

import csv
import json
from math import isfinite
from dataclasses import asdict
from enum import StrEnum

from .spectral_analysis import ChannelInterval, NearestVelocity, FullNative, CurveKind
from .time_series_analysis import (
    PreparedTimeSeries, PeriodogramResult, SpectralWindowResult, FoldedTimeSeries,
    PeriodicModel, TrialStatus,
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


def _json(value):
    """Strict JSON metadata; absent/nonfinite scalars are null, data columns retain NaN."""
    def clean(v):
        if isinstance(v,float) and not isfinite(v):
            return None
        if isinstance(v,dict):
            return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):
            return [clean(x) for x in v]
        return v
    return json.dumps(clean(value),default=str,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def _number(x):
    return format(float(x), ".17g")


def _unit(p):
    diag = p.unit_diagnostics
    label = diag.label
    return label + (" km/s" if p.source.source_type == CurveKind.INTEGRATED.value
                    and len(diag.declared)==1 and not diag.conflicting and not diag.undeclared_count
                    and not diag.malformed_count else "")


def _meta(stream, key, value):
    # Preamble values occupy one line even for caller-provided labels/paths.
    stream.write("# " + key + " = " + str(value).replace("\r","\\r").replace("\n","\\n") + "\n")


def _source_type(source):
    if source.spectral_selection is None:
        return source.source_type
    if source.source_type != CurveKind.AOV.value:
        return source.source_type
    local = source.spectral_selection.local
    return ("nearest velocity" if isinstance(local,NearestVelocity) else
            "legacy channels" if isinstance(local,ChannelInterval) else
            "full native AOV" if isinstance(local,FullNative) else "velocity AOV")


def _preamble(stream, p):
    source, stats, sel = p.source, p.statistics, p.selection
    def meta(key,value): _meta(stream,key,value)
    meta("source_curve",source.label)
    meta("polarization",source.polarization)
    meta("unit",_unit(p))
    meta("source_type",_source_type(source))
    meta("source_uncertainty_model",source.uncertainty_model)
    meta("algorithm_profile",p.algorithm_profile)
    if source.spectral_selection is not None:
        selection=source.spectral_selection
        bounds=selection.physical_bounds
        reference=selection.reference
        channels=selection.reference_channels
        meta("requested_lower_km_s",_number(bounds[0]) if bounds else "nan")
        meta("requested_upper_km_s",_number(bounds[1]) if bounds else "nan")
        meta("reference_path",reference.identity.source_path or "" if reference else "")
        meta("reference_epoch",reference.ordinal if reference else 0)
        meta("reference_first_channel",channels.first if channels else 0)
        meta("reference_last_channel",channels.last if channels else 0)
        meta("spectral_selection",_json({"request_type":type(selection.request).__name__,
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
        meta(k,v)
    meta("amplitude_unit_diagnostics",_json(asdict(p.unit_diagnostics)))
    if p.unit_diagnostics.messages:
        meta("amplitude_unit_warning","; ".join(p.unit_diagnostics.messages))
    # Membership, identity and native coverage of every original scalar input
    # are available independently of the prepared membership/row output.
    reasons={r.source_index:r for r in p.rejected}
    t,y,r,mapping=source.times,source.amplitudes,source.uncertainties,p.original_to_prepared
    for i,info in enumerate(source.observations):
        provenance=asdict(info)
        if info.channel_rms is None:
            provenance.pop("channel_rms")
        meta("source_observation",_json({
            "source_index":i,"prepared_index":int(mapping[i]),
            "mjd":float(t[i]),"amplitude":float(y[i]),"input_uncertainty":float(r[i]),
            "provenance":provenance,"rejection":asdict(reasons[i]) if i in reasons else None,
        }))


def _grid_meta(stream,result):
    grid=result.grid
    for k,v in (("frequency_min_day^-1",_number(grid.minimum)),("frequency_max_day^-1",_number(grid.maximum)),
                ("frequency_step_day^-1",_number(grid.step) if grid.step is not None else "explicit"),
                ("frequency_count",grid.count)):
        _meta(stream,k,v)
    tags={.1:"FAP_10_percent_power",.01:"FAP_1_percent_power",.001:"FAP_0.1_percent_power"}
    for level in result.significance_levels:
        if level.probability in tags:
            _meta(stream,tags[level.probability],_number(level.power))
        _meta(stream,"FAP_level",_json({"probability":level.probability,"power":level.power}))
    _meta(stream,"best_period_days",_number(result.best_model.period))
    _meta(stream,"model_origin_MJD",_number(result.best_model.origin))


def _model_meta(stream,model):
    for k,v in (("model_origin_MJD",model.origin),("model_offset",model.offset),
                ("model_cos",model.cosine),("model_sin",model.sine)):
        _meta(stream,k,_number(v))


def _write_model(writer,model):
    writer.writerow(["frequency_day^-1","period_days","origin_MJD","offset","cosine","sine",
                     "amplitude","phase_radians","GLS_standard_power","trial_status"])
    writer.writerow([*(_number(v) for v in (model.frequency,model.period,model.origin,
                     model.offset,model.cosine,model.sine,model.amplitude,model.phase_radians,model.power)),
                     model.status.name])


def _write_samples(writer,p,folded,include_iso):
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
    writer.writerow(title)
    t,y,r,e,w=p.times,p.amplitudes,p.input_uncertainties,p.effective_uncertainties,p.weights
    phases=folded.phases if folded is not None else None
    model=folded.model_values if folded is not None else None
    for i,source_index in enumerate(p.source_indices):
        info=source.observations[source_index]
        identity,chosen=info.identity,info.selected
        out=[info.ordinal if info.ordinal is not None else int(source_index)+1,int(source_index)+1,
             (identity.source_path or "") if identity else "",_number(t[i])]
        if phases is not None:
            out.append(_number(phases[i]))
        out += [_number(v) for v in (y[i],r[i],e[i],w[i])]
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
        writer.writerow(out)


def write_time_series(stream,result,delimiter,include_iso,kind):
    kind=validate_kind(result,kind)
    p=result if isinstance(result,PreparedTimeSeries) else result.prepared
    _preamble(stream,p)
    if isinstance(result,PeriodogramResult):
        _grid_meta(stream,result)
    elif isinstance(result,SpectralWindowResult):
        f=result.frequencies
        _meta(stream,"frequency_min_day^-1",_number(f.min()))
        _meta(stream,"frequency_max_day^-1",_number(f.max()))
        _meta(stream,"frequency_count",len(f))
    writer=csv.writer(stream,delimiter=delimiter,lineterminator="\n")
    if kind==TimeSeriesExportKind.PREPARED:
        _write_samples(writer,p,None,include_iso)
    elif kind==TimeSeriesExportKind.FOLDED:
        _meta(stream,"selected_period_days",_number(result.period))
        _meta(stream,"reference_MJD",_number(result.reference_mjd))
        if result.model is not None:
            _model_meta(stream,result.model)
        _write_samples(writer,p,result,include_iso)
    elif kind==TimeSeriesExportKind.MODEL:
        model=result.best_model if isinstance(result,PeriodogramResult) else result
        _model_meta(stream,model)
        _write_model(writer,model)
    elif kind==TimeSeriesExportKind.PEAKS:
        writer.writerow(["frequency_day^-1","period_days","GLS_standard_power","Baluev_FAP","trial_index","rank"])
        for rank,peak in enumerate(result.peaks,1):
            writer.writerow([*(_number(v) for v in (peak.frequency,peak.period,peak.power,peak.fap)),peak.index,rank])
    elif kind==TimeSeriesExportKind.SIGNIFICANCE:
        writer.writerow(["false_alarm_probability","GLS_standard_power","maximum_frequency_day^-1"])
        for level in result.significance_levels:
            writer.writerow([_number(level.probability),_number(level.power),_number(result.grid.maximum)])
    elif kind==TimeSeriesExportKind.PERIODOGRAM:
        writer.writerow(["frequency_day^-1","period_days","GLS_standard_power","Baluev_FAP","trial_status"])
        for f,power,fap,status in zip(result.frequencies,result.power,result.fap,result.status):
            writer.writerow([*(_number(v) for v in (f,1/f,power,fap)),TrialStatus(int(status)).name])
    else:
        window=result.window if isinstance(result,PeriodogramResult) else result
        weighted=kind==TimeSeriesExportKind.WEIGHTED_WINDOW
        _meta(stream,"window_mode","effective fitting weights" if weighted else "ordinary sampling")
        writer.writerow(["frequency_day^-1","period_days","window_power"])
        for f,value in zip(window.frequencies,window.weighted if weighted else window.ordinary):
            writer.writerow([_number(f),_number(1/f) if f>0 else "inf",_number(value)])
