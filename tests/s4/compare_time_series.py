"""Quantify identical-input S.4 parity and a separate real reader comparison."""
from pathlib import Path
import json
import sys

import numpy as np

from tests.test_time_series_parity import CASES, case_result, original, captured, ROOT
from tests.test_desktop_analysis_parity import identical_input_dataset
from ncu_salsa_rt4 import SpectralDataset
from ncu_salsa_rt4.spectral_analysis import VelocityInterval, FullNative, light_curve_at_velocity, average_over_velocity, integrated_flux_density
from ncu_salsa_rt4.time_series_analysis import TimeSeries, TimeSeriesSelection, FrequencyGrid, prepare_time_series, generalized_lomb_scargle


def stats(actual,expected):
    a,b=np.asarray(actual),np.asarray(expected)
    finite=np.isfinite(a)&np.isfinite(b)
    delta=np.abs(a[finite]-b[finite])
    mask=np.abs(b[finite])>1e-10
    return {"count":a.size,"max_abs":float(delta.max()) if delta.size else None,
            "max_relative_above_1e_10":float((delta[mask]/np.abs(b[finite][mask])).max()) if mask.any() else None,
            "finite_mask_differences":int(np.count_nonzero(np.isfinite(a)!=np.isfinite(b)))}


def reference_comparison():
    independent,desktop={},{}
    for case in CASES:
        c,p,r,fold=case_result(case)
        e,ad=original(case,"trials"),original(case,"admitted")
        tab=captured(case,"trials")
        prepared=captured(case,"prepared")
        coeff=captured(case,"model")
        dfold=captured(case,"folded")
        data={
            "frequency":r.frequencies,"power":r.power,"ordinary_window":r.window.ordinary,
            "weighted_window":r.window.weighted,"fap":r.fap}
        model=np.asarray([fold.model.origin,fold.model.frequency,fold.model.offset,
                          fold.model.cosine,fold.model.sine,fold.model.power])
        a={k:stats(v,e[:,i]) for i,(k,v) in enumerate(data.items())}
        b={k:stats(v,tab[:,i]) for i,(k,v) in enumerate(data.items())}
        a.update(effective=stats(p.effective_uncertainties,ad[:,1]),
                 levels=stats([x.power for x in r.significance_levels],c[16:19]),
                 phases=stats(fold.phases,ad[:,2]),model_values=stats(fold.model_values,ad[:,3]),
                 model_relative_to_max=float(np.max(np.abs(fold.model_values-ad[:,3]))/np.max(np.abs(ad[:,3]))),
                 membership_equal=bool(np.array_equal(p.source_indices,ad[:,0])),
                 best_peak_equal=bool(abs(r.peaks[0].period-c[14])<=1e-8))
        b.update(effective=stats(p.effective_uncertainties,prepared[:,4]),weights=stats(p.weights,prepared[:,5]),
                 levels=stats([x.power for x in r.significance_levels],captured(case,"levels")),
                 phases=stats(fold.phases,dfold[:,1]),model_values=stats(fold.model_values,dfold[:,2]),
                 model_coefficients=stats(model,coeff),
                 model_relative_to_max=float(np.max(np.abs(fold.model_values-dfold[:,2]))/np.max(np.abs(dfold[:,2]))),
                 membership_equal=bool(np.array_equal(p.source_indices,prepared[:,0])),
                 peak_order_equal=bool(np.array_equal([x.index for x in r.peaks],np.atleast_1d(captured(case,"peaks")))))
        independent[case]=a
        desktop[case]=b
    def summarize(cases):
        result={}
        for k,v in next(iter(cases.values())).items():
            values=[a[k] for a in cases.values()]
            if isinstance(v,dict):
                result[k]={m:sum(x[m] for x in values) if m in ("count","finite_mask_differences")
                           else max((x[m] for x in values if x[m] is not None),default=None) for m in v}
            elif isinstance(v,bool):
                result[k]=all(values)
            else:
                result[k]=max(values)
        return result
    return {"independent":independent,"desktop":desktop,
            "independent_summary":summarize(independent),"desktop_summary":summarize(desktop)}


def real_reader_comparison():
    desktop=identical_input_dataset("capture-real-v2")
    salsa=SpectralDataset.from_fits([ROOT/"tests/data/fits_files"/x.identity.filename for x in desktop])
    assert [x.identity.filename for x in salsa]==[x.identity.filename for x in desktop]
    grid=FrequencyGrid.from_bounds(.001,.05,401)
    operations={
        "nearest_1.2":lambda d:light_curve_at_velocity(d,1.2),
        "aov_minus2_to4":lambda d:average_over_velocity(d,VelocityInterval(-2,4)),
        "full_integrated_flux":lambda d:integrated_flux_density(d,FullNative()),
    }
    output={}
    for label,op in operations.items():
        curves=[op(d) for d in (salsa,desktop)]
        series=[TimeSeries.from_curve(c,"I",label="Cep A") for c in curves]
        # Common finite selection covering both reader epochs.
        lower=min(x.times.min() for x in series);upper=max(x.times.max() for x in series)
        prep=[prepare_time_series(x,TimeSeriesSelection(lower,upper)) for x in series]
        result=[generalized_lomb_scargle(p,grid) for p in prep]
        a,b=result
        output[label]={"prepared_counts":[len(p) for p in prep],
            "amplitude":stats(series[0].amplitudes,series[1].amplitudes),
            "uncertainty":stats(series[0].uncertainties,series[1].uncertainties),
            "MJD":stats(series[0].times,series[1].times),
            "power":stats(a.power,b.power),"ordinary_window":stats(a.window.ordinary,b.window.ordinary),
            "weighted_window":stats(a.window.weighted,b.window.weighted),"fap":stats(a.fap,b.fap),
            "best_period_salsa_days":a.peaks[0].period,"best_period_desktop_days":b.peaks[0].period}
    return output


if __name__=="__main__":
    report=reference_comparison()
    report["real_reader_difference"]=real_reader_comparison()
    with open(sys.argv[1],"x") as out:
        json.dump(report,out,indent=2)
        out.write("\n")
