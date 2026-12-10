"""Report algorithm parity separately from differences in reader conventions.

Reads the S.2 captures and original files. Synthetic admission failures are
reported, not repaired or silently removed from a numerical comparison.
"""
import json
from pathlib import Path
import sys
import numpy as np

from ncu_salsa_rt4 import SpectralDataset, NativeSpectrum, FitsLoadError
from ncu_salsa_rt4.spectral_analysis import (
    POLARIZATIONS, ChannelInterval, VelocityInterval, NearestVelocity,
    ReferenceChannels, FullNative, average_over_velocity, integrated_flux_density,
    average_over_time, variability, peak_light_curve, compatible_velocity_grids,
)
from tests.test_desktop_analysis_parity import (
    ROOT, DESKTOP_ROOT, identical_input_dataset, read_table, checked,
)


def compare(actual, expected):
    a,b = np.asarray(actual),np.asarray(expected)
    finite = np.isfinite(a)&np.isfinite(b)
    delta = np.abs(a[finite]-b[finite])
    return {"values":a.size,"max_abs":float(delta.max()) if delta.size else None,
            "finite_mask_differences":int(np.count_nonzero(np.isfinite(a)!=np.isfinite(b)))}


def curve_data(result, field):
    return np.asarray([getattr(r,field) for r in result.rows])


def reference_algorithms(case, d):
    aovs = {k:average_over_velocity(d,s) for k,s in {
        "nearest":NearestVelocity(1.2),"interval":VelocityInterval(-2,4),
        "out_of_coverage":NearestVelocity(1000),"local_channels":ChannelInterval(25,60),
        "reference_channels":ReferenceChannels(d[0].identity.observation_id,25,60)}.items()}
    actual, expected, coordinates, expected_coordinates = [], [], [], []
    selection_differences = 0
    for x in read_table(case+"/aov.tsv"):
        r = aovs[x["selection"]].rows[int(x["epoch"])-1]
        actual.extend(r.flux)
        expected.extend(float(x[p]) for p in POLARIZATIONS)
        coordinates.extend((r.selected.minimum,r.selected.maximum,r.selected.mean))
        expected_coordinates.extend(float(x[k]) for k in ("min","max","mean"))
        selection_differences += (r.selected.first or 0,r.selected.last or 0,r.selected.count) != tuple(
            int(x[k]) for k in ("first","last","count"))
    modes = {"full":FullNative(),"physical":VelocityInterval(-2,4),"single":VelocityInterval(1.2,1.2),
             "single_center":VelocityInterval(d[0].velocity[50],d[0].velocity[50]),"disjoint":VelocityInterval(1000,1001)}
    if case=="capture-real-v2":
        modes["legacy"] = ChannelInterval(25,60)
    integrals = {k:integrated_flux_density(d,s) for k,s in modes.items()}
    flux, expected_flux, error, expected_error = [],[],[],[]
    for x in read_table(case+"/integrals.tsv"):
        r = integrals[x["selection"]].rows[int(x["epoch"])-1]
        flux.extend(r.flux); expected_flux.extend(float(x[p]) for p in POLARIZATIONS)
        error.extend(r.integration_uncertainty); expected_error.extend(float(x["error_"+p]) for p in POLARIZATIONS)
    matched = SpectralDataset(tuple(r for r in d if compatible_velocity_grids(d[0].axis,r.axis)
                                     and all(np.isfinite(r.samples(p)).all() for p in POLARIZATIONS)))
    avg,var = average_over_time(matched),variability(matched,relative_error=.05)
    common=np.loadtxt(checked(case+"/common.tsv"),delimiter="\t",skiprows=1)
    comparisons = {"aov":compare(actual,expected),"aov_coords":compare(coordinates,expected_coordinates),
                   "selection_differences":selection_differences,
                   "integration":compare(flux,expected_flux),"integration_uncertainty":compare(error,expected_error)}
    for label,series,start in (("aot",avg.flux,2),("VI",var.vi,6),("FI",var.fi,10),("chi2",var.reduced_chi_squared,14)):
        comparisons[label]=compare(np.stack([series.samples(p) for p in POLARIZATIONS],axis=1),common[:,start:start+4])
    peaks=peak_light_curve(matched,ChannelInterval(25,60))
    table=read_table(case+"/peaks.tsv")
    comparisons["peak_flux"]=compare(curve_data(peaks,"flux"),[[float(x[p]) for p in POLARIZATIONS] for x in table])
    comparisons["peak_velocity"]=compare(curve_data(peaks,"peak_velocity"),[float(x["velocity"]) for x in table])
    comparisons["aot_rms"]=compare(avg.rms,np.loadtxt(checked(case+"/mean_rms.tsv"),delimiter="\t",skiprows=1))
    return comparisons


def reader_difference(desktop):
    salsa = SpectralDataset.from_fits([ROOT/"tests/data/fits_files"/r.identity.filename for r in desktop])
    assert [r.identity.filename for r in salsa]==[r.identity.filename for r in desktop]
    result = {"axis":compare([r.velocity for r in salsa],[r.velocity for r in desktop]),
              "mjd":compare([r.metadata.mjd for r in salsa],[r.metadata.mjd for r in desktop])}
    for p in POLARIZATIONS:
        result["samples_"+p]=compare([r.samples(p) for r in salsa],[r.samples(p) for r in desktop])
        attr={"I":"i","V":"v","LHC":"lhc","RHC":"rhc"}[p]
        result["rms_"+p]=compare([getattr(r.rms,attr) for r in salsa],[getattr(r.rms,attr) for r in desktop])
    operations = {
        "nearest":lambda d:average_over_velocity(d,NearestVelocity(1.2)),
        "aov_physical":lambda d:average_over_velocity(d,VelocityInterval(-2,4)),
        "aov_local":lambda d:average_over_velocity(d,ChannelInterval(25,60)),
        "integration_full":lambda d:integrated_flux_density(d,FullNative()),
        "integration_interval":lambda d:integrated_flux_density(d,VelocityInterval(-2,4)),
        "integration_local":lambda d:integrated_flux_density(d,ChannelInterval(25,60)),
        "peak":lambda d:peak_light_curve(d,ChannelInterval(25,60)),
    }
    for name,op in operations.items():
        a,b=op(salsa),op(desktop)
        result[name]={"flux":compare(curve_data(a,"flux"),curve_data(b,"flux")),
                      "different_selected_indices":sum((x.selected.start,x.selected.stop)!=(y.selected.start,y.selected.stop) for x,y in zip(a.rows,b.rows))}
        if name.startswith("integration"):
            result[name]["uncertainty"]=compare(curve_data(a,"integration_uncertainty"),curve_data(b,"integration_uncertainty"))
        if name=="peak":
            result[name]["velocity"]=compare(curve_data(a,"peak_velocity"),curve_data(b,"peak_velocity"))
            result[name]["different_peak_channels"]=sum(x.peak_channels!=y.peak_channels for x,y in zip(a.rows,b.rows))
    avg_s, avg_d=average_over_time(salsa),average_over_time(desktop)
    var_s,var_d=variability(salsa,relative_error=.05),variability(desktop,relative_error=.05)
    result["aot_rms"]=compare(avg_s.rms,avg_d.rms)
    for label,a,b in (("aot",avg_s.flux,avg_d.flux),("VI",var_s.vi,var_d.vi),("FI",var_s.fi,var_d.fi),
                      ("chi2",var_s.reduced_chi_squared,var_d.reduced_chi_squared)):
        result[label]=compare([a.samples(p) for p in POLARIZATIONS],[b.samples(p) for p in POLARIZATIONS])
    return result


if __name__ == "__main__":
    cases=("capture-native-v2","capture-real-v2")
    datasets={case:identical_input_dataset(case) for case in cases}
    report={"algorithm_parity":{case:reference_algorithms(case,d) for case,d in datasets.items()},
            "real_reader_difference":reader_difference(datasets["capture-real-v2"])}
    admission={}
    for path in sorted((DESKTOP_ROOT/"fixtures").glob("*.fits")):
        try:
            NativeSpectrum.from_fits(path)
            admission[path.name]="accepted"
        except FitsLoadError as exc:
            admission[path.name]=str(exc)
    report["original_synthetic_admission"]=admission
    with open(sys.argv[1],"x") as file:
        json.dump(report,file,indent=2)
        file.write("\n")
