"""Independent S.2 Astropy expectations and freshly captured tagged Desktop values."""
from pathlib import Path
import csv
import hashlib
import json
import os

import numpy as np
import pytest

from ncu_salsa_rt4.observation import ObservationIdentity, UnitDeclaration
from ncu_salsa_rt4.spectral_analysis import Coverage, SelectedChannels
from ncu_salsa_rt4.time_series_analysis import (
    TimeSeries, TimeSeriesObservation, TimeSeriesSelection, FrequencyGrid,
    prepare_time_series, generalized_lomb_scargle, phase_fold, spectral_window,
    fit_periodic_model, rank_periodogram_peaks,
)
from ncu_salsa_rt4.scientific_exports import serialize_result, TimeSeriesExportKind

ROOT=Path(__file__).resolve().parents[1]
S2=json.loads((ROOT/"tests/s2/reference_inventory.json").read_text())
S4=json.loads((ROOT/"tests/s4/desktop_inventory.json").read_text())
ASTROPY_ROOT=Path(os.environ.get("SALSA_DESKTOP_REFERENCE",ROOT/S2["artifact_root"]))/"reference"
DESKTOP_ROOT=Path(os.environ.get("SALSA_TIME_SERIES_REFERENCE",ROOT/S4["artifact_root"]))
CASES=sorted({Path(path).parts[1] for path in S2["numerical_tsv_sha256"] if path.startswith("reference/")})


def pinned(root,relative,expected):
    path=root/relative
    if not path.is_file():
        pytest.skip("Pinned reference missing; see S.2/S.4 reproduction instructions")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,relative
    return path


def original(case,name):
    relative=f"{case}/{name}.tsv"
    return np.loadtxt(pinned(ASTROPY_ROOT,relative,S2["numerical_tsv_sha256"]["reference/"+relative]))


def captured(case,name):
    relative=f"{case}/{name}.tsv"
    return np.loadtxt(pinned(DESKTOP_ROOT,relative,S4["sha256"][relative]))


def case_result(case):
    c=original(case,"config")
    source=original(case,"source")
    p=prepare_time_series(TimeSeries.from_arrays(*source.T,unit="K"),
                           TimeSeriesSelection(c[0],c[1],bool(c[2]),bool(c[3]),c[4]))
    r=generalized_lomb_scargle(p,FrequencyGrid.from_bounds(c[5],c[6],int(c[7])))
    fold=phase_fold(p,c[14],c[15],fit_model=True)
    return c,p,r,fold


@pytest.mark.parametrize("case",CASES)
def test_independent_astropy_reference(case):
    c,p,r,fold=case_result(case)
    s=p.statistics
    assert (s.source,s.interval,s.invalid,s.duplicates,s.unique)==tuple(c[8:13])
    assert abs(s.baseline-c[13])<=1e-12
    e,ad=original(case,"trials"),original(case,"admitted")
    np.testing.assert_allclose(r.frequencies,e[:,0],rtol=0,atol=1e-15)
    for a,b in [(r.power,e[:,1]),(r.window.ordinary,e[:,2]),(r.window.weighted,e[:,3])]:
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-9)
    np.testing.assert_allclose(r.fap,e[:,4],rtol=0,atol=2e-8)
    np.testing.assert_allclose([l.power for l in r.significance_levels],c[16:19],rtol=0,atol=1e-8)
    assert abs(r.peaks[0].period-c[14])<=1e-8
    np.testing.assert_array_equal(p.source_indices,ad[:,0])
    np.testing.assert_allclose(p.effective_uncertainties,ad[:,1],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(fold.phases,ad[:,2],rtol=0,atol=2e-12)
    assert np.max(np.abs(fold.model_values-ad[:,3]))<=2e-9*np.max(np.abs(ad[:,3]))
    assert spectral_window(p,0.).ordinary[0]==spectral_window(p,0.).weighted[0]==1.


@pytest.mark.parametrize("case",CASES)
def test_direct_tagged_desktop_reference(case):
    assert S2["desktop_revision"]==S4["desktop_revision"]=="ef979aec254ad3bb1f7ef3a2a93d9dc50507891f"
    c,p,r,fold=case_result(case)
    e=captured(case,"trials")
    # Direct comparison uses the same quantity-specific bounds as the tagged
    # independent tests, not an invented bitwise requirement.
    np.testing.assert_allclose(r.frequencies,e[:,0],rtol=0,atol=1e-15)
    for a,b in [(r.power,e[:,1]),(r.window.ordinary,e[:,2]),(r.window.weighted,e[:,3])]:
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-9,equal_nan=True)
    np.testing.assert_allclose(r.fap,e[:,4],rtol=0,atol=2e-8,equal_nan=True)
    for a,b in [(r.power,e[:,1]),(r.fap,e[:,4])]:
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
    prepared=captured(case,"prepared")
    np.testing.assert_array_equal(p.source_indices,prepared[:,0])
    np.testing.assert_array_equal(p.times,prepared[:,1])
    np.testing.assert_array_equal(p.amplitudes,prepared[:,2])
    np.testing.assert_array_equal(p.input_uncertainties,prepared[:,3])
    np.testing.assert_allclose(p.effective_uncertainties,prepared[:,4],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(p.weights,prepared[:,5],rtol=1e-12,atol=1e-15)
    s=p.statistics
    stats=captured(case,"statistics")
    np.testing.assert_array_equal([s.source,s.interval,s.invalid,s.invalid_time,s.duplicates,s.unique],stats[:6])
    np.testing.assert_allclose([s.baseline,p.origin,p.variance_time],stats[6:],rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal([peak.index for peak in r.peaks],np.atleast_1d(captured(case,"peaks")))
    np.testing.assert_allclose([l.power for l in r.significance_levels],captured(case,"levels"),rtol=0,atol=1e-8)
    model=fold.model
    coef=captured(case,"model")
    np.testing.assert_allclose([model.origin,model.frequency],coef[:2],rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose([model.offset,model.cosine,model.sine],coef[2:5],rtol=2e-9,atol=2e-9*np.max(np.abs(coef[2:5])))
    np.testing.assert_allclose(model.power,coef[5],rtol=0,atol=2e-9)
    folded=captured(case,"folded")
    np.testing.assert_array_equal(np.arange(len(p)),folded[:,0])
    np.testing.assert_allclose(fold.phases,folded[:,1],rtol=0,atol=2e-12)
    assert np.max(np.abs(fold.model_values-folded[:,2]))<=2e-9*np.max(np.abs(folded[:,2]))


def rows(text,delimiter=","):
    return list(csv.DictReader((line for line in text.splitlines() if not line.startswith("#")),delimiter=delimiter))


def test_tagged_export_reference():
    # The actual tagged test's dedup fixture and exports, with scalar
    # identity/selection provenance supplied explicitly.
    d=UnitDeclaration("explicit",True,"K",False,None)
    info=tuple(TimeSeriesObservation(ObservationIdentity.create(f"epoch-{i}",f"epoch-{i}"),i,
                                     selected=SelectedChannels(1,2,1.2,1.2,1.2,Coverage.COMPLETE),
                                     declarations=(d,)) for i in range(1,10))
    source=TimeSeries.from_arrays([6,6,6,7,8,9,10,np.nan,11],[1,2,9,0,-2,3,2,1,np.nan],
                                  [0,1,.01,1,1,1,1,1,1],observations=info,label="dedup",
                                  uncertainty_model="original_channel_rms_not_mean_uncertainty")
    p=prepare_time_series(source,TimeSeriesSelection(6,11))
    grid=FrequencyGrid.from_bounds(.06,.44,39)
    result=generalized_lomb_scargle(p,grid)
    folded=phase_fold(p,2,8,fit_model=True)
    for filename,actual,delimiter in (
        ("folded.csv",serialize_result(folded),";"),
        ("window.csv",serialize_result(result,time_series_kind=TimeSeriesExportKind.WEIGHTED_WINDOW),","),
    ):
        path=ASTROPY_ROOT/filename
        if not path.is_file():
            pytest.skip("Tagged exporter reference missing")
        expected=rows(path.read_text(),delimiter)
        out=rows(actual)
        assert list(out[0])[:len(expected[0])]==list(expected[0])
        for x,y in zip(out,expected,strict=True):
            for key in y:
                if key=="observation_path":
                    assert x[key]==y[key]
                else:
                    np.testing.assert_allclose(float(x[key]),float(y[key]),rtol=1e-12,atol=1e-12,equal_nan=True)
    # Tagged periodogram text has whitespace-separated numeric columns.
    path=ASTROPY_ROOT/"periodogram.txt"
    expected=[
        line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    rendered=rows(serialize_result(result))
    # Header is a non-comment first line in the tagged text exporter.
    header=expected.pop(0)
    assert header==["frequency_day^-1","period_days","GLS_standard_power","Baluev_FAP"]
    for x,y in zip(rendered,expected,strict=True):
        np.testing.assert_allclose([float(x[k]) for k in header],list(map(float,y)),rtol=1e-12,atol=1e-12)
