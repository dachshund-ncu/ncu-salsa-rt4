"""Focused S.4 contracts, analytic signals and independent edge cases."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import StringIO
from pathlib import Path
import csv
import math
import weakref

import numpy as np
import pytest

from ncu_salsa_rt4 import SpectralDataset
from ncu_salsa_rt4.observation import ObservationIdentity, UnitDeclaration
from ncu_salsa_rt4.spectral_analysis import (
    VelocityInterval, ChannelInterval, FullNative, average_over_velocity,
    light_curve_at_velocity, integrated_flux_density, peak_light_curve,
)
from ncu_salsa_rt4.time_series_analysis import (
    TimeSeries, TimeSeriesObservation, TimeSeriesSelection, RejectionReason,
    FrequencyGrid, TrialStatus, prepare_time_series, suggested_periods, make_frequency_grid,
    generalized_lomb_scargle, spectral_window, false_alarm_probability, false_alarm_level,
    rank_periodogram_peaks, fit_periodic_model, evaluate_periodic_model, phase_fold,
)
from ncu_salsa_rt4.scientific_exports import serialize_result, write_result, TimeSeriesExportKind


def prepare(t,y,e=None,*,weighted=True,calibration=False,fraction=.1,lo=None,hi=None,**options):
    t=np.asarray(t)
    return prepare_time_series(TimeSeries.from_arrays(t,y,e,**options),
                              TimeSeriesSelection(float(np.nanmin(t)) if lo is None else lo,
                                                  float(np.nanmax(t)) if hi is None else hi,
                                                  weighted,calibration,fraction))


def test_preparation_membership_validity_precedes_deduplication():
    times=[6,6,6,7,8,9,10,np.nan,11,12,4,8]
    amplitudes=[1,2,9,0,-2,3,2,1,np.nan,4,7,8]
    rms=[0,1,.01,1,1,1,1,1,1,1,1,-1]
    p=prepare(times,amplitudes,rms,lo=6,hi=11)
    assert p.source_indices.tolist()==[1,3,4,5,6]
    assert p.original_to_prepared.tolist()==[-1,0,-1,1,2,3,4,-1,-1,-1,-1,-1]
    s=p.statistics
    assert (s.source,s.interval,s.invalid,s.invalid_time,s.duplicates,s.unique,s.valid,s.baseline)==(12,9,4,1,1,5,6,4)
    rejected={r.source_index:r for r in p.rejected}
    assert rejected[0].reason==RejectionReason.INVALID_UNCERTAINTY
    assert rejected[2].duplicate_of==0
    assert rejected[7].reason==RejectionReason.INVALID_TIMESTAMP
    assert rejected[8].reason==RejectionReason.INVALID_AMPLITUDE
    assert rejected[9].reason==RejectionReason.OUTSIDE_INTERVAL
    assert p.origin==6 and p.variance_time==pytest.approx(2)
    np.testing.assert_allclose(p.weights, .2)
    assert len(p.source)==12
    unweighted=prepare(times,amplitudes,rms,lo=6,hi=11,weighted=False,calibration=True)
    assert unweighted.source_indices.tolist()==[0,3,4,5,6]
    assert unweighted.effective_uncertainties[0]==.1
    np.testing.assert_allclose(unweighted.weights,.2)
    unordered=prepare([5,2,4,1,3],[1,2,3,4,5],[1]*5)
    assert unordered.times.tolist()==[5,2,4,1,3]
    assert unordered.origin==5 and unordered.statistics.baseline==4


def test_weighting_calibration_and_invalid_uncertainties():
    p=prepare([1,2,3,4,5],[4,-3,0,8,9],[2,1,0,np.nan,-1],
              weighted=True,calibration=True,fraction=.5)
    assert p.source_indices.tolist()==[0,1]
    np.testing.assert_allclose(p.effective_uncertainties,[math.hypot(2,2),math.hypot(1,-1.5)])
    expected=1/p.effective_uncertainties**2
    expected/=expected.sum()
    np.testing.assert_allclose(p.weights,expected)
    u=prepare([1,2,3,4,5],[4,-3,0,8,9],None,weighted=False)
    assert len(u)==5 and np.isnan(u.effective_uncertainties).all()
    np.testing.assert_allclose(u.weights,.2)
    assert len(prepare([1,2,3,4],[1,2,3,4],None))==0
    zero=prepare([1,2,3,4],[4,-3,0,8],[0,0,0,0],calibration=True,fraction=.5)
    assert zero.source_indices.tolist()==[0,1,3]
    with pytest.raises(ValueError,match="dynamic range"):
        prepare([1,2,3,4],[1,2,3,4],[1e-300,1e300,1,1])
    with pytest.raises(ValueError):
        TimeSeriesSelection(1,2,calibration_fraction=-1)


def test_known_periodic_signal_weighted_and_unweighted():
    t=np.arange(100,dtype=float)*.91+59000
    f=.14
    y=4.+3*np.cos(2*np.pi*f*(t-t[0]))-2*np.sin(2*np.pi*f*(t-t[0]))
    for weighted in (True,False):
        p=prepare(t,y,np.linspace(.1,1,len(t)),weighted=weighted)
        grid=FrequencyGrid.from_bounds(.04,.24,201)
        result=generalized_lomb_scargle(p,grid)
        assert result.peaks[0].frequency==pytest.approx(f)
        assert result.peaks[0].power==pytest.approx(1.,abs=1e-14)
        model=fit_periodic_model(p,f)
        np.testing.assert_allclose([model.offset,model.cosine,model.sine],[4,3,-2],atol=2e-12)
        assert model.amplitude==pytest.approx(math.sqrt(13))
        assert model.phase_radians==pytest.approx(math.atan2(-2,3))
        np.testing.assert_allclose(evaluate_periodic_model(model,times=t),y,atol=2e-12)
        folded=phase_fold(p,1/f,t[0]+5,fit_model=True)
        assert np.array_equal(folded.source_indices,p.source_indices)
        np.testing.assert_allclose(folded.model_values,y,atol=2e-10)
        np.testing.assert_array_equal(spectral_window(p,grid).ordinary,result.window.ordinary)
        np.testing.assert_array_equal(spectral_window(p,grid).weighted,result.window.weighted)


def test_frequency_grid_limits_and_suggestions():
    p=prepare([4,1,11,2,7],[4,1,11,2,7],[1]*5)
    assert suggested_periods(p)==(6.,10.) # upper median gaps [1,2,3,4]
    grid=make_frequency_grid(p,2,10,5)
    assert grid.minimum==.1 and grid.maximum==.5 and grid.count==21
    assert grid.step==.02
    explicit=FrequencyGrid.from_frequencies([.01,.015,.2])
    assert explicit.step is None
    np.testing.assert_array_equal(generalized_lomb_scargle(p,explicit).frequencies,[.01,.015,.2])
    for args in ((0,1,5),(.2,.1,5),(.1,.2,0),(.1,.2,200002),(.1,.2,2.5)):
        with pytest.raises(ValueError):
            FrequencyGrid.from_bounds(*args)
    for f in ([.1,.1],[.1,np.nan],[0,.1],[.3,.1]):
        with pytest.raises(ValueError):
            FrequencyGrid.from_frequencies(f)
    with pytest.raises(ValueError):
        make_frequency_grid(p,1e-8,10,100)
    with pytest.raises(ValueError):
        fit_periodic_model(p,1e12)
    many=prepare(np.arange(2000),np.arange(2000),np.ones(2000))
    with pytest.raises(ValueError,match="250 million"):
        generalized_lomb_scargle(many,FrequencyGrid.from_bounds(.01,.5,200001))


def test_singular_constant_and_low_frequency_window():
    p=prepare([1,2,3,4],[1,2,4,3],[1]*4)
    singular=fit_periodic_model(p,1.)
    assert singular.status==TrialStatus.SINGULAR and math.isnan(singular.power)
    assert fit_periodic_model(p,0.).status==TrialStatus.ZERO_FREQUENCY
    r=generalized_lomb_scargle(p,FrequencyGrid.from_frequencies([.000000001,.2,.3,1.]))
    assert r.status[-1]==TrialStatus.SINGULAR and math.isnan(r.power[-1])
    assert r.status[0]==TrialStatus.SINGULAR
    assert r.window.ordinary[-1]==1.
    np.testing.assert_allclose(spectral_window(p,[0.,.5,1.]).ordinary,[1,0,1],atol=1e-15)
    assert (np.isnan(r.fap)).all() and all(math.isnan(x.power) for x in r.significance_levels)
    c=prepare([1,2,3,4,5],[2]*5,[1]*5)
    with pytest.raises(ValueError,match="Constant"):
        generalized_lomb_scargle(c,FrequencyGrid.from_bounds(.1,.4,5))
    assert fit_periodic_model(c,.15).status==TrialStatus.UNDEFINED_VARIANCE
    assert spectral_window(c,0.).ordinary[0]==1.
    nearly=prepare(np.arange(30),2+1e-12*np.sin(np.arange(30)),np.ones(30))
    assert np.isfinite(generalized_lomb_scargle(nearly,FrequencyGrid.from_bounds(.01,.4,20)).power).any()
    only=prepare([5]*4,[1,2,3,4],[1]*4)
    assert len(only)==1
    assert spectral_window(only,1000.).weighted[0]==1.
    with pytest.raises(ValueError,match="four"):
        generalized_lomb_scargle(only,FrequencyGrid.from_bounds(.1,.4,4))
    with pytest.raises(ValueError,match="singular"):
        generalized_lomb_scargle(p,FrequencyGrid.from_frequencies([1.,2.]))


def test_fap_boundaries_and_peaks():
    p=prepare(np.arange(10),np.arange(10),np.linspace(.1,1,10))
    powers=[0.,np.nextafter(0.,1.),.2,.9,np.nextafter(1.,0.),1.,-1.,1.1,np.nan]
    fap=false_alarm_probability(p,powers,.5)
    assert fap[0]==1 and fap[5]==0 and np.isnan(fap[-3:]).all()
    assert np.all(np.diff(fap[:6])<=0)
    assert np.all((fap[:6]>=0)&(fap[:6]<=1))
    assert math.isnan(false_alarm_probability(p,.5,0))
    for probability in (.1,.001,1e-8,1e-12):
        level=false_alarm_level(p,probability,.5)
        assert false_alarm_probability(p,level,.5)==pytest.approx(probability,rel=1e-8,abs=1e-15)
    assert math.isnan(false_alarm_level(p,1.,.5))
    assert false_alarm_probability(p,.7,1.)>false_alarm_probability(p,.7,.5)
    f=np.arange(1,10,dtype=float)
    values=[.8,.8,.2,np.nan,.8,.8,.2,.9,.9]
    peaks=rank_periodogram_peaks(f,values)
    assert [x.index for x in peaks]==[7,0,4]
    assert [x.index for x in rank_periodogram_peaks(f,values,max_count=2)]==[7,0]
    assert rank_periodogram_peaks(f,np.full(9,np.nan))==()


def test_phase_wrap_and_precision_guard():
    p=prepare([6,7,8,9,10],[1,2,3,4,5],[1]*5)
    fold=phase_fold(p,2.,8.)
    np.testing.assert_array_equal(fold.phases,[0,.5,0,.5,0])
    np.testing.assert_array_equal(fold.source_indices,p.source_indices)
    with pytest.raises(ValueError,match="precision"):
        phase_fold(p,1e-13,8.)
    with pytest.raises(ValueError):
        phase_fold(p,0,8.)
    long=prepare([50000,49999,60000,58000],[1,2,3,4],[1]*4)
    expected=((long.times-51000)/3.14159)%1
    np.testing.assert_array_equal(phase_fold(long,3.14159,51000).phases,expected)


def test_units_and_result_ownership_concurrent_calls():
    t=np.arange(20,dtype=float)+60000
    y=np.sin(np.arange(20))
    p=prepare(t,y,np.ones(20),units=["K","Jy",None,None]*5)
    q=prepare(t,y,np.ones(20),unit="K")
    grid=FrequencyGrid.from_bounds(.03,.4,100)
    r=generalized_lomb_scargle(p,grid)
    assert p.unit_diagnostics.conflicting and p.unit_diagnostics.undeclared_count==10
    np.testing.assert_array_equal(r.power,generalized_lomb_scargle(q,grid).power)
    originals=[p.source.times,p.source.amplitudes,p.source.uncertainties,p.source_indices,
               p.original_to_prepared,p.weights,p.effective_uncertainties,p.times,r.frequencies,r.power,r.fap,r.status,
               r.window.ordinary,r.window.weighted,phase_fold(p,4.,60000).phases]
    for array in originals:
        with pytest.raises(ValueError):
            array.setflags(write=True)
    before=r.power.tobytes()
    view=r.power
    view.shape=(10,10)
    assert r.power.shape==(100,)
    def callback(_): return generalized_lomb_scargle(p,grid).power.tobytes()
    with ThreadPoolExecutor(4) as pool:
        assert all(x==before for x in pool.map(callback,range(10)))
    assert len(p.source)==20


def test_real_s3_curves_conversion_and_export(tmp_path):
    paths=sorted((Path(__file__).parent/"data/fits_files").glob("cepa_*_AVR.fits"))
    d=SpectralDataset.from_fits(paths)
    ref=weakref.ref(d[0])
    curves=[light_curve_at_velocity(d,1.2),average_over_velocity(d,VelocityInterval(-2,4)),
            integrated_flux_density(d,FullNative()),peak_light_curve(d,ChannelInterval(101,120))]
    series=[]
    for curve in curves:
        for pol,index in (("I",0),("V",1),("LHC",2),("RHC",3)):
            source=TimeSeries.from_curve(curve,pol,label="Cep A")
            expected=[r.integration_uncertainty[index] if r.integration_uncertainty is not None
                      else getattr(r.channel_rms,pol.lower()) for r in curve.rows]
            np.testing.assert_array_equal(source.uncertainties,expected)
            assert [x.identity for x in source.observations]==[r.observation.identity for r in curve.rows]
            assert source.observations[0].selected==curve.rows[0].selected
            assert source.observations[0].channel_rms==getattr(curve.rows[0].channel_rms,pol.lower())
            assert source.uncertainty_model==curve.uncertainty_model
            assert source.unit_diagnostics.undeclared_count>0
            p=prepare_time_series(source,TimeSeriesSelection(source.times.min(),source.times.max()))
            if len(p)>=4:
                r=generalized_lomb_scargle(p,FrequencyGrid.from_bounds(.001,.05,401))
                assert np.isfinite(r.power).any()
        series.append(TimeSeries.from_curve(curve,"I"))
    del d,curves,curve
    assert ref() is None # scalar sources don't hold native spectral records
    source=series[2] # integrated errors, not channel RMS
    p=prepare_time_series(source,TimeSeriesSelection(source.times.min(),source.times.max()))
    r=generalized_lomb_scargle(p,FrequencyGrid.from_bounds(.001,.05,101))
    fold=phase_fold(p,r.peaks[0].period,p.origin,fit_model=True)
    text=serialize_result(fold)
    data=list(csv.DictReader(StringIO("\n".join(x for x in text.splitlines() if not x.startswith("#")))))
    assert data[0]["observation_id"]==source.observations[p.source_indices[0]].identity.observation_id
    assert "original_integration_uncertainty" in data[0]
    assert float(data[0]["original_integration_uncertainty"])==p.input_uncertainties[0]
    assert "original_RMS" not in data[0]
    for kind in (TimeSeriesExportKind.PERIODOGRAM,TimeSeriesExportKind.ORDINARY_WINDOW,
                 TimeSeriesExportKind.WEIGHTED_WINDOW,TimeSeriesExportKind.PEAKS,
                 TimeSeriesExportKind.SIGNIFICANCE,TimeSeriesExportKind.MODEL):
        value=serialize_result(r,time_series_kind=kind,delimiter="\t")
        assert "GLS_standard_power" in value or "window_power" in value
    assert "source_snapshot_index" in serialize_result(p)
    assert "window_power" in serialize_result(spectral_window(p,[0,.1]))
    assert "origin_MJD" in serialize_result(r.best_model)
    target=tmp_path/"folded.csv"
    write_result(fold,target)
    with pytest.raises(FileExistsError):
        write_result(fold,target)
    with pytest.raises(ValueError):
        write_result(fold,tmp_path/"invalid.csv",time_series_kind=TimeSeriesExportKind.PEAKS)
    assert not (tmp_path/"invalid.csv").exists()
    assert "source_uncertainty_model" in text
