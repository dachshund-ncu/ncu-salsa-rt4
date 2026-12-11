"""Bitwise S.5F checks against the accepted S.5E moment and ranking order.

The reference below deliberately materializes the old intermediates. It is
not the faster path and must not be updated to agree with changed science.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import weakref

import numpy as np
import pytest

from ncu_salsa_rt4 import time_series_analysis as ts
from ncu_salsa_rt4.scientific_exports import serialize_result, TimeSeriesExportKind


def _sum(values):
    np.add.accumulate(values, axis=-1, out=values)
    return values[..., -1].copy()


class _ReferenceSums:
    def __init__(self, p, *, signal):
        self.time = p.times - p.origin
        self.weights = p.weights
        self.weight_sum = float(_sum(self.weights.copy()))
        self.mean = self.variance = self.scale = 0.
        self.signal = None
        if signal:
            y = p.amplitudes
            self.scale = float(np.max(np.abs(y))) or 1.
            scaled = y / self.scale
            self.mean = float(_sum(self.weights * scaled / self.weight_sum))
            self.signal = scaled - self.mean
            self.variance = float(_sum(self.weights * self.signal * self.signal))
            if np.all(y == y[0]):
                self.variance = 0.


def _reference_evaluate(sums, frequencies, *, fit, window, scratch=None):
    cycles = frequencies[:, None] * sums.time
    angle = (cycles - np.rint(cycles)) * (2*math.pi)
    cs, sn = np.cos(angle), np.sin(angle)
    w = sums.weights
    c = _sum(cs*w)/sums.weight_sum
    s = _sum(sn*w)/sums.weight_sum
    ordinary = weighted = None
    if window:
        n = sums.time.size
        uc, us = _sum(cs.copy())/n, _sum(sn.copy())/n
        ordinary = uc*uc + us*us
        weighted = c*c + s*s
    if not fit:
        return ordinary, weighted
    x, z = cs-c[:, None], sn-s[:, None]
    cc, ss, sc = _sum(w*x*x), _sum(w*z*z), _sum(w*x*z)
    wy = w*sums.signal
    yc, ys = _sum(wy*x), _sum(wy*z)
    high = (cc+ss+np.hypot(cc-ss, 2*sc))/2
    det = cc*ss-sc*sc
    status = np.full(frequencies.size, ts.TrialStatus.VALID, dtype=np.uint8)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        singular = ~((high>0)&(det>0)&(det/(high*high)>1e-12))
        a = (ss*yc-sc*ys)/det
        b = (cc*ys-sc*yc)/det
        power = (a*yc+b*ys)/sums.variance
        status[singular] = ts.TrialStatus.SINGULAR
        bad = ~np.isfinite(power)|(power < -1e-10)|(power > 1+1e-10)
        status[(status==0)&bad] = ts.TrialStatus.INVALID_POWER
        cosine, sine = a*sums.scale, b*sums.scale
        offset = (sums.mean-a*c-b*s)*sums.scale
        bad_model = ~(np.isfinite(offset)&np.isfinite(cosine)&np.isfinite(sine))
        status[(status==0)&bad_model] = ts.TrialStatus.INVALID_MODEL
        if not sums.variance>0 or not math.isfinite(sums.variance):
            status[:] = ts.TrialStatus.UNDEFINED_VARIANCE
        status[frequencies==0.] = ts.TrialStatus.ZERO_FREQUENCY
        power = np.clip(power,0.,1.)
        for row in (power, offset, cosine, sine):
            row[status!=0] = float("nan")
    return power, status, offset, cosine, sine, ordinary, weighted


def _bits(actual, reference):
    if reference is None:
        assert actual is None
    else:
        a, b = np.asarray(actual), np.asarray(reference)
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes()


def _prepared(n, weighted, case):
    rng = np.random.default_rng(9864+n)
    t = 59000 + np.arange(n, dtype=float)
    if case != "regular":
        t += rng.uniform(-.25,.25,n)
        t = t[::-1]  # negative offsets, first occurrence not earliest
    y = rng.normal(size=n)
    y[0] = -0.
    if case == "near_zero":
        y *= 1e-300
    elif case == "near_constant":
        y = 2. + y * 1e-13
    elif case == "constant":
        y[:] = -0.
    elif case == "cancellation":
        y[::4] = 1e300
        y[2::4] = -1e300
    e = rng.uniform(.1,2.,n)
    if case == "duplicates":
        # An invalid first duplicate must not discard the later valid row.
        t = np.r_[t[0], t, t[0], np.nan, np.inf]
        y = np.r_[np.nan, y, 42., 1., 1.]
        e = np.r_[1., e, 1., 1., 1.]
    return ts.prepare_time_series(ts.TimeSeries.from_arrays(t,y,e,unit="K"),
                                  ts.TimeSeriesSelection(float(np.min(t[np.isfinite(t)])),
                                                         float(np.max(t[np.isfinite(t)])),weighted))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n,case", [(1,"regular"), (5,"regular"), (128,"duplicates"),
                                    (129,"near_zero"), (521,"near_constant"),
                                    (3600,"cancellation"), (13,"constant")])
def test_bounded_moments_preserve_s5e_bits(n, case, weighted):
    p = _prepared(n,weighted,case)
    f = np.r_[0., -0., 1e-12, np.linspace(.001,.9,73), 1., 2.]
    # The reference consumes a different layout of blocks.
    # Assert every power, status, model coefficient and window, including
    # the NaN/sign-bit representation, not just tolerance of final power.
    for fit,window in ((False,True),(True,False),(True,True)):
        ref = _ReferenceSums(p,signal=fit)
        sums = ts._Sums(p,signal=fit)
        for name in ("weight_sum","mean","variance","scale"):
            _bits(getattr(sums,name),getattr(ref,name))
        expected = _reference_evaluate(ref,f,fit=fit,window=window)
        scratch = ts._TrialScratch(min(7,f.size),len(p))
        pieces = []
        for start in range(0,f.size,7):
            pieces.append(ts._evaluate(sums,f[start:start+7],fit=fit,window=window,scratch=scratch))
        # Reuse must not overwrite earlier returned vectors.
        for a,b in zip(zip(*pieces),expected,strict=True):
            _bits(None if b is None else np.concatenate(a),b)


def _reference_rank(f, p, probabilities, count):
    peaks = []
    i = 0
    while i < p.size:
        if not math.isfinite(p[i]):
            i += 1
            continue
        end = i + 1
        while end < p.size and p[end] == p[i]:
            end += 1
        if ((i == 0 or not math.isfinite(p[i-1]) or p[i] > p[i-1]) and
                (end == p.size or not math.isfinite(p[end]) or p[i] > p[end])):
            peaks.append(i)
        i = end
    peaks.sort(key=lambda j: -p[j])
    return tuple(ts.PeriodogramPeak(j,float(f[j]),float(1/f[j]),float(p[j]),float(probabilities[j]))
                 for j in peaks[:count])


def test_rank_exact_plateau_gaps_ties_and_long_grid():
    rng = np.random.default_rng(335)
    cases = [
        [], [-0.], [-0.,0.], [-0.,-1.,0.], [np.nan,np.inf,-np.inf,np.nan],
        [3.,3.,np.nan,3.,np.inf,3.,3.,2.,np.nextafter(3.,4.)],
        np.zeros(200001),
        np.r_[np.ones(100000),np.nan,np.ones(100000)],
        np.tile([.9,.1],100001)[:200001],
        rng.choice([-.0,.0,.2,np.nextafter(.2,1),.9,np.inf,-np.inf,np.nan],size=200001),
    ]
    for powers in cases:
        p = np.asarray(powers)
        f = np.arange(1,p.size+1,dtype=float)
        prob = np.full(p.size,np.nan)
        if p.size:
            prob[0] = -0.
        # Test full output and limited stable ties.
        expected = _reference_rank(f,p,prob,None)
        for count in (None,0,1,np.int64(10),300000):
            result = ts.rank_periodogram_peaks(f,p,prob,max_count=count)
            assert [r.index for r in result] == [r.index for r in expected[:count]]
            a = np.array([(r.frequency,r.period,r.power,r.fap) for r in result])
            b = np.array([(r.frequency,r.period,r.power,r.fap) for r in expected[:count]])
            _bits(a,b)


@pytest.mark.parametrize("budget",[4096,32768,262144])
def test_full_results_and_exports_exact_with_reference(monkeypatch,budget):
    p = _prepared(521,True,"duplicates")
    grid = ts.FrequencyGrid.from_frequencies(np.r_[1e-12,np.linspace(.003,.49,129),1.])
    monkeypatch.setattr(ts,"_BLOCK_CELLS",budget)
    actual = ts.generalized_lomb_scargle(p,grid,max_peaks=12)
    folded = ts.phase_fold(p,actual.best_model.period,p.origin+5.,fit_model=True)
    monkeypatch.setattr(ts,"_BLOCK_CELLS",262144)
    monkeypatch.setattr(ts,"_Sums",_ReferenceSums)
    monkeypatch.setattr(ts,"_evaluate",_reference_evaluate)
    expected = ts.generalized_lomb_scargle(p,grid,max_peaks=12)
    expected_fold = ts.phase_fold(p,expected.best_model.period,p.origin+5.,fit_model=True)
    for a,b in ((actual.power,expected.power),(actual.status,expected.status),
                (actual.fap,expected.fap),(actual.window.ordinary,expected.window.ordinary),
                (actual.window.weighted,expected.window.weighted),
                (folded.phases,expected_fold.phases),(folded.model_values,expected_fold.model_values)):
        _bits(a,b)
    for kind in (None,TimeSeriesExportKind.ORDINARY_WINDOW,TimeSeriesExportKind.WEIGHTED_WINDOW,
                 TimeSeriesExportKind.PEAKS,TimeSeriesExportKind.SIGNIFICANCE,TimeSeriesExportKind.MODEL):
        assert serialize_result(actual,time_series_kind=kind) == serialize_result(expected,time_series_kind=kind)
    assert serialize_result(folded) == serialize_result(expected_fold)


def test_scratch_allocated_once_and_released(monkeypatch):
    original = ts._TrialScratch
    created = []
    class Tracked(original):
        def __init__(self,trials,observations):
            super().__init__(trials,observations)
            created.append((trials, observations, tuple(weakref.ref(x) for x in
                                                       (self.work,self.cosine,self.sine))))
    monkeypatch.setattr(ts,"_TrialScratch",Tracked)
    p = _prepared(3600,True,"regular")
    g = ts.FrequencyGrid.from_bounds(.001,.4,140)
    result = ts.generalized_lomb_scargle(p,g,max_peaks=5)
    # One block workspace for the scan; one row for the best-model fit.
    assert len(created) == 2
    assert created[0][:2] == (ts._BLOCK_CELLS//len(p),len(p))
    assert created[1][:2] == (1,len(p))
    assert all(ref() is None for _,_,refs in created for ref in refs)
    assert ts._block_size(ts._BLOCK_CELLS+1) == 1
    actual = result.power.tobytes()
    with ThreadPoolExecutor(4) as pool:
        for power in pool.map(lambda _:ts.generalized_lomb_scargle(p,g).power.tobytes(),range(8)):
            assert power == actual
    assert result.power.tobytes() == actual
    assert all(ref() is None for _,_,refs in created for ref in refs)
    with pytest.raises(ValueError, match="singular"):
        ts.generalized_lomb_scargle(p, ts.FrequencyGrid.from_frequencies([1e-20,2e-20]))
    assert all(ref() is None for _,_,refs in created for ref in refs)


def test_single_row_fallback_above_scratch_budget():
    p = _prepared(ts._BLOCK_CELLS+1, True, "regular")
    f = np.array([.001,.013,.301])
    expected = _reference_evaluate(_ReferenceSums(p,signal=True),f,fit=True,window=True)
    power,status,ordinary,weighted = ts._scan_trials(p,f,True)
    for actual, reference in zip((power,status,ordinary,weighted),
                                 (expected[0],expected[1],expected[5],expected[6]),strict=True):
        _bits(actual,reference)


def test_significance_factor_reused_without_changing_bisection(monkeypatch):
    p = _prepared(128,True,"regular")
    grid = ts.FrequencyGrid.from_bounds(.001,.4,100)
    probabilities = [1e-15,.1,float("nan"),.1,1.,0.,.01]
    expected = [ts.false_alarm_level(p,q,grid.maximum) for q in probabilities]
    factor = ts._significance_factor
    calls = []
    def tracked(*args):
        calls.append(1)
        return factor(*args)
    monkeypatch.setattr(ts,"_significance_factor",tracked)
    result = ts.generalized_lomb_scargle(p,grid,probabilities=iter(probabilities))
    assert len(calls) == 1
    _bits([x.power for x in result.significance_levels],expected)
    _bits(result.fap,ts.false_alarm_probability(p,result.power,grid.maximum))
