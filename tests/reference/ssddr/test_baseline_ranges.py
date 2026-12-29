import numpy as np
import pytest

from ncu_salsa_rt4 import reduction as r


@pytest.mark.parametrize("size", [1502, 2048, 4096, 6000, 8192])
@pytest.mark.parametrize("on_off", [True, False])
@pytest.mark.parametrize("degree", [1, 3, 10])
def test_actual_support(size, on_off, degree, monkeypatch):
    x = np.arange(1., size + 1)
    y = np.sin(x / 8.)
    calls = []
    original = np.polyfit

    def observe(axis, row, *args, **kwargs):
        calls.append((axis, row))
        return original(axis, row, *args, **kwargs)

    monkeypatch.setattr(np, "polyfit", observe)
    bounds = r.default_scan_ranges(size, on_off=on_off)
    trace = r.fit_scan_residual(y, bounds, degree, on_off=on_off)
    n = size if on_off else size // 2
    assert trace.contribution.size == n
    v = np.linspace(20, -20, n)
    final = r.finalize_spectrum(v, trace.contribution, baseline=r.FinalBaseline(degree, r.default_final_ranges(n)))
    for (actual, values), axis, row, fit in zip(calls, (x, v), (y, trace.contribution), (trace.fit, final.fit), strict=True):
        np.testing.assert_array_equal(actual, axis[fit.mask])
        np.testing.assert_array_equal(values, row[fit.mask])
        c = r.baseline_coverage(axis, fit.mask, degree)
        assert c.first == max(10, len(axis) // 100) + 1
        assert c.last == len(axis) - max(10, len(axis) // 100)
        assert not c.risky
        assert not fit.mask[len(axis)//(2 if fit is final.fit or on_off else 4)]
    if not on_off:
        assert not trace.fit.mask[3*size//4]
    if size == 4096:
        if on_off:
            assert bounds == ((11, 1800), (2201, 4086))
            assert r.default_final_ranges(n) == ((10, 1800), (2200, 4086))
        else:
            assert bounds == ((10, 824), (1224, 2872), (3272, 4086))
            assert r.default_final_ranges(n) == ((10, 900), (1100, 2038))


def test_manual_legacy_and_invalid_support():
    x = np.linspace(-1., 1., 4097)
    mask = r.channel_mask(x.size, [(10, 900), (1100, 2038), (1100, 1800)], inclusive=False)
    y = x.copy()
    y[80] = np.nan
    fit = r.fit_baseline(x, y, mask, 10)
    c = r.baseline_coverage(x, fit.mask, 10)
    assert c.risky and c.count == 1797 and c.last == 2038 and c.outside_fraction > .5
    with pytest.raises(r.BaselineSupportError, match="1797/4097"):
        c.require_automatic_support()
    for intervals in [[(-1, 3)], [(1, 4098)], [(True, 5)]]:
        with pytest.raises(ValueError):
            r.channel_mask(x.size, intervals, inclusive=False)
    for degree in [True, -1, 1.5]:
        with pytest.raises(ValueError):
            r.fit_baseline(x, y, mask, degree)
    for bad in [np.ones_like(x), x * np.nan, 1 + x * 1e-12]:
        with pytest.raises(ValueError):
            r.fit_baseline(bad, y, mask, 3)
    with pytest.raises(r.BaselineSupportError, match="distinct finite") as error:
        r.fit_baseline(x, y, ~np.ones_like(mask), 1)
    assert "0/4097" in error.value.diagnostic


def test_extrapolation_is_not_an_internal_gap():
    axis = np.arange(4096.)
    data = np.sin(axis / 50)
    for bounds, risky in [([(40, 1000), (3040, 4055)], False), ([(40, 3000)], True)]:
        fit = r.fit_baseline(axis, data, r.channel_mask(4096, bounds), 10)
        assert fit.coverage.risky is risky
        if risky:
            with pytest.raises(r.BaselineSupportError, match="Extrapolation"):
                fit.coverage.require_automatic_support()


def test_mandatory_one_channel_cut_does_not_veto_full_continuum():
    fit = r.fit_scan_residual(np.arange(16.), [(1, 16)], 10, on_off=True).fit
    assert fit.coverage.risky
    fit.coverage.require_automatic_support()
