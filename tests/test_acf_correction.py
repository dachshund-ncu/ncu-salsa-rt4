"""Optimized ACF contracts. The scalar Van Vleck thresholds are different."""

import numpy as np
import pytest

from ncu_salsa_rt4.scan import Scan


pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


def correct(samples):
    scan = Scan.__new__(Scan)
    scan.auto = samples
    scan.correct_auto_optimized()
    return scan


@pytest.mark.parametrize("bbc", range(4))
@pytest.mark.parametrize(("first", "lag", "tail", "multiple", "nmax"), [
    (16, 2, 0, 0, 0),     # zero mean
    (1, 2, 2, 0, 0),      # half rounds to even
    (1, 2, .5, 2, 0),     # nonzero multiple, truncated Nmax
    (16, 1, 1, 16, 1),    # zero lag after bias subtraction
    (0, 0, 0, 0, 0),      # empty BBC
])
def test_zero_denominators_are_local(bbc, first, lag, tail, multiple, nmax):
    samples = np.ones((4, 4097))
    samples[:, :2] = [16, 2]
    control = correct(samples)
    if first == lag == tail == 0:
        samples[bbc] = 0
    samples[bbc, 3857:] = tail
    samples[bbc, :2] = [first, lag]
    scan = correct(samples)
    assert scan.multiple.dtype == scan.Nmax.dtype == np.int64
    assert scan.r0.dtype == scan.bias0.dtype == scan.auto.dtype == np.float64
    assert scan.multiple[bbc] == multiple
    assert scan.Nmax[bbc] == nmax
    assert scan.zero_lag_auto[bbc] == lag - nmax
    assert scan.bias0[bbc] == scan.r0[bbc] == 0
    assert scan.auto[bbc].tobytes() == np.zeros(4097).tobytes()

    other = np.arange(4) != bbc
    for field in ("average", "auto0tab", "multiple", "Nmax", "bias0",
                  "zero_lag_auto_raw", "zero_lag_auto", "r0", "auto"):
        assert getattr(scan, field)[other].tobytes() == getattr(control, field)[other].tobytes()


def test_round_multiple_then_truncate_nmax():
    samples = np.full((4, 4097), 2.)
    samples[:, 0] = [5, 7, 9, -5]
    samples[:, 1] = 3
    scan = correct(samples)
    np.testing.assert_array_equal(scan.multiple, [2, 4, 4, -2])
    np.testing.assert_array_equal(scan.Nmax, [2, 1, 2, 2])
    np.testing.assert_array_equal(scan.bias0, [0, 1, 0, 0])
    np.testing.assert_array_equal(scan.r0, [.5, 2, .5, .5])


def test_nonfinite_tail_does_not_reach_integer_cast():
    # RAW admission rejects nonfinite inputs. Direct calls retain the diagnostic mean.
    samples = np.full((4, 4097), 1000.)
    samples[:, :2] = [10000, 1500]
    control = correct(samples)
    samples[0, -1] = np.nan
    scan = correct(samples)
    assert np.isnan(scan.average[0])
    np.testing.assert_array_equal(scan.auto[0], 0)
    assert scan.auto[1:].tobytes() == control.auto[1:].tobytes()


def high_bias_reference(x, r0):
    """Eager high-bias expressions from RT4-091, including the optimized endpoints."""
    x2 = x ** 2
    fac = 4.167810515925 - r0 * 7.8518131881775
    a = -0.0007292201019684441 - 0.0005671518541787936 * fac
    b = 1.2358980680949918 + 0.03931789097196692 * fac
    c = -0.11565632506887912 + 0.08747950965746415 * fac
    d = 0.01573239969731158 - 0.06572872697836053 * fac
    small = a + (b + (c + d * x2) * x2) * x
    positive = (
        -1.1568973833585783 + 10.27012449073475 * x - 27.537554958512125 * x2
        + 40.54762923890069 * x ** 3 - 28.758995213769058 * x2 ** 2
        + 7.635693826008257 * x ** 5
        + 0.218044850 * (0.53080867 - r0) * np.cos(3.12416 * (x - 0.49721))
    )
    negative = (
        -0.0007466171982634772 + x * (1.2660000881004778 + x2 * (
            -0.4237089538779861 + x2 * (
                1.0910718879007775 + x2 * (-1.452946181286572 + x2 * 0.520334578982730))))
        + 0.22613222 * (0.53080867 - r0) * np.cos(3.11635 * (x - 0.49595))
    )
    return np.where(x >= .5, positive, np.where(x <= -.5, negative, small))


@pytest.mark.parametrize("density", ["empty", "sparse", "positive", "negative", "mixed"])
@pytest.mark.parametrize("mixed_bias", [False, True])
def test_van_vleck_selects_samples_with_their_own_bbc(monkeypatch, density, mixed_bias):
    scan = Scan.__new__(Scan)
    scan.r0 = np.array([.19, .3, .71, .9])
    scan.bias0 = np.full(4, np.nextafter(1e-5, np.inf))
    if mixed_bias:
        scan.bias0[[0, 3]] = [np.nextafter(1e-5, 0), 1e-5]
    rng = np.random.default_rng(94)
    x = rng.uniform(-.45, .45, (4, 4097))
    if density == "sparse":
        edges = np.array([np.nextafter(.5, 0), .5, np.nextafter(.5, 1)])
        for i, row in enumerate(x):
            row[i:i + 6] = np.r_[edges, -edges]
        x[2, -1] = -.7
    elif density == "mixed":
        x[:] = rng.uniform(-1, 1, x.shape)
    elif density != "empty":
        x[:] = rng.uniform(.5, 1, x.shape) * (1 if density == "positive" else -1)

    high = scan.bias0 > 1e-5
    expected = high_bias_reference(x[high], scan.r0[high, None])
    if mixed_bias:
        low = Scan.__new__(Scan)
        low.auto = x[~high]
        low.bias0 = np.zeros(2)
        low.r0 = scan.r0[~high]
        low._Scan__correct_acf_new()

    calls = []
    cosine = np.cos

    def counted(values):
        calls.append(values.size)
        return cosine(values)

    monkeypatch.setattr(np, "cos", counted)
    scan.auto = x.copy()
    scan._Scan__correct_acf_new()
    assert scan.auto[high].tobytes() == expected.tobytes()
    if mixed_bias:
        assert scan.auto[~high].tobytes() == low.auto.tobytes()
    sizes = [np.count_nonzero(x[high] >= .5), np.count_nonzero(x[high] <= -.5)]
    assert calls == [n for n in sizes if n]
