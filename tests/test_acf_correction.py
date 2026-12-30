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
