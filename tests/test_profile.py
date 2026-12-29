import numpy as np
import pytest

from ncu_salsa_rt4.profile import measure_profile, measure_profiles
from ncu_salsa_rt4.profile_uncertainty import measure


@pytest.mark.parametrize("pol", ["I", "V", "LHC", "RHC"])
@pytest.mark.parametrize("step", [1, -1])
def test_same_native_points(pol, step):
    x = np.arange(5.0)[::step]
    rows = np.array(
        [
            [0, 5, 3, 5, 0],
            [0, 4.99, 0, 0, 0],
            [0] * 5,
            [np.nan] * 5,
            [0, 10, np.nan, 3, 0],
            [-4, -1, -2, -3, -4],
            [0, 8, 0, 0, 0],
            [0, 8, 0, 0, 0],
            [0, 0, 0, 7, 6],
            [0, -np.inf, 0, 0, 0],
        ]
    )[:, ::step]
    noise = [1.0, 1.0, 0.0, None, 1.0, 0.0, np.nan, -1.0, 0.0, 0.0]
    batch = measure_profiles(x, rows, noise, pol, first_channel=42)
    yes = "signed_v" if pol == "V" else "detected"
    weak = yes if pol == "V" else "below_5sigma"
    assert list(batch.status) == [
        yes,
        weak,
        "zero_signal",
        "unavailable",
        yes,
        weak,
        "missing_rms",
        "missing_rms",
        yes,
        "signed_v" if pol == "V" else "zero_signal",
    ]
    assert batch.peak_channel[0] == (43 if step > 0 else 45)
    assert batch.peak_velocity[0] == 1
    assert np.isnan(batch.fwhm[[4, 8]]).all()
    assert batch.peak_flux[6] == 8
    for i, y in enumerate(rows):
        point = measure_profile(x, y, noise[i], pol, first_channel=42)
        np.testing.assert_equal(point[:4], tuple(field[i] for field in batch[:4]))
        assert (point.peak_channel or -1) == batch.peak_channel[i]
        assert point.status == batch.status[i]
        c, w, k, *_ = measure(
            x, np.tile(y, (32, 1)), np.asarray(noise[i], float), pol == "V"
        )
        np.testing.assert_equal(c, point.centroid)
        np.testing.assert_equal(w, point.fwhm)
        np.testing.assert_equal(
            k, point.peak_channel - 42 if point.peak_channel else -1
        )


def test_native_slice():
    assert measure_profile([], [], None, "I").status == "unavailable"
    assert measure_profile([3], [8], 1, "I").peak_channel == 1
    for x, y in [([1], []), ([1, 1], [1, 2]), ([1, np.nan], [1, 2])]:
        with pytest.raises(ValueError):
            measure_profile(x, y, 0, "I")
    with pytest.raises(ValueError):
        measure_profile([1], [1], 0, "I", first_channel=0)


def test_masked_samples_leave_gaps_in_all_rows():
    axis = np.arange(4)
    y = np.ma.array([0, 7, 9, 0], mask=[0, 0, 1, 0])
    point = measure_profile(axis, y, 1, "I")
    assert point.peak_channel == 2 and np.isnan(point.fwhm) and np.isnan(point.centroid)
    batch = measure_profiles(axis, [y, y], np.ma.array([1, 1], mask=[0, 1]), "I")
    assert list(batch.peak_channel) == [2, -1]
    assert list(batch.status) == ["detected", "missing_rms"]
    assert np.isnan(batch.fwhm).all()


def test_independent_axes():
    axes = [[1, 2, 4, 8], [5, 3, 0, -4]]
    rows = [[0, 7, 7, 0], [0, 7, 7, 0]]
    batch = measure_profiles(axes, rows, 1, "I")
    assert list(batch.peak_channel) == [2, 3]
    for i, x in enumerate(axes):
        np.testing.assert_equal(
            tuple(v[i] for v in batch), measure_profile(x, rows[i], 1, "I")
        )
    with pytest.raises(ValueError):
        measure_profiles([axes[0], [1, 2, 2, 4]], rows, 1, "I")
