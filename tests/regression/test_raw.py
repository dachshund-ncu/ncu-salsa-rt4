import numpy as np
import pytest

from .capture import load_raw, ssddr_boundary
from .checks import assert_snapshot, tolerance
from .environment import input_path, load_manifest

# The frozen on_off key forces a stress geometry on PI-confirmed FS data.
CASES = load_manifest()["raw_cases"]


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("case_name", CASES)
@pytest.mark.parametrize("mode", ["scalar", "optimized"])
def test_raw_observation(case_name, mode, manifest):
    case = manifest["raw_cases"][case_name]
    if case_name == "on_off" and not input_path(case["archive"]).is_file():
        pytest.skip("Forced ON/OFF stress fixture is in the pinned SSDDR checkout. See AGENTS.md.")
    observation, arrays = load_raw(manifest, case_name, mode)
    assert_snapshot(f"{case_name}_{mode}", arrays)

    scans = observation.scans
    pairs = observation.mergedScans
    assert len(scans) == observation.noOfScans == 2 * len(pairs)
    for pair, first, second in zip(pairs, scans[::2], scans[1::2], strict=True):
        assert first.time_of_observation.scale == second.time_of_observation.scale == "utc"
        assert first.spectr_bbc_final.shape == second.spectr_bbc_final.shape == (4, 4096)
        assert pair.number_of_channels == 4096
        assert pair.mjd == second.mjd
        np.testing.assert_array_equal(pair.tsys, [first.tsys, second.tsys])
        # Convert the two high-amplitude inputs before differencing, as in the reference.
        expected_K = (first.spectr_bbc_final / 1000 - second.spectr_bbc_final / 1000) / 2
        rtol, atol = tolerance("pair_spectra_K")
        np.testing.assert_allclose(pair.pols, expected_K, rtol=rtol, atol=atol)
        np.testing.assert_array_equal(pair.backupPols, pair.pols)
        assert not np.shares_memory(pair.backupPols, pair.pols)
    np.testing.assert_array_equal(arrays["pair_mjd"], arrays["scan_mjd"][1::2])

    original = pairs[0].pols[0, 100]
    pairs[0].pols[0, 100] = original + 1
    assert pairs[0].pols[0, 100] == original + 1
    assert pairs[0].backupPols[0, 100] == original
    pairs[0].cancel_remove(1)
    np.testing.assert_array_equal(pairs[0].pols, pairs[0].backupPols)


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("case_name", ["frequency_switch", "on_off"])
def test_ssddr_boundary(case_name, manifest):
    case = manifest["raw_cases"][case_name]
    required = [case["archive"], *manifest["ssddr"]["sources"].values()]
    if any(not input_path(path).is_file() for path in required):
        pytest.skip("Downstream boundary checks require the pinned SSDDR checkout. See AGENTS.md.")
    observation, _ = load_raw(manifest, case_name, "optimized")
    arrays = ssddr_boundary(observation, manifest, case["on_off"])
    expected_channels = 4096 if case["on_off"] else 2048
    assert arrays["residual_K"].shape == (2, 2, expected_channels)
    assert arrays["frequency_MHz"].shape == arrays["velocity_km_s"].shape == (2, expected_channels)
    assert np.all(np.diff(arrays["frequency_MHz"], axis=1) > 0)
    assert np.all(np.diff(arrays["velocity_km_s"], axis=1) > 0)
    assert_snapshot(f"{case_name}_ssddr", arrays)
