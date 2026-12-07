import fitsio
import numpy as np
import pytest

from .capture import POLARIZATIONS, capture_fits
from .checks import assert_snapshot
from .environment import input_path


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("kind", ["path", "bytes", "file_storage"])
def test_fits_and_compatible_cep_a_cube(kind, manifest):
    arrays = capture_fits(manifest, kind)
    assert_snapshot("fits", arrays)

    for index, name in enumerate(manifest["fits"]["paths"]):
        with fitsio.FITS(str(input_path(name))) as source:
            data = source[1].read(columns=["Pol 1", "Pol 2"])
        for key, column in (("fits_lhc_tab", "Pol 1"), ("fits_rhc_tab", "Pol 2")):
            actual = arrays[key][index]
            np.testing.assert_array_equal(actual[25:-25], data[column][::-1][25:-25])
            np.testing.assert_array_equal(actual[:25], 0)
            np.testing.assert_array_equal(actual[-25:], 0)
    np.testing.assert_array_equal(arrays["fits_i_tab"], (arrays["fits_lhc_tab"] + arrays["fits_rhc_tab"]) / 2)
    np.testing.assert_array_equal(arrays["fits_v_tab"], (arrays["fits_rhc_tab"] - arrays["fits_lhc_tab"]) / 2)
    assert np.all(np.diff(arrays["fits_velocity_table"], axis=1) > 0)
    assert np.all(np.diff(arrays["fits_frequency_MHz"], axis=1) < 0)
    assert np.all(np.diff(arrays["cube_mjd"]) > 0)
    for pol in POLARIZATIONS:
        assert arrays[f"cube_matrix_{pol}"].shape == (2048, len(arrays["cube_mjd"]))


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("operation", ["mean", "light_curve"])
def test_cube_warns_on_mixed_historical_grids(operation, manifest):
    from ncu_salsa_rt4 import FitsCube, SpectralGridError, SpectralGridWarning

    names = manifest["fits"]["paths"]
    paths = [input_path(names[0]), input_path(names[-1])]
    cube = FitsCube(cat_with_source=str(paths[0].parent), fits_files=list(map(str, paths)))
    first, second = cube.spectra
    assert first.i_tab.shape == second.i_tab.shape
    assert not np.allclose(first.velocity_table, second.velocity_table)

    with pytest.warns(SpectralGridWarning, match="velocity grids"):
        if operation == "mean":
            result = cube.get_mean_spectrum()
            expected = np.mean([sp.i_tab for sp in cube.spectra], axis=0)
            np.testing.assert_array_equal(result["I"], expected)
        else:
            velocity = first.velocity_table[len(first.velocity_table) // 2]
            result = cube.get_light_curve(velocity)
            expected = [sp.i_tab[len(first.velocity_table) // 2] for sp in cube.spectra]
            np.testing.assert_array_equal(result["I"], expected)

    cube.strict = True
    with pytest.raises(SpectralGridError, match="velocity grids"):
        if operation == "mean":
            cube.get_mean_spectrum()
        else:
            cube.get_light_curve(-2.3)
