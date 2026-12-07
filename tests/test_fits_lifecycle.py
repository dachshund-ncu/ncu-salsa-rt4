"""Resource ownership and independent slices for reduced FITS observations."""

from io import BytesIO
from pathlib import Path
import tempfile

import fitsio
import numpy as np
import pytest
from werkzeug.datastructures import FileStorage

from benchmarks.metrics import process_metrics
from ncu_salsa_rt4 import FitsCube, FitsLoadError, FitsSpectrum, SpectralGridError, SpectralGridWarning
from .regression.environment import FIXTURES
from .test_input_validation import HISTORICAL

ARRAYS = ("velocity_table", "i_tab", "v_tab", "lhc_tab", "rhc_tab")


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    directory = tmp_path / "fits-scratch"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


@pytest.mark.parametrize("kind", ["path", "bytes", "file_storage"])
@pytest.mark.parametrize("malformed", [False, True])
def test_cfitsio_closes_on_success_and_failure(kind, malformed, tmp_path, scratch, monkeypatch):
    path = HISTORICAL
    if malformed:
        path = tmp_path / "bad.fits"
        # Keep a readable primary HDU and omit the required extension.
        data = HISTORICAL.read_bytes()
        path.write_bytes(data[:2880])
    payload = path.read_bytes()
    stream = BytesIO(payload)
    stream.seek(12)
    source = {"path": str(path), "bytes": stream, "file_storage": FileStorage(stream, filename=path.name)}[kind]

    entered = []
    enter = fitsio.FITS.__enter__

    def observe(handle):
        entered.append(handle)
        return enter(handle)

    monkeypatch.setattr(fitsio.FITS, "__enter__", observe)
    if malformed:
        with pytest.raises(FitsLoadError, match="HDU 1") as failure:
            FitsSpectrum(source)
        assert failure.value.__cause__ is not None
    else:
        spectrum = FitsSpectrum(source)
        assert spectrum.i_tab.size == 2048
        assert spectrum.fits_original_fname == (path.name if kind != "bytes" else "spectrum.fits")
        assert Path(spectrum.fits_input).is_file() == (kind == "path")

    # Keep a strong reference to the CFITSIO owner and, on failure, to its traceback.
    assert len(entered) == 1 and entered[0]._FITS is None
    assert list(scratch.iterdir()) == []
    assert not stream.closed
    assert stream.tell() == (12 if kind == "path" else len(payload))


def test_temporary_file_is_removed_when_stream_read_fails(scratch):
    class BrokenStream(BytesIO):
        def read(self, size=-1):
            if self.tell() > 0:
                raise OSError("read interrupted")
            return super().read(12)

    stream = BrokenStream(HISTORICAL.read_bytes())
    with pytest.raises(OSError, match="read interrupted"):
        FitsSpectrum(stream)
    assert not stream.closed and stream.tell() == 12
    assert list(scratch.iterdir()) == []
    assert FitsSpectrum(BytesIO(HISTORICAL.read_bytes())).i_tab.size == 2048


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="Linux descriptor accounting")
def test_large_stream_cubes_do_not_retain_descriptors_or_temporary_copies(scratch):
    paths = sorted((FIXTURES / "fits_files").glob("cepa*_AVR.fits"))
    assert len(paths) == 13
    inputs = [FileStorage(BytesIO(path.read_bytes()), filename=path.name) for path in paths * 10]
    fd_count = process_metrics()["fd_count"]

    live_cubes = []
    for _ in range(3):
        live_cubes.append(FitsCube(str(scratch), inputs))
        assert list(scratch.iterdir()) == []
        assert process_metrics()["fd_count"] == fd_count
    assert all(cube.get2_ddata_array().shape == (2048, 130) for cube in live_cubes)
    assert all(not upload.stream.closed and not upload.stream.read(1) for upload in inputs)


@pytest.mark.parametrize("kind", ["path", "bytes", "file_storage"])
def test_spectrum_slice_is_independent_and_preserves_metadata(kind, tmp_path):
    path = tmp_path / HISTORICAL.name
    path.write_bytes(HISTORICAL.read_bytes())
    with path.open("rb") as stream:
        source = {"path": str(path), "bytes": stream, "file_storage": FileStorage(stream, filename=path.name)}[kind]
        original = FitsSpectrum(source)
        if kind != "path":
            assert stream.tell() == path.stat().st_size
    path.unlink()

    channels = slice(100, 140, 3)
    sliced = original.make_slice(channels)
    assert sliced.get_header_data() == original.get_header_data()
    assert sliced.fits_original_fname == original.fits_original_fname
    assert sliced.tsys == original.tsys

    for field in ARRAYS:
        source_array = getattr(original, field)
        result = getattr(sliced, field)
        np.testing.assert_array_equal(result, source_array[channels])
        assert result.dtype == source_array.dtype
        assert not np.shares_memory(result, source_array)
        result[0] = 100
        assert source_array[100] != 100
    assert original.make_slice(np.array([], dtype=int)).get_dataframe().shape == (0, 5)
    assert original.make_slice(np.array([10])).get_dataframe().shape == (1, 5)


def test_cube_slice_reversed_inclusive_bounds_and_empty_results(tmp_path):
    inputs = [str(HISTORICAL.with_name("cepa_58412988_AVR.fits")), str(HISTORICAL)]
    cube = FitsCube(str(tmp_path), inputs, strict=True)
    a, b = cube.get_mjd_array()
    velocity = cube.get_vel_array()
    selected = cube.make_slice((velocity[120], velocity[100]), (b, a))
    assert selected.strict and selected.data_catalog == cube.data_catalog
    assert selected.flagged_obs is not cube.flagged_obs
    np.testing.assert_array_equal(selected.get_mjd_array(), [a, b])
    np.testing.assert_array_equal(selected.get_vel_array(), velocity[100:121])
    np.testing.assert_array_equal(selected.get2_ddata_array(), cube.get2_ddata_array()[100:121, :])

    no_epochs = cube.make_slice((-100, 100), (b + 2, b + 1))
    assert no_epochs.spectra == []
    assert no_epochs.get2_ddata_array().shape == (0, 0)
    assert no_epochs.get_mean_spectrum().shape == (0, 5)
    assert no_epochs.get_integrated_flux_density(0, 1, df=True).shape == (0, 5)
    assert no_epochs.make_slice((-1, 1), (a, b)).spectra == []
    with pytest.raises(BufferError):
        no_epochs.get_light_curve(0)

    no_channels = cube.make_slice((velocity[-1] + 1, velocity[-1] + 2), (a, b))
    np.testing.assert_array_equal(no_channels.get_mjd_array(), [a, b])
    assert no_channels.get_vel_array().shape == (0,)
    assert no_channels.get2_ddata_array().shape == (0, 2)
    assert no_channels.get_mean_spectrum().shape == (0, 5)
    with pytest.raises(SpectralGridError, match="invalid velocity array"):
        no_channels.get_light_curve(0)


@pytest.mark.parametrize("strict", [False, True])
def test_cube_slice_uses_each_velocity_grid_and_retains_compatibility_policy(tmp_path, strict):
    body = HISTORICAL.read_bytes()
    cube = FitsCube(str(tmp_path), [BytesIO(body), BytesIO(body)], strict=strict)
    first, second = cube.spectra
    grid = first.velocity_table
    step = grid[101] - grid[100]
    second.velocity_table += 0.3 * step

    lo, hi = grid[100] + 0.1 * step, grid[109] + 0.1 * step
    subset = cube.make_slice((lo, hi), (first.mjd, second.mjd))
    for original, sliced in zip(cube.spectra, subset.spectra, strict=True):
        mask = (original.velocity_table >= lo) & (original.velocity_table <= hi)
        np.testing.assert_array_equal(sliced.velocity_table, original.velocity_table[mask])
        np.testing.assert_array_equal(sliced.i_tab, original.i_tab[mask])
    if strict:
        with pytest.raises(SpectralGridError, match="velocity grids"):
            subset.get_mean_spectrum()
    else:
        with pytest.warns(SpectralGridWarning, match="velocity grids"):
            assert subset.get_mean_spectrum().shape == (9, 5)
