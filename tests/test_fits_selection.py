"""RT4-113. Reproduce the five-epoch S7 selection with existing Cep A fixtures."""

from io import BytesIO
from pathlib import Path
from shutil import copyfile
import warnings

import numpy as np
import pytest
from werkzeug.datastructures import FileStorage

from examples import fits_quickstart as example
from ncu_salsa_rt4 import (
    ExcludedObservation, FitsCube, FitsLoadDiagnostics, FitsLoadError, FitsSpectrum, SpectralDataset,
)

DATA = Path(__file__).resolve().parent / "data" / "fits_files"
SAMPLES = sorted(DATA.glob("cepa*AVR.fits"))[:5]


@pytest.fixture
def archive(tmp_path):
    directory = tmp_path / "archive"
    directory.mkdir()
    return [copyfile(source, directory / name) for source, name in zip(SAMPLES, example.S7, strict=True)]


def results(cube):
    assert np.all(np.diff(cube.get_mjd_array()) >= 0)
    return (cube.get_mjd_array(), cube.get_mean_spectrum().values,
            cube.get_integrated_flux_density(1238, 1253))


@pytest.mark.parametrize("workers", [1, 4])
def test_s7_selection_is_independent_of_cwd(archive, tmp_path, monkeypatch, workers):
    files = list(map(str, reversed(archive)))
    directory = archive[0].parent
    flag = directory / "flagged_obs.dat"
    flag.write_text(f"# archived\n{archive[0].name} # excluded\n")
    full = results(FitsCube(fits_files=files, strict=True))
    subset = results(FitsCube(fits_files=files[:-1], strict=True))
    assert len(full[0]) == 5 and len(subset[0]) == 4
    for i, cwd_flag in enumerate([None, archive[1], archive[2]]):
        cwd = tmp_path / str(i)
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        if cwd_flag:
            Path("flagged_obs.dat").write_text(cwd_flag.name)
        for args, reference, mode in [
            (dict(fits_files=files), full, "disabled"),
            (dict(cat_with_source=directory, fits_files=files), full, "disabled"),
            (dict(cat_with_source=directory), full, "disabled"),
            (dict(fits_files=files, flag_file=flag), subset, "explicit"),
            (dict(fits_files=files, flagged_names=[archive[0].name]), subset, "explicit"),
        ]:
            cube = FitsCube(**args, max_workers=workers, strict=True)
            assert cube.strict and cube.max_workers == workers
            info = cube.load_diagnostics
            assert isinstance(info, FitsLoadDiagnostics)
            assert (info.input_count, info.loaded_count, info.flag_mode) == (5, len(reference[0]), mode)
            assert [entry.filename for entry in info.excluded] == ([] if reference is full else [archive[0].name])
            for observed, expected in zip(results(cube), reference, strict=True):
                np.testing.assert_array_equal(observed, expected)


def test_archive_overrides_never_merge(archive, monkeypatch):
    monkeypatch.chdir(archive[0].parent)
    info = FitsCube().load_diagnostics
    assert info.archive_exists and info.flag_file_exists is None and info.flags_empty is None
    flag = Path("flagged_obs.dat")
    flag.write_text(archive[0].name)
    assert len(FitsCube().spectra) == 5
    assert len(FitsCube(flag_file=flag).spectra) == 4
    assert FitsCube(fits_files=[]).load_diagnostics == FitsLoadDiagnostics(0, 0, (), "disabled")
    empty = FitsCube(flagged_names=[]).load_diagnostics
    assert empty.flags_empty and empty.loaded_count == 5 and empty.flag_file is None
    other = Path("other.dat")
    other.write_text(archive[1].name)
    info = FitsCube(flag_file=other).load_diagnostics
    assert info.loaded_count == 4 and info.excluded[0].filename == archive[1].name
    assert info.flag_file == "other.dat" and info.flag_file_exists and not info.flags_empty
    missing = FitsCube("typo").load_diagnostics
    assert missing.archive_exists is False and missing.input_count == 0


@pytest.mark.parametrize("body", ["", "  # comment\n\n", "unmatched.fits"])
def test_empty_or_unmatched_flags_are_quiet(archive, body):
    directory = archive[0].parent
    flag = directory / "flagged_obs.dat"
    flag.write_text(body)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for cube in (FitsCube(directory, flag_file=flag), FitsCube(fits_files=archive, flag_file=flag)):
            info = cube.load_diagnostics
            assert info.flag_file_exists and info.flags_empty == (body != "unmatched.fits")
            assert info.loaded_count == 5 and not info.excluded


def test_all_flagged_no_decoding_or_private_paths(archive, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("No flagged file should be decoded")

    monkeypatch.setattr(FitsSpectrum, "__init__", unexpected)
    flag = archive[0].parent / "flagged_obs.dat"
    flag.write_text("\n".join([p.name for p in archive] * 2))
    cube = FitsCube(fits_files=archive, flag_file=flag)
    info = cube.load_diagnostics
    assert info.input_count == 5 and info.loaded_count == 0
    assert info.excluded == tuple(ExcludedObservation(i, p.name, None, "flagged") for i, p in enumerate(archive))
    assert str(flag.parent) not in repr(info)
    assert cube.to_dataset().excluded == info.excluded


def test_invalid_flag_sources_are_never_silent(tmp_path):
    flag = tmp_path / "flagged_obs.dat"
    with pytest.raises(FileNotFoundError):
        FitsCube(fits_files=[], flag_file=flag)
    with pytest.raises(IsADirectoryError):
        FitsCube(fits_files=[], flag_file=tmp_path)
    with pytest.raises(ValueError, match="either"):
        FitsCube(fits_files=[], flag_file=flag, flagged_names=[])
    with pytest.raises(TypeError):
        FitsCube(fits_files=[], flagged_names="test.fits")
    for body in [b"bad\xff", b"dir/path.fits", b"bad\0name", b"a.fits b.fits\nc.fits"]:
        flag.write_bytes(body)
        with pytest.raises(ValueError):
            FitsCube(fits_files=[], flag_file=flag)
        assert FitsCube(tmp_path).load_diagnostics.flag_file is None
        assert FitsCube(tmp_path, []).load_diagnostics.flag_mode == "disabled"


def test_duplicate_basenames_are_occurrences(tmp_path):
    name = SAMPLES[0].name
    paths = [SAMPLES[0], copyfile(SAMPLES[1], tmp_path / name)]
    assert len(FitsCube(fits_files=paths).spectra) == 2
    info = FitsCube(fits_files=paths, flagged_names=[name]).load_diagnostics
    assert [entry.input_index for entry in info.excluded] == [0, 1]
    upload = FileStorage(stream=BytesIO(), filename=name)
    for inputs in ([paths[0], upload], [upload, paths[0]], [upload, upload]):
        with pytest.raises(ValueError, match="Ambiguous"):
            FitsCube(fits_files=inputs, flagged_names=[name])


def test_mixed_streams_use_only_real_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    body = SAMPLES[0].read_bytes()
    upload = FileStorage(stream=BytesIO(body), filename="private/upload.fits")
    anonymous = FileStorage(stream=BytesIO(body), filename="", name="field")
    flags = ["upload.fits", SAMPLES[1].name, "spectrum.fits", "field"]
    Path("flagged_obs.dat").write_text("\n".join(flags))
    with SAMPLES[1].open("rb") as stream:
        inputs = [SAMPLES[2], upload, stream, BytesIO(body), anonymous]
        assert len(FitsCube(fits_files=inputs).spectra) == 5
        stream.seek(0)
        upload.seek(0)
        cube = FitsCube(fits_files=inputs, flagged_names=flags, max_workers=4)
        assert stream.tell() == upload.tell() == 0
    info = cube.load_diagnostics
    assert info.loaded_count == 3 and info.unnamed_indices == (3, 4)
    assert info.excluded == (ExcludedObservation(1, "upload.fits", None),
                             ExcludedObservation(2, SAMPLES[1].name, None))


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("strict", [True, False])
def test_decode_errors_propagate_once(tmp_path, workers, strict, monkeypatch):
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"bad")
    files = [SAMPLES[0], bad, SAMPLES[1]]
    with pytest.raises(FitsLoadError, match="bad.fits"):
        FitsCube(fits_files=files, strict=strict, max_workers=workers)
    calls = []
    original = FitsSpectrum.__init__

    def observe(self, path, **options):
        calls.append(path)
        original(self, path, **options)

    monkeypatch.setattr(FitsSpectrum, "__init__", observe)
    cube = FitsCube(fits_files=files, strict=strict, max_workers=workers, flagged_names=[bad.name])
    assert cube.load_diagnostics.loaded_count == 2
    assert sorted(calls) == sorted(map(str, SAMPLES[:2]))


def test_dataset_already_selected(archive, monkeypatch):
    dataset = SpectralDataset.from_fits(archive, flagged_names=[archive[0].name])
    monkeypatch.chdir(archive[0].parent)
    Path("flagged_obs.dat").write_text(archive[1].name)
    cube = dataset.to_fits_cube()
    info = cube.load_diagnostics
    assert info.flag_mode == "inherited" and info.loaded_count == 4
    assert info.excluded == (ExcludedObservation(0, archive[0].name, None),)
    assert cube.to_dataset().excluded == dataset.excluded


def test_quickstart(archive, capsys, tmp_path):
    with pytest.raises(ValueError, match="directory"):
        example.run(tmp_path / "typo")
    with pytest.raises(ValueError, match="Missing"):
        example.run(tmp_path)
    example.run(archive[0].parent)
    output = capsys.readouterr().out
    assert output.count("loaded_count=5") == 2 and output.count("loaded_count=4") == 1
    assert output.count("inclusive, count 16") == 3
    assert output.count("Mean spectrum") == 3
    (archive[0].parent / "flagged_obs.dat").write_text(archive[0].name)
    example.run(archive[0].parent)
    assert output == capsys.readouterr().out
    with pytest.raises(ValueError, match="expected 5"):
        example.analyze("Archive", SpectralDataset.from_fits(archive[:4]), 5)
    assert "Mean spectrum" not in capsys.readouterr().out


def test_quickstart_intervals_and_reference_arithmetic():
    cube = FitsCube(fits_files=SAMPLES, strict=True)
    assert example.validate_interval(cube, 1, 2048) == 2048
    assert example.validate_interval(cube, 1238, 1253) == 16
    for first, last in [(0, 1253), (1253, 1238), (1, 2049), (3, 3), (1.5, 2), (True, 2)]:
        with pytest.raises(ValueError):
            example.validate_interval(cube, first, last)
    assert np.isnan(cube.get_integrated_flux_density(3, 3)[:, 1:]).all()
    np.testing.assert_array_equal(cube.get_integrated_flux_density(0, 1253),
                                  cube.get_integrated_flux_density(1, 1253))
    mean = cube.get_mean_spectrum()
    flux = cube.get_integrated_flux_density(1238, 1253, df=True)
    for column in ("I", "V", "LHC", "RHC"):
        rows = np.array([getattr(s, column.lower() + "_tab") for s in cube.spectra])
        np.testing.assert_array_equal(mean[column], rows.mean(axis=0))
        values = rows[:, 1237:1253].astype(float)
        widths = np.abs(np.diff([s.velocity_table[1237:1253] for s in cube.spectra]))
        np.testing.assert_array_equal(flux[column], (widths * (values[:, :-1] + values[:, 1:]) / 2).sum(axis=1))


def test_unreadable_flags_never_fall_back_to_an_unfiltered_archive(tmp_path, monkeypatch):
    from ncu_salsa_rt4 import _fits_selection

    def deny(*args, **kwargs):
        raise PermissionError("unreadable")

    monkeypatch.setattr(_fits_selection, "open", deny, raising=False)
    with pytest.raises(PermissionError):
        SpectralDataset.from_directory(tmp_path, flag_file=tmp_path / "flags.dat")
    with pytest.raises(PermissionError):
        FitsCube(fits_files=[], flag_file=tmp_path / "flags.dat")
    assert FitsCube(tmp_path, flagged_names=[]).load_diagnostics.flags_empty
    assert FitsCube(tmp_path, []).load_diagnostics.flag_file is None


def test_original_indices_survive_filtering_sorting_and_conversion():
    files = [SAMPLES[4], SAMPLES[2], SAMPLES[0], SAMPLES[0]]
    cube = FitsCube(fits_files=files, flagged_names=[SAMPLES[2].name], max_workers=4)
    info = cube.load_diagnostics
    assert info.loaded_indices == (2, 3, 0)
    assert info.excluded[0].input_index == 1
    dataset = cube.to_dataset()
    assert tuple(record.identity.input_index for record in dataset) == info.loaded_indices
    restored = dataset.to_fits_cube()
    assert restored.load_diagnostics.loaded_indices == info.loaded_indices
    assert dataset.load_diagnostics.flag_mode == restored.load_diagnostics.flag_mode == "inherited"
    assert dataset.load_diagnostics.excluded == restored.load_diagnostics.excluded == info.excluded
    assert [r.identity for r in restored.to_dataset()] == [r.identity for r in dataset]
    for actual, expected in zip(results(restored), results(cube), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.fixture(params=["cube-list", "cube-directory", "native-list", "native-directory"])
def load(request, archive):
    directory = archive[0].parent
    return {
        "cube-list": lambda **kw: FitsCube(fits_files=archive, **kw),
        "cube-directory": lambda **kw: FitsCube(directory, **kw),
        "native-list": lambda **kw: SpectralDataset.from_fits(archive, **kw),
        "native-directory": lambda **kw: SpectralDataset.from_directory(directory, **kw),
    }[request.param]


@pytest.mark.parametrize("workers", [1, 4])
def test_shared_s7_policy(load, archive, workers, tmp_path, monkeypatch):
    flag = archive[0].parent / "flagged_obs.dat"
    flag.write_text(archive[0].name)
    reference = [results(FitsCube(fits_files=archive[offset:])) for offset in (0, 1)]
    for i in [1, 2]:
        cwd = tmp_path / str(i)
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        Path("flagged_obs.dat").write_text(archive[i].name)
        for args, offset in [({}, 0), (dict(flagged_names=None, flag_file=None), 0),
                             (dict(flagged_names=[]), 0), (dict(flag_file=flag), 1),
                             (dict(flagged_names=[archive[0].name]), 1)]:
            data = load(**args, max_workers=workers)
            info = data.load_diagnostics
            assert info.input_count == 5 and info.loaded_count == 5 - offset
            explicit = args.get("flagged_names") is not None or args.get("flag_file") is not None
            assert info.flag_mode == ("explicit" if explicit else "disabled")
            assert info.flags_empty is (offset == 0 if explicit else None)
            assert info.flag_file == (flag.name if args.get("flag_file") else None)
            assert [e.filename for e in info.excluded] == list(example.S7[:offset])
            cube = data if isinstance(data, FitsCube) else data.to_fits_cube(writable=False)
            assert [s.fits_original_fname for s in cube.spectra] == list(example.S7[offset:])
            for actual, expected in zip(results(cube), reference[offset], strict=True):
                np.testing.assert_array_equal(actual, expected)
    empty = load(flagged_names=example.S7).load_diagnostics
    assert empty.loaded_count == 0 and {e.filename for e in empty.excluded} == set(example.S7)
    assert all(e.reason == "flagged" and e.source_path is None for e in empty.excluded)


def test_never_probe_ambient_flags(load, archive, tmp_path, monkeypatch):
    import builtins
    import io
    import os

    monkeypatch.chdir(tmp_path)
    for folder in (tmp_path, archive[0].parent):
        (folder / "flagged_obs.dat").write_bytes(b"bad\xff")

    def guard(original):
        def checked(path, *args, **kwargs):
            if str(path).endswith("flagged_obs.dat"):
                pytest.fail("Implicit flag probe")
            return original(path, *args, **kwargs)
        return checked

    for module, name in [(builtins, "open"), (io, "open"), (os, "open"), (os, "stat"),
                         (os, "lstat"), (os, "access")]:
        monkeypatch.setattr(module, name, guard(getattr(module, name)))
    assert load().load_diagnostics.loaded_count == 5


def test_shared_source_errors(load, tmp_path):
    path = tmp_path / "flags.dat"
    for names in ([], ["a.fits"]):
        with pytest.raises(ValueError):
            load(flagged_names=names, flag_file=path)
    for bad in ["a.fits", 1, [None]]:
        with pytest.raises(TypeError):
            load(flagged_names=bad)
    with pytest.raises(TypeError):
        load(flag_file=0)
    with pytest.raises(FileNotFoundError):
        load(flag_file=path)
    with pytest.raises(IsADirectoryError):
        load(flag_file=tmp_path)
    path.write_bytes(b"bad\xff")
    with pytest.raises(ValueError):
        load(flag_file=path)
    path.write_bytes(b"")
    info = load(flag_file=path).load_diagnostics
    assert info.flag_file_exists and info.flags_empty and info.loaded_count == 5


@pytest.mark.parametrize("loader", [lambda items, **kw: FitsCube(fits_files=items, **kw),
                                    SpectralDataset.from_fits])
def test_real_and_synthetic_stream_names(loader, tmp_path):
    path = copyfile(SAMPLES[0], tmp_path / "spectrum.fits")
    body = path.read_bytes()
    upload = FileStorage(stream=BytesIO(body), filename="uploaded.fits")
    anonymous = FileStorage(stream=BytesIO(body), filename="", name="field")
    with SAMPLES[1].open("rb") as stream:
        data = loader([BytesIO(body), anonymous, path, upload, stream, str(path)],
                      flagged_names=[path.name, "uploaded.fits", "field", SAMPLES[1].name])
    info = data.load_diagnostics
    assert info.unnamed_indices == info.loaded_indices == (0, 1)
    other = tmp_path / "other"
    other.mkdir()
    duplicate = copyfile(SAMPLES[1], other / path.name)
    repeated = loader([path, duplicate], flagged_names=[path.name])
    assert [e.input_index for e in repeated.load_diagnostics.excluded] == [0, 1]
    assert [e.input_index for e in info.excluded] == [2, 3, 4, 5]
    with pytest.raises(ValueError, match="Ambiguous"):
        loader([path, FileStorage(stream=BytesIO(body), filename=path.name)], flagged_names=[path.name])
