"""Bounded input and recovery diagnostics for the Phase 6 audit.

An expected failure marks a confirmed defect and describes the desired
behavior. Its observed output is not part of the scientific baseline.
"""

import gc
import importlib.util
import os
import subprocess
import sys
import tarfile
import tempfile
import weakref
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, StringIO, UnsupportedOperation
from pathlib import Path
from random import Random
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from werkzeug.datastructures import FileStorage

from benchmarks.concurrency_cases import prepared_cache
from benchmarks.metrics import process_metrics
from benchmarks.run import NATIVE_THREADS
from .regression.environment import FIXTURES, ROOT, SSDDR, load_manifest, reference_astronomy

HISTORICAL = FIXTURES / "fits_files/cepa_58341422_AVR.fits"
RAW_ARCHIVE = FIXTURES / "archives/g32p74_20260226.tar.bz2"


@pytest.fixture(scope="module", autouse=True)
def astronomy():
    with reference_astronomy(load_manifest()):
        yield


def make_archive(path, members):
    with tarfile.open(path, "w:bz2") as archive:
        for name, body in members:
            if isinstance(body, tarfile.TarInfo):
                archive.addfile(body)
            else:
                member = tarfile.TarInfo(name)
                member.size = len(body)
                archive.addfile(member, BytesIO(body))
    return path


def extract(path, destination):
    from ncu_salsa_rt4 import ScanSet

    return [Path(name) for name in ScanSet.__new__(ScanSet)._ScanSet__unpack_archive(
        str(path), str(destination)
    )]


def test_archive_extracts_nested_regular_files_in_archive_order(tmp_path):
    symlink = tarfile.TarInfo("symlink")
    symlink.type, symlink.linkname = tarfile.SYMTYPE, "nested/second"
    hardlink = tarfile.TarInfo("hardlink")
    hardlink.type, hardlink.linkname = tarfile.LNKTYPE, "nested/second"
    directory = tarfile.TarInfo("unused-directory")
    directory.type = tarfile.DIRTYPE
    fifo = tarfile.TarInfo("fifo")
    fifo.type = tarfile.FIFOTYPE
    archive = make_archive(tmp_path / "input.tar.bz2", [
        ("nested/second", b"second"), ("first", b"first"),
        *((member.name, member) for member in (symlink, hardlink, directory, fifo)),
    ])
    outside = tmp_path / "sibling"
    outside.mkdir()
    (outside / "sentinel").write_bytes(b"untouched")
    root = tmp_path / "extracted"
    root.mkdir()

    paths = extract(archive, root)
    assert [path.relative_to(root).as_posix() for path in paths] == ["nested/second", "first"]
    assert [path.read_bytes() for path in paths] == [b"second", b"first"]
    assert set(root.rglob("*")) == {*paths, root / "nested"}
    assert sorted(tmp_path.iterdir()) == sorted((root, archive, outside))
    assert list(outside.iterdir()) == [outside / "sentinel"]
    assert (outside / "sentinel").read_bytes() == b"untouched"


@pytest.mark.parametrize("kind", ["empty", "single", "truncated", "corrupt"])
def test_failed_archive_removes_scratch_and_allows_next_extraction(kind, tmp_path, monkeypatch):
    from ncu_salsa_rt4 import ScanSet

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    archive = tmp_path / "input.tar.bz2"
    expected = ValueError
    if kind == "empty":
        make_archive(archive, [])
    elif kind == "single":
        make_archive(archive, [("one", b"one")])
    elif kind == "corrupt":
        archive.write_bytes(b"not a compressed archive")
        expected = tarfile.ReadError
    else:
        body = Random(6).randbytes(4096)
        make_archive(archive, [("one", body), ("two", body)])
        compressed = archive.read_bytes()
        archive.write_bytes(compressed[:len(compressed) // 2])
        expected = tarfile.ReadError
    with pytest.raises(expected, match="complete pair" if kind in ("empty", "single") else None):
        ScanSet(str(archive))
    assert not list(scratch.iterdir())

    valid = make_archive(tmp_path / "valid.tar.bz2", [("one", b"1"), ("two", b"2")])
    with tempfile.TemporaryDirectory() as root:
        assert [p.read_bytes() for p in extract(valid, root)] == [b"1", b"2"]
    assert not list(scratch.iterdir())


def test_duplicate_member_name_is_rejected(tmp_path):
    archive = make_archive(tmp_path / "input.tar.bz2", [("scan", b"one"), ("scan", b"two")])
    with pytest.raises(ValueError, match="Duplicate archive member name"):
        extract(archive, tmp_path / "output")


def test_bounded_member_and_size_sample(tmp_path):
    random_bytes = Random(6)
    count, size = 72, 320 * 1024
    members = ((f"{i:03}.dat", random_bytes.randbytes(size)) for i in range(count))
    archive = make_archive(tmp_path / "input.tar.bz2", members)
    root = tmp_path / "extracted"
    paths = extract(archive, root)
    assert len(paths) == count
    assert sum(path.stat().st_size for path in paths) == count * size


@pytest.fixture
def raw_lines():
    with tarfile.open(RAW_ARCHIVE) as archive:
        member = next(member for member in archive if member.isfile())
        with archive.extractfile(member) as source:
            return source.read().decode().splitlines()


def replace_field(lines, row, field, value):
    fields = lines[row].split()
    fields[field] = value
    lines[row] = " ".join(fields)


@pytest.mark.parametrize(("damage", "field"), [
    ("empty", "header"), ("short_header", "header"), ("bad_number", "REST BBC slot 1"),
    ("short_acf", "ACF BBC slot 4, sample 4097"), ("empty_acf_value", "ACF BBC slot 1, sample 2"),
    ("bad_acf_value", "ACF BBC slot 1, sample 2"), ("bad_month", "DATE month"),
    ("bad_day", "DATE calendar date"), ("bad_time", "UTST UTC hours"),
])
def test_raw_parser_rejects_malformed_positional_input(raw_lines, damage, field, tmp_path):
    from ncu_salsa_rt4 import ScanLoadError
    from ncu_salsa_rt4.scan import Scan

    if damage == "empty":
        raw_lines = []
    elif damage == "short_header":
        raw_lines = raw_lines[:12]
    elif damage == "short_acf":
        raw_lines.pop()
    elif damage == "empty_acf_value":
        raw_lines[20] = "1"
    else:
        row, column, value = {
            "bad_number": (8, 1, "bad"),
            "bad_acf_value": (20, 1, "bad"),
            "bad_month": (5, 4, "Unknown"),
            "bad_day": (5, 5, "30"),
            "bad_time": (4, 1, "24"),
        }[damage]
        replace_field(raw_lines, row, column, value)
    path = tmp_path / "scan.dat"
    path.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""))
    with pytest.raises(ScanLoadError, match="scan.dat") as failure:
        Scan(path)
    assert failure.value.field == field
    assert failure.value.archive_name is None


@pytest.mark.parametrize(("row", "column", "value", "field"), [
    (1, 1, "25", "RADEC right ascension hours"),
    (1, 2, "60", "RADEC right ascension minutes"),
    (1, 3, "-1", "RADEC right ascension seconds"),
    (1, 4, "91", "RADEC declination degrees"),
    (1, 5, "65", "RADEC declination minutes"),
    (1, 6, "-1", "RADEC declination seconds"),
    (1, 6, "60", "RADEC declination seconds"),
    (2, 1, "361", "AZEL azimuth"),
    (2, 2, "-91", "AZEL elevation"),
    (4, 1, "-0.5", "UTST UTC hours"),
    (4, 2, "1.5", "UTST UTC minutes"),
    (4, 3, "60", "UTST UTC seconds"),
    (4, 5, "60", "UTST sidereal minutes"),
    (5, 5, "12.5", "DATE day"),
    (9, 1, "inf", "BBCFR BBC slot 1"),
    (11, 3, "0", "BW BBC slot 3"),
    (15, 2, "-inf", "TSYS BBC slot 2"),
    (20, 1, "nan", "ACF BBC slot 1, sample 2"),
    (21, 1, "inf", "ACF BBC slot 1, sample 3"),
])
def test_raw_parser_reports_the_invalid_value(raw_lines, row, column, value, field, tmp_path):
    from ncu_salsa_rt4 import ScanLoadError
    from ncu_salsa_rt4.scan import Scan

    replace_field(raw_lines, row, column, value)
    path = tmp_path / "scan.dat"
    path.write_text("\n".join(raw_lines))
    with pytest.raises(ScanLoadError) as failure:
        Scan(path)
    assert failure.value.field == field


@pytest.mark.parametrize(("row", "line", "field"), [
    (0, "INT 31.0 source", "INT source name"),
    (1, "", "RADEC"),
    (10, "BBC 1 1 1", "BBC"),
    (12, "POL A", "POL"),
    (15, "TSYS 20 21 22 23 24", "TSYS"),
])
def test_raw_parser_requires_header_fields_and_four_bbc_slots(raw_lines, row, line, field, tmp_path):
    from ncu_salsa_rt4 import ScanLoadError
    from ncu_salsa_rt4.scan import Scan

    raw_lines[row] = line
    path = tmp_path / "scan.dat"
    path.write_text("\n".join(raw_lines))
    with pytest.raises(ScanLoadError) as failure:
        Scan(path)
    assert failure.value.field == field


def test_raw_parser_preserves_lag_label_and_opaque_trailer_compatibility(raw_lines, tmp_path):
    from ncu_salsa_rt4.scan import Scan

    replace_field(raw_lines, 20, 0, "9876")
    raw_lines.append("opaque instrument trailer")
    path = tmp_path / "scan.dat"
    path.write_text("\n".join(raw_lines) + "\n")
    scan = Scan(path)
    assert scan.auto.shape == (4, 4097)
    assert scan.auto[0, 1] == float(raw_lines[20].split()[1])


def test_raw_parser_preserves_fractional_utc_and_temperature_fallback_input(raw_lines, tmp_path):
    from ncu_salsa_rt4.scan import Scan

    replace_field(raw_lines, 4, 3, "39.1234569")
    raw_lines[15] = "TSYS 20 0 -7 23"
    path = tmp_path / "scan.dat"
    path.write_text("\n".join(raw_lines))
    scan = Scan(path)
    assert scan.isotime.endswith("39.123456")
    np.testing.assert_array_equal(scan.tsys, [20, 0, -7, 23])
    scan.scale_tsys_to_mK()
    np.testing.assert_array_equal(scan.tsys, [20_000, 0, 1_000_000, 23_000])


def test_raw_parser_rejects_surplus_acf_record(raw_lines, tmp_path):
    from ncu_salsa_rt4 import ScanLoadError
    from ncu_salsa_rt4.scan import Scan

    path = tmp_path / "scan.dat"
    path.write_text("\n".join([*raw_lines, "16388 1.0"]))
    with pytest.raises(ScanLoadError, match="ACF.*exactly 16388"):
        Scan(path)


def test_raw_parser_reports_bad_text_encoding(tmp_path):
    from ncu_salsa_rt4 import ScanLoadError
    from ncu_salsa_rt4.scan import Scan

    path = tmp_path / "scan.dat"
    path.write_bytes(b"INT \xff")
    with pytest.raises(ScanLoadError, match="scan.dat.*encoding"):
        Scan(path)


def test_raw_invalid_declination_reports_archive_member_and_field(raw_lines, tmp_path):
    from ncu_salsa_rt4 import ScanLoadError, ScanSet

    replace_field(raw_lines, 1, 4, "91")
    body = "\n".join(raw_lines).encode()
    archive = make_archive(tmp_path / "input.tar.bz2", [("nested/one", body), ("two", body)])
    with pytest.raises(ScanLoadError, match="input.tar.bz2.*nested/one.*declination") as failure:
        ScanSet(archive)
    assert failure.value.archive_name == str(archive)
    assert failure.value.scan_name == str(Path("nested/one"))


def test_raw_reduction_rejects_nonfinite_tsys(raw_lines, tmp_path):
    from ncu_salsa_rt4 import ScanLoadError, ScanSet

    first = "\n".join(raw_lines).encode()
    replace_field(raw_lines, 15, 1, "nan")
    second = "\n".join(raw_lines).encode()
    archive = make_archive(tmp_path / "input.tar.bz2", [("first", first), ("second", second)])
    with pytest.raises(ScanLoadError, match="input.tar.bz2.*second.*TSYS BBC slot 1"):
        ScanSet(archive)


def test_raw_reduction_does_not_validate_pair_semantics(raw_lines, tmp_path):
    from ncu_salsa_rt4 import ScanSet

    first = "\n".join(raw_lines).encode()
    raw_lines[0] = "INT 31.0 'other_source'"
    raw_lines[10] = "BBC 4 3 2 1"
    replace_field(raw_lines, 8, 1, "6035.092")
    replace_field(raw_lines, 11, 1, "8.0")
    second = "\n".join(raw_lines).encode()
    archive = make_archive(tmp_path / "input.tar.bz2", [
        ("left/G32P74_0001.DAT", first), ("right/G32P74_0001.DAT", second),
    ])
    with np.errstate(divide="ignore", invalid="ignore"):
        observation = ScanSet(archive)
    a, b = observation.scans
    pair = observation.mergedScans[0]
    assert Path(a.fname).name == Path(b.fname).name
    assert a.sourcename != b.sourcename and a.mjd == b.mjd
    assert a.bbcnr.tolist() != b.bbcnr.tolist() and a.rest[0] != b.rest[0] and a.bw[0] != b.bw[0]
    assert pair.pols.shape == (4, 4096) and np.isfinite(pair.pols).all()
    pytest.xfail("Source, tuning and BBC mismatches can silently merge by slot into a finite result")


def make_fits(path, *, edit=None, columns=None):
    with fits.open(HISTORICAL) as hdus:
        table = None if columns is None else fits.BinTableHDU.from_columns(columns, header=hdus[1].header)
        if table is not None:
            hdus[1] = table
        if edit is not None:
            edit(hdus[1].header)
        hdus.writeto(path)
    return path


@pytest.mark.parametrize(("case", "field"), [
    ("no_extension", "HDU 1"), ("image_extension", "binary table"),
    ("missing_object", "OBJECT"), ("invalid_frequency_type", "FREQ"),
    ("invalid_timestamp", "DATE-OBS"), ("missing_pol", "Pol 2"),
    ("unequal_pol", "Pol 1.*scalar"), ("empty", "HDU 1"), ("truncated", "HDU 1"),
])
def test_fits_malformed_path_input(case, field, tmp_path):
    from ncu_salsa_rt4 import FitsLoadError, FitsSpectrum

    path = tmp_path / "input.fits"
    if case == "no_extension":
        fits.PrimaryHDU().writeto(path)
    elif case == "image_extension":
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2)))]).writeto(path)
    elif case == "empty":
        path.touch()
    elif case == "truncated":
        path.write_bytes(HISTORICAL.read_bytes()[:6000])
    elif case in {"missing_pol", "unequal_pol"}:
        columns = [fits.Column(name="Pol 1", format="2E", array=np.zeros((80, 2)))]
        if case == "unequal_pol":
            columns.append(fits.Column(name="Pol 2", format="3E", array=np.zeros((80, 3))))
        make_fits(path, columns=columns)
    else:
        def edit(header):
            if case == "missing_object":
                del header["OBJECT"]
            elif case == "invalid_frequency_type":
                header["FREQ"] = "invalid"
            else:
                header["DATE-OBS"] = "invalid"
        make_fits(path, edit=edit)
    with pytest.raises(FitsLoadError, match=rf"input.fits.*{field}"):
        FitsSpectrum(str(path))


class NonSeekable(BytesIO):
    def seek(self, *_):
        raise UnsupportedOperation("not seekable")

    def seekable(self):
        return False


@pytest.mark.parametrize(("factory", "error"), [
    (lambda: object(), TypeError), (lambda: StringIO("text"), TypeError),
    (lambda: NonSeekable(b"data"), UnsupportedOperation),
])
def test_fits_rejects_unsupported_inputs(factory, error):
    from ncu_salsa_rt4 import FitsSpectrum

    value = factory()
    with pytest.raises(error):
        FitsSpectrum(value)
    if hasattr(value, "closed"):
        assert not value.closed


@pytest.mark.parametrize(("row", "value"), [(0, np.nan), (100, np.nan), (200, np.inf)])
def test_nonfinite_fits_samples_are_rejected_before_zeroing_edges(tmp_path, row, value):
    from ncu_salsa_rt4 import FitsLoadError, FitsSpectrum

    rows = np.ones(512, dtype=np.float32)
    rows[row] = value
    columns = [fits.Column(name=name, format="E", array=data) for name, data in
               [("Pol 1", rows), ("Pol 2", np.ones_like(rows))]]
    path = make_fits(tmp_path / "nonfinite.fits", columns=columns)
    with pytest.raises(FitsLoadError, match=rf"nonfinite.fits.*Pol 1.*FITS row {row + 1}"):
        FitsSpectrum(str(path))


def test_equal_length_vector_polarizations_are_rejected(tmp_path):
    from ncu_salsa_rt4 import FitsLoadError, FitsSpectrum

    columns = [fits.Column(name=name, format="2E", array=np.ones((80, 2)))
               for name in ("Pol 1", "Pol 2")]
    path = make_fits(tmp_path / "vector.fits", columns=columns)
    with pytest.raises(FitsLoadError, match="vector.fits.*Pol 1.*scalar"):
        FitsSpectrum(str(path))


@pytest.mark.parametrize("mismatch", ["rest frequencies", "amplitude units", "velocity grids"])
def test_cube_warns_by_default_and_rejects_mismatches_in_strict_mode(mismatch, tmp_path):
    from ncu_salsa_rt4 import FitsCube, SpectralGridError, SpectralGridWarning

    first = HISTORICAL

    def set_units(header, unit):
        header["TUNIT1"] = unit
        header["TUNIT2"] = unit

    def edit(header):
        if mismatch == "rest frequencies":
            header["FREQ"] += 500_000
        elif mismatch == "amplitude units":
            set_units(header, "K")
        else:
            header["VSYS"] += 0.02

    if mismatch == "amplitude units":
        first = make_fits(tmp_path / "jansky.fits", edit=lambda header: set_units(header, "Jy"))
    modified = make_fits(tmp_path / "different.fits", edit=edit)
    paths = [str(first), str(modified)]
    cube = FitsCube(str(tmp_path), paths)
    strict = FitsCube(str(tmp_path), paths, strict=True)
    with pytest.warns(SpectralGridWarning, match=mismatch) as reported:
        matrix = cube.get2_ddata_array()
    assert len(reported) == 1
    np.testing.assert_array_equal(matrix, np.column_stack([sp.i_tab for sp in cube.spectra]))
    if mismatch == "amplitude units":
        with pytest.warns(SpectralGridWarning, match=mismatch):
            np.testing.assert_array_equal(strict.get2_ddata_array(), matrix)
    else:
        with pytest.raises(SpectralGridError, match=mismatch):
            strict.get2_ddata_array()


@pytest.mark.parametrize("strict", [False, True])
def test_cube_rejects_incompatible_channel_counts_at_operation(tmp_path, strict):
    from ncu_salsa_rt4 import FitsCube, SpectralGridError

    columns = [fits.Column(name=name, format="E", array=np.ones(512)) for name in ("Pol 1", "Pol 2")]
    modified = make_fits(tmp_path / "short.fits", columns=columns)
    cube = FitsCube(str(tmp_path), [str(HISTORICAL), str(modified)], strict=strict)
    for operation in (cube.get2_ddata_array, cube.get_mean_spectrum, lambda: cube.get_light_curve(0)):
        with pytest.raises(SpectralGridError, match="incompatible channel counts.*short.fits"):
            operation()
    if strict:
        with pytest.raises(SpectralGridError, match="channel counts"):
            cube.get_light_curve(-100)
    else:
        from ncu_salsa_rt4 import SpectralGridWarning

        with pytest.warns(SpectralGridWarning, match="channel counts"):
            assert cube.get_light_curve(-100).shape == (2, 9)


def test_historical_fits_temperature_fallback_and_missing_temperature(tmp_path):
    from ncu_salsa_rt4 import FitsSpectrum

    def remove_pol_temperatures(header):
        del header["TSYS1"]
        del header["TSYS2"]

    def use_legacy_temperature(header):
        remove_pol_temperatures(header)
        header["TSYS"] = 40.0

    fallback = make_fits(tmp_path / "fallback.fits", edit=use_legacy_temperature)
    assert FitsSpectrum(str(fallback)).tsys == 40
    missing = make_fits(tmp_path / "missing.fits", edit=remove_pol_temperatures)
    assert np.isnan(FitsSpectrum(str(missing)).tsys)


@pytest.mark.parametrize("has_tsys", [True, False])
def test_current_ssddr_writer_round_trip(has_tsys, raw_lines, tmp_path):
    from ncu_salsa_rt4 import FitsCube, FitsSpectrum, SpectralGridError, SpectralGridWarning
    from ncu_salsa_rt4.scan import Scan

    exporter = SSDDR / "src/simpleSingleDishDataReductor/data/exports.py"
    if not exporter.is_file():
        pytest.skip("Current SSDDR writer source is unavailable")
    spec = importlib.util.spec_from_file_location("ssddr_phase6_exports", exporter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    path = tmp_path / "scan.dat"
    path.write_text("\n".join(raw_lines))
    scan = Scan(str(path))
    scan.tsys = scan.tsys * 1000  # Writer receives reduced reader scan temperatures in mK.
    scan.rest[:] = 6668.518
    observation = SimpleNamespace(scans=[scan], mjd=scan.mjd)
    lhc = np.linspace(-1, 1, 2048)
    rhc = np.linspace(-2, 2, 2048)
    grids = np.tile(np.linspace(scan.rest[0] - 1, scan.rest[0] + 1, len(lhc)), (4, 1))
    # Supplied samples and velocities are in reader order, frequencies in FITS order.
    velocities = 299792.458 * (1 - grids[:, ::-1] / scan.rest[:, None])
    if not has_tsys:
        scan.tsys[0] = np.nan
        missing = tmp_path / "ssddr-missing-tsys.fits"
        module.write_fits(observation, [lhc, rhc], (1, 2), grids, velocities,
                          {"LHC": None, "RHC": None}, True, destination=missing)
        with fits.open(missing) as hdus:
            assert "TSYS1" not in hdus[1].header and "TSYS" not in hdus[1].header
            assert "TSYS2" in hdus[1].header
        spectrum = FitsSpectrum(str(missing))
        assert np.isnan(spectrum.tsys)
        np.testing.assert_array_equal(spectrum.rhc_tab[24:-24], rhc.astype(np.float32)[24:-24])
        return

    paths = []
    for coeff in (None, 1.0):
        destination = tmp_path / f"export-{coeff}.fits"
        module.write_fits(observation, [lhc, rhc], (1, 2), grids, velocities,
                          {"LHC": coeff, "RHC": coeff}, True, destination=destination)
        paths.append(str(destination))
        with fits.open(destination) as hdus:
            assert hdus[1].header["TUNIT1"] == ("K" if coeff is None else "Jy")
            assert hdus[1].header["GRIDMATCH"]
        spectrum = FitsSpectrum(str(destination))
        np.testing.assert_array_equal(spectrum.velocity_table, velocities[0])
        assert spectrum.tsys == pytest.approx((18.9 + 23.6) / 2)
        np.testing.assert_array_equal(spectrum.lhc_tab[24:-24], lhc.astype(np.float32)[24:-24])
        np.testing.assert_array_equal(spectrum.rhc_tab[24:-24], rhc.astype(np.float32)[24:-24])
    cube = FitsCube(str(tmp_path), [paths[0], paths[0]])
    assert cube.get2_ddata_array().shape == (2048, 2)

    grids[1] += 0.01
    velocities[1] = 299792.458 * (1 - grids[1, ::-1] / scan.rest[1])
    different = tmp_path / "ssddr-mixed-polarizations.fits"
    module.write_fits(observation, [lhc, rhc], (1, 2), grids, velocities,
                      {"LHC": None, "RHC": None}, False, destination=different)
    mixed = FitsCube(str(tmp_path), [str(different)])
    with pytest.warns(SpectralGridWarning, match="polarization grids.*GRIDMATCH=False") as reported:
        result = mixed.get_mean_spectrum()
    assert len(reported) == 1
    np.testing.assert_array_equal(result["I"], mixed.spectra[0].i_tab)
    mixed.strict = True
    with pytest.raises(SpectralGridError, match="polarization grids"):
        mixed.get_mean_spectrum()


def test_failed_raw_and_fits_loads_release_resources_and_next_requests_succeed(raw_lines, tmp_path, monkeypatch):
    from ncu_salsa_rt4 import FitsCube, FitsLoadError, FitsSpectrum, ScanLoadError, ScanSet
    from ncu_salsa_rt4.scan import Scan

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    body = "\n".join(raw_lines).encode()
    failed = make_archive(tmp_path / "bad.tar.bz2", [("good", body), ("bad", b"bad header")])
    valid = make_archive(tmp_path / "good.tar.bz2", [("a", body), ("b", body)])

    def retain_failure(load, error, class_to_track):
        try:
            load()
        except error as exc:
            cause = exc
            while cause is not None:
                trace = cause.__traceback__
                while trace is not None:
                    obj = trace.tb_frame.f_locals.get("self")
                    if isinstance(obj, class_to_track):
                        return exc, weakref.ref(obj)
                    trace = trace.tb_next
                cause = cause.__cause__
        pytest.fail("No failed constructor frame was captured")

    gc.collect()
    before = process_metrics()
    error, raw_ref = retain_failure(lambda: ScanSet(str(failed)), ScanLoadError, Scan)
    assert raw_ref() is not None
    assert not list(scratch.iterdir())
    raw_held = process_metrics()
    del error

    upload = BytesIO(b"invalid FITS input")
    bad_file = FileStorage(stream=upload, filename="invalid.fits")
    prior = BytesIO(HISTORICAL.read_bytes())
    prior.seek(15)
    error, fits_ref = retain_failure(
        lambda: FitsCube(str(tmp_path), [prior, bad_file]), FitsLoadError, FitsSpectrum,
    )
    assert not list(scratch.iterdir()) and fits_ref() is not None
    assert not upload.closed and upload.tell() == len(upload.getvalue())
    assert not prior.closed and prior.tell() == len(prior.getvalue())
    fits_held = process_metrics()
    del error
    gc.collect()
    released = process_metrics()
    assert raw_ref() is None and fits_ref() is None and not list(scratch.iterdir())
    assert raw_held["fd_count"] == fits_held["fd_count"] == released["fd_count"] == before["fd_count"]

    with np.errstate(divide="ignore", invalid="ignore"):
        observation = ScanSet(str(valid))
    assert observation.noOfScans == 2 and np.isfinite(observation.mergedScans[0].pols).all()
    prior.seek(10)
    spectrum = FitsSpectrum(FileStorage(stream=prior, filename="valid.fits"))
    assert not prior.closed and prior.tell() == len(prior.getvalue())
    assert spectrum.i_tab.size == 2048
    del observation, spectrum
    gc.collect()
    after = process_metrics()
    assert not list(scratch.iterdir()) and after["fd_count"] == before["fd_count"]
    for stage, metrics in zip(("before", "raw_error_held", "fits_error_held", "released", "after_recovery"),
                              (before, raw_held, fits_held, released, after), strict=True):
        print(f"Phase 6 cleanup {stage} RSS={metrics['rss_bytes'] / 2**20:.1f} MiB "
              f"FDs={metrics['fd_count']}")


def test_missing_scan_raises_recoverably_in_child_process(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    missing = tmp_path / "missing.dat"
    command = """
import sys
import tempfile
from pathlib import Path
from benchmarks.run import block_network
sys.addaudithook(block_network)
from ncu_salsa_rt4 import ScanLoadError
from ncu_salsa_rt4.scan import Scan

try:
    with tempfile.TemporaryDirectory(prefix="salsa-phase6-exit-") as directory:
        print("scratch-created", flush=True)
        Scan(sys.argv[1])
except ScanLoadError as exc:
    assert isinstance(exc.__cause__, FileNotFoundError)
    assert exc.field == "file" and exc.scan_name == sys.argv[1]
    print("recoverable-load-failure", flush=True)
else:
    raise AssertionError("missing scan loaded")
"""
    with prepared_cache(tmp_path / "resources", raw_cases=()) as plan:
        root = Path(plan["root"])
        env = {
            **os.environ,
            **dict.fromkeys(NATIVE_THREADS, "1"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_CONFIG_HOME": str(root / "config"),
            "TMPDIR": str(scratch),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        result = subprocess.run(
            [sys.executable, "-c", command, str(missing)], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=30, check=False,
        )
    assert result.returncode == 0, result.stderr
    assert "scratch-created" in result.stdout and not list(scratch.iterdir()), result.stdout
    assert "recoverable-load-failure" in result.stdout, result.stdout


def json_observation(value):
    from ncu_salsa_rt4 import ScanSet

    observation = ScanSet.__new__(ScanSet)
    observation.scans = [SimpleNamespace(spectr_bbc_final=np.array([[value]]))]
    return observation


def test_cwd_controls_default_json_but_never_explicit_fits_flags(tmp_path, monkeypatch):
    from ncu_salsa_rt4 import FitsCube

    flagged = tmp_path / "flagged"
    flagged.mkdir()
    independent = tmp_path / "independent"
    independent.mkdir()
    (flagged / "flagged_obs.dat").write_text(f"{HISTORICAL.name}\n")
    monkeypatch.chdir(flagged)
    json_observation(1).save_to_file_json()
    assert (flagged / "spectral_data.json").is_file()
    # RT4-113 requires an explicit opt-in to the old CWD sidecar.
    assert len(FitsCube(fits_files=[str(HISTORICAL)]).spectra) == 1
    assert not FitsCube(fits_files=[str(HISTORICAL)], flag_file="flagged_obs.dat").spectra
    assert len(FitsCube(str(independent), [str(HISTORICAL)]).spectra) == 1
    assert len(FitsCube(fits_files=[FileStorage(
        stream=BytesIO(HISTORICAL.read_bytes()), filename=HISTORICAL.name,
    )]).spectra) == 1
    monkeypatch.chdir(independent)
    assert len(FitsCube(fits_files=[str(HISTORICAL)]).spectra) == 1
    json_observation(2).save_to_file_json()
    assert (flagged / "spectral_data.json").read_bytes() != (independent / "spectral_data.json").read_bytes()


def test_shared_json_destination_accepts_overlapping_writers(tmp_path, monkeypatch):
    import json
    from ncu_salsa_rt4 import scan_set

    path = tmp_path / "shared.json"
    real_dump = json.dump
    first_closed = Event()
    first_entered = Event()
    second_entered = Event()

    def dump(data, stream, **options):
        if data[0]["bbc_1"] == [1]:
            first_entered.set()
            second_entered.wait(1)
        else:
            second_entered.set()
            assert first_closed.wait(5)
        real_dump(data, stream, **options)

    def write_first():
        json_observation(1).save_to_file_json(str(path))
        first_closed.set()

    monkeypatch.setattr(scan_set.json, "dump", dump)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(write_first)
        assert first_entered.wait(5)
        second = pool.submit(json_observation(2).save_to_file_json, str(path))
        first.result(timeout=10)
        try:
            second.result(timeout=10)
        except FileExistsError:
            return
    assert json.loads(path.read_text()) == [{"bbc_1": [2]}]
    pytest.xfail("Two concurrent JSON writers can open the same path and both report success")


def test_read_only_raw_scan_but_read_only_archive_and_fits_are_readable(raw_lines, tmp_path):
    from ncu_salsa_rt4 import FitsSpectrum
    from ncu_salsa_rt4.scan import Scan

    path = tmp_path / "scan.dat"
    body = "\n".join(raw_lines).encode()
    path.write_bytes(body)
    archive = make_archive(tmp_path / "readonly.tar.bz2", [("one", body), ("two", body)])
    fits_path = tmp_path / "readonly.fits"
    fits_path.write_bytes(HISTORICAL.read_bytes())
    for item in (path, archive, fits_path):
        item.chmod(0o444)
    if os.access(path, os.W_OK):
        pytest.skip("This identity can write to mode 0444 inputs")
    assert len(extract(archive, tmp_path / "output")) == 2
    assert FitsSpectrum(str(fits_path)).i_tab.size == 2048
    assert Scan(path).auto.shape == (4, 4097)


def test_unwritable_scratch_and_output_fail_recoverably(tmp_path, monkeypatch):
    from ncu_salsa_rt4 import FitsSpectrum, ScanSet

    scratch = tmp_path / "readonly"
    scratch.mkdir(mode=0o555)
    if os.access(scratch, os.W_OK):
        pytest.skip("This identity can write to mode 0555 directories")
    upload = BytesIO(HISTORICAL.read_bytes())
    upload.seek(15)
    try:
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))
        with pytest.raises(PermissionError):
            ScanSet(str(RAW_ARCHIVE))
        with pytest.raises(PermissionError):
            FitsSpectrum(upload)
        assert not upload.closed and upload.tell() == 0
        with pytest.raises(PermissionError):
            json_observation(1).save_to_file_json(str(scratch / "output.json"))
        assert not list(scratch.iterdir())
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        assert FitsSpectrum(upload).i_tab.size == 2048
        json_observation(1).save_to_file_json(str(tmp_path / "output.json"))
    finally:
        scratch.chmod(0o755)
