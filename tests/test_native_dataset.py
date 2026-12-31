"""S.1 immutable reduced records and explicitly scoped dataset loading."""
from dataclasses import FrozenInstanceError, replace
from io import BytesIO
from pathlib import Path
from threading import Lock, get_ident
from time import sleep
import gc
import weakref

import fitsio
import numpy as np
import pytest
from astropy.io import fits
from werkzeug.datastructures import FileStorage

from ncu_salsa_rt4 import (
    AmplitudeUnitWarning, FitsCube, FitsLoadError, FitsSpectrum, NativeSpectrum,
    NativeVelocityAxis, SpectralDataset, SpectralGridError,
)
from ncu_salsa_rt4._fits_loading import parallel_fits_supported
from .test_input_validation import HISTORICAL, make_fits

ROWS = {"velocity_table": "velocity", "i_tab": "stokes_i", "v_tab": "stokes_v",
        "lhc_tab": "lhc", "rhc_tab": "rhc"}


def fixture(path, n=2048, dtype="E", *, date=None, shift=0, unit=None, right=None, scale=None):
    x = np.arange(n, dtype=np.float64)
    left = 2 + x / 1024
    rhs = 4 - x / 2048
    if dtype == "J":
        left, rhs = (left * 1024).astype(np.int32), (rhs * 1024).astype(np.int32)
    columns = [fits.Column(name="Pol 1", format=dtype, array=left),
               fits.Column(name="Pol 2", format=dtype, array=rhs)]
    def edit(header):
        if date:
            header["DATE-OBS"] = date
        header["VSYS"] += shift
        for k, value in [("TUNIT1", unit), ("TUNIT2", right), ("TSCAL1", scale)]:
            if value is not None:
                header[k] = value
    return make_fits(path, columns=columns, edit=edit)


def assert_legacy_rows(legacy, record):
    for old, new in ROWS.items():
        before, after = getattr(legacy, old), getattr(record, new)
        assert before.dtype == after.dtype
        assert before.tobytes() == after.tobytes()
    assert legacy.get_header_data() == record.to_fits_spectrum().get_header_data()
    np.testing.assert_equal(record.rms.i, legacy.rmsIhc)
    np.testing.assert_equal(record.rms.v, legacy.rmsVhc)
    np.testing.assert_equal(record.rms.lhc, legacy.rmsLhc)
    np.testing.assert_equal(record.rms.rhc, legacy.rmsRhc)


@pytest.mark.parametrize("kind", ["E", "D", "J", "scaled"])
def test_native_exact_storage_and_adapter_preserve_precision(tmp_path, kind):
    p = fixture(tmp_path / "native.fits", dtype="E" if kind == "scaled" else kind,
                scale=0.125 if kind == "scaled" else None)
    from ncu_salsa_rt4.noise import LEGACY_SALSA_FITS_RMS, CLIPPED_NOISE, fits_noise
    old = FitsSpectrum(str(p), noise_estimator=LEGACY_SALSA_FITS_RMS)
    record = NativeSpectrum.from_fits(p, noise_estimator=LEGACY_SALSA_FITS_RMS)
    canonical = NativeSpectrum.from_fits(p)
    assert canonical.rms.estimator == CLIPPED_NOISE
    assert canonical.rms.i == fits_noise(record.stokes_i)
    assert canonical.stokes_i.tobytes() == record.stokes_i.tobytes()
    assert_legacy_rows(old, record)
    assert record.metadata.coordinate_policy == "rt4-full-band-v2"
    assert record.metadata.taper_provenance == "rt4_native_pi_hanning_v1"
    writable = record.to_fits_spectrum()
    borrowed = record.to_fits_spectrum(writable=False)
    for field, row in ROWS.items():
        assert not np.shares_memory(getattr(writable, field), getattr(record, row))
        assert np.shares_memory(getattr(borrowed, field), getattr(record, row))
        assert getattr(writable, field).flags.writeable
        assert not getattr(borrowed, field).flags.writeable
    np.testing.assert_array_equal(writable.get_integrated_flux_density(100, 500),
                                  old.get_integrated_flux_density(100, 500))
    # Edits are captured without recomputing Stokes or historical RMS.
    writable.v_tab[100] = 123
    assert writable.to_record().stokes_v[100] == 123
    assert record.stokes_v[100] != 123
    assert writable.to_record().identity == record.identity


def test_readonly_storage_and_exact_axis_interning():
    d = SpectralDataset.from_fits([HISTORICAL, HISTORICAL])
    a, b = d
    assert a.identity.observation_id != b.identity.observation_id
    assert a.axis is b.axis
    assert np.shares_memory(a.velocity, b.velocity)
    assert not np.shares_memory(a.lhc, b.lhc)
    assert d.unique_axis_count == 1
    assert d.array_nbytes == a.sample_nbytes + b.sample_nbytes + a.axis.nbytes
    for row in ROWS.values():
        values = getattr(a, row)
        with pytest.raises(ValueError):
            values[100] = 0
        with pytest.raises(ValueError):
            values.setflags(write=True)
        values.shape = (1024, 2)
        assert getattr(a, row).shape == (2048,)
    with pytest.raises(FrozenInstanceError):
        a.metadata.mjd = 1
    with pytest.raises(FrozenInstanceError):
        d.records = ()
    shifted = NativeVelocityAxis.from_values(np.nextafter(a.velocity, np.inf))
    # One ULP is enough to create a distinct axis, even inside the legacy tolerance.
    modified = replace(b, axis=shifted)
    assert SpectralDataset((a, modified)).unique_axis_count == 2
    assert SpectralDataset((a, b))[1:].records[0] is b
    with pytest.raises(ValueError, match="unique"):
        SpectralDataset((a, a))


def test_ragged_native_order_flags_and_duplicate_epochs(tmp_path, monkeypatch):
    early = fixture(tmp_path / "early.fits", 1024, date="2024-01-01T00:00:00")
    late = fixture(tmp_path / "late.fits", 8192, date="2024-01-02T00:00:00")
    wide = fixture(tmp_path / "wide.fits", 22000, date="2024-01-01T00:00:00", shift=1)
    other = fixture(tmp_path / "other.fits", 2048, date="2024-01-01T00:00:00")
    (tmp_path / "flagged_obs.dat").write_text("early.fits\n")
    monkeypatch.chdir(tmp_path)
    d = SpectralDataset.from_fits([late, wide, early, other, early], max_workers=4)
    assert [r.identity.input_index for r in d] == [1, 2, 3, 4, 0]
    assert [r.channel_count for r in d] == [22000, 1024, 2048, 1024, 8192]
    assert d[1].axis is d[3].axis
    assert len({r.identity.observation_id for r in d}) == 5
    assert d.unique_axis_count == 4
    assert d[0].metadata.mjd == d[1].metadata.mjd
    with pytest.raises(SpectralGridError, match="channel counts"):
        d.to_fits_cube(writable=False).get_mean_spectrum()
    # RT4-113 forbids implicit unions. Supply the intended union explicitly.
    with pytest.raises(ValueError):
        SpectralDataset.from_fits([late, early, wide, early], flag_file=tmp_path / "flagged_obs.dat",
                                  flagged_names={"wide.fits"})
    filtered = SpectralDataset.from_fits([late, early, wide, early], flagged_names={"early.fits", "wide.fits"})
    assert [r.identity.filename for r in filtered] == ["late.fits"]
    assert [e.input_index for e in filtered.excluded] == [1, 2, 3]
    assert filtered.flagged_names == frozenset({"early.fits", "wide.fits"})
    assert SpectralDataset.from_fits([], max_workers=4).records == ()


def test_amplitude_metadata_informational_even_in_strict_mode(tmp_path):
    p = fixture(tmp_path / "mix.fits", unit="Jy", right="K")
    q = fixture(tmp_path / "missing.fits", unit="Jy")
    r = fixture(tmp_path / "malformed.fits", unit=123, right="K")
    d = SpectralDataset.from_fits([p, q, r])
    assert len(d) == 3
    assert d[0].metadata.lhc_unit.column_value == "Jy"
    assert d[0].metadata.rhc_unit.column_value == "K"
    assert d[2].metadata.lhc_unit.column_value == 123
    assert d[2].metadata.lhc_unit.malformed_cards == ("TUNIT1",)
    assert d.unit_diagnostics.conflicting
    assert d.unit_diagnostics.malformed_count == 1
    assert d.unit_diagnostics.undeclared_count >= 1
    assert d[0].metadata.header_value("TUNIT2") == "K"
    assert d[0].metadata.header_value("FRQ_RANG") == FitsSpectrum(str(p))._FitsSpectrum__freqRang
    assert d[0].metadata.unit_diagnostics.label == "mixed units"
    for rec in d:
        np.testing.assert_array_equal(rec.stokes_i, d[0].stokes_i)
        np.testing.assert_array_equal(rec.stokes_v, d[0].stokes_v)
    cube = d.to_fits_cube(strict=True, writable=False)
    for method in (cube.get_mean_spectrum, cube.get2_ddata_array, lambda: cube.get_light_curve(-3)):
        with pytest.warns(AmplitudeUnitWarning):
            method()
    assert cube.get_integrated_flux_density(100, 500).shape == (3, 5)
    assert cube.unit_diagnostics == d.unit_diagnostics
    back = cube.to_dataset()
    assert [s.identity for s in back] == [s.identity for s in d]
    assert back.unique_axis_count == 1


def test_explicit_stream_flags_serial_aliases_and_cleanup(tmp_path):
    stream = BytesIO(HISTORICAL.read_bytes())
    a = FileStorage(stream, filename="a.fits")
    b = FileStorage(stream, filename="b.fits")
    d = SpectralDataset.from_fits([a, b, a], flagged_names={"b.fits"}, max_workers=8)
    assert len(d) == 2
    assert d.loading_workers == 1
    assert d[0].identity.source_path is None
    assert d[0].identity.filename == "a.fits"
    assert not stream.closed and stream.tell() == len(stream.getvalue())
    assert [e.filename for e in d.excluded] == ["b.fits"]
    assert d[0].axis is d[1].axis
    assert d[0].stokes_i.tobytes() == d[1].stokes_i.tobytes()
    assert d.to_fits_cube().spectra[0].fits_input is None


def test_bounded_parallel_loader_and_serial_fallback(monkeypatch):
    original = FitsSpectrum._read_fits_file
    active = maximum = 0
    threads = set()
    lock = Lock()

    def observe(self, path):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            threads.add(get_ident())
        try:
            sleep(0.008)
            return original(self, path)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(FitsSpectrum, "_read_fits_file", observe)
    paths = [str(HISTORICAL)] * 12
    if parallel_fits_supported():
        p = SpectralDataset.from_fits(paths, max_workers=3)
        assert p.loading_workers == 3
        assert 1 < maximum <= 3
        assert len(threads) <= 3
        assert [r.identity.input_index for r in p] == list(range(12))
    else:
        p = SpectralDataset.from_fits(paths, max_workers=3)
        assert p.loading_workers == 1
    monkeypatch.setattr(fitsio, "cfitsio_is_reentrant", lambda: False, raising=False)
    maximum = 0
    threads.clear()
    s = SpectralDataset.from_fits(paths, max_workers=4)
    assert s.loading_workers == 1
    assert maximum == 1 and len(threads) == 1
    for a, b in zip(p, s, strict=True):
        for field in ROWS.values():
            assert getattr(a, field).tobytes() == getattr(b, field).tobytes()
    # Legacy opt-in loading uses the same safety guard and preserves order.
    c = FitsCube(fits_files=paths, max_workers=4)
    assert len(c.spectra) == 12
    assert maximum == 1


def test_parallel_failure_order_and_no_partial_publication(tmp_path, monkeypatch):
    first = tmp_path / "first_bad.fits"
    second = tmp_path / "second_bad.fits"
    first.touch()
    second.touch()
    existing = SpectralDataset.from_fits([HISTORICAL])
    entered = []
    lock = Lock()
    original = fitsio.FITS.__enter__
    def observe(handle):
        with lock:
            entered.append(handle)
        return original(handle)
    monkeypatch.setattr(fitsio.FITS, "__enter__", observe)
    with pytest.raises(FitsLoadError, match="first_bad.fits"):
        existing = SpectralDataset.from_fits([HISTORICAL, first, second, HISTORICAL], max_workers=3)
    assert len(existing) == 1
    assert all(h._FITS is None for h in entered)
    assert len(SpectralDataset.from_fits([HISTORICAL], max_workers=3)) == 1


def test_dataset_release_no_global_axis_or_record_cache():
    d = SpectralDataset.from_fits([HISTORICAL] * 3)
    dataset_ref = weakref.ref(d)
    refs = [weakref.ref(r) for r in d]
    borrowed = d[0].stokes_i
    expected = borrowed[100]
    del d
    gc.collect()
    assert dataset_ref() is None and all(r() is None for r in refs)
    # An outstanding NumPy view owns only its immutable bytes, not a record/dataset.
    assert borrowed[100] == expected
    assert not borrowed.flags.writeable


@pytest.mark.parametrize("workers", [0, -1, 1.5, True, 33])
def test_loader_worker_bounds(workers):
    with pytest.raises(ValueError, match="max_workers"):
        SpectralDataset.from_fits([], max_workers=workers)


def test_directory_discovery_and_independent_parallel_datasets(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    p = fixture(tmp_path / "b.FITS", date="2024-01-01T00:00:00")
    q = fixture(tmp_path / "a.fits", date="2024-01-01T00:00:00")
    (tmp_path / "not-a-fits.txt").write_text("ignored")
    d = SpectralDataset.from_directory(tmp_path, max_workers=2)
    assert [x.identity.filename for x in d] == [q.name, p.name]
    assert d.unique_axis_count == 1
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [f.result() for f in [pool.submit(SpectralDataset.from_fits, [p, q] * 4, max_workers=2)
                                     for _ in range(2)]]
    assert a[0].axis is not b[0].axis
    assert not np.shares_memory(a[0].velocity, b[0].velocity)
    assert a[0].identity.observation_id != b[0].identity.observation_id
    assert a[0].velocity.tobytes() == b[0].velocity.tobytes()


def test_empty_and_singleton_compatibility_slices():
    old = FitsSpectrum(str(HISTORICAL))
    for indices in (np.array([], dtype=int), np.array([100])):
        sliced = old.make_slice(indices)
        record = sliced.to_record()
        assert record.channel_count == len(indices)
        assert_legacy_rows(sliced, record)
        assert record.to_fits_spectrum().get_dataframe().shape == (len(indices), 5)


def test_original_unit_cards_follow_named_columns_with_explicit_fallback(tmp_path):
    x = np.ones(512, dtype=np.float32)
    p = make_fits(tmp_path / "columns.fits", columns=[
        fits.Column(name="extra", format="E", array=x, unit="unused"),
        fits.Column(name="Pol 2", format="E", array=x),
        fits.Column(name="Pol 1", format="E", array=2*x, unit="Jy"),
    ], edit=lambda h: h.__setitem__("BUNIT", "K"))
    record = NativeSpectrum.from_fits(p)
    lhc, rhc = record.metadata.lhc_unit, record.metadata.rhc_unit
    assert lhc.column_card == "TUNIT3" and lhc.column_value == "Jy"
    assert rhc.column_card == "TUNIT2" and not rhc.column_present
    assert rhc.source_card == "BUNIT" and rhc.effective == "K"
    assert lhc.conflicting_fallback
    assert record.unit_diagnostics.conflicting
    assert record.stokes_i[100] == 1.5 and record.stokes_v[100] == -0.5


def test_borrowed_snapshot_reuses_bytes_and_preserves_flag_provenance(tmp_path):
    excluded = tmp_path / "excluded.fits"
    original = SpectralDataset.from_fits([HISTORICAL, excluded, HISTORICAL],
                                        flagged_names={"excluded.fits"})
    borrowed = original.to_fits_cube(writable=False)
    snapshot = borrowed.to_dataset()
    assert snapshot.excluded == original.excluded
    assert snapshot.flagged_names == original.flagged_names
    assert snapshot.unique_axis_count == 1
    for a, b in zip(original, snapshot, strict=True):
        assert a.identity == b.identity
        for row in ROWS.values():
            assert np.shares_memory(getattr(a, row), getattr(b, row))
    # A sliced or edited borrowed row needs to be captured in its current form.
    borrowed.spectra[0].v_tab = np.ones(2048)
    edited = borrowed.to_dataset()
    assert not np.shares_memory(edited[0].stokes_v, original[0].stokes_v)
    assert edited[0].stokes_v[100] == 1
