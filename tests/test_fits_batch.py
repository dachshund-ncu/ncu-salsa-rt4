"""One handle per input, ordered validation and exact UTC conversion."""
from pathlib import Path
import warnings

import fitsio
import numpy as np
import pytest
from astropy.time import conf

from ncu_salsa_rt4 import FitsLoadError, FitsSpectrum, FitsSpectrumBatch, SpectralDataset
from ncu_salsa_rt4.noise import CLIPPED_NOISE, LEGACY_SALSA_FITS_RMS, POOLED_NOISE
from .test_native_dataset import assert_legacy_rows, fixture


@pytest.mark.parametrize("parser", ["True", "False"])
@pytest.mark.parametrize("estimator", [CLIPPED_NOISE, LEGACY_SALSA_FITS_RMS, POOLED_NOISE])
def test_native_and_staged_batch_exact(tmp_path, parser, estimator):
    dates = ["2016-12-31T23:59:60.5", "2016-12-31T23:59:59.999999", "2017-01-01T00:00:00",
             "2024-02-29T11:23:45.1", "2024-02-29T11:23:45.100000", "2024-02-29T11:23:45.123456789"]
    dates += [f"2025-01-15T13:{i:02}:01.{i:06}" for i in range(60)]
    files = [fixture(tmp_path / f"{i}.fits", n=1024 + i, shift=i / 100, date=t) for i, t in enumerate(dates)]
    files += files[:3]
    with conf.set_temp("use_fast_parser", parser):
        expected = [FitsSpectrum(str(p), noise_estimator=estimator) for p in files]
        batch = FitsSpectrumBatch(noise_estimator=estimator)
        for path in files:
            batch.add(path)
        staged = batch.finish()
        native = SpectralDataset.from_fits(files, noise_estimator=estimator)
    for old, new in zip(expected, staged, strict=True):
        assert old.fits_original_fname == new.fits_original_fname
        assert np.float64(old.mjd).tobytes() == np.float64(new.mjd).tobytes()
        assert_legacy_rows(old, new.to_record())
    assert [r.identity.input_index for r in native] == sorted(range(len(files)), key=lambda i: expected[i].mjd)
    for record in native:
        assert_legacy_rows(expected[record.identity.input_index], record)


def test_one_open_and_preflight_before_read(tmp_path, monkeypatch):
    path = fixture(tmp_path / "input.fits")
    events = []
    original = fitsio.FITS.__init__
    read = fitsio.hdu.TableHDU.read

    def trace_open(*args, **kwargs):
        events.append("open")
        return original(*args, **kwargs)

    def trace_read(*args, **kwargs):
        events.append("table")
        return read(*args, **kwargs)

    monkeypatch.setattr(fitsio.FITS, "__init__", trace_open)
    monkeypatch.setattr(fitsio.hdu.TableHDU, "read", trace_read)
    batch = FitsSpectrumBatch()
    assert batch.add(path, admit=lambda n, width: events.append((n, width)),
                     headers=lambda a, b: events.append((a["SIMPLE"], b["NAXIS2"]))) == 2048
    assert events == ["open", (2048, 8), "table", (True, 2048)]
    assert len(batch.finish()) == 1
    with pytest.raises(RuntimeError):
        batch.finish()

    def reject(*_):
        raise ValueError("limit")

    refused = FitsSpectrumBatch()
    with pytest.raises(ValueError, match="limit"):
        refused.add(path, admit=reject)
    assert events[-1] == "open"
    with pytest.raises(RuntimeError):
        refused.finish()


def test_first_invalid_date_and_warning_order(tmp_path):
    ok = fixture(tmp_path / "ok.fits")
    dubious = fixture(tmp_path / "dubious.fits", date="1800-03-01T00:00:00")
    bad = fixture(tmp_path / "staged.fits", date="2024-02-31T00:00:00")
    batch = FitsSpectrumBatch()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for path in (ok, dubious, dubious):
            batch.add(path)
    assert sum("dubious year" in str(w.message) for w in caught) == 2
    with pytest.raises(FitsLoadError, match="original.fits.*DATE-OBS"):
        batch.add(bad, filename="original.fits")
    with pytest.raises(RuntimeError):
        batch.finish()
    with pytest.raises(FitsLoadError, match="staged.fits.*DATE-OBS"):
        SpectralDataset.from_fits([ok, fixture(tmp_path / "next.fits", date="2021-11-11T00:00:00")]
                                  + [ok] * 61 + [bad, tmp_path / "missing.fits"])


def test_ssddr_products_and_partial_block():
    products = Path(__file__).parent / "reference" / "ssddr" / "products"
    paths = sorted(products.glob("*.fits"))
    assert paths
    batch = FitsSpectrumBatch()
    for path in paths:
        batch.add(path)
    for path, staged in zip(paths, batch.finish(), strict=True):
        direct = FitsSpectrum(str(path))
        assert staged._header_cards == direct._header_cards
        assert_legacy_rows(direct, staged.to_record())


def test_vector_parser_failure_replays_scalar_in_input_order(tmp_path, monkeypatch):
    from ncu_salsa_rt4 import fits_spectrum

    path = fixture(tmp_path / "input.fits", date="2024-01-03T00:00:00")
    original = fits_spectrum.Time
    calls = []

    def reject_array(values, **kwargs):
        calls.append(values)
        if isinstance(values, list):
            raise ValueError("array parser failure")
        return original(values, **kwargs)

    monkeypatch.setattr(fits_spectrum, "Time", reject_array)
    batch = FitsSpectrumBatch()
    for _ in range(2):
        batch.add(path)
    a, b = batch.finish()
    assert a.mjd == b.mjd
    assert calls == [[a.isotime], a.isotime, b.isotime]


def test_repeated_native_utc_keeps_scalar_cache(tmp_path, monkeypatch):
    path = fixture(tmp_path / "same.fits", date="2024-01-03T00:00:00")
    original = FitsSpectrum._read_mjd
    calls = []

    def observe(spectrum):
        calls.append(spectrum.isotime)
        return original(spectrum)

    monkeypatch.setattr(FitsSpectrum, "_read_mjd", observe)
    assert len(SpectralDataset.from_fits([path] * 128)) == 128
    assert calls == ["2024-01-03T00:00:00"]


def test_clipped_block_tail_and_heterogeneous_widths(tmp_path):
    files = [fixture(tmp_path / f"w{n}.fits", n=n) for n in (1024, 600, 2048)]
    batch = FitsSpectrumBatch()
    assert 0 < batch.noise_workspace_bytes(2) < batch.noise_workspace_bytes(64)
    assert batch.noise_workspace_bytes(64) == batch.noise_workspace_bytes(1024)
    assert not FitsSpectrumBatch(batch_utc=False).noise_workspace_bytes(2)
    assert not FitsSpectrumBatch(noise_estimator=POOLED_NOISE).noise_workspace_bytes(2)
    for path in files*23:
        batch.add(path)
    expected = [FitsSpectrum(str(p)).noise_diagnostics for p in files]
    assert [s.noise_diagnostics for s in batch.finish()] == expected*23


def test_native_short_admission_and_working_blocks(tmp_path, monkeypatch):
    from ncu_salsa_rt4 import fits_spectrum

    first = fixture(tmp_path / "first.fits", date="2020-01-01T00:00:00")
    second = fixture(tmp_path / "second.fits", date="2021-01-01T00:00:00")
    blocks = []
    complete = fits_spectrum._complete_noise

    def observe(pending):
        blocks.append(len(pending))
        complete(pending)

    monkeypatch.setattr(fits_spectrum, "_complete_noise", observe)
    for count, expected in [(3, []), (4, [2]), (32, [16, 14]), (63, [16, 16, 16, 13]),
                            (64, [62]), (65, [63]), (67, [64, 1])]:
        blocks.clear()
        ds = SpectralDataset.from_fits([first, second] + [first] * (count - 2))
        assert blocks == expected
        assert [r.identity.input_index for r in ds] == [0, *range(2, count), 1]
    blocks.clear()
    SpectralDataset.from_fits([first] * 30 + [second, first])
    SpectralDataset.from_fits([first, second, first, tmp_path / "skip"], flagged_names=["skip"])
    assert not blocks
    batch = FitsSpectrumBatch()
    for path in [first, second] * 16:
        batch.add(path)
    assert len(batch.finish()) == 32
    assert blocks == [32]
    assert batch.noise_workspace_bytes(32) == 32 * 160 * 1024


def test_concurrent_short_transactions_and_scalar_stream(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from werkzeug.datastructures import FileStorage
    from ncu_salsa_rt4._fits_loading import parallel_fits_supported

    dates = ["2016-12-31T23:59:58", "2016-12-31T23:59:59", "2016-12-31T23:59:60",
             "2017-01-01T00:00:00", "2017-01-01T00:00:00.000001"]
    paths = [fixture(tmp_path / f"{i}.fits", n=1024 if i != 3 else 600, shift=i, date=t)
             for i, t in enumerate(dates)]
    sources = paths * 3
    expected = [FitsSpectrum(str(p)) for p in paths]
    with ThreadPoolExecutor(max_workers=2 if parallel_fits_supported() else 1) as pool:
        a, b = pool.map(SpectralDataset.from_fits, [sources, sources])
    upload = FileStorage(stream=BytesIO(paths[-1].read_bytes()), filename=paths[-1].name)
    mixed = SpectralDataset.from_fits([*sources[:-1], upload], max_workers=3)
    assert mixed.loading_workers == 1
    assert a[0].metadata is not b[0].metadata
    for ds in (a, b, mixed):
        for record in ds:
            scalar = expected[record.identity.input_index % len(paths)]
            assert_legacy_rows(scalar, record)
            assert record.metadata.header_cards == scalar._header_cards
            assert np.float64(record.metadata.mjd).tobytes() == np.float64(scalar.mjd).tobytes()
            assert record.rms == scalar.to_record().rms


def test_short_pending_failure_releases_transaction(tmp_path, monkeypatch):
    from ncu_salsa_rt4._fits_metadata import _NativeDecode

    a = fixture(tmp_path / "a.fits", date="2020-01-01T00:00:00")
    b = fixture(tmp_path / "b.fits", date="2021-01-01T00:00:00")
    bad = fixture(tmp_path / "bad.fits", date="2021-02-31T00:00:00")
    closed = []
    original = _NativeDecode.close

    def close(context):
        original(context)
        closed.append(context)

    monkeypatch.setattr(_NativeDecode, "close", close)
    with pytest.raises(FitsLoadError, match="bad.fits.*DATE-OBS") as failure:
        SpectralDataset.from_fits([a, b, b, bad, tmp_path / "missing.fits"])
    assert failure.value and len(closed) == 1 and closed[0].batch_utc
    assert not closed[0].metadata._cards and not closed[0].timestamps._values
    assert len(SpectralDataset.from_fits([a, b, b, a])) == 4
