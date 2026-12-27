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
