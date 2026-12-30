"""Exact S.5D sharing and decode-transaction ownership."""
from io import BytesIO
import struct
import warnings
import weakref

import numpy as np
import pytest
from astropy.time import Time
from werkzeug.datastructures import FileStorage

from ncu_salsa_rt4.noise import LEGACY_SALSA_FITS_RMS
from ncu_salsa_rt4 import FitsSpectrum, SpectralDataset, FitsLoadError
from ncu_salsa_rt4._fits_metadata import _MetadataPool, _TimestampCache, _NativeDecode, _exact_key
from .test_native_dataset import fixture, assert_legacy_rows
from .test_input_validation import HISTORICAL, make_fits


def test_card_exact_keys_and_duplicate_order():
    nan_a = struct.unpack("=d", struct.pack("=Q", 0x7ff8000000000001))[0]
    nan_b = struct.unpack("=d", struct.pack("=Q", 0x7ff8000000000002))[0]
    # Use different types and bit patterns that Python equality can merge.
    values = [1, 1., True, 0., -0., nan_a, nan_b, "", None, " ", complex(0., -0.)]
    records = [{"name": "HISTORY", "value": value, "comment": "unchanged"} for value in values]
    pool = _MetadataPool()
    a = pool.cards(records + records[:1])
    b = pool.cards(records + records[:1])
    assert a is b and a[0] is a[-1]
    assert len({id(card) for card in a[:-1]}) == len(values)
    for card, expected in zip(a, values, strict=False):
        assert _exact_key(card.value) == _exact_key(expected)
        assert card.keyword == "HISTORY" and card.comment == "unchanged"
    assert a[0].keyword is a[1].keyword
    assert a[0].comment is a[1].comment
    # Separate transaction owns its own cards.
    c = _MetadataPool().cards(records)
    assert c[0] is not a[0]


def test_bounded_pool_does_not_discard_cards():
    records = [{"name": "X", "value": i, "comment": str(i)} for i in range(500)]
    pool = _MetadataPool(byte_budget=2048, entry_limit=9)
    cards = pool.cards(records)
    assert pool._entries <= 9 and pool._remaining >= 0
    assert len(cards) == len(records)
    assert [c.value for c in cards] == list(range(500))
    pool.clear()
    assert pool._entries == 0
    assert cards[-1].value == 499


def test_actual_header_duplicate_cards_units_and_independent_occurrences(tmp_path):
    def edit(header):
        header.append(("HISTORY", "same"))
        header.append(("HISTORY", "same"))
        header.append(("COMMENT", "ordered first"))
        header.append(("COMMENT", "ordered second"))
        # FITSHDR's historical normal-key replacement semantics, not a new
        # raw-card parser, remain authoritative.
        header.append(("DUPKEY", 1, "first"))
        header.append(("DUPKEY", 2., "last"))
        header["TUNIT1"] = ""
        header["BUNIT"] = "K"

    path = make_fits(tmp_path / "duplicate.fits", edit=edit)
    legacy = FitsSpectrum(str(path), noise_estimator=LEGACY_SALSA_FITS_RMS)
    ds = SpectralDataset.from_fits([path, path, path], noise_estimator=LEGACY_SALSA_FITS_RMS)
    for record in ds:
        assert_legacy_rows(legacy, record)
        assert len(record.metadata.header_cards) == len(legacy._header_cards)
        for old, new in zip(legacy._header_cards, record.metadata.header_cards, strict=True):
            assert (old.keyword, _exact_key(old.value), old.comment) == (
                new.keyword, _exact_key(new.value), new.comment)
        assert record.metadata.lhc_unit.column_present
        assert record.metadata.lhc_unit.column_value == legacy._unit_declarations[0].column_value
    assert ds[0].metadata is ds[1].metadata is ds[2].metadata
    assert len({r.identity.observation_id for r in ds}) == 3
    histories = [c for c in ds[0].metadata.header_cards if c.keyword == "HISTORY" and c.value == "same"]
    assert len(histories) == 2 and histories[0] is histories[1]
    another = SpectralDataset.from_fits([path])
    assert another[0].metadata is not ds[0].metadata
    assert ds[1:][0] is ds[1]


def test_distinct_header_sequences_share_cards_and_units(tmp_path):
    a = fixture(tmp_path / "first.fits", date="2024-01-01T00:00:00")
    b = fixture(tmp_path / "second.fits", date="2024-01-02T00:00:00")
    ds = SpectralDataset.from_fits([a, b, a])
    x, duplicate, y = ds
    assert x.metadata is duplicate.metadata
    assert x.metadata is not y.metadata
    assert x.metadata.header_cards is not y.metadata.header_cards
    assert x.metadata.lhc_unit is y.metadata.lhc_unit
    assert x.metadata.source_name is y.metadata.source_name
    for p in ("OBJECT", "FREQ", "FRQ_RANG"):
        assert next(c for c in x.metadata.header_cards if c.keyword == p) is next(
            c for c in y.metadata.header_cards if c.keyword == p)
    assert ds.unique_axis_count == 1


def test_time_cache_preserves_values_warnings_and_failure_order():
    cache = _TimestampCache(limit=4)
    dates = ["1972-06-30T23:59:59.999999", "1972-06-30T23:59:60",
             "2016-12-31T23:59:60.123456", "2017-01-01T00:00:00",
             "2024-01-01T12:34:56.123456", "2100-01-01T00:00:00",
             "2000-01-01"] * 3
    def parse(t):
        return Time(t, format="isot", scale="utc").mjd
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        expected = np.array([parse(t) for t in dates])
    with warnings.catch_warnings(record=True) as a:
        warnings.simplefilter("always")
        actual = np.array([cache.mjd(t, lambda t=t: parse(t)) for t in dates])
    assert actual.tobytes() == expected.tobytes()
    assert [(type(x.message), str(x.message)) for x in w] == [(type(x.message), str(x.message)) for x in a]
    assert len(cache._values) <= 4
    assert "2100-01-01T00:00:00" not in cache._values
    count = []
    t = "2024-02-01T00:00:00"
    c = _TimestampCache()
    def observed():
        count.append(1)
        return parse(t)
    assert c.mjd(t, observed) == c.mjd(t, observed)
    assert len(count) == 1
    with pytest.raises(ValueError):
        c.mjd("2024-02-31T00:00:00", lambda: parse("2024-02-31T00:00:00"))
    assert "2024-02-31T00:00:00" not in c._values


def test_time_cache_leap_table_change_in_fresh_process():
    from .test_import_isolation import run_python
    run_python("""
import erfa
import numpy as np
from astropy.time import Time
from ncu_salsa_rt4._fits_metadata import _TimestampCache
t = "2020-06-30T12:00:00"
cache = _TimestampCache()
calls = []
def scalar():
    calls.append(1)
    return Time(t, format="isot", scale="utc").mjd
first = cache.mjd(t, scalar)
assert cache.mjd(t, scalar) == first and len(calls) == 1
table = erfa.leap_seconds.get()
new = np.concatenate((table, np.array([(2020, 7, 38.)], dtype=table.dtype)))
erfa.leap_seconds.set(new)
second = cache.mjd(t, scalar)
assert len(calls) == 2 and second != first
assert second == Time(t, format="isot", scale="utc").mjd
assert cache.mjd(t, scalar) == second and len(calls) == 2
""")


def test_transaction_tables_released_even_with_held_failure(monkeypatch, tmp_path):
    contexts = []
    original = _NativeDecode.__init__
    def observe(self):
        original(self)
        contexts.append(self)
    monkeypatch.setattr(_NativeDecode, "__init__", observe)
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"not a FITS file")
    with pytest.raises(FitsLoadError) as held:
        SpectralDataset.from_fits([HISTORICAL, HISTORICAL, bad, HISTORICAL], max_workers=2)
    assert held.value.__traceback__ is not None
    ctx = contexts[-1]
    assert ctx.metadata._entries == 0 and not ctx.timestamps._values
    ds = SpectralDataset.from_fits([HISTORICAL, HISTORICAL])
    assert contexts[-1].metadata._entries == 0
    assert ds[0].metadata is ds[1].metadata
    assert ds[0].stokes_i.tobytes() == FitsSpectrum(str(HISTORICAL)).i_tab.tobytes()


def test_stream_failure_order_and_immutable_view_lifetime(tmp_path):
    first = BytesIO(HISTORICAL.read_bytes())
    bad = BytesIO(b"bad")
    last = BytesIO(HISTORICAL.read_bytes())
    last.seek(11)
    with pytest.raises(FitsLoadError):
        SpectralDataset.from_fits([FileStorage(first, filename="first.fits"), bad, last], max_workers=8)
    assert not first.closed and first.tell() == len(first.getvalue())
    assert not bad.closed and bad.tell() == len(bad.getvalue())
    assert not last.closed and last.tell() == 11
    ds = SpectralDataset.from_fits([HISTORICAL, HISTORICAL])
    borrowed = ds[0].stokes_i
    metadata = ds[0].metadata
    refs = [weakref.ref(ds), *(weakref.ref(r) for r in ds)]
    del ds
    assert all(r() is None for r in refs)
    assert metadata.header_cards and not borrowed.flags.writeable
    with pytest.raises(ValueError):
        borrowed.setflags(write=True)


def test_fresh_axis_capture_does_not_bypass_legacy_edit_validation(monkeypatch):
    from ncu_salsa_rt4 import NativeVelocityAxis
    original = NativeVelocityAxis.from_values
    calls = []

    def observe(values):
        calls.append(values.shape)
        return original(values)

    monkeypatch.setattr(NativeVelocityAxis, "from_values", staticmethod(observe))
    ds = SpectralDataset.from_fits([HISTORICAL] * 3)
    assert calls == [] and ds.unique_axis_count == 1
    legacy = ds[0].to_fits_spectrum()
    legacy.velocity_table[100] = legacy.velocity_table[99]
    with pytest.raises(ValueError, match="strictly monotone"):
        legacy.to_record()
    assert calls == [(2048,)]


def test_independent_concurrent_metadata_pools():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(lambda _: SpectralDataset.from_fits([HISTORICAL] * 4, max_workers=2), range(2)))
    assert all(r.metadata is a[0].metadata for r in a)
    assert all(r.metadata is b[0].metadata for r in b)
    assert a[0].metadata is not b[0].metadata
    assert a[0].metadata.header_cards[0] is not b[0].metadata.header_cards[0]
    assert len({r.identity.observation_id for ds in (a, b) for r in ds}) == 8
    assert a[0].stokes_i.tobytes() == b[0].stokes_i.tobytes()


def test_held_failure_does_not_retain_partial_record_graph(monkeypatch, tmp_path):
    original = FitsSpectrum._to_record
    refs = []
    def observe(self, **kwargs):
        record = original(self, **kwargs)
        refs.append(weakref.ref(record))
        return record
    monkeypatch.setattr(FitsSpectrum, "_to_record", observe)
    bad = tmp_path / "invalid.fits"
    bad.touch()
    with pytest.raises(FitsLoadError) as held:
        SpectralDataset.from_fits([HISTORICAL, HISTORICAL, bad])
    assert held.value.__traceback__ is not None
    assert len(refs) == 2 and all(r() is None for r in refs)


def test_full_header_callback_and_private_snapshot(tmp_path):
    import fitsio
    from astropy.io import fits
    from ncu_salsa_rt4 import FitsSpectrumBatch

    path = tmp_path / "captured.fits"
    with fits.open(HISTORICAL) as hdus:
        hdus[0].header.append(("HISTORY", "primary history"))
        hdus[0].header.append(("COMMENT", "first"))
        hdus[0].header.append(("COMMENT", "second"))
        hdus[0].header["RT4SMTH"] = "HANN1FULL"
        hdus[1].header["RT4SMTH"] = "HANN1FULL"
        hdus[1].header["HIERARCH Instrument.Serial"] = ("001", "preserve leading zeroes")
        hdus[1].header["LONGSTR"] = "abcdefghij" * 17
        hdus.writeto(path)
    with fitsio.FITS(path) as handle:
        expected = [handle[i].read_header().records() for i in (0, 1)]
    observed = []

    def headers(primary, extension):
        assert isinstance(primary, fitsio.FITSHDR) and isinstance(extension, fitsio.FITSHDR)
        observed.append([primary.records(), extension.records()])

    batch = FitsSpectrumBatch()
    batch.add(path, headers=headers)
    staged, = batch.finish()
    ds = SpectralDataset.from_fits([path, path])
    path.unlink()
    assert observed == [expected]
    assert staged.taper_provenance == ds[0].metadata.taper_provenance
    assert staged._header_cards == ds[0].metadata.header_cards == _MetadataPool().cards(expected[1])
    editable = ds[0].to_fits_spectrum()
    editable.i_tab[100] = 12345
    editable.sourcename = "changed"
    assert ds[1].metadata.source_name == staged.sourcename
    assert_legacy_rows(staged, ds[1])


@pytest.mark.parametrize("names", [
    ["FREQ", "SOME.KEY", "other"],
    ["FREQ", "HISTORY", "freq", "HISTORY", "COMMENT", "COMMENT"],
    [None, "FREQ", None, "CONTINUE", "CONTINUE"],
])
def test_header_lookup_matches_fitsio_and_preserves_record_order(names):
    import fitsio
    from ncu_salsa_rt4.fits_spectrum import _table_header

    cards = [dict(name=name, value=i, comment=str(i)) for i, name in enumerate(names)]
    expected = fitsio.FITSHDR(cards)
    lookup, records = _table_header(cards, callback=False)
    assert records == expected.records()
    for key in ["FREQ", "SOME.KEY", "OTHER", "HISTORY", "MISSING"]:
        assert (key in lookup) == (key in expected)
        assert lookup.get(key, -1) == expected.get(key, -1)


def test_pool_rejects_oversize_keys_without_walking_them(monkeypatch):
    from ncu_salsa_rt4 import _fits_metadata

    pool = _MetadataPool()
    shared = pool.cards([dict(name="A", value="retained")])
    pool._remaining = 100
    monkeypatch.setattr(_fits_metadata, "_key_bytes", lambda key: pytest.fail("walked oversized key"))
    assert pool.cards([dict(name="A", value="retained")]) is shared
    records = [dict(name="B", value=i) for i in range(500)]
    assert [card.value for card in pool.cards(records)] == list(range(500))
    assert pool._remaining == 100
