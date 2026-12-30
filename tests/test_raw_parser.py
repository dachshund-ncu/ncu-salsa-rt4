"""Preserve Python float conversion and positional RAW validation."""

import numpy as np
import pytest

from ncu_salsa_rt4.scan import Scan, ScanLoadError

SAMPLES = 4097


@pytest.fixture
def scan():
    instance = Scan.__new__(Scan)
    instance.fname = "fixture.dat"
    return instance


def test_acf_conversion_preserves_float_bits_order_and_lists(scan):
    rows = [f"lag-{index}\t {index - 4000} extra text" for index in range(4 * SAMPLES)]
    values = ("-0", "3e-324", "-2e-324", "1.0000000000000001110223024625156540424",
              "1_000.0", "１２.５", "+2.2250738585072014E-308", "1.7976931348623157e308")
    for offset in range(0, 4 * SAMPLES, SAMPLES):
        for index, value in enumerate(values, start=offset):
            rows[index] = f"opaque-label\u2003{value}\t opaque additional fields"
    expected = np.asarray([float(row.split()[1]) for row in rows]).reshape(4, SAMPLES)
    expected[3, 1312:1315] = expected[3, 1311]
    scan.read_data([*rows, "", "opaque trailer", "123 456"])
    assert scan.auto.tobytes() == expected.tobytes()
    for block, reference in zip((scan.bbc1I, scan.bbc2I, scan.bbc3I, scan.bbc4I), expected, strict=True):
        assert isinstance(block, list) and all(type(value) is float for value in block)
        assert np.asarray(block).tobytes() == reference.tobytes()
    assert not np.shares_memory(scan.auto, expected)


def test_acf_conversion_accepts_byte_rows_for_direct_callers(scan):
    scan.read_data([b"label -0"] * (4 * SAMPLES))
    assert np.signbit(scan.auto).all()


@pytest.mark.parametrize(("earlier", "later", "slot", "sample", "reason"), [
    ("label nan", "label invalid", 1, 2, "sample must be finite"),
    ("label 1e309", "label", 1, 2, "sample must be finite"),
    ("label 1.2junk", "label inf", 1, 2, "expected a numeric sample in column 2"),
    ("label 1", "label 1\x00tail", 4, 4097, "expected a numeric sample in column 2"),
])
def test_acf_conversion_reports_first_invalid_sample(scan, earlier, later, slot, sample, reason):
    rows = ["label 0"] * (4 * SAMPLES)
    rows[1], rows[-1] = earlier, later
    with pytest.raises(ScanLoadError) as error:
        scan.read_data(rows)
    assert error.value.scan_name == "fixture.dat"
    assert error.value.field == f"ACF BBC slot {slot}, sample {sample}"
    assert error.value.reason == reason


@pytest.fixture
def recorder_rows():
    values = ("0.00000000e+08", "9.99999999e+09", "1.23456789e+08", "3.00000000e+09",
              *(f"1.23456789e+0{i}" for i in range(8)))
    return [f"{i} {values[i % 4]}\n" for i in range(4 * SAMPLES)]


def test_recorder_layout_exact_across_all_label_widths_and_bbc_boundaries(scan, recorder_rows):
    from ncu_salsa_rt4.scan import _fixed_acf

    expected = np.array([float(row.split()[1]) for row in recorder_rows]).reshape(4, SAMPLES)
    actual = _fixed_acf("".join(recorder_rows))
    assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
    scan._set_acf(actual)
    expected[3, 1312:1315] = expected[3, 1311]
    assert scan.auto.tobytes() == expected.tobytes()
    assert scan.bbc4I == expected[3].tolist()
    scan.bbc4I[0] = -1
    assert scan.auto[3, 0] == expected[3, 0]


@pytest.mark.parametrize("token", [
    "1.23456789e+10", "1.23456789e-07", "-0", "1_000", "１２.５", "3e-324",
    "1.23456789e+0x", "1.23456789e+8x", "1.2345a789e+08", "1.23456789e+0\x00",
    "NaN", "inf", "1e309", "1.2junk", "",
])
def test_recorder_fallback_keeps_float_grammar_and_first_error(
    scan, recorder_rows, token, tmp_path, monkeypatch
):
    from ncu_salsa_rt4.scan import _fixed_acf

    index = 3 * SAMPLES + 1313  # Even a sample overwritten by the BBC4 repair must be valid.
    recorder_rows[index] = f"{index} {token}\n"
    body = "".join(recorder_rows)
    assert _fixed_acf(body) is None
    scan.fname = tmp_path / "scan"
    scan.fname.write_text("\n" * 19 + body)
    monkeypatch.setattr(scan, "read_file_metadata", lambda header: None)
    reference = Scan.__new__(Scan)
    try:
        reference.read_data(recorder_rows)
    except ScanLoadError as exc:
        with pytest.raises(ScanLoadError) as error:
            scan.read_header_and_data()
        assert (error.value.field, error.value.reason) == (exc.field, exc.reason)
    else:
        scan.read_header_and_data()
        assert scan.auto.tobytes() == reference.auto.tobytes()


def test_fixed_decimal_rounding_and_row_boundaries():
    from ncu_salsa_rt4.scan import _fixed_acf

    rng = np.random.default_rng(88)
    mantissas = rng.integers(0, 10**9, 4 * SAMPLES)
    tokens = [f"{m // 10**8}.{m % 10**8:08d}e+0{i % 10}" for i, m in enumerate(mantissas)]
    text = "".join(f"{i} {token}\n" for i, token in enumerate(tokens))
    assert _fixed_acf(text).tobytes() == np.array(list(map(float, tokens))).tobytes()
    for changed in (text[:-1], text + "\n", text.replace("\n", " ", 1),
                    text.replace(" ", "\n", 1), text.replace(".", "0", 1)):
        assert _fixed_acf(changed) is None


def load_record(tmp_path, monkeypatch, rows):
    path = tmp_path / "scan.dat"
    path.write_text("\n" * 19 + "".join(rows))
    monkeypatch.setattr(Scan, "read_file_metadata", lambda self, header: None)
    return path


@pytest.mark.parametrize("unusual", [False, True])
def test_compact_acf_has_only_owned_samples(tmp_path, recorder_rows, monkeypatch, unusual):
    import weakref

    if unusual:
        recorder_rows[0] = "lag -0\n"
        recorder_rows[2] = "lag １２.５ extra\n"
    path = load_record(tmp_path, monkeypatch, recorder_rows)
    full, compact = Scan(path), Scan._load_compact(path)
    assert type(compact) is Scan and compact.auto.flags.owndata
    assert compact.auto.tobytes() == full.auto.tobytes()
    np.testing.assert_array_equal(compact.auto[3, 1312:1315], compact.auto[3, 1311])
    for bbc in range(4):
        name = f"bbc{bbc + 1}I"
        assert not hasattr(compact, name)
        diagnostic = getattr(full, name)
        assert isinstance(diagnostic, list)
        assert np.asarray(diagnostic).tobytes() == compact.auto[bbc].tobytes()
        diagnostic[1] = -1
        full.auto[bbc, 2] = -2
        assert full.auto[bbc, 1] == compact.auto[bbc, 1]
        assert diagnostic[2] == compact.auto[bbc, 2]
    ref = weakref.ref(compact.auto)
    del compact
    assert ref() is None


@pytest.mark.parametrize("bbc", range(4))
@pytest.mark.parametrize("token", ["nan", "bad", ""])
def test_compact_rejects_same_first_error(tmp_path, recorder_rows, monkeypatch, bbc, token):
    i = bbc * SAMPLES + 1313
    recorder_rows[i] = f"{i} {token}\n"
    recorder_rows[-1] = "broken\n"
    path = load_record(tmp_path, monkeypatch, recorder_rows)
    with pytest.raises(ScanLoadError) as full:
        Scan(path)
    with pytest.raises(ScanLoadError) as compact:
        Scan._load_compact(path)
    assert str(full.value) == str(compact.value)
    assert compact.value.field == f"ACF BBC slot {bbc+1}, sample 1314"


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("bbc", range(4))
def test_compact_zero_bbc(tmp_path, recorder_rows, monkeypatch, bbc):
    for i in range(bbc * SAMPLES, (bbc + 1) * SAMPLES):
        recorder_rows[i] = f"{i} 0.00000000e+00\n"
    path = load_record(tmp_path, monkeypatch, recorder_rows)
    full, compact = Scan(path), Scan._load_compact(path)
    for scan in (full, compact):
        scan.correct_auto_optimized()
        assert not scan.auto[bbc].any()
    assert full.auto.tobytes() == compact.auto.tobytes()
