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
