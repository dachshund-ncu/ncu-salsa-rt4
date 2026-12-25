"""Integrity and current FITS-reader admission for the independent SSDDR products."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import NativeSpectrum


REFERENCE = Path(__file__).parent
MANIFEST = json.loads((REFERENCE / "manifest.json").read_text())
CASES = json.loads((REFERENCE / "cases.json").read_text())


def test_independent_ssddr_fixture_integrity():
    for path, meta in MANIFEST["artifacts"].items():
        value = (REFERENCE / path).read_bytes()
        assert len(value) == meta["bytes"], path
        assert sha256(value).hexdigest() == meta["sha256"], path
    for case, arrays in MANIFEST["case_arrays"].items():
        with np.load(REFERENCE / "products" / f"{case}.npz", allow_pickle=False) as archive:
            for key, meta in arrays.items():
                assert (key in archive.files) is meta["stored"], (case, key)
                if meta["stored"]:
                    array = archive[key]
                    assert list(array.shape) == meta["shape"], (case, key)
                    assert array.dtype.str == meta["dtype"], (case, key)
                    assert sha256(array.tobytes()).hexdigest() == meta["sha256"], (case, key)
    calibration = REFERENCE / "calibration"
    for band in json.loads((calibration / "manifest.json").read_text())["bands"]:
        for table in band["tables"]:
            raw = gzip.decompress((calibration / table["snapshot"]).read_bytes())
            assert sha256(raw).hexdigest() == table["sha256"]


@pytest.mark.parametrize("case", CASES)
def test_current_salsa_reads_ssddr_reference_product(case):
    path = REFERENCE / "products" / f"{case}.fits"
    meta = json.loads((REFERENCE / "decisions" / f"{case}.json").read_text())
    record = NativeSpectrum.from_fits(path)
    samples = []
    with (fits.open(path, memmap=False) as hdus,
          np.load(REFERENCE / "products" / f"{case}.npz", allow_pickle=False) as arrays):
        hdus.verify("exception")
        assert len(hdus) == 2
        table = hdus[1]
        assert table.columns.names == ["Pol 1", "Pol 2"]
        assert table.data.dtype.descr == [("Pol 1", ">f4"), ("Pol 2", ">f4")]
        assert len(table.data) == meta["channel_count"] == record.channel_count
        bbc = CASES[case]["bbcs"][0]
        old = arrays["observation.velTab"][bbc-1]
        # Historical full-band files sampled both edges. Keep that evidence,
        # project its span to N steps and use the PI tuning index.
        n = len(old)
        expected = (old[0] + old[-1]) / 2 + (np.arange(n) - n // 2) * (old[-1] - old[0]) / n
        np.testing.assert_allclose(record.velocity, expected, atol=2e-10, rtol=0)
        for column, pol in enumerate(("LHC", "RHC"), start=1):
            values = arrays[f"{pol}.final.calibrated_or_original"]
            fit_column = table.data[f"Pol {column}"]
            np.testing.assert_array_equal(fit_column.view(">u4"), values[::-1].astype(">f4").view(">u4"))
            expected = fit_column[::-1].copy()
            expected[:25] = expected[-25:] = 0
            actual = record.samples(pol)
            assert not actual.flags.writeable
            np.testing.assert_array_equal(actual.view(">u4"), expected.view(">u4"))
            samples.append(expected)
        left, right = samples
        np.testing.assert_array_equal(record.stokes_i, (left + right) / 2)
        np.testing.assert_array_equal(record.stokes_v, (right - left) / 2)
        assert record.metadata.source_name == table.header["OBJECT"]
        assert record.metadata.iso_time == table.header["DATE-OBS"]
        assert record.metadata.lhc_unit.effective == table.header["TUNIT1"]
        assert record.metadata.rhc_unit.effective == table.header["TUNIT2"]
        assert table.header["GRIDMATCH"] is (meta["grid_differences"] is None)
        assert bool(record.metadata.polarization_grid_mismatches) is (not table.header["GRIDMATCH"])
        if case == "synthetic-short":
            assert "TSYS2" not in table.header and np.isnan(record.metadata.system_temperature_k)
            assert table.header["DOPP_VSU"] is None and table.header["DOPP_VOB"] is None
