"""Synthetic final_write records. No telescope data."""

from io import BytesIO
import os
import subprocess

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import avr
from ncu_salsa_rt4.fits_spectrum import FitsSpectrum


def hands():
    left = np.arange(2048, dtype=float) - 1000
    right = -2 * left + 0.1
    left[[24, 1024, 2023]] = [-1234, 4321, 5678]
    right[[25, 1023, 2022]] = [987, -8765, 6543]
    return left, right


def fixture(rest="6668.51807", bw=2, vc=-3, count=2048, date="290224", ignored="      10.1", width=11):
    header = ["???", " 12 0 1 -0 30 12", "0 0 0 0", "-125 30 45 15", "    " + date,
              "0 0 1", "99.5", "0", "0", "$$$",
              f"     {count:4}         {bw:6.3f}         0.5000000    {vc:9.4f}      {rest:>{width}}",
              "Test star", "***", "23 59 59 31"]
    rows = (header + [" " + ignored * 8] * 256) * 2
    for hand in hands():
        rows.extend(header)
        rows.extend(" " + "".join(f"{v:10.1f}" for v in group) for group in hand.reshape(-1, 8))
    return rows


def encode(rows):
    return ("\n".join(rows) + "\n").encode()


@pytest.mark.parametrize("rest,bw,vc,count,date,width", [
    ("6668.51807", 2, -3, 2048, "290224", 10),
    ("6668.51800", 4, 10.25, 2000, "311224", 11),
    ("12178.59473", 1, -60.1234, 2048, "010100", 11),
    ("12178.59500", 2, 0, 2048, "311223", 11),
])
def test_native(tmp_path, rest, bw, vc, count, date, width):
    path = tmp_path / "extensionless"
    path.write_bytes(encode(fixture(rest, bw, vc, count, date, width=width)))
    out = tmp_path / "new.fits"
    obs = avr.convert_avr_to_fits(path, out)
    assert obs.metadata.utc == f"20{date[4:]}-{date[2:4]}-{date[:2]}T23:59:59"
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        avr.convert_avr_to_fits(path, out)
    assert out.read_bytes() == original
    spec = FitsSpectrum(str(out))
    assert spec.taper_provenance == "rt4_native_pi_hanning_v1"
    left, right = hands()
    for hand in (left, right):
        hand[:24] = hand[-24:] = 0
        hand /= 1000
    np.testing.assert_array_equal(spec.lhc_tab, left)
    np.testing.assert_array_equal(spec.rhc_tab, right)
    np.testing.assert_array_equal(spec.i_tab, (left + right) / 2)
    np.testing.assert_array_equal(spec.v_tab, (right - left) / 2)
    c = 299792.458
    ref = c * (1 - np.sqrt((c - vc) / (c + vc)))
    expected = ref + (np.arange(2048) - 1024) * c * bw / 2048 / float(rest)
    np.testing.assert_allclose(spec.velocity_table, expected, rtol=0, atol=2e-10)
    with fits.open(out) as hdus:
        h = hdus[1].header
        assert h["FREQ"] == h["RESTFRQ"] == int(rest.replace(".", "")) * 10
        assert h["DOPP_VTO"] == 0 and h["VSYS"] == vc and h["RT4REF"] == 1024
        assert h["SRC_DEC"] == "-00d30m12s" and h["AZ"] == -124.5
        assert h["ORIGFILE"] == path.name and h["TSYS"] == 99.5
        assert not {"TUNIT1", "TUNIT2", "BUNIT", "RT4TUNE"}.intersection(h)
        assert hdus[1].columns.names == ["Pol 1", "Pol 2"]
        for col, values in zip(hdus[1].columns.names, (left, right)):
            np.testing.assert_array_equal(hdus[1].data[col], values[::-1])
    if os.getenv("RT4_AVR_PROBE"):
        result = subprocess.run([os.environ["RT4_AVR_PROBE"]], input=f"{path}\n{out}\n",
                                text=True, capture_output=True, check=True)
        for row in result.stdout.splitlines()[1::2]:
            np.testing.assert_array_equal(np.fromstring(row, sep=" ").reshape(3, -1),
                                          [spec.velocity_table, left, right])
        assert len(result.stdout.splitlines()) == 4


def test_ignore_stale_or_invalid_stokes():
    def scientific(ignored):
        obs = avr.read_avr(BytesIO(encode(fixture(ignored=ignored))), filename="/tmp/example")
        with fits.open(BytesIO(avr.avr_fits_bytes(obs))) as hdus:
            del hdus[1].header["DATE"]
            return str(hdus[1].header), hdus[1].data.tobytes()
    baseline = scientific("       0.0")
    for ignored in ("    -999.9", "******", "NaN", "inf", "arbitrary", ""):
        assert scientific(ignored) == baseline


@pytest.mark.parametrize("line,value,reason", [
    (0, "BAD", "marker"), (1, "", "RA"), (3, "", "azimuth"), (4, "    290223", "UTC"),
    (6, "NaN", "temperature"), (10, "", "tuning"), (11, " ", "source"), (13, "", "UTC"),
    (540, "$$$", "marker"), (820, "x", "inconsistent"), (554, "", "LHC"),
    (557, " " + "       nan" * 8, "LHC"), (900, " " + "       inf" * 8, "RHC"),
    (1079, " " + "       1.0" * 9, "RHC"),
])
def test_invalid(line, value, reason):
    rows = fixture()
    rows[line] = value
    with pytest.raises(avr.AvrError, match="bad.dat.*" + reason):
        avr.read_avr(BytesIO(encode(rows)), filename="bad.dat")


def test_incomplete_or_unsupported():
    for rows in (fixture()[:-270], fixture()[:-1], fixture(count=1024), fixture(bw=0), fixture(rest="")):
        with pytest.raises(avr.AvrError):
            avr.read_avr(BytesIO(encode(rows)))
    with pytest.raises(avr.AvrError, match="128 KiB"):
        avr.read_avr(BytesIO(b"x" * (avr.MAX_AVR_BYTES + 1)))


def test_batch(tmp_path, monkeypatch):
    good = tmp_path / "star.DAT"
    good.write_bytes(encode(fixture()))
    first, bad, last = avr.convert_avr_batch([good, tmp_path / "missing", good], tmp_path)
    assert first.metadata == last.metadata and first.warnings and bad.error
    assert [first.output.name, last.output.name] == ["star.fits", "star-2.fits"]
    monkeypatch.setattr(avr, "_serialize", lambda obs: b"bad")
    before = set(tmp_path.iterdir())
    with pytest.raises(avr.AvrError, match="verification"):
        avr.convert_avr_to_fits(good, tmp_path / "bad.fits")
    assert set(tmp_path.iterdir()) == before
