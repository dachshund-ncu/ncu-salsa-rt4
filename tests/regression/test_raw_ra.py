"""RT4-105. Historical RA tokens must yield the canonical science and FITS bytes."""
from contextlib import nullcontext
from itertools import islice
import tarfile

from astropy.io import fits
import numpy as np
import pytest

from ncu_salsa_rt4 import ScanLoadError, ScanSet, UnpairedScanWarning, programmatic as api
from ncu_salsa_rt4.scan import Scan
from tests.test_input_validation import make_archive
from .odd import SOURCE
from .switching import verify_product


@pytest.fixture(scope="module")
def records():
    with tarfile.open(SOURCE) as src:
        return list(islice((src.extractfile(m).read() for m in src if m.isfile()), 5))


def coordinates(record, ra):
    first, header, rest = record.split(b"\n", 2)
    assert header.split()[0] == b"RADEC"
    return b"\n".join((first, b"RADEC " + ra.encode() + b" " + header.split(None, 4)[4], rest))


@pytest.mark.parametrize(("ra", "unit"), [
    ("-1 59 60", "hours"), ("24 59 60", "hours"), ("x 59 60", "hours"),
    ("23 -1 60", "minutes"), ("23 60 60", "minutes"), ("23 5.0 60", "minutes"),
    ("12 34 -1", "seconds"), ("12 34 61", "seconds"), ("12 34 60.0", "seconds"),
    ("12 34 60x", "seconds"), ("12 34 6_0", "seconds"), ("12 34 6e1", "seconds"),
])
def test_bad_ra(records, tmp_path, ra, unit):
    path = tmp_path / "scan.dat"
    path.write_bytes(coordinates(records[0], ra))
    with pytest.raises(ScanLoadError) as error:
        Scan(path)
    assert error.value.field == "RADEC right ascension " + unit


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize(("original", "canonical", "card"), [
    ("12 34 60", (12, 35, 0), "12h35m00s"),
    ("12 59 60", (13, 0, 0), "13h00m00s"),
    ("23 59 60", (0, 0, 0), "00h00m00s"),
    ("23 59 59", (23, 59, 59), "23h59m59s"),
])
@pytest.mark.parametrize("on_off", [False, True])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("odd", [False, True])
def test_canonical_reduction(records, tmp_path, original, canonical, card, on_off, compact, odd):
    normal = " ".join(map(str, canonical))
    h, m, s = canonical
    outputs = []
    for label, token in (("canonical", normal), ("historical", original)):
        # Change only the first and fourth RA. Keep the two middle scans canonical.
        members = [(f"{i}.DAT", coordinates(dat, token if i in (0, 3) else normal))
                   for i, dat in enumerate(records[:4])]
        if odd:
            members.append(("last.DAT", coordinates(records[4], "24 60 61")))
        path = make_archive(tmp_path / (label + ".tar.bz2"), members)
        with pytest.warns(UnpairedScanWarning) if odd else nullcontext():
            raw = ScanSet(path, on_off=on_off, compact_memory=compact)
        assert len(raw.scans) == 4
        for scan in raw.scans:
            assert (scan.rah, scan.ram, scan.ras) == canonical
            assert scan.RA == float(h) + m / 60.0 + s / 3600.0
        obs = api.prepare_observation(raw)
        assert obs.metadata.ra == canonical and obs.metadata.source_ra == card
        assert len(obs.pairs) == 2
        out = tmp_path / (label + ".fits")
        product, record = verify_product(raw, obs, ((0, 1), (1,)), out)
        assert fits.getval(out, "SRC_RA", ext=1) == card
        outputs.append((raw, obs, product, record, out.read_bytes()))

    (a, left, p, x, first), (b, right, q, y, second) = outputs
    assert a.mjd == b.mjd
    for u, v in zip(a.scans, b.scans, strict=True):
        for field in ("baryvel", "lsrvel", "Vdop", "rotation_bins", "fsky", "fvideo",
                      "original_tsys_k", "tsys_substituted", "spectr_bbc_final"):
            np.testing.assert_array_equal(getattr(u, field), getattr(v, field))
    for slot in range(1, 5):
        for i in range(2):
            assert left.check_tsys(i, slot) == right.check_tsys(i, slot)
            np.testing.assert_array_equal(left.pair(i).row(slot), right.pair(i).row(slot))
    for u, v in ((p.lhc, q.lhc), (p.rhc, q.rhc)):
        assert u.selection.accepted == v.selection.accepted
        np.testing.assert_array_equal(u.grid.frequency_mhz, v.grid.frequency_mhz)
        np.testing.assert_array_equal(u.grid.velocity_kms, v.grid.velocity_kms)
        np.testing.assert_array_equal(u.spectrum.samples, v.spectrum.samples)
    assert first == second and x.rms == y.rms
    for field in ("lhc", "rhc", "stokes_i", "stokes_v", "velocity"):
        np.testing.assert_array_equal(getattr(x, field), getattr(y, field))
