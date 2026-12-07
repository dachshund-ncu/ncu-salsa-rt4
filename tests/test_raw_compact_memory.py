"""Ownership and downstream contracts for opt-in compact RAW reductions."""

import json
import tarfile

import numpy as np
import pytest

from ncu_salsa_rt4 import ScanSet
from .regression.environment import FIXTURES, load_manifest, reference_astronomy

RELEASED = ("auto", "auto_prepared_to_fft", "spectr_bbc", "bbc1I", "bbc2I", "bbc3I", "bbc4I")


@pytest.fixture
def two_scan_archive(tmp_path):
    source = FIXTURES / "archives/g32p74_20260226.tar.bz2"
    path = tmp_path / "two-scans.tar.bz2"
    with tarfile.open(source, "r|bz2") as stream, tarfile.open(path, "w:bz2") as target:
        for _ in range(2):
            member = stream.next()
            with stream.extractfile(member) as scan:
                target.addfile(member, scan)
    return path


@pytest.mark.parametrize(("optimized", "threaded"), [(False, False), (True, False), (True, True)])
def test_compact_mode_preserves_products_and_ownership(two_scan_archive, tmp_path, optimized, threaded):
    with reference_astronomy(load_manifest()), np.errstate(divide="ignore", invalid="ignore"):
        full = ScanSet(two_scan_archive, use_optimized_methods=optimized)
        settings = dict(compact_memory=True, use_optimized_methods=optimized,
                        use_multithreaded_utils=threaded)
        compact = ScanSet(two_scan_archive, **settings)
        independent = ScanSet(two_scan_archive, **settings)

    assert compact.noOfScans == full.noOfScans == 2
    assert compact.mjd == full.mjd
    for new, old, sibling in zip(compact.scans, full.scans, independent.scans, strict=True):
        assert all(hasattr(old, name) and not hasattr(new, name) for name in RELEASED)
        assert new.isotime == old.isotime
        for field in ("spectr_bbc_final", "bbcnr", "rest", "auto0tab", "zero_lag_auto"):
            actual, baseline = getattr(new, field), getattr(old, field)
            assert actual.tobytes() == baseline.tobytes()
            assert not np.shares_memory(actual, getattr(sibling, field))
        assert new.spectr_bbc_final.base is None
        if optimized:
            base = new.auto0tab.base
            assert base.nbytes == 8 * np.dtype("float64").itemsize
            assert new.zero_lag_auto.base is base
            assert np.shares_memory(new.zero_lag_auto, new.zero_lag_auto_raw)
            assert new.zero_lag_auto_raw.tobytes() == old.zero_lag_auto_raw.tobytes()

    pair = compact.mergedScans[0]
    assert pair.tsys[0] is compact.scans[0].tsys and pair.tsys[1] is compact.scans[1].tsys
    assert pair.mjd == compact.scans[1].mjd and pair.number_of_channels == 4096
    assert pair.pols.flags.writeable and pair.backupPols.flags.writeable
    assert not np.shares_memory(pair.pols, pair.backupPols)
    expected = full.mergedScans[0].pols
    assert pair.pols.tobytes() == expected.tobytes()
    pair.pols[0, 150] += 1
    assert pair.pols[0, 150] != pair.backupPols[0, 150]
    assert independent.mergedScans[0].pols.tobytes() == expected.tobytes()
    pair.cancel_remove(1)
    assert pair.pols.tobytes() == pair.backupPols.tobytes() == expected.tobytes()

    output = tmp_path / "scans.json"
    compact.save_to_file_json(output)
    records = json.loads(output.read_text())
    for scan, record in zip(full.scans, records, strict=True):
        assert list(record) == ["bbc_1", "bbc_2", "bbc_3", "bbc_4"]
        assert np.asarray(list(record.values())).tobytes() == scan.spectr_bbc_final.tobytes()
