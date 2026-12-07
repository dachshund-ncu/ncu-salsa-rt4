"""Isolation checks for independent requests using the frozen astronomy inputs."""

import multiprocessing
import os
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

import numpy as np
import pytest

from benchmarks import concurrency_cases as cases
from benchmarks.concurrency import initialize
from benchmarks.run import NATIVE_THREADS
from .regression.environment import load_manifest, reference_astronomy
from .test_input_validation import make_archive


@pytest.fixture(scope="module")
def request_plan():
    manifest = load_manifest()
    with reference_astronomy(manifest):
        yield cases.input_plan(manifest, ("astronomy", "frequency_switch"))


@pytest.mark.parametrize("second", ["astronomy", "frequency_switch"])
def test_overlapping_raw_requests_have_independent_outputs_and_storage(request_plan, second, monkeypatch):
    from ncu_salsa_rt4 import ScanSet

    original = ScanSet._ScanSet__unpack_archive
    ready = Barrier(2, timeout=30)
    roots = []
    lock = Lock()

    def unpack(instance, filename, directory):
        extracted = original(instance, filename, directory)
        with lock:
            roots.append(Path(directory))
        ready.wait()
        assert len(set(roots)) == 2 and all(path.is_dir() for path in roots)
        assert all(Path(path).is_file() for path in extracted)
        ready.wait()
        return extracted

    with monkeypatch.context() as patch:
        patch.setattr(ScanSet, "_ScanSet__unpack_archive", unpack)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(cases.raw_observation, request_plan, case) for case in ("astronomy", second)]
            left, right = [job.result(timeout=60) for job in jobs]
    assert all(not path.exists() for path in roots)
    for name, item in zip(("astronomy", second), (left, right)):
        cases.verify_golden(name, cases.payload(request_plan, name, item))

    diagnostics = ("auto", "auto_prepared_to_fft", "spectr_bbc")
    scan_fields = ("spectr_bbc_final", "auto0tab", "zero_lag_auto", "rest", "bbcnr", "polnames", "tsys")
    assert left.compact_memory == right.compact_memory
    if not left.compact_memory:
        scan_fields += diagnostics
    for a, b in zip(left.scans, right.scans):
        if left.compact_memory:
            assert all(not hasattr(scan, field) for scan in (a, b) for field in diagnostics)
        for field in scan_fields:
            assert not np.shares_memory(getattr(a, field), getattr(b, field)), field
        assert a.time_of_observation is not b.time_of_observation
    for a, b in zip(left.mergedScans, right.mergedScans):
        for field in ("pols", "backupPols"):
            assert not np.shares_memory(getattr(a, field), getattr(b, field))

    edit = Barrier(2, timeout=15)

    def modify(item, column, marker):
        scan, merged = item.scans[0], item.mergedScans[0]
        original_pols, original_backup = merged.pols.copy(), merged.backupPols.copy()
        original_arrays = {name: getattr(scan, name).copy() for name in ("spectr_bbc_final", "bbcnr", "rest")}
        timestamp = scan.time_of_observation.isot
        edit.wait()
        merged.pols[0, column] = marker
        scan.spectr_bbc_final[0, column] = marker
        scan.bbcnr[column] = marker
        scan.rest[column] = marker
        scan.time_of_observation.precision = column + 4
        item.mjd = marker
        edit.wait()
        assert item.mjd == marker and scan.time_of_observation.precision == column + 4
        assert scan.time_of_observation.isot.split(".")[0] == timestamp.split(".")[0]
        original_pols[0, column] = marker
        np.testing.assert_array_equal(merged.pols, original_pols)
        np.testing.assert_array_equal(merged.backupPols, original_backup)
        original_arrays["spectr_bbc_final"][0, column] = marker
        for name in ("bbcnr", "rest"):
            original_arrays[name][column] = marker
        for name, expected in original_arrays.items():
            np.testing.assert_array_equal(getattr(scan, name), expected)

    with ThreadPoolExecutor(max_workers=2) as pool:
        mutations = [pool.submit(modify, item, column, marker)
                     for item, column, marker in ((left, 0, 1001), (right, 1, 2002))]
        for job in mutations:
            job.result(timeout=30)


def test_concurrent_fits_upload_and_matrix_isolation(request_plan, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(cases.fits_collection, request_plan) for _ in range(2)]
        left, right = [job.result(timeout=30) for job in jobs]
    for item in (left, right):
        cases.verify_golden("fits", cases.payload(request_plan, "fits", item))
    temporary = [Path(path) for item in (left, right) for path in cases.temporary_paths("fits", item)]
    assert len(set(temporary)) == 26 and all(not path.exists() for path in temporary)
    assert list(tmp_path.iterdir()) == []
    for a, b in zip(left.spectra, right.spectra, strict=True):
        assert a is not b
        for field in ("i_tab", "lhc_tab", "rhc_tab", "v_tab", "velocity_table"):
            assert not np.shares_memory(getattr(a, field), getattr(b, field))

    edit = Barrier(2, timeout=15)

    def modify(item, channel, marker):
        cube_matrix = item.get2_ddata_array()
        expected = cube_matrix.copy()
        edit.wait()
        cube_matrix[channel, 0] = marker
        item.spectra[0].i_tab[channel] = marker
        edit.wait()
        expected[channel, 0] = marker
        np.testing.assert_array_equal(cube_matrix, expected)
        np.testing.assert_array_equal(item.get2_ddata_array(), expected)

    with ThreadPoolExecutor(max_workers=2) as pool:
        mutations = [pool.submit(modify, item, channel, marker)
                     for item, channel, marker in ((left, 500, -101), (right, 501, -202))]
        for job in mutations:
            job.result(timeout=30)
    assert list(tmp_path.iterdir()) == []


def test_threaded_failure_cleans_its_directory_and_pool_accepts_more_requests(request_plan, tmp_path, monkeypatch):
    from ncu_salsa_rt4 import ScanSet

    invalid = tmp_path / "incomplete.tar.bz2"
    invalid.write_bytes(b"synthetic incomplete archive")
    original = ScanSet._ScanSet__unpack_archive
    failed_roots = []

    def unpack(instance, filename, directory):
        if Path(filename) == invalid:
            failed_roots.append(Path(directory))
        return original(instance, filename, directory)

    with monkeypatch.context() as patch:
        patch.setattr(ScanSet, "_ScanSet__unpack_archive", unpack)
        with ThreadPoolExecutor(max_workers=2) as pool:
            failed = pool.submit(ScanSet, str(invalid))
            sibling = pool.submit(cases.raw_observation, request_plan, "astronomy")
            with pytest.raises(tarfile.ReadError):
                failed.result(timeout=30)
            for job in (sibling, pool.submit(cases.raw_observation, request_plan, "astronomy")):
                cases.verify_golden("astronomy", cases.payload(request_plan, "astronomy", job.result(timeout=60)))
    assert len(failed_roots) == 1 and not failed_roots[0].exists()


def _process_load(plan, invalid=None):
    if invalid is not None:
        from ncu_salsa_rt4 import ScanSet
        ScanSet(invalid)
    observation = cases.raw_observation(plan, "astronomy")
    fields = cases.payload(plan, "astronomy", observation)
    cases.verify_golden("astronomy", fields)
    return os.getpid(), cases.checksum(fields)


def test_spawned_worker_accepts_next_request_after_raw_load_failure(tmp_path, monkeypatch):
    from ncu_salsa_rt4 import ScanLoadError

    invalid = tmp_path / "incomplete.tar.bz2"
    invalid.write_bytes(b"synthetic incomplete archive")
    malformed = make_archive(tmp_path / "bad-scans.tar.bz2", [("one", b""), ("two", b"")])
    work = tmp_path / "uploads"
    work.mkdir()
    with cases.prepared_cache(tmp_path / "prepared", ("astronomy",)) as plan:
        root = Path(plan["root"])
        for key in NATIVE_THREADS:
            monkeypatch.setenv(key, "1")
        monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "config"))
        monkeypatch.setenv("TMPDIR", str(work))
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize, initargs=(plan,),
        ) as pool:
            first = pool.submit(_process_load, plan).result(timeout=60)
            with pytest.raises(tarfile.ReadError):
                pool.submit(_process_load, plan, str(invalid)).result(timeout=30)
            assert pool.submit(_process_load, plan).result(timeout=60) == first
            with pytest.raises(ScanLoadError, match="bad-scans.tar.bz2.*one.*header") as failure:
                pool.submit(_process_load, plan, str(malformed)).result(timeout=30)
            assert failure.value.scan_name == "one"
            assert list(work.iterdir()) == []
            assert pool.submit(_process_load, plan).result(timeout=60) == first
    assert not list(work.iterdir())
