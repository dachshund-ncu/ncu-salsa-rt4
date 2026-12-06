"""Scoped instrumentation for sequential raw reductions only."""

from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


def profile_observation(load, fingerprint):
    import barycorrpy
    from astropy.coordinates import FK5, SkyCoord, solar_system
    from astropy.time import Time
    from jplephem.spk import SPK, Segment

    from ncu_salsa_rt4 import ScanSet
    from ncu_salsa_rt4.scan import Scan

    stages = defaultdict(list)
    extracted = []

    def timed(label, function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                stages[label].append(perf_counter() - start)
        return wrapper

    extract = ScanSet._ScanSet__unpack_archive
    open_spk = SPK.open
    body = solar_system._get_body_barycentric_posvel
    generate = Segment.generate

    def extract_archive(*args, **kwargs):
        paths = timed("archive_extraction", extract)(*args, **kwargs)
        stats = [Path(path).stat() for path in paths]
        extracted.append({"files": len(stats), "logical_bytes": sum(item.st_size for item in stats),
                          "allocated_bytes": sum(item.st_blocks * 512 for item in stats)})
        return paths

    @classmethod
    def open_kernel(cls, *args, **kwargs):
        kernel = timed("spk_open", open_spk)(*args, **kwargs)
        # Astropy closes the underlying file directly for an explicit, non-default kernel.
        file = kernel.daf.file
        close = timed("spk_file_close", file.close)

        def close_once():
            del file.close
            return close()

        file.close = close_once
        return kernel

    def planetary_position(name, *args, **kwargs):
        return timed(f"body_{name}", body)(name, *args, **kwargs)

    def generate_position(segment, *args, **kwargs):
        iterator = generate(segment, *args, **kwargs)
        elapsed = 0.0
        try:
            while True:
                started = perf_counter()
                try:
                    value = next(iterator)
                except StopIteration:
                    break
                finally:
                    elapsed += perf_counter() - started
                yield value
        finally:
            stages["spk_segment_evaluation"].append(elapsed)
            iterator.close()

    targets = {
        ScanSet: {
            "read_scans_from_filenames": "read_parse_including_metadata",
            "_ScanSet__make_initial_settings": "observation_setup_including_coordinates",
            "merge_scans": "scan_pairing",
        },
        Scan: {
            "read_file_metadata": "metadata_and_time",
            "read_data": "acf_text_parse",
            "correct_auto": "van_vleck", "correct_auto_optimized": "van_vleck",
            "hanning_smooth": "acf_window",
            "_Scan__calculate_velocities": "astronomical_correction_including_lsr",
            "_Scan__lsr_motion": "solar_lsr",
            "_Scan__match_rest_frequencies": "rest_frequency_matching",
            "_Scan__correct_doppler_shift": "doppler_tuning_rotation",
            "do_statistics": "statistics",
            "scale_tsys_to_mK": "temperature_scale",
            "perform_fourier_transform": "fft_selection",
            "calibrate_in_tsys": "temperature_calibration",
        },
        barycorrpy: {"get_BC_vel": "barycorrpy"},
        solar_system: {"_get_kernel": "spk_cache_lookup_and_open"},
        SkyCoord: {"transform_to": "skycoord_transform"},
        FK5: {"__init__": "fk5_frame_setup"},
        Time: {"__init__": "time_init", "_set_scale": "time_scale_conversion"},
    }
    with ExitStack() as stack:
        for obj, methods in targets.items():
            for name, label in methods.items():
                stack.enter_context(patch.object(obj, name, timed(label, getattr(obj, name))))
        for obj, name, instrumented in (
            (ScanSet, "_ScanSet__unpack_archive", extract_archive),
            (SPK, "open", open_kernel),
            (Segment, "generate", generate_position),
            (solar_system, "_get_body_barycentric_posvel", planetary_position),
        ):
            stack.enter_context(patch.object(obj, name, instrumented))
        started = perf_counter()
        obs = load()
        wall = perf_counter() - started
    astropy_body = [t for name, times in stages.items() if name.startswith("body_") for t in times]
    return {
        "wall_s": wall,
        "stages": {name: {"seconds": sum(times), "calls": len(times)} for name, times in stages.items()},
        "planetary_body_calls_s_inclusive": sum(astropy_body),
        "temporary_extraction": extracted[0],
        "science_sha256": fingerprint(obs),
    }
