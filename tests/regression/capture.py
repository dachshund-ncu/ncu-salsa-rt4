"""Observe the unmodified reader at its public entry points and stage boundaries."""

import sys
import tarfile
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

from .environment import input_path, verify_file

C_KM_S = 299792.458
POLARIZATIONS = ("I", "V", "LHC", "RHC")
SCAN_FIELDS = """
    sourcename isotime datestring INT RA rah ram ras DEC decd decm decs epoch AZ EL
    UTh UTm UTs STh STm STs lsec dayn year month day decimalyear jd mjd freq freqa
    rest bbcfr bbcnr bw polnames vlsr lo tsys NN NNch no_of_channels isOnOff
    average auto0tab multiple Nmax bias0 zero_lag_auto r0 rMean ACF0 V_sigma
    baryvel lsrvel Vdop fsky f_IF fvideo kanalf q kanalv v1024f v1024v fc fcBBC fr
""".split()


def load_raw(manifest, case_name, mode, *, compact_memory=False):
    from ncu_salsa_rt4 import ScanSet
    from ncu_salsa_rt4.scan import Scan

    case = manifest["raw_cases"][case_name]
    archive = verify_file(input_path(case["archive"]), manifest["input_sha256"][case["archive"]])
    method = "correct_auto" if mode == "scalar" else "correct_auto_optimized"
    kwargs = manifest["scan_set_kwargs"] | manifest["processing_modes"][mode]
    wanted = set(case["stage_scans"])
    stages = {}
    parsed_headers = []
    extraction_root = None

    unpack = ScanSet._ScanSet__unpack_archive
    correct = getattr(Scan, method)
    window = Scan.hanning_smooth
    rotate = Scan._Scan__correct_doppler_shift
    fourier = Scan.perform_fourier_transform

    def remember_extraction(scan_set, filename, directory):
        nonlocal extraction_root
        extraction_root = Path(directory)
        return unpack(scan_set, filename, directory)

    def capture_acf(scan):
        index = len(parsed_headers)
        parsed_headers.append((scan.rest.copy(), scan.lo.copy(), scan.tsys.copy()))
        if index in wanted:
            stages[scan] = {"raw_acf": scan.auto.copy()}
        correct(scan)
        if index in wanted:
            stages[scan]["corrected_acf"] = scan.auto.copy()

    def capture_selected_fft(scan):
        fourier(scan)
        if scan in stages:
            stages[scan]["full_fft"] = scan.spectr_bbc.copy()
            stages[scan]["selected_fft"] = scan.spectr_bbc_final.copy()

    def capture_window(scan):
        window(scan)
        if scan in stages:
            stages[scan]["windowed_acf"] = scan.auto.copy()

    def capture_rotation(scan, *args):
        rotate(scan, *args)
        if scan in stages:
            stages[scan]["rotated_acf"] = scan.auto_prepared_to_fft.copy()

    with (
        patch.object(ScanSet, "_ScanSet__unpack_archive", remember_extraction),
        patch.object(Scan, method, capture_acf),
        patch.object(Scan, "hanning_smooth", capture_window),
        patch.object(Scan, "_Scan__correct_doppler_shift", capture_rotation),
        patch.object(Scan, "perform_fourier_transform", capture_selected_fft),
    ):
        # Phase 2 references predate native REST and require the complete historical tuning rule.
        observation = ScanSet(str(archive), on_off=case["on_off"], compact_memory=compact_memory,
                              rest_policy="legacy", **kwargs)

    with tarfile.open(archive, "r:bz2") as stream:
        members = [member.name for member in stream if member.isfile()]
    scans = observation.scans
    pairs = observation.mergedScans
    names = [Path(scan.fname).relative_to(extraction_root).as_posix() for scan in scans]
    assert names == members

    arrays = {f"scan_{field}": np.asarray([getattr(scan, field) for scan in scans]) for field in SCAN_FIELDS}
    if mode == "optimized":
        arrays["scan_zero_lag_auto_raw"] = np.asarray([scan.zero_lag_auto_raw for scan in scans])
    rest, lo, tsys = zip(*parsed_headers, strict=True)
    arrays.update(
        scan_raw_rest=np.asarray(rest),
        scan_raw_lo=np.asarray(lo),
        scan_raw_tsys=np.asarray(tsys),
        scan_fft_sign=np.sign(arrays["scan_fvideo"]).astype(np.int8),
        scan_fft_upper=arrays["scan_fvideo"] > 0,
        scan_calibrated_mK=np.stack([scan.spectr_bbc_final for scan in scans]),
        pair_spectra_K=np.stack([pair.pols for pair in pairs]),
        pair_tsys_mK=np.asarray([pair.tsys for pair in pairs]),
        pair_channels=np.asarray([pair.number_of_channels for pair in pairs]),
        pair_mjd=np.asarray([pair.mjd for pair in pairs]),
        pair_members=np.asarray(names).reshape(-1, 2),
        scan_members=np.asarray(names),
        mjd=np.asarray(observation.mjd),
        scan_count=np.asarray(observation.noOfScans),
        stage_indices=np.asarray(case["stage_scans"]),
        site=np.asarray([observation.longitude_deg, observation.latitude_deg, observation.height_m_asl]),
        source_j2000_deg=np.asarray([observation.source_J2000.ra.deg, observation.source_J2000.dec.deg]),
        source_jnow_deg=np.asarray([observation.source_JNOW.ra.deg, observation.source_JNOW.dec.deg]),
        source_galactic_deg=np.asarray([observation.source_L, observation.source_B]),
    )
    selected = [scans[index] for index in case["stage_scans"]]
    for field in ("raw_acf", "corrected_acf", "selected_fft", "windowed_acf", "rotated_acf", "full_fft"):
        arrays[field] = np.stack([stages[scan][field] for scan in selected])
    return observation, arrays


def ssddr_boundary(observation, manifest, on_off):
    settings = manifest["ssddr"]
    modules = {}
    with ExitStack() as stack:
        for name, relative_path in settings["sources"].items():
            path = verify_file(input_path(relative_path), manifest["input_sha256"][relative_path])
            module = ModuleType(f"_salsa_regression_ssddr_{name}")
            module.__file__ = str(path)
            # Register for dataclasses and compile directly to keep the sibling checkout read-only.
            sys.modules[module.__name__] = module
            stack.callback(sys.modules.pop, module.__name__)
            exec(compile(path.read_bytes(), module.__file__, "exec"), module.__dict__)
            modules[name] = module
        adapter = modules["observation"]
        numerics = modules["numerics"]
        adapter.validate_observation(observation, 4, on_off)
        diagnostics = adapter.diagnostics(observation, 4)
        first = observation.scans[0]
        slots = settings["bbc_slots"]
        frequencies = np.stack([adapter.frequency_grid_mhz(first, slot, on_off) for slot in slots])
        velocities = C_KM_S * (1 - frequencies[:, ::-1] / first.rest[np.asarray(slots) - 1, None])
        residuals = np.asarray([
            [
                numerics.fit_scan_residual(
                    observation.mergedScans[index].pols[slot - 1],
                    settings["baseline_ranges"],
                    settings["baseline_order"],
                    on_off=on_off,
                    edge_fraction=settings["edge_fraction"],
                )[2]
                for slot in slots
            ]
            for index in settings["pair_indices"]
        ])
    return {
        "frequency_MHz": frequencies,
        "velocity_km_s": velocities,
        "residual_K": residuals,
        "stack_K": np.mean(residuals, axis=0),
        "system_temperature_K": diagnostics.system_temperature_k,
        "pair_hours": diagnostics.pair_hours,
        "scan_hours": diagnostics.scan_hours,
    }


def fits_input(path, kind):
    if kind == "path":
        return str(path)
    stream = BytesIO(path.read_bytes())
    if kind == "file_storage":
        from werkzeug.datastructures import FileStorage

        return FileStorage(stream, filename=path.name, content_type="application/fits")
    stream.name = path.name
    return stream


def capture_fits(manifest, kind):
    from ncu_salsa_rt4 import FitsCube, FitsSpectrum

    settings = manifest["fits"]
    paths = [verify_file(input_path(path), manifest["input_sha256"][path]) for path in settings["paths"]]
    bounds = settings["channel_bounds_exclusive"]
    spectra = [FitsSpectrum(fits_input(path, kind)) for path in paths]
    headers = [spectrum.get_header_data() for spectrum in spectra]
    # Keep numerical metadata under numerical tolerances even when the API presents it as text.
    numeric_header = ("Frequency (MHz)", "Bandwidth (MHz)", "V_lsr (km/s)")
    header_keys = tuple(headers[0])
    text_keys = tuple(key for key in header_keys if key not in numeric_header and key not in (
        "Obs. time (mjd)", "RMS I", "RMS V", "RMS LHC", "RMS RHC",
    ))
    arrays = {
        "fits_names": np.asarray([path.name for path in paths]),
        "fits_header_keys": np.asarray(header_keys),
        "fits_header_text": np.asarray([[header[key] for key in text_keys] for header in headers]),
        "fits_sample_dtypes": np.asarray([
            [getattr(spectrum, field).dtype.str for field in ("lhc_tab", "rhc_tab", "i_tab", "v_tab")]
            for spectrum in spectra
        ]),
        "fits_header_frequency_MHz": np.asarray([float(header["Frequency (MHz)"]) for header in headers]),
        "fits_header_bandwidth_MHz": np.asarray([float(header["Bandwidth (MHz)"]) for header in headers]),
        "fits_header_velocity_km_s": np.asarray([float(header["V_lsr (km/s)"]) for header in headers]),
    }
    for field in ("lhc_tab", "rhc_tab", "i_tab", "v_tab", "velocity_table", "tsys", "mjd", "isotime"):
        arrays[f"fits_{field}"] = np.asarray([getattr(spectrum, field) for spectrum in spectra])
    arrays["fits_frequency_MHz"] = arrays["fits_header_frequency_MHz"][:, None] * (
        1 - arrays["fits_velocity_table"] / C_KM_S
    )
    arrays["fits_rms"] = np.asarray([
        [spectrum.rmsIhc, spectrum.rmsVhc, spectrum.rmsLhc, spectrum.rmsRhc] for spectrum in spectra
    ])
    fits_integrated = np.stack([spectrum.get_integrated_flux_density(*bounds) for spectrum in spectra])
    arrays["fits_integrated_mjd"] = fits_integrated[:, 0]
    arrays["fits_integrated"] = fits_integrated[:, 1:]
    arrays["fits_dataframe_columns"] = np.asarray(spectra[0].get_dataframe().columns, dtype=str)

    # The historical AVR subset has a common grid. The more recent Cep A file is a single-spectrum case.
    avr_paths = [path for path in paths if path.name.endswith("_AVR.fits")]
    cube = FitsCube(cat_with_source=str(paths[0].parent), fits_files=[
        fits_input(path, kind) for path in reversed(avr_paths)
    ])
    velocity = cube.get_vel_array()
    for spectrum in cube.spectra:
        np.testing.assert_array_equal(spectrum.velocity_table, velocity)
    light_curve = cube.get_light_curve(settings["light_curve_velocity_km_s"])
    integrated = cube.get_integrated_flux_density(*bounds, df=True)
    mean = cube.get_mean_spectrum()
    arrays.update(
        cube_names=np.asarray([spectrum.fits_original_fname for spectrum in cube.spectra]),
        cube_mjd=cube.get_mjd_array(),
        cube_velocity_km_s=velocity,
        cube_light_curve_mjd=light_curve.iloc[:, 0].to_numpy(),
        cube_light_curve=light_curve.iloc[:, 1:].to_numpy(),
        cube_light_curve_columns=np.asarray(light_curve.columns, dtype=str),
        cube_integrated_mjd=integrated.iloc[:, 0].to_numpy(),
        cube_integrated=integrated.iloc[:, 1:].to_numpy(),
        cube_integrated_columns=np.asarray(integrated.columns, dtype=str),
        cube_mean_velocity_km_s=mean.iloc[:, 0].to_numpy(),
        cube_mean=mean.iloc[:, 1:].to_numpy(),
        cube_mean_columns=np.asarray(mean.columns, dtype=str),
    )
    for pol in POLARIZATIONS:
        arrays[f"cube_matrix_{pol}"] = cube.get2_ddata_array(pol)

    np.testing.assert_array_equal(
        cube.get_light_curve(settings["light_curve_velocity_km_s"], df=False), light_curve.to_numpy()
    )
    np.testing.assert_array_equal(cube.get_integrated_flux_density(*bounds), integrated.to_numpy())
    return arrays


def van_vleck_edges():
    from ncu_salsa_rt4.scan import Scan

    def neighbors(value):
        return [np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf)]

    samples = np.asarray([-np.inf, *neighbors(-0.5), 0.0, *neighbors(0.5), np.inf, np.nan])
    r0 = np.asarray([0.0, *neighbors(0.3), *neighbors(0.9), 0.6, 0.6, 0.6])
    bias = np.asarray([1e-5] * 7 + neighbors(1e-5))
    scan = Scan.__new__(Scan)
    scan.auto = np.tile(samples, (len(r0), 1))
    scan.r0 = r0
    scan.bias0 = bias
    with np.errstate(invalid="ignore", over="ignore"):
        scalar = [
            [scan._Scan__correctACF(sample, row_r0, row_bias) for sample in samples]
            for row_r0, row_bias in zip(r0, bias, strict=True)
        ]
        scan._Scan__correct_acf_new()
    return {
        "samples": samples,
        "r0": r0,
        "bias": bias,
        "scalar_defined": np.asarray([[value is not None for value in row] for row in scalar]),
        "scalar": np.asarray([[0.0 if value is None else value for value in row] for row in scalar]),
        "optimized": scan.auto,
    }
