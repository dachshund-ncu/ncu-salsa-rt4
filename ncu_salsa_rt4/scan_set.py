
"""
Module: ncu_salsa_rt4.scan_set
Creation date: 2026-02-01
Owner: Michał Durjasz
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, FK5
from astropy.time import Time

from ._raw_archive import ArchiveLimits, DEFAULT_ARCHIVE_LIMITS, unpack_with_diagnostics
from ._raw_decoder import ArchiveDecoder
from .scan import Scan, ScanLoadError
from ._solar_lsr import _project_solar_lsr
from . import _barycentric
from .scan_merged import MergedScan
from .astronomy import _check_iers_coverage, configured_astronomy
from .scientific_contracts import MixerSetting, RawMode, RawReductionProvenance, RestFrequencyPolicy
from .transitions import TransitionRegistry, _bind_registry


def _observation_barycentric(scans, latitude, longitude, height):
    _check_iers_coverage([scan.mjd for scan in scans])
    return _barycentric._observation_barycentric(scans, latitude, longitude, height)


def _json_scan(spectra):
    return {f"bbc_{i + 1}": spectrum.tolist() for i, spectrum in enumerate(spectra)}


class ScanSet:
    @property
    def registry(self) -> TransitionRegistry:
        return self._registry

    @property
    def rest_policy(self) -> RestFrequencyPolicy:
        return self._rest_policy

    def __init__(
        self,
        archive_filename: str,
        on_off: bool = False,
        debug: bool = False,
        use_optimized_methods: bool = True,
        use_multithreaded_utils: bool = False,
        *,
        archive_limits: ArchiveLimits | None = None,
        compact_memory: bool = False,
        decoder: ArchiveDecoder | None = None,
        rest_policy: RestFrequencyPolicy = RestFrequencyPolicy.LEGACY_BOUNDED,
        registry: TransitionRegistry | None = None,
        allow_nonfinite_tsys: bool = False,
    ):
        """Reduce an observation, optionally releasing per-scan diagnostic buffers."""
        self._rest_policy = RestFrequencyPolicy(rest_policy)
        self._registry = _bind_registry(registry)
        self.isOnOff = on_off
        self.debug = debug
        self.use_optimized_methods = use_optimized_methods
        self.use_multithreaded_utils = use_multithreaded_utils
        self.compact_memory = compact_memory
        self.allow_nonfinite_tsys = allow_nonfinite_tsys
        self._decoder = decoder
        self._archive_limits = archive_limits if archive_limits is not None else DEFAULT_ARCHIVE_LIMITS

        self.archive_directory = os.path.dirname(archive_filename)
        self.archive_filename = archive_filename

        astronomy = configured_astronomy()
        self.__load_data(self.archive_filename)
        self.reduction_provenance = RawReductionProvenance(
            RawMode.ON_OFF if on_off else RawMode.FREQUENCY_SWITCH,
            bool(use_optimized_methods), astronomy, rest_policy=self.rest_policy,
            rest_frequencies=tuple(scan.rest_frequencies for scan in self.scans),
            registry=self.registry,
            single_hanning_full_rate=True,
            original_tsys_k=tuple(scan.original_tsys_k for scan in self.scans),
            tsys_substituted=tuple(scan.tsys_substituted for scan in self.scans),
            rotation_convention=self.scans[0].rotation_convention if self.scans else None,
            mixer_settings=tuple(
                tuple(MixerSetting(int(scan.bbcnr[i]), scan.declared_lo_mhz[0], float(scan.lo[0]),
                                   float(scan.bbcfr[i]), float(scan.fsky[i]), float(scan.fvideo[i]),
                                   float(scan.rest[i]), float(scan.bw[i]), float(scan.rotation_bins[i]))
                      for i in range(len(scan.fvideo)))
                for scan in self.scans
            ),
        )

    def __load_data(self, archive_filename: str):
        # Keep temporary files available throughout processing.
        with TemporaryDirectory(prefix="ncu_salsa_rt4_") as tmp_dir:
            scan_filenames = self.__unpack_archive(
                archive_filename, tmp_dir
            )

            try:
                self.scans = self.read_scans_from_filenames(scan_filenames)
            except ScanLoadError as exc:
                raise ScanLoadError(
                    os.path.relpath(exc.scan_name, tmp_dir), exc.field, exc.reason,
                    archive_name=archive_filename,
                ) from exc

            self.__make_initial_settings()
            self.__process_data()

        # The temporary paths are no longer valid after this point.

    def __process_data(self):
        self.noOfScans = len(self.scans)

        if self.use_multithreaded_utils:
            self.scans = self.proceed_scans()
        else:
            self.scans = self.proceed_scans_sequential()

        self.mergedScans: list[MergedScan] = self.merge_scans(
            self.scans
        )

        self.mjd = self.__calculate_mjd()

    def __unpack_archive(
        self,
        archive_filename: str,
        tmp_dir: str,
    ) -> list[str]:
        paths, self.archive_diagnostics = unpack_with_diagnostics(
            archive_filename, tmp_dir, getattr(self, "_archive_limits", DEFAULT_ARCHIVE_LIMITS),
            decoder=getattr(self, "_decoder", None),
        )
        return paths

    def read_scans_from_filenames(self, list_of_filenames):
        load = Scan._load_compact if self.compact_memory else Scan
        return [
            load(filename, self.isOnOff, rest_policy=self.rest_policy, scan_index=i,
                 registry=self.registry, allow_nonfinite_tsys=self.allow_nonfinite_tsys)
            for i, filename in enumerate(list_of_filenames)
        ]

    def __make_initial_settings(self):
        """
        Perform initial settings required for further processing.
        """

        # Piwnice 32 m radio telescope location
        self.longitude_deg = 18.56406
        self.latitude_deg = 53.09546
        self.height_m_asl = 133.61

        # Source coordinates from the first scan (J2000)
        first_scan = self.scans[0]

        self.source_J2000 = SkyCoord(
            ra=first_scan.RA * u.hourangle,
            dec=first_scan.DEC * u.degree,
            frame=FK5(equinox=Time("J2000", format="jyear_str")),
        )

        # Precession to the scan epoch
        self.frame_now = FK5(
            equinox=Time(f"J{first_scan.decimalyear}", format="jyear_str")
        )

        self.source_JNOW = self.source_J2000.transform_to(
            self.frame_now
        )

        # Galactic coordinates
        self.l_ga = self.source_JNOW.galactic

        self.source_L = self.l_ga.l.degree
        self.source_B = self.l_ga.b.degree

        self.source_ld = int(self.source_L)
        self.source_lm = int(60.0 * (self.source_L % 1))

        self.source_bd = int(self.source_B)
        self.source_bm = int(60.0 * (self.source_B % 1))

    def _process_single_scan(
        self,
        scan,
        source_J2000,
        latitude_deg,
        longitude_deg,
        height_m_asl,
        debug,
        i,
    ):
        # Normal observation processing supplies the invariant scalar in the
        # historical source argument slot, together with the occurrence velocity.
        # A direct private caller supplying
        # a SkyCoord still takes the historical per-scan path.
        if isinstance(source_J2000, SkyCoord):
            frame_now = FK5(
                equinox=Time(f"J{scan.decimalyear}", format="jyear_str")
            )
            source_JNOW = source_J2000.transform_to(frame_now)
        else:
            source_JNOW = None

        # Signal processing
        if self.use_optimized_methods:
            scan.correct_auto_optimized()
            if self.compact_memory:
                # Retain both diagnostic columns and preserve the zero-lag alias.
                stats = np.column_stack((scan.auto0tab, scan.zero_lag_auto))
                scan.auto0tab = stats[:, 0]
                scan.zero_lag_auto = stats[:, 1]
                scan.zero_lag_auto_raw = stats[:, 1]
        else:
            scan.correct_auto()

        scan.hanning_smooth()

        if source_JNOW is None:
            if isinstance(source_J2000, tuple):
                lsr_velocity, barycentric_velocity = source_J2000
            else:
                lsr_velocity, barycentric_velocity = source_J2000, None
            scan._doppset_with_lsr(
                lsr_velocity, latitude_deg, longitude_deg, height_m_asl,
                barycentric_velocity=barycentric_velocity,
            )
        else:
            scan.doppset(
                source_JNOW.ra.degree, source_JNOW.dec.degree,
                latitude_deg, longitude_deg, height_m_asl,
            )

        if debug:
            print(
                f"-----> scan {i + 1}: line rotated by "
                f"{scan.fcBBC[0]:4.3f} channels"
            )

        scan.do_statistics()
        scan.scale_tsys_to_mK()
        scan.perform_fourier_transform()
        if self.compact_memory:
            # The selected half was copied into its own array by the transform.
            del scan.auto_prepared_to_fft, scan.spectr_bbc
        scan.calibrate_in_tsys()
        if self.compact_memory:
            del scan.auto

        return scan

    def proceed_scans(self):
        no_of_scans = len(self.scans)
        lsr_velocity = _project_solar_lsr(self.source_J2000)
        barycentric = _observation_barycentric(
            self.scans, self.latitude_deg, self.longitude_deg, self.height_m_asl,
        )

        with ThreadPoolExecutor() as executor:
            results = list(
                executor.map(
                    self._process_single_scan,
                    self.scans,
                    zip([lsr_velocity] * no_of_scans, barycentric, strict=True),
                    [self.latitude_deg] * no_of_scans,
                    [self.longitude_deg] * no_of_scans,
                    [self.height_m_asl] * no_of_scans,
                    [self.debug] * no_of_scans,
                    range(no_of_scans),
                )
            )

        return results

    def proceed_scans_sequential(self):
        lsr_velocity = _project_solar_lsr(self.source_J2000)
        barycentric = _observation_barycentric(
            self.scans, self.latitude_deg, self.longitude_deg, self.height_m_asl,
        )
        for i, scan in enumerate(self.scans):
            self.scans[i] = self._process_single_scan(
                scan,
                (lsr_velocity, barycentric[i]),
                self.latitude_deg,
                self.longitude_deg,
                self.height_m_asl,
                self.debug,
                i,
            )

        return self.scans

    def merge_scans(self, scans):
        if len(scans) % 2 != 0:
            raise ValueError(
                "Cannot merge an odd number of scans."
            )

        return [
            MergedScan(scans[i], scans[i + 1])
            for i in range(0, len(scans), 2)
        ]

    def __calculate_mjd(self):
        return np.mean([scan.mjd for scan in self.scans])

    def save_to_file_json(
        self,
        filename: str = "spectral_data.json",
    ) -> None:
        # Snapshot mutable samples before opening/truncating the output,
        # as the legacy Python lists did. Keep normal RAW snapshots packed
        # and box only one scan at a time. Nonstandard caller-edited arrays
        # keep the original conversion and json.dump path.
        snapshots = []
        legacy = None
        for scan in self.scans:
            spectra = scan.spectr_bbc_final
            if (legacy is None and type(spectra) is np.ndarray
                    and spectra.ndim == 2 and spectra.dtype == np.dtype(np.float64)):
                snapshots.append(spectra.copy())
            else:
                if legacy is None:
                    legacy = [_json_scan(item) for item in snapshots]
                    snapshots.clear()
                legacy.append(_json_scan(spectra))
        with open(filename, "w", encoding="utf-8") as json_file:
            if legacy is not None or not snapshots:
                json.dump(legacy if legacy is not None else [], json_file, indent=4)
                return
            prefix = "[\n    "
            for spectra in snapshots:
                # The outer list contributes exactly one four-space
                # indentation level to each standalone object.
                body = json.dumps(_json_scan(spectra), indent=4)
                json_file.write(prefix)
                json_file.write(body.replace("\n", "\n    "))
                prefix = ",\n    "
            json_file.write("\n]")
