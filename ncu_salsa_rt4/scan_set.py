
"""
Module: ncu_salsa_rt4.scan_set
Creation date: 2026-02-01
Owner: Michał Durjasz
"""

import json
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, FK5
from astropy.time import Time

from .scan import Scan
from .scan_merged import MergedScan


class ScanSet:
    def __init__(
        self,
        archive_filename: str,
        on_off: bool = False,
        debug: bool = False,
        use_optimized_methods: bool = True,
        use_multithreaded_utils: bool = False,
    ):
        self.isOnOff = on_off
        self.debug = debug
        self.use_optimized_methods = use_optimized_methods
        self.use_multithreaded_utils = use_multithreaded_utils

        self.archive_directory = os.path.dirname(archive_filename)
        self.archive_filename = archive_filename

        self.__load_data(self.archive_filename)

    def __load_data(self, archive_filename: str):
        # Keep temporary files available throughout processing.
        with TemporaryDirectory(prefix="ncu_salsa_rt4_") as tmp_dir:
            scan_filenames = self.__unpack_archive(
                archive_filename, tmp_dir
            )

            self.scans = self.read_scans_from_filenames(
                scan_filenames
            )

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
        with tarfile.open(archive_filename, "r:bz2") as archive:
            members = [
                member
                for member in archive.getmembers()
                if member.isfile()
            ]

            if not members:
                raise ValueError(
                    f"Archive contains no scan files: {archive_filename}"
                )

            if len(members) % 2 != 0:
                raise ValueError(
                    f"Expected an even number of scans, "
                    f"got {len(members)} in {archive_filename}"
                )

            archive.extractall(
                path=tmp_dir,
                members=members,
                filter="data",
            )

            return [
                os.path.join(tmp_dir, member.name)
                for member in members
            ]

    def read_scans_from_filenames(self, list_of_filenames):
        return [
            Scan(filename, self.isOnOff)
            for filename in list_of_filenames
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
        # Calculate source position for this scan's epoch.
        frame_now = FK5(
            equinox=Time(f"J{scan.decimalyear}", format="jyear_str")
        )

        source_JNOW = source_J2000.transform_to(frame_now)

        source_JNOW_RA = source_JNOW.ra.degree
        source_JNOW_DEC = source_JNOW.dec.degree

        # Signal processing
        if self.use_optimized_methods:
            scan.correct_auto_optimized()
        else:
            scan.correct_auto()

        scan.hanning_smooth()

        scan.doppset(
            source_JNOW_RA,
            source_JNOW_DEC,
            latitude_deg,
            longitude_deg,
            height_m_asl,
        )

        if debug:
            print(
                f"-----> scan {i + 1}: line rotated by "
                f"{scan.fcBBC[0]:4.3f} channels"
            )

        scan.do_statistics()
        scan.scale_tsys_to_mK()
        scan.perform_fourier_transform()
        scan.calibrate_in_tsys()

        return scan

    def proceed_scans(self):
        no_of_scans = len(self.scans)

        with ThreadPoolExecutor() as executor:
            results = list(
                executor.map(
                    self._process_single_scan,
                    self.scans,
                    [self.source_J2000] * no_of_scans,
                    [self.latitude_deg] * no_of_scans,
                    [self.longitude_deg] * no_of_scans,
                    [self.height_m_asl] * no_of_scans,
                    [self.debug] * no_of_scans,
                    range(no_of_scans),
                )
            )

        return results

    def proceed_scans_sequential(self):
        for i, scan in enumerate(self.scans):
            self.scans[i] = self._process_single_scan(
                scan,
                self.source_J2000,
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
        dictionaries = []

        for scan_single in self.scans:
            scan_dictionary = {}

            for bbc_index, spectrum in enumerate(
                scan_single.spectr_bbc_final
            ):
                scan_dictionary[
                    f"bbc_{bbc_index + 1}"
                ] = spectrum.tolist()

            dictionaries.append(scan_dictionary)

        with open(filename, "w", encoding="utf-8") as json_file:
            json.dump(
                dictionaries,
                json_file,
                indent=4,
            )
