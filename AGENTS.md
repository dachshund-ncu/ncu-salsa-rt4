# NCU SALSA RT4 maintainer notes

## Phase 1 audit baseline

The Phase 1 audit covered SALSA `0.1.4` at commit `401ff26360ce2358d5ebc1b7147a6e92bcafdb09`. Findings below describe that revision. The sibling SSDDR checkout used for compatibility review was at `c44cf546474b50a7046ab2fc8a2011c7e494dffd` and pinned that SALSA revision. Treat observed behavior as a regression reference. Scientific validity requires independent evidence.

The existing suite ran with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider` on Fedora 44 x86-64, CPython 3.11.18, using cached IERS B and JPL DE430. It passed **13 tests in 86.42 seconds with 24 warnings** from divide-by-zero and invalid divide/cast in optimized ACF preprocessing. Archive tests cover loading and approximate legacy/optimized agreement on final per-scan spectra. FITS tests cover headers, shapes, zeroed edges, sorting, flagging, path and stream parity, and light-curve length. Timing and ISO timestamp tests mainly print diagnostics. Independent science goldens, lower-half FFT selection, on-off reduction, malformed input, recovery, slicing and mismatched grids remain uncovered in this suite. SSDDR has separate observational and overlapping-load checks that Phase 1 reviewed without running. [Raw processing tests](tests/test_data_processing.py#L8) · [Archive loading tests](tests/test_file_loading.py#L7) · [FITS loading tests](tests/test_fits_file_loading.py#L14) · [FITS light-curve test](tests/test_fits_files_processing.py#L7) · [SSDDR integration tests](../simpleSingleDishDataReductor/tests/integration/test_reduction_pipeline.py#L743)

## Architecture and public contracts

- **Raw observations.** The package exports `ScanSet`, `FitsSpectrum` and `FitsCube`. `ScanSet(archive_filename, on_off=False, debug=False, use_optimized_methods=True, use_multithreaded_utils=False)` takes a filesystem path and eagerly completes reduction. It extracts regular members from a bzip2 tar archive into a per-load `TemporaryDirectory` using the `data` filter, requires a nonzero even member count, and retains archive order. `Scan` parses fixed-position text headers and four blocks of 4,097 ACF values. In order, the scan stages apply scalar or optimized Van Vleck correction, a Hanning window, Doppler rotation, statistics, temperature scaling, FFT and temperature calibration. `MergedScan` holds each adjacent-pair difference. The JSON method writes per-scan samples under `bbc_1` through `bbc_4`. [Exports](ncu_salsa_rt4/__init__.py#L1) · [Archive lifecycle](ncu_salsa_rt4/scan_set.py#L22) · [Parser](ncu_salsa_rt4/scan.py#L48) · [Stage order](ncu_salsa_rt4/scan_set.py#L151) · [Pairing and JSON](ncu_salsa_rt4/scan_set.py#L233)
- **SSDDR compatibility.** Preserve the constructor and defaults, ordered `scans` and `mergedScans`, `noOfScans`, observation MJD and the exposed metadata. SSDDR reads `NNch`, `rest`, `bw`, `vlsr`, `tsys`, pointing, sexagesimal coordinates, BBC IDs, and both astronomical correction terms. It edits writable `MergedScan.pols` rows in place and restores them from the independent `backupPols` copy. Pair `tsys` aliases the constituent scans’ arrays. Processing methods mutate their inputs and require stage order. Reprocessing an existing scan can repeat the LO shift and temperature scaling. Preserve pair shape, ordering, sign and timestamp semantics. SSDDR’s tests also instrument the private extraction and per-scan methods. [Pair representation](ncu_salsa_rt4/scan_merged.py#L13) · [SSDDR dependency pin](../simpleSingleDishDataReductor/pyproject.toml#L36) · [Observation adapter](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py#L18) · [Pair edits](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/dataClass.py#L449) · [FITS export metadata](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py#L107)
- **Reduced FITS.** `FitsSpectrum` eagerly reads HDU 1 from a string path, seekable binary stream, or Werkzeug `FileStorage`. It exposes mutable polarization/velocity arrays and string-valued `get_header_data()`. Its DataFrame columns are `Velocity, I, LHC, RHC, V`. Integrated flux uses exclusive one-based bounds and returns `[MJD, I, V, LHC, RHC]`. `FitsCube` loads a catalog or an explicit input list, filters string paths against the catalog’s `flagged_obs.dat`, and sorts by ascending MJD. Its spectral matrix is shaped `(channels, epochs)`, and `get_vel_array()` returns the first spectrum’s live array. Preserve documented input forms and established result schemas. [Spectrum inputs](ncu_salsa_rt4/fits_spectrum.py#L16) · [Spectrum analysis](ncu_salsa_rt4/fits_spectrum.py#L204) · [Cube loading and shape](ncu_salsa_rt4/fits_cube.py#L14)

## Dependency assessment

Python is declared as `>=3.11`, with setuptools `>=61` for builds. Runtime declarations are unpinned, Astropy is listed twice, and the local `uv.lock` is ignored. The following versions are from the audited environment. [Dependency declarations](pyproject.toml#L8) · [Lockfile ignore rule](.gitignore#L209)

| Dependency | Role and constraints |
|---|---|
| NumPy 2.4.2 | Core array, FFT, polynomial, statistics and integration implementation. Native extensions and BLAS/LAPACK via the installed wheel. FITS integration uses `np.trapezoid`, introduced in NumPy 2.0. |
| Astropy 7.2.0 | Essential for UTC times, coordinates, frames and units in raw reduction, and timestamps in FITS. Native extensions and PyERFA 2.0.1.5. Packaged and cached Earth-orientation and leap-second data can affect results. |
| barycorrpy 0.4.4 | Essential to the existing raw correction. Import loads or downloads IERS B and changes process-wide Astropy configuration. The calculation uses DE430 via jplephem 2.24, with native numerical dependencies underneath. The SALSA path supplies coordinates directly and avoids catalogue queries. |
| mpmath 1.4.0 | Pure-Python `nint` in the legacy ACF path, eagerly imported. Rounding overlaps with NumPy and needs boundary comparisons before consolidation. |
| fitsio 1.4.2 | Native CFITSIO wrapper used for local FITS reading. Astropy FITS overlaps in capability and is used by SSDDR for export. |
| Pandas 3.0.5 | Native-extension package used for DataFrame outputs in the two FITS modules. Feature-specific but eagerly loaded. |
| Werkzeug 3.1.8 | FITS input annotation and test fixture. Runtime input handling uses stream attributes. Python package with transitive MarkupSafe. Flask itself is outside SALSA’s runtime dependencies. |
| pytest 9.0.2, pandas-stubs 3.0.5.260730, validators 0.35.0 | Test-only, typing-only and unused respectively in the audited code. |
| SciPy 1.17.1 | Native numerical stack with BLAS/LAPACK, pulled in by barycorrpy. SALSA has no direct SciPy import. |

[Raw imports](ncu_salsa_rt4/scan.py#L9) · [FITS imports](ncu_salsa_rt4/fits_spectrum.py#L6) · [Cube imports](ncu_salsa_rt4/fits_cube.py#L1) · [NumPy integration API](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html)

## Scientific invariants

- **ACF and precision.** Preserve BBC 4 indices `1312:1315` copied from index `1311`, the tail mean at `3857:`, rounded sample multiple, truncated `Nmax`, bias subtraction, zero-lag normalization, Van Vleck branches at `bias0 = 1e-5`, and the cosine-squared window. Raw spectra use primarily float64, discrete quantities such as `Nmax` use int64, and the FFT input is complex128. The optimized path zeroes nonfinite correction results. The legacy path substitutes zero for undefined correction branches. [BBC 4 replacement](ncu_salsa_rt4/scan.py#L88) · [ACF preprocessing](ncu_salsa_rt4/scan.py#L305) · [Window](ncu_salsa_rt4/scan.py#L424) · [Van Vleck branches](ncu_salsa_rt4/scan.py#L667)
- **Frames and corrections.** Parse UTC with fractional seconds truncated to integer microseconds. Preserve signed-zero declination. Astropy derives JD, MJD and decimal year. The LSR calculation uses the first raw pointing in FK5 J2000, precessed to each scan’s equinox, and projects the 20 km/s FK5/B1900 solar apex at 18h, +30°. The barycentric call uses each scan’s own RA × 15 and DEC and passes `epoch=2000`. It converts m/s to km/s. The site constants are longitude 18.56406°, latitude 53.09546°, height 133.61 m. `Vdop = baryvel + lsrvel` and `fsky = rest × (1 − (vlsr − Vdop)/c)` with `c = 299792.458 km/s`. [Metadata and time](ncu_salsa_rt4/scan.py#L109) · [Site and source frames](ncu_salsa_rt4/scan_set.py#L111) · [Correction calls](ncu_salsa_rt4/scan.py#L462) · [LSR projection](ncu_salsa_rt4/scan.py#L632)
- **Tuning and channel order.** Frequencies and bandwidth are in MHz on the raw path. Rest frequencies match templates by integer-part equality. The code subtracts `bw[0]/4` from `lo[0]` and uses that adjusted LO for all BBCs. Signed `fvideo` controls the channel estimate, its reversed velocity counterpart, and rotation to target channel 1024. Preserve the opposite signs in `v1024f` and `v1024v`, the fractional phase shift, conjugate reflection, and zero at FFT input index 4096. The real FFT selects its upper half for `fvideo > 0` and the lower half otherwise, returning a `(4, 4096)` array in reader order. [Tuning and phase](ncu_salsa_rt4/scan.py#L486) · [FFT half selection](ncu_salsa_rt4/scan.py#L582)
- **Temperature, pairs and folding.** Header `Tsys` is in K. Multiply by 1,000 for mK, substitute 1,000,000 mK for negatives, and preserve zero. NaN temperatures are unvalidated. Multiply FFT samples by the resulting per-BBC temperatures. Adjacent pairs use `(first_mK / 1000 − second_mK / 1000) / 2` in K and take the second scan’s MJD. Observation MJD is the mean of raw scan MJDs. SALSA keeps four BBC slots in file order and runs the same pair reduction for both mode flags. SSDDR explicitly selects one-based BBC slots and scans, subtracts baselines, folds frequency-switch residuals as `(first half − second half) / 2`, and keeps full on-off residuals. SSDDR builds an inclusive frequency grid about a relativistically shifted center using half or full bandwidth respectively. Its working radio velocity axis is `c × (1 − f/rest)` on the reversed frequency grid. [Temperature stages](ncu_salsa_rt4/scan.py#L561) · [Pair arithmetic](ncu_salsa_rt4/scan_merged.py#L59) · [Pair and observation MJD](ncu_salsa_rt4/scan_set.py#L233) · [SSDDR folding](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/numerics.py#L83) · [SSDDR grid](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py#L72)
- **FITS conventions.** Reverse HDU 1 `Pol 1` and `Pol 2` into LHC and RHC and zero 25 channels at each end. Use `I = (LHC + RHC)/2` and `V = (RHC − LHC)/2`. The reader uses `VSYS + DOPP_VTO` for the relativistic band center, `FREQ` in Hz, `FRQ_RANG` in MHz, and an increasing radio velocity axis. RMS uses `[25:300]` and `[-300:-25]` with denominator 549. FITS temperature is the mean of `TSYS1` and `TSYS2`, with a `TSYS` fallback. Observed input polarization columns were big-endian float32, computed I/V were float32, and velocity was float64. Sample units follow the input columns without conversion. [FITS implementation](ncu_salsa_rt4/fits_spectrum.py#L60)

## Web readiness and prioritized risks

Source inspection found fresh spectral arrays and extraction directories for independent observations, with no SALSA module-level observation store or working-directory change. Temporary archive cleanup is context-managed through normal exception unwinding. `Scan.fname` points into the removed directory after construction. A live observation remains mutable, and external astronomy state and cache resources are shared. Thread safety, process safety, worker preload, and behavior under concurrent cache access remain unverified. [Raw loading and threading](ncu_salsa_rt4/scan_set.py#L41) · [Pair ownership](ncu_salsa_rt4/scan_merged.py#L13)

| Severity and status | Finding and follow-up |
|---|---|
| Critical · Confirmed | `FitsCube` silently averages same-length spectra on different velocity grids and reuses a single channel index for light curves. The bundled Cep A and `g30p398` files reproduced the incompatible-grid mean. Define and validate a common-grid contract. [Cube operations](ncu_salsa_rt4/fits_cube.py#L99) |
| Critical · Confirmed behavior, scientific impact unmeasured | Cached IERS B ended at MJD 61031. The February 2026 scans at about MJD 61096–61097 use endpoint values for polar motion and pole offsets in barycorrpy 0.4.4’s `PINT_erfautils.gcrs_posvel_from_itrf`. SALSA discards the correction call’s diagnostics. Quantify the effect against data covering these epochs and define coverage/status handling. [Correction call](ncu_salsa_rt4/scan.py#L462) |
| Critical · Confirmed validation gap, wrong pairing unobserved | Pairing trusts archive order without checking member-name uniqueness, source, phase, tuning or scan IDs. Bundled member names were sorted and unique. Verify the instrument’s pairing metadata before imposing new checks. [Extraction](ncu_salsa_rt4/scan_set.py#L71) · [Pairing](ncu_salsa_rt4/scan_set.py#L233) |
| High · Confirmed | Even the FITS-only package import raised `URLError` with an empty offline Astropy cache. barycorrpy 0.4.4’s `PINT_erfautils` loads or downloads IERS B at import, sets `iers.conf.auto_max_age = 15`, and assigns an IERS table. DE430 is required at correction time. Define explicit initialization and verify startup with cold and warm caches. [Package imports](ncu_salsa_rt4/__init__.py#L1) · [Astronomy cache behavior](https://docs.astropy.org/en/stable/utils/data.html) |
| High · Confirmed source behavior | Missing scan files raise `SystemExit`, which can terminate a worker depending on the runner. Scan reads use `r+` and manual closure. Establish a recoverable load exception and verify cleanup and reuse after failure. [Scan open and error path](ncu_salsa_rt4/scan.py#L48) |
| High · Confirmed architecture, deployment impact unmeasured | Constructors block on disk and computation. Raw loads retain intermediates and lack project-level input resource limits. FITS streams are rewound, copied in full, left open at EOF, and their temporary copies rely on `__del__`. The FITS HDU is read without a FITS context manager. Measure resource use and define ownership before choosing server limits. Default JSON output can overwrite a shared relative path. FITS flags can come from the working directory even for explicit file lists. [Raw load](ncu_salsa_rt4/scan_set.py#L41) · [JSON output](ncu_salsa_rt4/scan_set.py#L247) · [FITS temp file](ncu_salsa_rt4/fits_spectrum.py#L38) · [Flag catalog](ncu_salsa_rt4/fits_cube.py#L59) |
| Medium · Confirmed | Optimized and scalar ACF differ at exact `r0 = 0.3`, `r0 = 0.9`, and high-bias `autof = +0.5`. Eager arithmetic within `np.where` produces the observed warnings. Capture mode-specific boundary results before consolidating the paths. [Legacy branch](ncu_salsa_rt4/scan.py#L667) · [Optimized branch](ncu_salsa_rt4/scan.py#L718) |
| Medium · Confirmed | Cube slicing calls a removed constructor keyword and attempts to mutate reversed tuple bounds. Stream-backed spectrum slicing deep-copies a temporary handle and raises `TypeError`. An empty cube returns a scalar-shaped matrix. Define slicing ownership and empty-result contracts. [Cube slice](ncu_salsa_rt4/fits_cube.py#L150) · [Spectrum slice](ncu_salsa_rt4/fits_spectrum.py#L224) · [Empty matrix branch](ncu_salsa_rt4/fits_cube.py#L80) |
| Medium · Confirmed | Dependency declarations include duplicate Astropy, test/typing dependencies and unused validators. FITS integration requires NumPy 2.0 or later, a floor absent from the declaration. Review dependency boundaries after capturing baselines. [Declarations](pyproject.toml#L9) · [FITS integration](ncu_salsa_rt4/fits_spectrum.py#L211) |
| Low · Confirmed | `MergedScan.fit_cheby` actually uses `np.polyfit` and `np.polyval`. Clarify the established polynomial behavior while retaining the callable name for existing clients. [Baseline method](ncu_salsa_rt4/scan_merged.py#L20) |

**Open scientific questions.** The barycorrpy epoch argument is documented as Julian date 2451545.0 for J2000. SALSA passes 2000, and the affected motion terms use zero defaults on this path. No velocity bias was established. Validate the first-scan LSR pointing, integer-MHz rest matching, shared LO and quarter-band shift, and negative-temperature fallback against independent instrument records or a trusted reduction. These questions do not justify changing the Phase 1 reference outputs. [Correction and tuning](ncu_salsa_rt4/scan.py#L462) · [Temperature fallback](ncu_salsa_rt4/scan.py#L572)

## Recommended Phase 2 numerical regression scope

| Dataset | Purpose |
|---|---|
| [`g30p398_20160517.tar.bz2`](tests/data/archives/g30p398_20160517.tar.bz2) | Frequency-switch primary reference. 30 scans, 15 pairs, both bias regimes and one zeroed BBC spectrum. Capture 4,096-channel SALSA pairs and 2,048-channel SSDDR folded residuals. |
| [SSDDR `g111p25_20170318.tar.bz2`](../simpleSingleDishDataReductor/tests/sample_data_k/g111p25_20170318.tar.bz2) | On-off reference. 40 scans, 20 pairs, 22,235.080 MHz rest frequency and 8 MHz bandwidth. Capture full 4,096-channel downstream residuals. |
| [`g23p207_20180120.tar.bz2`](tests/data/archives/g23p207_20180120.tar.bz2) and [`g32p74_20260226.tar.bz2`](tests/data/archives/g32p74_20260226.tar.bz2) | Zero and negative-fallback temperatures in BBC 3 for the former. Signed-zero declination, rest-frequency matching, zeroed BBC and astronomy coverage sensitivity for the latter. |
| [Cep A FITS series and `g30p398_57525988.fits`](tests/data/fits_files) | Orientation, Stokes, RMS, radio velocities, integrated flux and light curves. Use the same-grid Cep A AVR subset for time series. Use the mixed-source pair to exercise grid incompatibility. Historical FITS products need provenance before use as raw-to-final goldens. |

Record fixture and astronomy-resource hashes and dependency versions. Capture member order, parsed metadata, ACF intermediates, astronomical terms, tuning and rotation, selected FFT half, calibrated scan values and pair arrays with MJD and temperature. At the SSDDR boundary capture selected slots and pairs, baseline residuals, fold and axis conventions, and FITS row orientation. Compare IDs, shapes, branch choices and invalid masks exactly, with quantity-specific floating-point tolerances. All 400 tracked raw scans exercised positive `fvideo`, so add isolated fixtures for negative and zero `fvideo` as well as exact ACF thresholds and malformed or degenerate data. Keep behavior goldens distinct from independently validated scientific expectations. [Fixture discovery](tests/data/__init__.py#L4) · [SSDDR reference cases](../simpleSingleDishDataReductor/tests/integration/test_reduction_pipeline.py#L23)

## Phase 2 regression baseline

The reference manifest records SALSA and SSDDR commits, CPython 3.11.18 on Fedora 44 x86-64, exact dependency versions, SHA-256 for each input and output, resource URLs, the astronomy configuration and the full `ScanSet` options. All captures use the unchanged SALSA source and sequential processing. The 12 compressed NPZ files total 63,767,791 bytes. Existing observations supply the inputs directly. [Manifest](tests/data/regression/manifest.json) · [Capture command](tests/regression/generate.py)

| Reference files | Coverage |
|---|---|
| `{frequency_switch,on_off,temperature,astronomy}_{scalar,optimized}.npz` | All 120 scans and 60 adjacent pairs per ACF path. Archive order, pair members, source and BBC metadata, times, ACF statistics, temperatures, velocity terms, Doppler tuning and phase, FFT half selection, and full calibrated and paired arrays. Nine representative raw scans per path retain complete parsed, corrected, windowed, rotated and transformed arrays, including the selected FFT half before calibration. The temperature case includes representative scans with zero and negative header values. |
| `{frequency_switch,on_off}_ssddr.npz` | The pinned SSDDR observation adapter and baseline/fold implementation process the first two pairs in BBC slots 3 and 2. Checks cover 2,048-channel frequency-switch and 4,096-channel on-off residuals, frequency and radio velocity axes, a two-pair mean and time/temperature diagnostics. The harness reads the verified sibling source files without writing to that checkout. |
| `fits.npz` | Fourteen Cep A FITS observations and the `g30p398` observation. Covers paths, named `BytesIO` streams and Werkzeug `FileStorage`, headers, timestamps, temperatures, reversal and zeroed edges, Stokes, frequency and velocity, RMS and integrals. Cube goldens use the 13 compatible Cep A AVR epochs and cover timing, light curves, mean and channel-by-epoch matrices. |
| `van_vleck_edges.npz` | Mode-specific characterization at and adjacent to the `r0`, bias and `±0.5` ACF thresholds, including nonfinite inputs. Companion checks cover a nonfinite tail during preprocessing, signed-zero declination, zero and negative temperatures, and the closed-form FFT of a rotated two-lag ACF for positive, negative and zero `fvideo`. |

### Astronomy and external fixtures

- The fixtures include the exact Phase 1 cached IERS A, cached IERS B and Bulletin C 72 leap seconds, plus the bundled IERS B used by Astropy's `IERS_Auto` merge. The harness verifies the decompressed bytes, recreates the UT1 merge, pins the separate barycorrpy polar-motion table, and seeds an isolated Astropy cache with downloads disabled. The resulting barycentric and LSR values were identical to the Phase 1 warm-cache path for all 120 raw scans. Bundled IERS B is from `astropy-iers-data==0.2026.2.23.0.48.33`. [IERS resource catalog](https://datacenter.iers.org/eop.php) · [Fixture setup](tests/regression/environment.py#L61)
- DE430 is obtained separately. Use the existing Astropy cached copy or set `SALSA_DE430_FILE` to a local copy of `de430.bsp`. The harness requires the 119,741,440-byte kernel with SHA-256 `6e1b277c5f07135a84950604b83e56b736be696a7f3560bcddb1d4aeb944fca1`. The Phase 1 file also matches NAIF’s published MD5. To prepare an empty cache, retrieve the kernel once and verify the SHA-256 before running offline. [DE430 download](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de430.bsp) · [NAIF checksum list](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/aa_checksums.txt)
- The default sibling location is `../simpleSingleDishDataReductor`. Set `SALSA_SSDDR_ROOT` to use another checkout at the recorded revision. The two on-off tests and two SSDDR boundary checks skip if their sibling inputs are absent. A full reference capture requires every listed input. [SSDDR pin and hashes](tests/data/regression/manifest.json)

### Tolerances, discrepancies and known defects

Names, identifiers, shapes, dtypes, ordering, branch selection, input ACF samples, header temperatures, and nonfinite masks and signs are checked exactly. Astronomy terms and axes use absolute tolerances of `1e-9 km/s` and `1e-10 MHz`. JD/MJD use `5e-10 day`, decimal year uses `5e-12 year`, and sky-coordinate arrays use `1e-11 degree`. Normalized ACF values use relative `3e-13` and absolute `2e-14`. Uncalibrated FFTs use relative `3e-12` and absolute `2e-12`. Calibration scales the absolute floor to `2e-6 mK` for raw spectra and `2e-9 K` for pairs and downstream residuals. FITS amplitude and aggregate estimates use relative `3e-7` and absolute `2e-8` in the output quantity's units, alongside exact polarization reversal and edge checks. The floors account for floating-point rounding near zero and the 1,000 K calibration fallback. The relative terms account for float64 FFT/baseline arithmetic and the few float32 rounding steps in FITS processing. The frequency floor is tens of float64 ULPs at these rest frequencies and is far below the smallest covered channel spacing. Repeated captures were identical on the reference host. Cross-platform repeatability remains unmeasured. [Executable tolerance policy](tests/regression/checks.py#L7)

Across the captured ACFs, the largest scalar/optimized difference was `4.66e-10` in the discarded index-zero sample of temperature scan 20, BBC 1, about one float64 ULP at its magnitude. The modes produced identical calibrated and paired arrays in the four observations. Exact Van Vleck boundary cases do differ, so the suite preserves separate numeric goldens. The temperature case also preserves extreme historical outputs of about `1.19e12 mK` in one raw channel and `5.91e8 K` in absolute value in one paired channel. These values characterize the implementation and need scientific review. The mixed-grid FITS mean and light-curve checks are explicit expected failures and omit mixed-grid goldens. The February 2026 reference preserves the IERS B endpoint behavior, whose scientific impact still needs independent validation. Malformed loads and cleanup, FITS slicing and legacy `TSYS` fallback, broader observational sideband coverage, and deployment concurrency remain outside this baseline. [Threshold and edge tests](tests/regression/test_edges.py) · [Incompatible-grid tests](tests/regression/test_fits.py#L31)

### Running and regenerating

From the SALSA repository root with the recorded environment and prepared resources, run the regression suite or the full repository suite.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/regression
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider
```

An ordinary test run only reads the checked-in references. To reproduce them explicitly, keep the production sources at the recorded SALSA revision, use the manifest versions and pinned SSDDR checkout, and generate candidates into a new directory. Compare every candidate SHA-256 against the manifest before considering any baseline update.

```sh
capture_dir=$(mktemp -d)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m tests.regression.generate --output "$capture_dir"
```

Verification on the reference host gave 18 passed and two expected failures in 14.60 seconds from an empty Astropy cache with downloads disabled and the verified local kernel supplied. The full suite gave 31 passed and two expected failures in 100.36 seconds. The optimized ACF path still emits the documented divide and cast warnings. All regenerated NPZ files matched the manifest hashes byte for byte. Tests establish repeatability against the recorded implementation. Scientific correctness still requires an independent reduction or instrument reference.

## Phase 3 astronomy resource lifecycle

Measured on CPython 3.11.18 with Astropy 7.2.0, barycorrpy 0.4.4 and the Phase 2 dependency versions. The probes used fresh processes and isolated temporary Astropy cache and configuration directories. The prepared runs seeded checksum-verified Phase 2 resources and denied writes to the cache as an unprivileged user. The live cold-import probe fetched only into a temporary cache. The normal cache supplied the existing DE430 bytes by read only. [Lifecycle probe](tests/astronomy_probe.py) · [Diagnostic tests](tests/test_astronomy_lifecycle.py)

| Stage or resource | Observed behavior and implementation |
|---|---|
| Astropy and package import | Plain `import astropy` took 0.08–0.15 s in the sampled processes. SALSA eagerly imports `scan_set` and `scan` before exposing the FITS classes. barycorrpy imports `PINT_erfautils`, sets `iers.conf.auto_max_age` from 30 to 15 days, and calls `download_file(IERS_B_URL, cache=True)` unconditionally. It stores the parsed table in `IERS_B.iers_table`, `IERS.iers_table` and its own `iers_tab`. The age setting changes even when import fails. |
| Raw archive initialization | Extraction, parsing UTC headers and building FK5 positions precede the per-scan correction. The probe traced the first A, leap and DE430 opens to the first `Scan.doppset` call, after those setup stages. Explicit station coordinates and sky position bypass site and catalogue lookup. barycorrpy's `JDUTC_to_JDTDB` calls Astropy `Time.tdb` and `Time.tt`. The older barycorrpy leap downloader remains in the dependency but is outside this path. |
| Leap seconds | Astropy's first relevant time-scale conversion runs `_check_leapsec` and `LeapSeconds.auto_open` and can update the process-wide ERFA table. The prepared first raw load read the bundled table and cached Bulletin C 72. With the auxiliary cache entries missing and automatic lookup enabled, it attempted IERS and IANA sources. The repeat load reused the initialized state. The observed ERFA last effective leap remained January 2017. |
| IERS A and B in scan processing | `PINT_erfautils.gcrs_posvel_from_itrf` gets UT1 via Astropy `Time.ut1` and its Earth-orientation state, normally `IERS_Auto`. `IERS_Auto` merges A and B columns and consults `IERS_B.open()`, which can reuse the class table populated by barycorrpy. PINT separately interpolates polar motion and pole offsets from its import-time `iers_tab` with `np.interp`. It holds endpoint values outside coverage. Updating a cache file after import alone leaves that module reference in place. |
| JPL DE430 | barycorrpy supplies the explicit `de430` name for one Earth state and three Sun/Jupiter/Saturn positions per scan. Astropy `_get_body_barycentric_posvel` opens and closes an explicit non-default kernel for each call. The process default remained `builtin` with no resident SPK. The warm URL cache saved HTTP transfers but still gave 80 SPK file opens for a 20-scan archive on each load. |
| FITS and cache access | After package import, the sampled FITS read used header UTC/MJD and touched none of the astronomy files. It worked with just IERS B available for the import. Astropy `download_file(cache=True)` looks for hit bytes under the URL key before checking `allow_internet`. A prepared read-only cache works for hits. Miss, refresh and cache-clear paths can require writes. The probe observed permission warnings when a refresh path tried to clear a read-only cache. |

[SALSA exports](ncu_salsa_rt4/__init__.py#L1) · [Scan initialization](ncu_salsa_rt4/scan_set.py#L41) · [Per-scan correction](ncu_salsa_rt4/scan.py#L462) · [FITS time conversion](ncu_salsa_rt4/fits_spectrum.py#L85) · [Astropy IERS guidance](https://docs.astropy.org/en/stable/utils/iers.html) · [Astropy download cache](https://docs.astropy.org/en/stable/utils/data.html)

### Cold and warm cache results

Wall times are indicative single-run stage measurements on the reference host. Package import was timed after the Astropy imports used by the probe. Raw loads include extraction and reduction of the 20-scan February 26 archive.

| Isolated case | Result |
|---|---|
| Empty cache, live networking | Package import succeeded in 1.10 s with a request for IERS B at Paris Observatory. The subsequent FITS read took about 1.5 ms with no further request. |
| Empty cache, offline | Package import raised `URLError` at IERS B in 0.023 s. A FITS entry point in the still-empty cache raised the same error in about 1 ms. The guarded online-path probe reached socket name resolution. The offline case made no socket calls. |
| Missing DE430, A/B and leap data present | Adding IERS B after failed import let the same process import successfully in 0.54 s. FITS then worked in 1.4 ms. Raw loading read A and leap data and raised `URLError` at the first DE430 lookup in 0.57 s. Adding the kernel let the same process load all 20 scans in 0.53 s. Recovery here exercised missing files. Stale already-initialized tables require different handling. |
| Complete read-only cache, offline | Import 0.54 s, FITS 1.5 ms, first raw 0.75 s, repeated raw 0.56 s. Both raw loads succeeded with zero misses and zero socket calls. Only the first loaded the IERS A and leap tables. |
| IERS B and DE430 only, offline | With automatic lookup enabled, Astropy attempted leap-second sources, IERS A and its mirror, then fell back to the bundled A table. The first and repeated raw calls took 0.66 s and 0.57 s and failed with `ValueError` on stale predictive data. With `auto_download=False`, it selected the bundled table immediately and failed the same 15-day age check in 0.51 s and 0.34 s. |

### February 2026 IERS coverage experiment

The covering input was the official IERS Earth Orientation Centre C04 operational table served on 2026-12-06. Its header identifies the IERS 20 C04 0h UTC ITRF2020 format. It covered MJD 37665–61349 and had SHA-256 `88b4cf0cc62f210f1ced66a80c35a1039ee8ce20d32f487b101cab425a54dc44`. The included three-row excerpt preserves the bracketing MJD 61096–61098 values for replay. Its SHA-256 is `3890acad40aa4394e0d6c8ebbe47d725a86ca3ac27d748eb9a6fc384261c4e38`. The Phase 2 PINT table ended at MJD 61031. The February 26 control passed the existing optimized golden. The February 25 companion was reduced under the same Phase 2 resources before comparison. Its archive SHA-256 is `95a22444dd91c7a2e5ec323fffbeb6593af3e2b9a92f0f0400a5776087b26b2a`. [Official C04 data](https://datacenter.iers.org/products/eop/long-term/c04_operational/) · [Replay input](tests/data/astronomy/c04-2026-feb25-27.txt) · [Phase 2 manifest](tests/data/regression/manifest.json)

The experiment varied PINT polar motion and pole offsets, Astropy UT1, and both together, with the same observations, DE430, leap seconds, SALSA and dependencies. At these scan epochs the control and covering UT1 inputs were identical. The UT1-only run produced zero measured changes, and changing both matched the polar-only run. The table gives maximum absolute differences over all scans, BBCs and applicable spectral channels.

| Quantity | February 25, MJD 61096.30866–61096.31682 | February 26, MJD 61097.23795–61097.24611 |
|---|---:|---:|
| Barycentric correction, m/s | 1.1423 × 10⁻⁴ | 8.7603 × 10⁻⁵ |
| Solar LSR correction, m/s | 0 | 0 |
| Combined Doppler correction, m/s | 1.1423 × 10⁻⁴ | 8.7603 × 10⁻⁵ |
| Sky and video frequency, Hz | 0.0025411 | 0.0019481 |
| Fractional spectral rotation `fc`, channels | 2.6021 × 10⁻⁶ | 1.9949 × 10⁻⁶ |
| Phase increment `fr`, rad per lag | 1.9958 × 10⁻⁹ | 1.5301 × 10⁻⁹ |
| Calibrated per-scan spectrum, mK | 0.09919 | 0.07118 |
| Merged spectrum, K | 2.5089 × 10⁻⁶ | 1.1059 × 10⁻⁵ |

Barycentric and sky-frequency deltas were negative on both dates. Neither integer channel estimate changed. The raw spacing in each BBC is 976.5625 Hz, equivalent to 43.9027 m/s at the rest frequency. The largest displacement was about 2.60 millionths of a channel. These are resource-induced differences in the unchanged implementation. They exceed some of the frozen numerical regression tolerances while remaining small relative to channel spacing for these two observations. Other directions, epochs and sensitivity requirements remain untested. This comparison does not independently validate the SALSA velocity convention, epoch argument, or data accuracy. [Replay calculation](tests/astronomy_probe.py)

### Proposed offline worker contract

1. An explicit preparation step owned by deployment builds a versioned resource bundle, verifies bytes and date coverage, primes exact cache keys, and records the resource and package versions. Retain the Phase 2 bundle for historical reproducibility. Use a coverage policy covering both Astropy UT1 and PINT's separate Earth-orientation data.
2. Before importing current SALSA, select the prepared cache and deny internet access. Select an explicit Earth-orientation and leap-second policy at startup. With `auto_download=False`, Astropy selects its packaged A table unless an explicit table is installed. Disabling downloads alone leaves predictive-age checks active. Keep config and table selection fixed for the worker lifetime.
3. Start raw-worker readiness with a representative offline reduction using the intended table policy. Treat missing, corrupt and out-of-coverage resources as startup or readiness failures with resource-specific messages. Use a read-only prepared cache and a separate writable working area for extracted archives and uploads. Roll resource updates through new workers so already-loaded tables remain tied to their recorded bundle.
4. A future module boundary should let FITS-only workers import without barycorrpy and should put raw astronomy initialization behind an explicit startup entry point. Investigate per-worker DE430 handle ownership and reuse separately. Fork/preload behavior, thread safety, concurrency and resource sharing across worker models remain unverified.

Replay with the prepared Phase 2 kernel from the repository root. The lifecycle diagnostics run each case in a fresh subprocess. Only the explicitly named `cold-online` probe permits networking.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m tests.astronomy_probe compare tests/data/astronomy/c04-2026-feb25-27.txt
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m tests.astronomy_probe lifecycle prepared
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/regression tests/test_astronomy_lifecycle.py
```

Verification before the investigation gave 18 passed and two expected failures in 14.38 s. Afterward, the same Phase 2 suite and three new diagnostics gave 21 passed and two expected failures in 19.64 s. The expected failures remain the mixed-grid FITS checks. All 12 Phase 2 NPZ hashes matched the manifest, and the three-row excerpt reproduced the full C04 comparison.

## Phase 4 performance baseline

The benchmark uses the unchanged production tree at `bb3ccfffbbadfaeb376f59a2dcd5fb2123feaf6b`, which matches the Phase 2 production files at `401ff26360ce2358d5ebc1b7147a6e92bcafdb09`. The reference host was Fedora 44 x86-64, CPython 3.11.18, 31.2 GiB RAM and an Intel Core i5-11400F with six physical cores, 12 logical CPUs and all 12 available to the process. The CPU governor was `performance`. Native BLAS/OpenMP and related numerical thread limits were set to one. The existing scan executor could start up to 16 workers under Python's default. Temporary storage was tmpfs. The report records the full installed dependency versions, CPU and NumPy build data, native-thread environment, input checksums, and the frozen Phase 2 astronomy resource versions and hashes. [Phase 2 manifest](tests/data/regression/manifest.json) · [Benchmark runner](benchmarks/run.py)

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.run --reps 5 --profile-reps 3 --output benchmarks/results/phase4.json
```

The runner uses fresh offline processes for the five prepared-cache package imports, each raw case/mode, each FITS size, and sequential reuse. It rejects socket access in workers. The raw first-constructor sample follows astronomy preparation and precedes five uninstrumented steady-state samples. Preparation is reported separately. Stage profiles use three instrumented sequential loads in separate processes, with inclusive nested wall-time spans. FITS timings use pre-read payloads for streams and fresh wrappers per load. Very small FITS operations are batched. Known ACF warnings are suppressed for timing. The JSON includes every timing sample, median and range, process CPU time, throughput, memory, descriptor counts and instrumentation fingerprints. RSS measurements use Linux `/proc`, with resettable peak accounting. Archive and FITS timings use warm filesystem pages, so the timings do not estimate cold-storage or HTTP upload latency. Generated outputs live under the ignored `benchmarks/results/` directory. [Measurement helpers](benchmarks/metrics.py) · [Profile hooks](benchmarks/profile_raw.py) · [Workloads](benchmarks/workloads.py)

### Raw timing and stage attribution

Values are steady-state median seconds with the observed min–max range. The four measured inputs are `g32p74_20260226`, `g30p398_20160517`, SSDDR `g111p25_20170318`, and `g22p356_20131204` respectively. The SSDDR fixture needs the sibling checkout or `SALSA_SSDDR_ROOT`. Each raw scan has four BBCs, 4,097 input ACF samples per BBC, and 4,096 retained spectral channels per BBC.

| Scans and mode | Compressed / extracted MiB | Scalar sequential | Scalar threaded | Optimized sequential | Optimized threaded | Optimized sequential scans/s |
|---|---:|---:|---:|---:|---:|---:|
| 20, frequency-switch | 1.45 / 6.36 | 0.965 [0.962–0.997] | 1.009 [0.990–1.037] | 0.519 [0.509–0.521] | 0.535 [0.526–0.546] | 38.6 |
| 30, frequency-switch | 2.19 / 9.55 | 1.476 [1.466–1.503] | 1.521 [1.508–1.545] | 0.795 [0.793–0.801] | 0.810 [0.801–0.841] | 37.7 |
| 40, on-off | 2.97 / 12.73 | 1.941 [1.939–1.957] | 2.006 [1.947–2.013] | 1.084 [1.074–1.095] | 1.086 [1.077–1.109] | 36.9 |
| 60, frequency-switch | 4.44 / 19.09 | 3.025 [2.987–3.044] | 3.072 [3.052–3.136] | 1.661 [1.646–1.676] | 1.712 [1.646–1.986] | 36.1 |

Prepared-cache package import took **0.785 s** median [0.756–0.816], with 0.781 s median process CPU time. Separate per-process Phase 2 astronomy preparation and package setup took 1.26–1.35 s. First optimized sequential reductions after preparation took 0.525, 0.799, 1.087 and 1.660 s. Compared with scalar sequential, optimized sequential improved throughput by 1.79–1.86×. No threaded median improved on its sequential counterpart. For the optimized 60-scan case, threading used 1.918 s process CPU versus 1.649 s sequentially. The closest wall-time result was the optimized on-off case, where the observed ranges overlapped substantially. These results apply to the existing scan thread pool on this host. [Raw pipeline](ncu_salsa_rt4/scan_set.py#L41) · [Executor](ncu_salsa_rt4/scan_set.py#L200)

The table shows median instrumented stage time for the largest input. Substages overlap their parent stages.

| Stage | Scalar ms | Optimized ms |
|---|---:|---:|
| Full profiled load | 2,978 | 1,696 |
| Archive extraction | 899 | 879 |
| Read and parse scans including metadata | 252 | 250 |
| ACF text parsing within read and parse | 188 | 186 |
| Metadata and time initialization within read and parse | 24.2 | 23.9 |
| Observation source setup | 5.4 | 5.2 |
| Sky-coordinate transformations across stages | 77.3 | 73.1 |
| ACF preprocessing and Van Vleck correction | 1,328 | 90.7 |
| ACF windowing | 5.6 | 3.4 |
| Astronomical correction including LSR | 338 | 315 |
| Barycorrpy within astronomical correction | 208 | 196 |
| Solar LSR within astronomical correction | 125 | 122 |
| Doppler tuning and phase rotation | 35.3 | 27.5 |
| FFT and half selection | 28.6 | 25.8 |
| Temperature scaling / FFT temperature calibration | 0.14 / 0.89 | 0.14 / 0.82 |
| Scan pairing | 3.4 | 3.3 |

Extraction accounted for about 51–52% of optimized profiles across the four inputs. In the 60-scan profile, scan reads/parsing contributed about 15% and the astronomical correction about 19%. Scalar ACF preprocessing contributed about 45% of scalar time. The measured optimized windowing, FFT and temperature-calibration stages together were under 2%. [Extraction and parsing](ncu_salsa_rt4/scan_set.py#L71) · [Numerical stages](ncu_salsa_rt4/scan_set.py#L151)

The 60-scan optimized profile counted 240 DE430 opens and closes. SPK open and construction used 11.9 ms and file closes 0.67 ms. The full URL-cache lookup and open span used 38.8 ms, inclusive of those opens. Astropy's four body-state requests per scan took 93.2 ms inclusive. JPL segment evaluation, including first data mapping for an opened segment, took 32.1 ms within those calls. Time object initialization and scale conversion took 92.9 ms and 28.0 ms across their inclusive spans. FK5 frame setup took 89.4 ms and overlaps with science stages and time construction. Reopening identical kernel bytes is repeat work. Eliminating all measured lookup/open and close time would remove about 2.3% of this optimized profile before any other change. Astropy evaluates positions at each scan time. All inputs were distinct by UTC/RA/DEC except one duplicate tuple in the February 26 archive (19 distinct for 20 scans). Corrections are already shared across the four BBCs. The site and solar apex definitions are invariant, and the archive source is precessed for the first epoch in both observation setup and first-scan processing. Later precession and Earth/source velocity depend on epoch or pointing. [Barycentric and LSR calls](ncu_salsa_rt4/scan.py#L462) · [Source setup](ncu_salsa_rt4/scan_set.py#L111) · [Instrumented call boundaries](benchmarks/profile_raw.py)

### FITS timing and scaling

The base set consists of the 13 compatible Cep A AVR epochs. Scaling to 52 and 130 repeats those fixtures in order. All spectra have 2,048 channels and the same velocity grid. Median milliseconds below use pre-read payloads for stream inputs and warm filesystem paths.

| Cube spectra | Path construction | BytesIO construction | FileStorage construction | I matrix | Mean DataFrame | Integrated-flux array | Light-curve array |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.96 | 1.02 | 0.95 | 0.001 | 0.121 | 0.100 | 0.018 |
| 4 | 3.11 | 3.40 | 3.30 | 0.008 | 0.143 | 0.394 | 0.020 |
| 13 | 9.74 | 10.92 | 10.62 | 0.029 | 0.153 | 1.279 | 0.025 |
| 52, repeated | 38.35 | 42.39 | 41.72 | 0.129 | 0.304 | 5.338 | 0.048 |
| 130, repeated | 95.43 | 104.50 | 105.07 | 0.322 | 0.675 | 13.459 | 0.103 |

Single `FitsSpectrum` loads took 0.746 ms from a path, 0.808 ms from BytesIO and 0.843 ms from FileStorage. Header dictionary extraction took about 15 µs per spectrum. Single-spectrum DataFrame construction took about 67–75 µs, and `to_numpy()` took about 1.1 µs or 2.7–3.0 µs with an explicit copy. For 130 spectra, integrated-flux and light-curve DataFrames took 13.94 ms and 0.176 ms respectively. The 130-path cube sustained about 1,362 spectra/s with a 93.43–99.02 ms range, and the stream forms added about 9–10 ms. Cube construction and flux integration scaled approximately with the number of spectra. [FITS reader](ncu_salsa_rt4/fits_spectrum.py#L16) · [Cube calculations](ncu_salsa_rt4/fits_cube.py#L80)

### Memory and cleanup

- Prepared-cache import left **130.5 MiB RSS** median from a 25.4 MiB process starting point, with about 160 MiB peak. Astronomy-prepared raw workers were about 144 MiB before the first load. First optimized sequential peak/retained RSS was 175, 194, 213 and 251 MiB for 20, 30, 40 and 60 scans. The 60-scan threaded first load peaked at 260 MiB. The extracted 60-scan files used 19.09 MiB logical and 19.22 MiB allocated tmpfs space and were removed before the constructor returned.
- A live 60-scan optimized result owned **75.05 MiB of NumPy buffers** and **30.07 MiB of parsed ACF lists and Python floats**, excluding other object overhead. The buffers included 30 MiB of complex FFT inputs, 15 MiB of full FFT arrays, 7.5 MiB each of windowed ACF and selected spectra, and 7.5 MiB retained through the optimized `auto0tab` view. The pair spectra and backups totalled 7.5 MiB. The scalar mode used 67.55 MiB of NumPy storage at that size.
- In the 130-spectrum cube, NumPy buffers occupied 6.09 MiB. The measured warm process RSS was about 153 MiB. Stream inputs retained 130 temporary files, 3.21 MiB logical, and raised the descriptor count from 3 to 133. The count returned to 3 and every sampled temporary file was removed after discard. Path cubes held no extra descriptors or temporary copies. [Memory accounting](benchmarks/workloads.py) · [Temporary FITS ownership](ncu_salsa_rt4/fits_spectrum.py#L38)
- Five rounds of independent 20-, 60- and 40-scan loads in one optimized sequential process exposed delayed collection. With automatic GC active, RSS after discard rose from 175 MiB after the first load to **1,043 MiB after 15 loads**, and the just-discarded observation, scans and pairs remained reachable through cyclic frames. A focused referrer trace found Astropy's `TimeBase._get_time_fmt` retaining failed format probes and their tracebacks during the LSR epoch conversion. The frame chain held the entire `ScanSet` and an explicit collection reclaimed the tracked object in that probe. After the 15-load natural-GC run, final collection reduced RSS from 1,043 to 839 MiB and the diagnostic glibc `malloc_trim(0)` further reduced it to 189 MiB. With collection at each boundary, the separate repeat run peaked at 251 MiB, retained approximately 155–171 MiB after discards, and no tracked objects stayed alive. Descriptors stayed at 3 and extracted files were removed. The measurements show delayed cyclic collection and a substantial reclaimable allocator component. They leave the source of the remaining process memory and longer-run behavior open. [LSR epoch construction](ncu_salsa_rt4/scan.py#L632) · [Reuse workload](benchmarks/workloads.py)

The reference NumPy build reports OpenBLAS 0.3.31.dev. A separate check of the loaded NumPy and SciPy OpenBLAS libraries reported one thread in each. To replay only the two independent sequential cleanup experiments, run the following command and choose a new output name if the file exists.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.run --section reuse --reps 5 --output benchmarks/results/phase4-reuse.json
```

### Prioritized optimization opportunities

| Priority and evidence | Expected impact, complexity and risks |
|---|---|
| 1. Resolve delayed collection and define intermediate ownership. Natural repeated processing reached 1,043 MiB. A live 60-scan object also held 105 MiB in counted arrays and ACF lists. | Highest worker-capacity priority. Check whether supplying explicitly formatted epoch values avoids Astropy's failed format probes, then separately identify consumers of the raw lists, complex FFT inputs and full FFT arrays. The identified complex and full FFT buffers account for 45 MiB per live 60-scan result. Removing retained fields or aliases can break callers and diagnostic access. Epoch changes need strict correction and output comparisons. Complexity is moderate and includes lifecycle validation. |
| 2. Reduce compressed archive traversal and text parsing. Extraction and reads/parsing together were about 67% of optimized time. | Highest latency opportunity. A 25% reduction in extraction cost alone would save about 13% of optimized wall time at the measured stage share. Prototype a single traversal and measure it separately. Preserve archive validation, order, errors and exact parsing. Complexity is moderate, public API impact can be low, and incorrect ordering or numeric parsing has high scientific impact. |
| 3. Separate eager FITS imports and explicit astronomy setup. A prepared import took 0.785 s and left about 130.5 MiB RSS, including both feature stacks. | High startup and deployment value. Measure the isolatable savings after defining import boundaries. Protect top-level exports and startup failure behavior. Complexity is moderate, steady-state impact is limited, and correction regressions are possible if resource selection moves. |
| 4. Investigate DE430 ownership and invariant astronomy setup. Lookup/open and close accounted for about 2.3% of the optimized 60-scan wall time. Time and frame setup spans were larger and overlap other stages. | Kernel reuse mainly removes repeated file and parsing work. The measured I/O/setup span bounds those direct savings, while reuse of mapped segments remains unmeasured. Keep each timestamp-dependent calculation and fixture comparison. Resource lifetime, process ownership and concurrency add moderate complexity, with limited public API impact if contained internally. |
| 5. Bound FITS stream descriptors and avoid unnecessary temporary copies when feasible. There were 130 extra descriptors and about 3.21 MiB of temporary copies at 130 spectra, with approximately 10 ms added construction latency. | Valuable for upload-heavy deployments. Decide whether the opened file must outlive materialized arrays. Medium complexity and compatibility risk for stream ownership or temporary path visibility. Preserve dtype, ordering, and FITS error behavior. Grid validation is a separate correctness issue. |
| 6. Keep FFT, routine array copies and additional scan threading behind higher-impact work. Windowing, FFT and temperature calibration together were under 2% of optimized 60-scan time. Threaded medians did not improve raw throughput. | Modest latency opportunity for these workloads. Investigate copies as part of memory ownership work. Additional threading needs deployment-level measurements. Changes to operation order or aliasing can affect floating-point results and callers. |

These measurements use warm page caches, one CPU host, modest repetition counts, a bounded 15-load reuse series, and compatible local FITS fixtures. Cold-storage performance, longer retention behavior, upload traffic, worker preloading and multi-user concurrency remain unmeasured. The Phase 2 suite gave 18 passed and two expected failures before and after the benchmark study, in 14.42 s and 15.46 s respectively. Instrumented sequential runs matched the recorded scientific arrays from uninstrumented runs byte-for-byte, and sequential/threaded fingerprints matched within each ACF implementation. All 12 reference NPZ hashes remained unchanged.

## Phase 5 concurrency and session isolation

Measured unchanged SALSA production files at `947e6d287cca761bcaba0e9435e8277474b8b796` on the Phase 4 Fedora 44 / CPython 3.11.18 host with six physical and twelve logical CPUs. The harness stages one checksum-verified Phase 2 cache, denies writes to it for the unprivileged user, pins the same IERS, ERFA and DE430 resources, and rejects network socket access in workers. Extraction and uploads use a separate writable scratch directory. The ordinary astronomy cache supplied the existing DE430 bytes by read only. Optimized sequential `ScanSet` is the default inside each request. BLAS/OpenMP and related numerical thread limits were one except for the explicit four-thread comparison. [Cache and workloads](benchmarks/concurrency_cases.py) · [Executor benchmark](benchmarks/concurrency.py)

The sequential oracle checks selected raw spectra, paired spectra, ordering, BBC metadata, times and corrections, plus compatible FITS cube outputs against the Phase 2 tolerance policy. Experimental requests compare those outputs with the verified sequential fingerprint and fall back to the same numerical policy if needed. The 17 main matrix scenarios produced bitwise matches for all 340 timed requests, and the 80 timed nested/native comparison requests also matched. FITS work builds a cube from fresh FileStorage wrappers for the 13 compatible Cep A AVR spectra and computes a matrix, mean, light curve and integrated flux. Requests travel through local Python executors. The measurements cover service construction and execution without HTTP, Flask routing, authentication, browser clients or a production Gunicorn process.

### Simultaneous execution and startup

| Model | Initialization exercised | Evidence and limits |
|---|---|---|
| Sequential | One fresh process with explicitly initialized resources | Baseline for results, throughput and runtime state. |
| Threads | One astronomy setup before releasing all initial requests to a barrier | Concurrent first raw reductions and subsequent requests matched the oracle with immutable shared tables. Changing astronomy state live and mutating one shared result remain outside the tested contract. |
| Spawn process pool | Each child imports and initializes separately against the same read-only cache | Independent process state and concurrent first use succeeded. Eight-worker startup through the first checked load took 3.48 s. |
| Fork before initialization | A fresh parent without Astropy imported forks, then each child initializes | Shared cache reads and independent astronomy setup succeeded. Eight-worker readiness took 3.93 s. Forking a master with running application threads was outside the experiment. |
| Preload-style fork | A single-threaded master imports SALSA and pins astronomy data, then forks before any raw reduction | Children inherited the initialized tables and first opened DE430 during their own reductions. Eight-worker readiness took 2.33 s. This supports that specific preload sequence. Forking with an active correction, resident custom SPK, running native worker pool, or live requests remains unverified. |

Startup probes with independently staged incomplete caches reported `URLError` at IERS B import and `FileNotFoundError` at the harness DE430 preflight. The socket guard stayed active. These are readiness failures. A deployable worker needs preparation and explicit startup checks before serving requests. [Offline worker contract](#proposed-offline-worker-contract) · [Startup probes](benchmarks/concurrency_cases.py)

### Throughput, queueing and memory

Each cell uses one warm burst of eight requests for the same immutable February 26 archive and one burst of twelve mixed requests. The latter interleaves two `g30p398` frequency-switch requests, two SSDDR `g111p25` on-off requests and eight compatible FITS visualization requests. The measured timings include local request construction, science payload and verification overhead, and result delivery. Service is worker start through completion. Queue time is enqueue through worker start. End-to-end time is enqueue through delivery. Process CPU comes from Linux tick deltas summed over all measured processes. Request-thread CPU is separate and excludes work on other threads. The p95 is nearest rank and is the observed maximum in these small bursts.

| Model | Same archive requests/s at 1 / 2 / 4 / 8 | Mixed requests/s at 1 / 2 / 4 / 8 |
|---|---|---|
| Sequential | 1.93 | 3.13 |
| Threads | 1.98 / 2.50 / 3.18 / 3.32 | 3.19 / 4.28 / 5.24 / 4.90 |
| Spawn | 1.86 / 2.87 / 6.86 / 7.58 | 2.90 / 4.57 / 10.53 / 9.93 |
| Fork before initialization | 2.07 / 3.78 / 6.52 / 7.91 | 3.38 / 4.62 / 8.42 / 9.58 |
| Preload-style fork | 1.75 / 3.43 / 6.95 / 8.91 | 2.80 / 4.86 / 10.09 / 10.45 |

| Mixed burst | Median queue / service / end-to-end, s | p95 end-to-end, all / FITS, s | Mean busy CPU cores | Peak aggregate RSS / retained aggregate PSS, MiB |
|---|---|---|---:|---:|
| Sequential | 1.899 / 0.014 / 2.304 | 3.829 / 3.829 | 0.99 | 630 / 617 |
| Threads, 4 | 0.052 / 0.075 / 0.690 | 2.292 / 1.419 | 1.91 | 768 / 754 |
| Spawn, 4 | 0.024 / 0.016 / 0.437 | 1.139 / 0.847 | 3.44 | 1,177 / 1,058 |
| Preload, 4 | 0.026 / 0.018 / 0.443 | 1.190 / 0.855 | 3.34 | 1,274 / 870 |
| Preload, 8 | 0.001 / 0.027 / 0.039 | 1.149 / 0.047 | 3.61 | 1,903 / 1,112 |

Peak RSS is the larger of the sampled peak and the end-of-burst RSS. It sums the coordinator and workers and counts shared pages for every process. PSS apportions shared pages and is sampled at the end. Eight preload-style workers delivered 4.61× the sequential same-archive throughput, about 58% parallel efficiency relative to the sequential baseline. Four reached 3.60×, about 90%. The four-worker spawn mixed burst averaged 3.44 busy cores and had median request-thread CPU of 0.945 s for its raw work and 0.014 s for FITS. With four or eight preloaded workers the mixed raw tail stayed near 1.2 s, while the FITS tail dropped from 0.855 to 0.047 s because the larger pool reduced queueing for cheap requests in this burst. There are too few samples to infer production latency percentiles.

At eight workers, the ordinary preload-style mixed burst had a sampled peak of 12 OS threads across workers and coordinator. Enabling internal scan threading raised this to 60 in mixed work and 76 in the same-archive burst, with throughput down from 10.45 to 9.36 mixed requests/s and from 8.91 to 8.06 same-archive requests/s. At two workers the nested burst was slightly faster in this run. Raising native limits to four with eight spawned workers raised sampled peak threads from 12 to 36. It yielded 8.69 same-archive and 10.17 mixed requests/s versus 7.58 and 9.93 at native limit one. These short runs establish the larger thread footprint. They leave the repeatability of a native-thread speedup open.

Observed worker RSS after the short mixed burst was 278–293 MiB for four spawned workers and 177–273 MiB for eight preloaded workers, with PSS ranges of 253–268 and 90–187 MiB respectively. Startup RSS, retained live requests, page sharing and delayed collection matter to capacity planning. The growth experiments below set a different bound for long-lived workers.

### Independent session state and request failure

Barrier-synchronized tests held two raw extraction directories live at once for both the same archive and different archives. The directories and contents were distinct and disappeared after construction. Initial results matched the science reference. The tests compared storage of raw ACF and FFT arrays, writable merged polarizations and backups, and BBC and temperature metadata. Simultaneous edits to separate objects preserved the other object's spectra, metadata and backups. Scan time objects were distinct, and changing one object's time display precision and observation MJD left its peer's state independent. Pairs and backups remained valid for in-place editing workflows.

Two concurrent FITS uploads of the same compatible 13 files produced independent spectrum objects, data arrays and matrices. Both used distinct temporary names and simultaneous edits remained local. All 26 temporary copies disappeared after the cubes were discarded. A synthetic incomplete archive produced `tarfile.ReadError` without leaving an extraction directory. Concurrent and subsequent thread requests stayed valid, and a one-worker spawn pool processed the next correct observation on the same PID with the same fingerprint. These guarantees cover independent objects with immutable inputs and stable astronomy configuration. Default relative JSON output and ambient FITS flag files remain shared pathname concerns for an eventual service. [Isolation and recovery tests](tests/test_concurrency.py)

### Long-lived worker memory and experimental epoch formats

Each policy used a separate fresh process for 60 requests, in the same order. The sequence contained 20 loads each of the 20-scan and 30-scan archives, 15 FITS requests and five expected archive errors. The next valid request after every error succeeded. Linux descriptors were at three after every request, and the request-scoped temporary paths were gone. Explicit collection and `malloc_trim(0)` were diagnostic operations confined to the harness.

| Policy | Peak RSS, MiB | Post-discard RSS after 10 / 30 / 60 requests, MiB | Maximum / final live observed object references before final GC | RSS after final GC / allocator trim, MiB |
|---|---:|---|---:|---:|
| Natural GC | 1,582 | 389 / 1,017 / 1,286 | 1,139 / 246 | 1,258 / 208 |
| Explicit collection at request boundaries | 203 | 157 / 161 / 161 | 0 / 0 | 161 / 150 |
| Explicit Astropy epoch formats with natural GC | 257 | 252 / 252 / 253 | 77 / 31 | 250 / 171 |

All remaining observed object references cleared on final collection. Natural GC eventually collected many observation graphs, but RSS remained high until the allocator released pages. This separates delayed object collection from allocator retention and found no accumulation of descriptors or temporary files over this run. The experimental Astropy patch supplied `byear_str` or `jyear_str` for the existing equinox strings without changing their values. A focused referrer trace on the 20-scan input found an LSR format-probe traceback cycle in the control and none with explicit formats. Both controls still had 31 tracked objects live immediately after discard in that focused probe, and both reached zero after explicit GC. Their science fingerprints were identical. The longer experiment stayed near 252–253 MiB from request 10 onward with the explicit formats. Other retention paths remain open, and 60 requests provide a bounded observation of stabilization. Explicit GC added roughly 25 ms to median FITS service in this trace and added about 29–32 ms to the two raw medians. [Experimental epoch conversion](benchmarks/concurrency_cases.py) · [Worker lifecycle harness](benchmarks/concurrency.py)

### Deployment recommendation and verification

- Use process workers for raw throughput and request isolation. Independently initialized processes are the conservative starting point. On a pre-fork server, prefer worker-local initialization until the actual application preload hook has been checked. The preload results apply to the tested single-threaded master with a pinned cache and prepared astronomy state, before raw processing or a live SPK handle. In that configuration eight-worker mixed retained PSS was 1,112 MiB versus 1,698 MiB for independent spawn.
- Begin with one native numerical thread per process and the existing internal scan pool disabled. Measure the installed worker model on its actual CPU and memory allocation. The four-to-eight-worker mixed results show that added slots can improve the FITS tail substantially while aggregate throughput changes little. A bounded raw queue or separate admission for short FITS requests is worth evaluating under sustained traffic.
- Pre-stage a versioned read-only astronomy bundle, verify hashes and date coverage at deployment, initialize and probe in each intended worker mode, and roll updates through fresh workers. Keep each request's mutable objects, upload streams, scratch and output paths private. Avoid ambient current-directory flag files and shared default output names.
- Budget from measured per-worker memory, summed proportional usage and the largest expected observation, with headroom for delayed reclamation. A process using the natural policy reached over 1.5 GiB in this workload even though short-burst spawned workers were around 278–293 MiB RSS at four workers. Evaluate recycling as a mitigation and size its interval from actual worker retention and readiness costs. Dachshund's CPU and memory limits remain unknown, so the bench counts are capacity observations for this host.

Replay from the repository root with the Phase 2 kernel and SSDDR fixture. The three benchmark outputs are local and ignored by Git.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m benchmarks.concurrency --section matrix --output benchmarks/results/phase5-matrix.json
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m benchmarks.concurrency --section extras --output benchmarks/results/phase5-extras.json
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m benchmarks.concurrency --section lifecycle --requests 60 --output benchmarks/results/phase5-lifecycle.json
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -p no:cacheprovider tests/regression tests/test_concurrency.py
```

Phase 2 before the study gave 18 passed and two expected failures in 14.64 s. The post-study run gave 23 passed including five Phase 5 tests, plus the same two known mixed-grid FITS expected failures, in 20.59 s. All 12 scientific NPZ and all four astronomy snapshot hashes matched the Phase 2 manifest.

## Phase 6 input validation, archive safety and failure resilience

The investigation used unchanged SALSA production files at `947e6d287cca761bcaba0e9435e8277474b8b796`, CPython 3.11.18 on Linux, and the frozen Phase 2 astronomy inputs. Diagnostics generated bounded fixtures in private temporary directories. The missing-scan probe ran in a network-guarded child with a separately prepared cache. FITS compatibility checks used the bundled Cep A historical data and products written to scratch by the checked-out SSDDR exporter at `c44cf546474b50a7046ab2fc8a2011c7e494dffd`. The current-writer products use real parsed scan metadata and synthetic spectral samples. Expected failures below identify defects or compatibility gaps. They do not define scientific reference outputs. [Phase 6 diagnostics](tests/test_input_validation.py) · [Frozen resources](tests/regression/environment.py) · [SSDDR FITS writer](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py#L71)

### Raw archives

| Status | Findings |
|---|---|
| Confirmed in bounded tests | `ScanSet` reads bzip2 tar archives, extracts selected regular members in archive order, and rejects zero or odd selected counts with `ValueError`. A nested regular file was extracted under the assigned directory. Harmless in-tree symbolic and hard links, an empty directory member and a FIFO were excluded. The bounded extraction left the sibling directory and sentinel untouched. Half-truncated bzip2 and invalid compressed input raised `tarfile.ReadError` in the tested cases. The temporary root disappeared on failure. [Extraction and cleanup](ncu_salsa_rt4/scan_set.py#L41) · [Archive probes](tests/test_input_validation.py#L56) |
| Confirmed integrity gap | Two regular members with the same name passed the count check. The second overwrote the first and both returned entries referred to the same file. There is no collision check for names that resolve to the same destination. The bounded count and expanded-size probe extracted 72 members totaling 22.5 MiB. Source inspection found no SALSA limit on compressed bytes, total logical bytes, regular-member size, member count or scan count. `getmembers()` gathers metadata for all members before the project checks the count. Python's regular-file predicate also includes contiguous and GNU sparse members. Sparse handling was reviewed in source. [Selection and extraction](ncu_salsa_rt4/scan_set.py#L71) · [Duplicate and size probes](tests/test_input_validation.py#L109) |
| Source-confirmed protections and unresolved containment | The installed Python `tarfile.data_filter` strips leading separators, normalizes parent components where needed, checks that the resolved write destination stays under the extraction root, and rejects still-absolute or outside destinations. It checks link targets when invoked on links, restricts modes, and ignores archive ownership. SALSA's preselection already removes links and special files from the extraction list. SALSA then builds parser paths using the original member names, independently of any name transformation by the filter. The checked write destination and subsequent read path can therefore diverge. This boundary was determined by inspecting `tarfile._get_filtered_attrs`, `TarFile.extractall` and the SALSA call site. Traversal and absolute-path escape payloads were outside the executed fixtures. Containment across crafted archives and other Python patch levels remains unverified. [SALSA filter and path construction](ncu_salsa_rt4/scan_set.py#L91) |

### Raw scans and FITS

| Area | Confirmed behavior and impact |
|---|---|
| Raw header, timestamp and ACF | Empty or short mandatory positional fields and missing sample rows or values produced `IndexError`. Malformed numeric values, month, day and hour produced `ValueError`. The parser consumes four blocks of 4,097 ACF rows at a fixed offset. It ignored a changed first-column lag label and an added trailing row. NaN and infinity in ACF values and an out-of-range sexagesimal position entered a parsed scan. An invalid declination failed later in observation setup through Astropy. A parsed NaN Tsys silently made all 4,096 calibrated samples for that BBC and the corresponding pair row NaN. Phase 2 separately records optimized ACF runtime warnings and mode-dependent handling of nonfinite intermediates. [Raw open and ACF](ncu_salsa_rt4/scan.py#L48) · [Metadata and time](ncu_salsa_rt4/scan.py#L103) · [Temperature scale and calibration](ncu_salsa_rt4/scan.py#L572) |
| BBC and adjacent-pair semantics | A parser accepted three repeated BBC IDs and one polarization label. Distinct nested member paths with the same scan basename and timestamp entered one pair. A pair with different sources, BBC ordering, rest frequency and bandwidth yielded a finite `(4, 4096)` array because subtraction uses slots and encounter order. The sample verifies acceptance of those mismatches. The meaning and uniqueness of scan identifiers, lag labels, trailers, legal BBC layouts and phase or tuning differences require instrument evidence. Preserve current ordering and pairing while clarifying those rules. [BBC metadata parsing](ncu_salsa_rt4/scan.py#L192) · [Pair construction](ncu_salsa_rt4/scan_set.py#L233) · [Pair arithmetic](ncu_salsa_rt4/scan_merged.py#L59) |
| FITS structure, metadata and streams | Absent or image HDU 1, missing `OBJECT`, invalid numeric `FREQ`, invalid `DATE-OBS`, missing polarization columns, unequal vector polarization lengths, empty files and a header-truncated FITS file all failed. Exceptions came from CFITSIO, NumPy, Astropy or Python. Equal two-value vector columns constructed a spectrum with 2-D Stokes data and a 1-D velocity axis, then failed on DataFrame conversion. Interior NaN and infinity passed into Stokes I and made RMS nonfinite. Non-stream objects and text streams raised `TypeError`, and nonseekable streams failed on rewind. [FITS reader](ncu_salsa_rt4/fits_spectrum.py#L17) · [Polarization and tabular export](ncu_salsa_rt4/fits_spectrum.py#L180) |
| FITS temperature | Historical `TSYS1`/`TSYS2` and a synthetic legacy `TSYS` fallback both worked. Missing temperature cards raised `KeyError`. Two current SSDDR exports with temperatures present were read with correct spectral orientation and 2,048 channels. The current writer omitted one temperature card when its source value was nonfinite, emitted no fallback `TSYS`, and SALSA rejected that product. Treat unavailable temperature as a metadata compatibility issue. Calibrated samples, their stated unit and temperature availability represent separate facts. [FITS temperature read](ncu_salsa_rt4/fits_spectrum.py#L73) · [SSDDR optional Tsys](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py#L158) |
| FITS cube compatibility | Phase 2 established same-length mixed-grid mean and light-curve defects. Phase 6 also confirmed that changing rest frequency by 500 kHz gave unequal velocity axes that still averaged. Explicit K and Jy spectra on an identical grid averaged by index. Unequal channel counts constructed a cube and then raised `ValueError` at matrix construction. The historical template used in these probes has no `TUNIT` cards, so the unit experiment labeled two derived files explicitly. Current SSDDR outputs carry K or Jy and can also declare differing polarization grids. Unknown historical units and per-polarization grids need explicit policies before combining files. [Cube construction and matrix](ncu_salsa_rt4/fits_cube.py#L15) · [Mean](ncu_salsa_rt4/fits_cube.py#L117) · [SSDDR grid metadata](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py#L119) |

### Failure recovery and filesystem ownership

- An archive with a good scan followed by a malformed scan removed its extraction directory while the exception and failed scan object were still reachable. A corrupt FITS upload placed second in a cube load kept one temporary file and one additional descriptor while its traceback was held. The earlier valid upload copy was already removed. In the diagnostic process descriptors went **5 → 5** for the held raw failure, **5 → 6** for the held FITS failure, then **6 → 5** when the exceptions were released and collection ran. Weak references to both failed constructors cleared. A subsequent two-scan reduction and a FITS upload succeeded, with five descriptors and empty scratch after discard. The focused run in a fresh pytest process measured RSS of 158.1 MiB before failures, 159.9 MiB holding the raw exception, 161.7 MiB holding the FITS exception, 161.7 MiB after collection and 163.4 MiB after recovery and discard. This one cycle measures cleanup and short-term retention. Phase 5 provides the longer-running memory evidence. [Raw lifecycle](ncu_salsa_rt4/scan_set.py#L41) · [FITS copy and destructor](ncu_salsa_rt4/fits_spectrum.py#L38) · [Failure and recovery test](tests/test_input_validation.py#L486)
- The reader seeks caller-owned streams to zero and copies them in full. Successful copies, including those that fail during later FITS decoding, leave streams open at EOF. Failure creating the copy leaves the input open at zero. The SALSA-owned temporary copy has a different lifetime and is currently tied to the spectrum object or its traceback. Replace destructor-dependent cleanup with scoped handles and document stream position and ownership. [Stream preprocessing](ncu_salsa_rt4/fits_spectrum.py#L38) · [Destructor](ncu_salsa_rt4/fits_spectrum.py#L240)
- The isolated child printed the missing-scan message and exited with status **0** before its post-load marker. An enclosing temporary-directory context still unwound. The source calls `exit()` from the open handler. An uncaught `SystemExit(None)` on a process main thread ends the process with a misleading success code. Direct read-only scan input failed with `PermissionError` because `Scan` opens `r+`. A read-only archive and a read-only FITS path worked. When scratch was explicitly pinned to a mode-0555 directory, raw extraction and FITS copy creation failed recoverably for the unprivileged user. JSON to that directory also failed. Reusing the FITS stream and writing JSON in a writable location then succeeded. [Scan open](ncu_salsa_rt4/scan.py#L48) · [Subprocess probe](tests/test_input_validation.py#L553) · [Permissions probes](tests/test_input_validation.py#L663)
- Default JSON output resolves in the current working directory. Two overlapping calls opened the same private pathname and both returned successfully. The controlled write ordering left the second result in that pathname. The method directly truncates the destination and provides no reservation or atomic publication. Also, `FitsCube(fits_files=...)` consults `flagged_obs.dat` from the current directory by default. It excluded an explicitly supplied absolute path by basename in the probe, while an upload with that same name stayed visible. Use request-private scratch, explicit input and output roots, and an explicit flag policy. Avoid process-wide working-directory changes in workers. [JSON write](ncu_salsa_rt4/scan_set.py#L247) · [FITS flags](ncu_salsa_rt4/fits_cube.py#L15) · [Path and writer probes](tests/test_input_validation.py#L604)

### Validation contracts and deployment limits

1. **Contain raw input and make failures recoverable.** Establish one canonical destination per accepted regular data member. Check containment, path and destination collisions, file type and declared size before writing. Retain the Python data filter as a second check and feed the same verified paths to the parser. Account for all members and actual emitted bytes during bounded reads. Replace the missing scan process exit with a recoverable load exception and close files through explicit scopes. Reserve or isolate each output destination and publish complete output only.
2. **Validate science inputs before combining them.** Report raw field, sample or BBC validation errors with scan context. Confirm pair compatibility rules with independent instrument records and both observing modes before enforcing metadata rules. Validate FITS extension and required card types, one-dimensional matching polarization arrays, finite-data or explicit mask policy, and optional temperature handling. Require compatible grids, rest settings and known or explicitly resolved units before cube calculations. Preserve the existing valid channel orientation and arithmetic. Leave regridding or unit conversion to an explicit operation.
3. **Own limits at admission and enforce them while consuming input.** The library should enforce validated schema and path semantics, accept supplied budgets, expose contextual errors, and count parsed and emitted data against those budgets. A future web service should cap bodies as they arrive, set per-request and aggregate scratch and descriptor budgets, and bound queues and active reductions. Derive assigned limits from supported observational products and deployment capacity.

| Configurable budget | Evidence and selection criteria |
|---|---|
| Compressed upload and expanded bytes | The Phase 4 60-scan archive used 4.44 MiB compressed and 19.09 MiB logical extraction. Use independent compressed, per-member and expanded limits, with actual byte accounting. Validate the admitted real-data envelope before setting values. The synthetic 22.5 MiB extraction shows a gap in enforcement, with no established production threshold. |
| Total tar members and accepted scans | Count every member independently of selected scans, include path-size or depth checks, and validate the even selected scan count. Phase 4 measured through 60 scans. The 72-member synthetic archive tested extraction only and establishes no instrument maximum. |
| FITS channels and collection size | Budget both per-spectrum rows and total channels across the request. The historical time series contains 13 compatible 2,048-channel products. The 130-spectrum scaling probe repeated these products and retained 130 extra descriptors and about 3.21 MiB of uploads. Document which products and lengths are supported before tuning quotas. |
| Temporary storage | Include concurrent staged uploads, expanded members, generated results and any retained copies. The 60-scan archive used 19.22 MiB allocated scratch before output and upload overhead. Base admission and quota accounting on the actual scratch volume and expected overlap. |
| Concurrent raw reductions | Bound active work and queue length from process memory, scratch and CPU measurements. Short four-worker spawn bursts retained 278–293 MiB RSS per worker. Natural collection in the bounded 60-request lifecycle reached 1,582 MiB in one process. Measure the actual worker policy and deployment budget before choosing slots or recycling thresholds. |

Open instrument and format questions include sanctioned scan identifiers and phase metadata, valid BBC counts and order, use of ACF lag labels and trailers, valid missing or flagged sample encodings, historically unlabeled FITS units, and the handling of SSDDR products marked with mismatched polarization grids. The confirmed validation defects establish where errors can enter results. They do not establish numerical thresholds for rejecting valid observations. [Phase 4 memory](#memory-and-cleanup) · [Phase 5 memory](#long-lived-worker-memory-and-experimental-epoch-formats)

### Verification

The standalone Phase 2 suite gave **18 passed, 2 expected failures** before and after the investigation, in 14.80 s and 15.28 s respectively. The combined run gave **51 passed, 18 expected failures** in 23.54 s. The 16 new expected failures are Phase 6 diagnostics, and the original two mixed-grid checks remained expected failures. Each run reported 31 warnings from the existing regression cases. All 12 scientific NPZ files, four decompressed astronomy snapshots and the DE430 kernel matched the Phase 2 manifest hashes. Replay on the prepared Phase 2 environment from the repository root.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -p no:cacheprovider -s -rx tests/regression tests/test_input_validation.py
```

## Phase 7A explicit Astropy epoch formats

The raw reduction now passes five explicitly formatted `Time` objects to FK5. In `Scan.__lsr_motion`, the solar apex uses `Time("B1900", format="byear_str")` and the target equinox uses the existing Julian epoch string with `format="jyear_str"`. In `ScanSet`, the source's `J2000` equinox and the Julian strings for the first scan and each individual scan use `jyear_str`. These calls retain the original epoch strings, the default TT scale, the FK5 frames and the order of the coordinate transformations and Doppler calculations. Raw and FITS observation timestamps already use `isot` with UTC. [Solar LSR projection](ncu_salsa_rt4/scan.py#L632) · [Source setup](ncu_salsa_rt4/scan_set.py#L111) · [Per-scan precession](ncu_salsa_rt4/scan_set.py#L152)

### Scientific regression

The frozen Phase 2 suite gave **18 passed and two expected failures** before the change. After the change it gave **19 passed and two expected failures**, including a test that records the epoch strings, explicit formats and effective scales supplied to Astropy during a raw load. The focused test failed on the original code because the FK5 strings entered Astropy with the format omitted. The combined Phase 2, astronomy lifecycle, concurrency and input-validation run gave **60 passed and 18 expected failures**. [Focused regression test](tests/regression/test_edges.py#L13)

Across 14 snapshot checks, all 868 arrays matched byte-for-byte before and after the change and matched their checked-in reference arrays. The comparison covered both scalar and optimized reduction, barycentric and LSR corrections, Doppler tuning and phase rotation, calibrated spectra, merged spectra, and the SSDDR frequency-switch and on-off outputs. The original numerical tolerances applied. All 12 reference NPZ files, four decompressed astronomy snapshots and the local DE430 kernel matched the Phase 2 manifest hashes. [Scientific regression suite](tests/regression) · [Phase 2 manifest](tests/data/regression/manifest.json)

### Natural-GC worker lifecycle

The Phase 5 lifecycle harness ran each 60- and 300-request sequence in a fresh process on Fedora 44 x86-64 with CPython 3.11.18 and the Phase 2 dependency versions. The control used the production source at `e48a443693f4b6a3c08ea80260be312cbf1200d6`. Both versions used the same request order, frozen offline astronomy cache, optimized sequential raw reduction and one native numerical thread. The 300-request sequence was five repetitions of the 60-request mix, totaling 100 loads of each raw archive, 75 FITS requests and 25 expected archive errors. The pre-change and patched workers had identical science-oracle fingerprints. [Worker lifecycle harness](benchmarks/concurrency.py#L221) · [Frozen cache setup](benchmarks/concurrency_cases.py#L38)

| 60-request build or policy | Peak RSS, MiB | Post-discard RSS after 10 / 30 / 60 requests, MiB | Maximum / final live tracked objects |
|---|---:|---:|---:|
| Phase 5 recorded control | 1,582 | 389 / 1,017 / 1,286 | 1,139 / 246 |
| Phase 5 recorded experimental wrapper | 257 | 252 / 252 / 253 | 77 / 31 |
| Phase 7A fresh control | 1,581 | 389 / 1,017 / 1,283 | 1,139 / 246 |
| Phase 7A replay of the Phase 5 wrapper on the control | 257 | 252 / 252 / 253 | 77 / 31 |
| Phase 7A production fix | 1,110 | 452 / 770 / 1,105 | 769 / 769 |

Two additional fresh-process checks reproduced the production row to the nearest MiB. One repeated the direct fix under natural GC and one also enabled the experimental `TimeAttribute.convert_input` wrapper. The wrapper only reformats strings, so with explicit `Time` objects it delegates to Astropy. The 257 MiB result reproduced when the wrapper handled epoch conversion in the control. The direct production change removed the FK5 probe cycles and delivered a smaller RSS reduction in this workload. The exact cause of the different collection patterns remains unmeasured.

| 300-request build | Peak RSS, MiB | Post-discard RSS after 60 / 120 / 180 / 240 / 300 requests, MiB | Maximum / final live tracked objects |
|---|---:|---:|---:|
| Phase 7A fresh control | 1,893 | 1,283 / 1,553 / 1,604 / 1,848 / 1,783 | 1,401 / 1,231 |
| Phase 7A production fix | 1,677 | 1,105 / 1,255 / 1,420 / 1,484 / 1,522 | 1,230 / 261 |

The production run set a new peak at request 280. Its post-discard RSS ranged from 1,487 to 1,663 MiB across requests 241–300. Long-term stabilization remains unverified. Each worker held three descriptors and zero request-scoped temporary paths after each request. The harness also found empty scratch at worker exit.

Final diagnostic collection cleared every tracked weak reference in each run. After 300 requests, the control measured 1,602 MiB after collection and 369 MiB after allocator trimming. The fix measured 1,503 and 384 MiB at the same boundaries. The gap after collection and before trimming shows that the allocator retained substantial memory after the tracked graphs cleared. The request sequences ran with natural GC. Collection and trimming were confined to the post-run diagnostics.

Local request samples are in the ignored `benchmarks/results/phase7a-lifecycle.json`. To replay with a prepared Phase 2 environment, use the Phase 5 lifecycle command with `--requests 60` or `--requests 300` and a new output file. The `natural` row measures the source directly and the `epochs` row enables the experimental wrapper.

### Remaining object retention

A fresh-process referrer probe on the 20-scan input found FK5 epoch-format probe tracebacks in the original code and zero in the fixed run. The same probe found two remaining Astropy format-detection paths within barycorrpy 0.4.4. `get_BC_vel` wraps a scalar time with `Time([JDUTC])` and `PINT_erfautils.gcrs_posvel_from_itrf` wraps it with `Time([toas])`. Their failed format probes retain traceback frames that can keep the observation graph live until cyclic collection. Both builds had 31 tracked objects live immediately after the focused discard, and both reached zero after diagnostic collection. [SALSA correction call](ncu_salsa_rt4/scan.py#L462) · [Phase 5 retention study](#long-lived-worker-memory-and-experimental-epoch-formats)

**Phase 7A is complete.** The five SALSA epoch constructions bypass format detection, the frozen science outputs match bitwise, and natural-GC runs cover both worker lifetimes. The dependency-level traceback cycles and allocator retention remain observable.

## Phase 7A.2 barycentric time construction and worker retention

SALSA now passes `self.time_of_observation.reshape(1)` to `barycorrpy.get_BC_vel`. The library accepts a one-dimensional array of observation times. This skips its scalar-to-array `Time([JDUTC])` conversion while preserving the original UTC instant, both Julian-date parts and the scalar `Scan.time_of_observation` attribute. The stellar correction arguments, algorithm and result indexing are the same. `get_BC_vel` still iterates over scalar times, so PINT's scalar-to-array conversion remains reachable. A two-dimensional `(1, 1)` input failed in the dependency with an ambiguous array truth value. [Production call](ncu_salsa_rt4/scan.py#L462) · [Shape and precision regression](tests/regression/test_edges.py#L40)

### Why the Phase 5 wrapper changed collection behavior

Astropy's `TimeAttribute` caches a converted value when its converter returns `converted=True`. The Phase 5 wrapper converted the string first, then returned the result of passing that `Time` object to the original converter. The original converter returned `False`, so succeeding descriptor reads could parse the same string again. On the 20-scan input the original implementation made 82 FK5 epoch constructions, the experimental wrapper made 246 and Phase 7A made 62. The wrapper and Phase 7A had the same surviving barycorrpy format-probe frames in the focused check.

A diagnostic wrapper that returned `True` for newly converted strings dropped back to 82 constructions. In the 60-request run this variant had 769 live tracked objects at discard and a 1,111 MiB peak, close to the direct Phase 7A result. The original wrapper had 108 live tracked objects at discard and a 348 MiB peak with the same GC instrumentation. From request 2 through 60 both wrappers ran 36 generation-1 collections and zero generation-2 collections. The repeated conversions changed when collections reached the observation graphs. Aggregate collection frequency alone does not explain when the graphs were released. The instrumented wrapper result and the earlier 257 MiB result also show the sensitivity of the measured peak to the measurement setup. [Phase 5 wrapper](benchmarks/concurrency_cases.py#L106)

### Dependency traceback paths

In Astropy 7.2.0, `Time([scalar_time])` tries other formats before reaching its internal handler for Time objects. Failed probes are saved in `_get_time_fmt` with their tracebacks. Those frames can retain the calling scan and its observation graph. On the 20-scan cold load, the focused probe found 20 such calls in barycorrpy 0.4.4's `get_BC_vel` and 20 in `PINT_erfautils.gcrs_posvel_from_itrf`, each with nine failed format probes. The SALSA reshape removed the outer 20 and left the PINT 20. Both dependency replacements removed all 40. A separate pair of failed probes came from Astropy's first leap-second initialization in `LeapSeconds.from_erfa`, on the first TT conversion. With natural GC and both dependency replacements, no tracked request objects were live at any sampled discard boundary. The focused probe suspended GC for its frame census and all tracked objects cleared on collection.

The tested upstream change replaces `JDUTC = Time([JDUTC])` with `JDUTC = JDUTC.reshape(1)` in the scalar branch of `get_BC_vel`. It also replaces `ttoas = Time([toas])` with `ttoas = toas.reshape(1)` in the scalar Time branch of `PINT_erfautils.gcrs_posvel_from_itrf`. The PINT-only experiment applied the second replacement alone. These were isolated source copies of barycorrpy 0.4.4. For upstream adoption, test the scalar promotion with supplied time metadata and locations, and assess the separate table-row branch against its supported inputs. [Phase 7A referrer findings](#remaining-object-retention)

### Natural-GC measurements

Each row used fresh processes for the same 60- and 300-request sequences as Phase 7A, the frozen offline cache and one native numerical thread. The Phase 5 harness sampled `gc.get_stats()` alongside process metrics. All request payload fingerprints matched the frozen lifecycle oracle. Every request boundary had three descriptors and zero request-scoped temporary paths. Worker scratch was empty at exit. GC counts below are generation 0 / 1 / 2 from request 2 through the end, excluding startup and the first request.

| Build | Peak / final RSS at 60, MiB | Max / final live refs at 60 | GC collections at 60 | Peak / final RSS at 300, MiB | Max / final live refs at 300 | GC collections at 300 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1,534 / 1,224 | 1,109 / 231 | 1,031 / 94 / 1 | 1,979 / 1,883 | 1,478 / 1,216 | 5,230 / 476 / 4 |
| Phase 5 experimental wrapper | 348 / 348 | 154 / 108 | 392 / 36 / 0 | 349 / 284 | 154 / 46 | 1,987 / 181 / 2 |
| Phase 7A direct formats | 1,110 / 1,105 | 769 / 769 | 396 / 36 / 0 | 1,602 / 1,462 | 1,169 / 261 | 2,004 / 182 / 3 |
| SALSA one-element Time array | 819 / 811 | 538 / 538 | 325 / 29 / 0 | 822 / 707 | 538 / 46 | 1,643 / 149 / 2 |
| PINT-only dependency change | 254 / 221 | 77 / 31 | 251 / 23 / 0 | 260 / 250 | 77 / 0 | 1,270 / 115 / 2 |
| Both dependency changes | 203 / 163 | 0 / 0 | 26 / 3 / 0 | 205 / 165 | 0 / 0 | 100 / 9 / 0 |

Over requests 241–300 the SALSA change held post-discard RSS between 707 and 708 MiB, compared with 1,390–1,588 MiB for Phase 7A. The combined dependency change held it at about 165 MiB. The SALSA candidate still reached 538 live tracked objects earlier in the run. Final diagnostic collection cleared the last 46, with RSS staying at 707 MiB until allocator trimming lowered it to 223 MiB. With both dependency changes, final collection left RSS at 165 MiB and trimming lowered it to 154 MiB. This separates delayed observation collection from memory still held by the native allocator. Collection and trimming were confined to post-run diagnostics. [Lifecycle harness](benchmarks/concurrency.py#L221) · [Local raw measurements](benchmarks/results/phase7a2-lifecycle.json)

### Verification and status

The frozen Phase 2 science suite gave 19 passes and two expected failures for Phase 7A and for each of the three reshape candidates. All 868 array comparisons matched byte-for-byte, with the original snapshot tolerances. The focused SALSA test also verifies the one-element UTC input and unchanged scalar timestamp at the call boundary. The combined regression, astronomy lifecycle, concurrency and input-validation run with the final code gave **61 passed and 18 expected failures**, with the same array fingerprints. All 12 reference NPZ files, four decompressed astronomy snapshots and DE430 matched the Phase 2 manifest.

**Phase 7A.2 implements the SALSA-side reduction.** The remaining per-scan PINT traceback path is addressed by the demonstrated upstream change. The recommended next action is upstream review and release verification of both scalar promotion changes.

## Phase 7A.2 upstream barycorrpy 0.5.0 evaluation

The official `shbhuk/barycorrpy` tag `v0.5.0` resolves to `e5dc4f491c0f9c3051800c09d4061d3352566150` (2026-06-23). The `v0.4.4` comparison tag resolves to `b7182b5ea7049a7cf90b8fc0c8becdf92b9e1718`. The candidate wheel was built from the detached 0.5.0 tag, installed with dependency resolution disabled into a copy of the CPython 3.11.18 environment, and verified against the tagged Python sources. All 47 other installed distribution versions matched the control, and the declared requirements passed the environment check. [Official tag commit](https://github.com/shbhuk/barycorrpy/commit/e5dc4f491c0f9c3051800c09d4061d3352566150) · [Upstream comparison](https://github.com/shbhuk/barycorrpy/compare/v0.4.4...v0.5.0)

The stellar-velocity implementation, UTC-to-TDB conversion, solar-system correction code and declared runtime requirements are identical between the two tags. The SIMBAD adapter now supports the astroquery field names and units on both sides of 0.4.8. SALSA supplies coordinates directly, which bypasses SIMBAD. In PINT the IERS B fetch and assignment to Astropy's `IERS.iers_table` move from import to the first correction. The interpolation and rotation code is identical, and the import still sets Astropy's `auto_max_age` to 15 days. On a cold offline cache, 0.5.0 imported SALSA and read FITS without accessing astronomy files. The first raw reduction required IERS B and raised a recoverable `URLError` with zero socket calls. With the verified read-only cache, the first raw load read the IERS inputs and both raw loads succeeded. Recovery after seeding IERS B and DE430 worked in the same process. [PINT source](https://github.com/shbhuk/barycorrpy/blob/e5dc4f491c0f9c3051800c09d4061d3352566150/barycorrpy/PINT_erfautils.py) · [SIMBAD adapter](https://github.com/shbhuk/barycorrpy/blob/e5dc4f491c0f9c3051800c09d4061d3352566150/barycorrpy/utils.py)

Both scalar `Time` conversions remain. A direct scalar correction produced one `_get_time_fmt` frame from `get_BC_vel` and one from `gcrs_posvel_from_itrf`, each retaining nine failed probes. The current SALSA one-element array bypassed the outer path. A 20-scan load produced 20 surviving PINT frames and kept 31 tracked objects live in the focused GC-suspended probe. Final collection cleared every tracked reference. [Scalar promotion](https://github.com/shbhuk/barycorrpy/blob/e5dc4f491c0f9c3051800c09d4061d3352566150/barycorrpy/barycorrpy.py#L169) · [PINT promotion](https://github.com/shbhuk/barycorrpy/blob/e5dc4f491c0f9c3051800c09d4061d3352566150/barycorrpy/PINT_erfautils.py#L72)

The complete frozen suite gave **20 passed and two expected failures** with 0.5.0. All **868 arrays matched byte-for-byte** at the original tolerances. The input, scientific snapshot and astronomy resource hashes also matched the Phase 2 manifest. A separate warm-cache check using the production IERS loading path gave identical payload fingerprints for three raw observations and the FITS collection. With a temporary SALSA diagnostic adapter for the new IERS lifecycle, the combined regression, astronomy lifecycle, concurrency and input-validation suite gave **61 passed and 18 expected failures**. SSDDR `c44cf546474b50a7046ab2fc8a2011c7e494dffd` passed **10 integration cases on each dependency version** with the same CPython 3.12.16 SSDDR environment and current SALSA source. These covered frequency-switch and on-off test reductions, reference products, concurrent observations and headless FITS output.

Each lifecycle sequence ran in a fresh process, with identical frozen resources, request order and native thread counts. Both versions matched the lifecycle science fingerprints. Every request boundary held three descriptors and zero request-scoped temporary paths.

| Sampling | barycorrpy | 60 requests, peak / final RSS (MiB) | 300 requests, peak / final RSS (MiB) | 300 requests, max / final live refs |
|---|---|---:|---:|---:|
| With GC counters | 0.4.4 | 215 / 215 | 217 / 217 | 46 / 46 |
| With GC counters | 0.5.0 | 366 / 366 | 367 / 290 | 138 / 77 |
| Without GC counters | 0.4.4 | 215 / 214 | 255 / 253 | 77 / 77 |
| Without GC counters | 0.5.0 | 366 / 366 | 366 / 294 | 138 / 77 |

With counters enabled, both versions recorded 1,642 generation-0, 149 generation-1 and two generation-2 collections from requests 2 through 300. The observed object lifetimes differed despite those equal totals. Final diagnostic collection cleared all tracked references. At 300 requests, the 0.5.0 processes still held 290–294 MiB after collection and 172–175 MiB after allocator trimming. The measurements compare the versions within each sampling mode. Absolute RSS also varied across the earlier Phase 7A.2 launcher and the current matched runs. [Raw runs and temporary SALSA diagnostic adapter](benchmarks/results/barycorrpy-0.5.0)

**Recommendation.** Keep the validated 0.4.4 environment and defer the 0.5.0 dependency change. Lazy IERS B improves offline FITS startup, while the candidate retains both traceback paths and raised peak and final RSS in every matched run. Upstream review of the two scalar promotion changes remains the next route to test.

## Phase 7A.4 upstream scalar Time promotion fix

The fork branch `fix/scalar-time-promotion` starts at the official barycorrpy `v0.5.0` tag, `e5dc4f491c0f9c3051800c09d4061d3352566150`. The candidate commit is `3251953265fe65344a8fa3e4e8ee374ce883a955`. It changes only scalar promotion in `get_BC_vel` and the scalar Time branch of `gcrs_posvel_from_itrf`, replacing `Time([value])` with `value.reshape(1)`. The numeric-input conversion and the vector, table and table-row paths retain their existing handling. The focused tests verify both Julian-date parts, the time scale, observer location, output shape, and PINT position and velocity equality for UTC and TAI. They reproduced both target failures on the official tag and passed on the candidate. A reshape also retains caller-supplied time-scale offsets. A focused Astropy check showed the legacy list constructor discarded explicit `delta_ut1_utc` and `delta_tdb_tt` overrides. [Candidate commit](https://github.com/dachshund-ncu/barycorrpy/commit/3251953265fe65344a8fa3e4e8ee374ce883a955)

The upstream suite gave nine passes on the official tag and eleven on the patch. Both runs failed the same live SIMBAD check because the primary capabilities endpoint returned HTTP 404. The configured Harvard mirror timed out when checked separately. The failing test does not exercise either changed branch. [Local upstream logs and draft PR](benchmarks/results/phase7a4)

SALSA ran all three builds with the same CPython 3.11.18 environment and the same 47 other installed distribution versions. The fork wheel was verified against the committed Python sources. All 868 arrays in the frozen science suite matched byte-for-byte across the builds at the existing tolerances. The patched candidate gave **61 passed and 18 expected failures** with the temporary 0.5.0 diagnostic adapter. The 10 SSDDR integration cases passed on all three builds in the same CPython 3.12.16 environment. All frozen reference files, observational inputs and astronomy resources matched the Phase 2 manifest.

Patched 0.5.0 imported and read FITS successfully on a cold offline cache. Its first raw reduction reported missing IERS B recoverably, and the same process recovered after the frozen IERS B and DE430 resources were seeded. First and repeated raw loads also succeeded with the prepared read-only cache. The probes recorded zero socket calls. A direct scalar correction and a 20-scan SALSA load both produced zero format-probe frames from the two changed paths.

| barycorrpy | 60 requests, peak / final RSS (MiB) | 300 requests, peak / final RSS (MiB) | 300 requests, max / final live refs |
|---|---:|---:|---:|
| 0.4.4 | 215 / 215 | 218 / 217 | 46 / 46 |
| Official 0.5.0 | 365 / 365 | 367 / 253 | 138 / 77 |
| Patched 0.5.0 | 275 / 203 | 275 / 244 | 0 / 0 |

Each lifecycle run used a fresh worker, the same request order, frozen offline astronomy inputs, one native numerical thread and the same GC sampling. Request fingerprints matched the frozen oracle. At every boundary the workers held three descriptors and zero request-scoped temporary paths. From request 2 through 300 the control builds each ran 1,642 generation-0, 149 generation-1 and two generation-2 collections. The patch ran 100, nine and zero respectively. Patched RSS ranged from 243 to 244 MiB over the last 60 requests and fell to 155 MiB after post-run diagnostic trimming. The fix eliminated observed request-object retention at discard and reduced peak RSS relative to official 0.5.0. Peak and final RSS still exceeded 0.4.4 in the 300-request comparison. [Matched worker records](benchmarks/results/phase7a4)

The fork is ready for upstream review. For a reproducible SALSA candidate install, use this requirement in an isolated environment with the validated remaining dependencies.

```text
barycorrpy @ git+https://github.com/dachshund-ncu/barycorrpy.git@3251953265fe65344a8fa3e4e8ee374ce883a955
```

A fresh install from that Git reference resolved the expected commit and passed the two focused upstream tests. Keep the current SALSA dependency declaration while upstream reviews the change and the live SIMBAD check remains unresolved. [Upstream PR draft](benchmarks/results/phase7a4/upstream-pr.txt)

## Phase 7A final runtime adoption

SALSA now declares barycorrpy 0.5.0 from the fork at `3251953265fe65344a8fa3e4e8ee374ce883a955`. This is a temporary downstream dependency until upstream accepts and releases both scalar promotion fixes. `uv lock` refreshed the local ignored lockfile, `uv sync --locked` updated `.venv`, and `uv pip check` passed. The other 47 installed distribution versions remained identical. [Dependency declaration](pyproject.toml#L12) · [Fork commit](https://github.com/dachshund-ncu/barycorrpy/commit/3251953265fe65344a8fa3e4e8ee374ce883a955) · [Installation](README.md#-installation)

SALSA imports barycorrpy at the first raw barycentric correction. The fork's own loader obtains IERS B on demand. A cold offline package import and FITS read left barycorrpy unloaded, preserved Astropy's IERS age setting and made zero astronomy-resource accesses. The first cold raw reduction reported missing IERS B. In the same process, it recovered from missing IERS B and then missing DE430 as each resource was seeded. With a prepared read-only cache, the first raw load read IERS B once and the repeated load reused it. All lifecycle probes made zero socket calls. The explicit FK5 epoch formats and the one-element UTC array remain at their original call sites. [Raw correction](ncu_salsa_rt4/scan.py#L461) · [Offline lifecycle checks](tests/test_astronomy_lifecycle.py)

The regression harness supplies the frozen polar-motion table through the fork's getter. The historical 0.4.4 table slot and experimental epoch wrapper are confined to tests and benchmarks. The prepared-worker smoke check matched the science reference and exercised both missing-resource preflights with 0.4.4 and the fork. The Phase 3 IERS coverage comparison also replayed with the frozen fixtures. Historical numerical and performance comparisons still require their recorded source and dependency versions. [Reference setup](tests/regression/environment.py#L56) · [Benchmark setup](benchmarks/concurrency_cases.py#L83) · [IERS comparison](tests/astronomy_probe.py#L172)

The complete SALSA suite passed **74 tests with 18 expected failures** using the locked environment and frozen offline cache. All **868 reference arrays matched byte-for-byte** at the original tolerances. SHA-256 checks passed for the 12 reference NPZ files, 21 input files, four decompressed astronomy snapshots and DE430. SSDDR at `c44cf546474b50a7046ab2fc8a2011c7e494dffd` passed all **10 integration cases** with the adopted SALSA source and exact fork commit. An independent, non-editable `uv sync` without a pre-existing lockfile or environment resolved the exact fork commit and passed `uv pip check`. The freshly installed package read FITS from a cold offline cache and reduced the 20-scan archive with the prepared cache. [Local verification records](benchmarks/results/phase7a-final)

**Phase 7A is complete.** The dependency pin and lazy initialization are active in SALSA. The upstream review draft remains available for follow-up. [Upstream PR draft](benchmarks/results/phase7a4/upstream-pr.txt)

## Phase 7B secure single-pass raw archive extraction

The old bzip2 reader used `getmembers()` to traverse the tar and then sought back to extract the scans. Seeking backward through bzip2 restarted decompression. The new reader opens the archive once and drives Python's streaming tar reader with bounded bzip2 reads. Each selected member is validated and written in encounter order. After the tar end marker, the reader checks that the remaining tar bytes are zero padding and finishes decoding through the bzip2 checksum. A malformed header, truncated data, invalid sparse extent or unexpected trailer raises `tarfile.ReadError` before the parser runs. [Extraction implementation](ncu_salsa_rt4/_raw_archive.py)

The extractor rejects absolute and drive-qualified paths, parent traversal components, duplicate effective member names, canonical file destination collisions and file/directory conflicts. GNU and PAX filename overrides are resolved by tarfile before path validation. Symbolic links, hard links and other nonregular entries are skipped for extraction. Regular-file selection still uses `TarInfo.isfile()`, including supported sparse files. The tarfile data filter checks the canonical name at extraction, and the parser receives the corresponding path in the request's private directory. The constructor requires a nonzero even scan count. Its temporary-directory context removes partial and complete extractions on normal return and exception unwinding, including parser or reduction failures. [Extraction lifecycle](ncu_salsa_rt4/scan_set.py) · [Path, limits and recovery tests](tests/test_archive_extraction.py)

`ScanSet` preserves its five existing constructor arguments and adds the optional keyword-only `archive_limits`. The private SSDDR hook still takes the reader, archive filename and temporary directory and returns the ordered scan paths. The paths remain available while scans are processed. Each observation has independent extraction state. The Phase 7A dependency pin and lazy astronomy behavior carry forward.

### Configuring per-archive limits

All five fields default to `None`. Values are inclusive nonnegative integers. A limit breach raises the exported `ArchiveLimitError`, a subclass of `ValueError`.

| Field | What it bounds |
|---|---|
| `max_compressed_bytes` | File size on the open descriptor and bytes consumed from it |
| `max_expanded_bytes` | Decompressed tar bytes, including headers, ignored members and padding. The same limit also bounds the sum of logical selected file sizes to account for sparse holes. |
| `max_member_bytes` | A member's declared size, including a GNU or PAX extension record's payload, and the effective size after overrides or sparse expansion |
| `max_members` | Tar headers, including skipped entries and GNU/PAX extension records. Sparse continuation blocks count toward expanded bytes. |
| `max_scans` | Selected regular files, checked before each write |

Set the limits to match the archives your deployment accepts. These values illustrate a configuration.

```python
from ncu_salsa_rt4 import ArchiveLimits, ScanSet

limits = ArchiveLimits(
    max_compressed_bytes=16 * 1024**2,
    max_expanded_bytes=64 * 1024**2,
    max_member_bytes=2 * 1024**2,
    max_members=256,
    max_scans=128,
)
observation = ScanSet("observation.tar.bz2", archive_limits=limits)
```

The budgets apply to one local archive. Upload admission, aggregate scratch and memory use, wall-clock time, and concurrent request limits belong to the caller. The temporary root assumes that other processes with the same user privileges leave it alone. Abrupt process termination can leave scratch files. Scan contents and pair metadata still follow the existing parser and instrument conventions. Filesystem behavior was verified on Linux.

### Matched extraction benchmark

Measured on Fedora 44 x86-64, CPython 3.11.18 and an Intel Core i7-13650HX using the frozen offline astronomy resources, the Phase 7A fork, one native numerical thread and default optimized sequential reduction. Each cell reports the median of five fresh processes. Inputs were warmed in the filesystem cache, extraction used tmpfs, and the total timed span was the `ScanSet` constructor. Process CPU seconds include user and system time. Linux peak RSS was reset after astronomy setup and includes memory already resident at that boundary. The control was Phase 7A at `b09729e`. [Runner](benchmarks/archive_extraction.py) · [Raw control samples](benchmarks/results/phase7b-before.json) · [Raw candidate samples](benchmarks/results/phase7b-after.json)

| Archive scans | Extraction wall, s | Extraction CPU, s | Reduction wall, s | Reduction CPU, s | Peak RSS, MiB |
|---|---:|---:|---:|---:|---:|
| 20 | 0.211 → 0.111 | 0.211 → 0.110 | 0.378 → 0.277 | 0.377 → 0.275 | 213.9 → 213.9 |
| 30 | 0.336 → 0.173 | 0.335 → 0.172 | 0.598 → 0.422 | 0.593 → 0.418 | 232.6 → 232.7 |
| 40 | 0.469 → 0.235 | 0.466 → 0.233 | 0.815 → 0.563 | 0.806 → 0.554 | 251.4 → 251.5 |
| 60 | 0.706 → 0.366 | 0.704 → 0.364 | 1.203 → 0.859 | 1.194 → 0.854 | 289.4 → 289.5 |

Median extraction time fell by 47–50% and median total constructor time by 27–31%. Median peak RSS moved by less than 0.1 MiB using the unrounded samples.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.archive_extraction --reps 5
```

Use the Phase 2 kernel and SSDDR fixture setup to replay the same four inputs.

### Verification

The complete SALSA suite gave **105 passed and 17 expected failures** in 76.09 s with frozen offline astronomy. Barrier-synchronized raw tests covered overlapping loads of both the same and different archives, disjoint directories and result storage, and recovery after a failed thread or spawned-worker request. The duplicate-member diagnostic is now an ordinary passing test. The focused archive tests cover path and destination rejection, canonical parser paths and order, early budget enforcement, sparse sizes, compressed stream integrity and recovery. [Archive tests](tests/test_archive_extraction.py) · [Session isolation tests](tests/test_concurrency.py)

The frozen science suite gave **20 passed and two expected failures** with the established tolerances. All **868 arrays** across 14 snapshot checks matched the Phase 7A control byte-for-byte on the benchmark host. Both versions matched 854 arrays from the historical files bitwise. The remaining 14 comparisons met their original tolerances on both builds, with differences in ACF, statistics and SSDDR residual/stack fields. SHA-256 checks passed for all 12 reference NPZ files, 21 input files, four decompressed astronomy snapshots and DE430. [Phase 2 manifest](tests/data/regression/manifest.json) · [Matched comparison logs](benchmarks/results/phase7b-control-science.log) · [Candidate comparison log](benchmarks/results/phase7b-candidate-science.log)

The complete SSDDR integration suite gave **94 passed** on CPython 3.12.13 with the Phase 7A fork, including the private extraction instrumentation, overlapping reductions and recovery tests. The historical SSDDR revision `c44cf546474b50a7046ab2fc8a2011c7e494dffd` was unavailable from the sibling checkout and remote. The locally available revision `11a901936af2901e91baa877381b234e0df34176` supplied the integration suite, and its on-off archive and the two boundary modules matched the Phase 2 manifest hashes. [SSDDR integration log](benchmarks/results/phase7b-ssddr.log)

## Phase 7C recoverable raw scan validation

Raw scan files are opened read-only and closed before parsing begins. File access and decoding errors, missing headers, and malformed fields or samples raise the exported `ScanLoadError`, a subclass of `ValueError`. The exception exposes `archive_name`, `scan_name`, `field` and `reason`. Direct `Scan` calls report the scan path and have no archive name. `ScanSet` reports the archive and relative member path and chains the original error. The exception can cross a process-pool boundary. The Phase 7B temporary-directory context still owns extraction cleanup. [Scan parser and exception](ncu_salsa_rt4/scan.py) · [Archive context](ncu_salsa_rt4/scan_set.py)

### Input and compatibility

- The parser checks required positional header labels and values, including the quoted source name. It validates sexagesimal RA and declination components, including the poles, and preserves signed-zero declination. Azimuth supports signed and unsigned values within one turn, and elevation uses the physical ±90° range. The UTC date must be a valid calendar date, clock fields must be in range, and UTC fractions still truncate to microseconds. The existing `datetime` path requires UTC seconds below 60. The redundant Unix timestamp, day-of-year and printed date clock have no cross-consistency policy.
- Each of the ten BBC header rows supplies four values in file order. Numeric fields must convert and floating inputs must be finite. Zero bandwidth and rest frequency are rejected because tuning divides by them. Finite zero and negative temperatures still enter the existing calibration, including the 1,000 K fallback for negatives. The parser applies no new positivity or plausibility thresholds to other finite values.
- The ACF parser requires four blocks of 4,097 finite samples in the existing second column. A missing row, missing or invalid value, nonfinite value, or contiguous extra numeric sample row raises an error. Lag labels remain uninterpreted and opaque text trailers remain accepted. The BBC 4 sample replacement and the scalar and optimized correction branches retain their existing behavior.

The fixture survey covered 400 bundled scans and the 40-scan SSDDR on-off archive. The on-off input uses BBC identifiers `7, 2, 3, 8`. Slot count validation imposes no identifier sequence, uniqueness check or polarization vocabulary. Adjacent-scan pairing continues to use encounter order. Interpretation of BBC IDs and ACF lag labels, additional trailer formats, missing or flagged sample encodings, tuning plausibility, redundant clock disagreement, and source, phase and tuning compatibility within pairs require instrument evidence. Nonfinite raw samples and temperatures now fail explicitly. Finite values that pass structural checks can still produce nonfinite intermediates or scientifically questionable results in the historical reduction. Phase 7B limits bound archive admission separately.

### Verification

The complete SALSA suite gave **134 passed and 11 expected failures** in 78.40 s with frozen offline astronomy. The converted diagnostics cover coordinate ranges, BBC row widths, nonfinite ACF samples and Tsys, missing files, and read-only files. Tests verified cleanup while the original parse exception was still reachable, and a spawned worker repeated the same valid reduction on the same PID after both a corrupt archive and a malformed scan. [Input diagnostics](tests/test_input_validation.py) · [Spawn recovery](tests/test_concurrency.py) · [Full suite log](benchmarks/results/phase7c-salsa.log)

The frozen science suite gave **20 passed and two expected failures**. All **868 arrays** matched the Phase 7B fingerprints byte-for-byte and met the original frozen tolerances. The same 854 arrays also matched the historical snapshot files bitwise on this host. SHA-256 checks passed for the 12 reference NPZ files, 21 input files, four decompressed astronomy snapshots and DE430. [Science log](benchmarks/results/phase7c-science.log) · [Phase 2 manifest](tests/data/regression/manifest.json)

All **94 SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with CPython 3.12.13 and the commit-pinned Phase 7A fork, including private extraction instrumentation and concurrent reductions. This is the available revision used in Phase 7B. The pinned historical on-off archive and two boundary modules were verified against the manifest in the same checkout. [SSDDR integration log](benchmarks/results/phase7c-ssddr.log)

## Phase 7D FITS validation and spectral grid diagnostics

`FitsSpectrum` still uses fitsio/CFITSIO. It checks that HDU 1 is a binary table with one scalar real `Pol 1` and one scalar real `Pol 2` value per row. The table must have more than 50 rows so the two 25-channel edge regions leave usable data. Required RT4 cards are checked for presence and type, with finite numeric values, positive `FREQ` and `FRQ_RANG`, a subluminal combined Doppler velocity, and a parseable UTC `DATE-OBS`. The resulting velocity grid must be finite and strictly increasing. `FitsLoadError`, a `ValueError` subclass, identifies the input by filename and the affected card, HDU or column. The reader rejects NaN and infinity in either polarization anywhere in the input, including within the edge regions. For finite samples the established reversal, edge zeroing, Stokes definitions, Doppler calculation, RMS and integrated-flux formulas carry forward. [Reader and validation](ncu_salsa_rt4/fits_spectrum.py)

The temperature is the mean of finite `TSYS1` and `TSYS2`. When either is missing or undefined, the reader uses finite legacy `TSYS` when available. Without that fallback, `tsys` is NaN, including when a current SSDDR export contains only one polarization temperature. This keeps incomplete temperature metadata distinct from a two-polarization mean. The temperature does not change the supplied spectral amplitudes.

### Channel compatibility

Catalog loading, flagging and chronological order support browsing heterogeneous observations. The matrix, mean and light-curve methods check compatibility at use time so changes to the public arrays are visible. The first chronological epoch supplies the reference velocity grid. Velocity comparisons use an absolute tolerance of `1e-6 km/s` and modern rest settings use `1e-5 Hz`. Legacy products without both polarization rest-frequency cards allow a `100 Hz` difference in the shared `FREQ` card, subject to the same velocity check. The Cep A fixture series needs this allowance for a `70 Hz` rounding difference with a maximum grid difference of approximately `4.72e-7 km/s`. Explicit modern rest settings are also checked against each other when the reference epoch is legacy.

Explicit amplitude units come from each polarization column's `TUNITn` card, with `BUNIT` as a fallback. Blank or missing labels are unknown and do not by themselves prevent an operation. Known labels within or across files must agree after stripping outer whitespace in strict mode. An unlabelled epoch cannot conceal a conflict between two labelled epochs. SALSA makes no unit assignment for unknown data. [Cube checks](ncu_salsa_rt4/fits_cube.py)

SSDDR exports with `GRIDMATCH=False` remain readable. The cube reports that declaration and checks available pairs of polarization rest-frequency, frequency endpoint and velocity endpoint cards. For those files the ordinary `FitsSpectrum` representation retains both polarization arrays, the established shared axis and the existing index-wise Stokes arithmetic. The cube provides diagnostics whenever an operation uses those arrays. Its permissive results carry no guarantee of physical alignment or scientific equivalence. Frequency offsets are intentional in RAW frequency-switch reduction, where SSDDR folding handles the switched lines. Phase 7D applies compatibility checks only to the reduced FITS operations.

By default, each affected operation emits one `SpectralGridWarning` with the observed problem categories, counts where applicable and representative files. It then uses the existing channel-index calculation. `strict=True` raises `SpectralGridError` for the same problems before combining data. Matrix and mean operations require equal channel counts in either mode. A light curve can use the existing index in the permissive mode when every epoch contains that index, with a warning for different counts. A missing index or an incompatible data-array shape raises in both modes. Standalone spectra and per-epoch integrated flux use each spectrum's own velocity grid. The public array and DataFrame schemas are the same.

```python
import warnings
from ncu_salsa_rt4 import FitsCube, SpectralGridWarning

paths = ["epoch-1.fits", "epoch-2.fits"]

# Diagnostics accompany index-wise results when dimensions allow the operation.
with warnings.catch_warnings(record=True) as diagnostics:
    warnings.simplefilter("always", SpectralGridWarning)
    mean = FitsCube(fits_files=paths).get_mean_spectrum()

# Reject scientific compatibility diagnostics for the same operation.
mean = FitsCube(fits_files=paths, strict=True).get_mean_spectrum()
```

Unit label aliases are not interpreted. The reader still uses the shared `FREQ`, `VSYS`, `DOPP_VTO` and `FRQ_RANG` convention to derive its one axis. FITS-specific null or flag encodings beyond nonfinite floating samples have no masking policy. Phase 7D provides diagnostics without interpolation, resampling, alignment or unit conversion. FITS temporary-file ownership and slicing remain pending.

### Verification

The complete SALSA suite gave **162 passed and two expected failures** with the frozen offline astronomy resources. The former FITS expected failures now pass as validation or warning checks. The related tests cover historical rest-card rounding, missing and conflicting amplitude labels, missing temperatures and legacy fallback, SSDDR exports with compatible and mismatched polarization grids, live grid changes, shape errors, and a single aggregated warning for a 25-epoch cube. [FITS diagnostics](tests/test_fits_grid_diagnostics.py) · [Input and SSDDR round-trip tests](tests/test_input_validation.py) · [Full SALSA log](benchmarks/results/phase7d-salsa.log)

The frozen science suite gave **22 passed**. All **868 arrays** across the 14 snapshot checks matched the Phase 7C control and the earlier Phase 7C fingerprints byte-for-byte, and met the original frozen tolerances. The same 854 arrays from both builds matched the historical snapshot files bitwise on this host. SHA-256 checks passed for all 12 reference NPZ files, 21 immutable inputs, four decompressed astronomy snapshots and DE430. [Phase 2 manifest](tests/data/regression/manifest.json) · [Matched control](benchmarks/results/phase7d-control-science.log) · [Candidate](benchmarks/results/phase7d-science.log)

All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with CPython 3.12.13 and the commit-pinned Phase 7A fork. The historical revision remains unavailable. The on-off archive and two boundary sources in the available checkout matched the manifest hashes. [SSDDR integration log](benchmarks/results/phase7d-ssddr.log)

## Phase 7E FITS ownership and slicing

`FitsSpectrum` now owns its fitsio/CFITSIO handle in a context and closes it as soon as the spectrum's data and metadata are materialized. A filesystem path goes directly to fitsio. The installed filename-based fitsio interface requires staging for a Python binary stream or Werkzeug `FileStorage`. The loader rewinds the caller's stream, copies it in bounded chunks to one private named file, closes the writer before CFITSIO opens the file, and unlinks the staged file on return or exception. It leaves successfully copied streams open at EOF, including when FITS validation subsequently fails. Failed copies leave the stream open where the copy stopped. Cleanup does not require the spectrum or exception to be discarded. A stream-backed spectrum's `fits_input` still records the internal pathname, which has expired when construction returns. `fits_original_fname` remains the display name for either input form. [Reader ownership](ncu_salsa_rt4/fits_spectrum.py)

### Slicing

- `FitsSpectrum.make_slice(indices)` selects channels by NumPy indexing and produces independent, writable copies of the four polarization and Stokes arrays and the velocity axis. An empty selection produces zero-length arrays. Original observation metadata, including the full-spectrum RMS, is retained. The slice needs neither the original file nor an open caller stream.
- `FitsCube.make_slice(velocities, epochs)` accepts bounds in either order. Both ranges are inclusive. It filters by MJD and selects the velocity range independently on each retained epoch's own axis. The result retains chronological order, catalog metadata, an independent copy of the flags and the original `strict` setting. Phase 7D diagnostics still apply when a later operation combines the selected channels. An independently selected window on different grids can produce different channel counts, and a matrix or mean still requires equal counts.
- With no selected epochs, the matrix has shape `(0, 0)`, the mean has zero rows and its usual columns, and the integrated-flux series has shape `(0, 5)`. Velocity and MJD access and the light curve retain the no-data `BufferError`. When epochs match and all have zero selected channels, the matrix has shape `(0, epochs)`, the mean is empty, the epochs remain readable, and the light curve raises `SpectralGridError` because no channel can be selected. [Spectrum slicing](ncu_salsa_rt4/fits_spectrum.py) · [Cube slicing and result shapes](ncu_salsa_rt4/fits_cube.py)

### Matched FITS measurements

The existing Phase 4 FITS workloads were repeated on the same host and interpreter used for Phase 7D. The inputs were the compatible 13 Cep A AVR files, repeated for larger cubes, with warm filesystem pages, preloaded stream contents, five measured repetitions and one native numerical thread. The table shows median cube construction wall time in milliseconds. [Existing workload](benchmarks/workloads.py) · [Phase 7D samples](benchmarks/results/phase7e-before.json) · [Phase 7E samples](benchmarks/results/phase7e-after.json)

| Spectra | Paths | BytesIO | FileStorage |
|---|---:|---:|---:|
| 1 | 0.65 → 0.70 | 0.70 → 0.77 | 0.72 → 0.70 |
| 4 | 2.19 → 2.25 | 2.35 → 2.59 | 2.40 → 2.64 |
| 13 | 6.94 → 6.56 | 7.80 → 7.82 | 7.57 → 7.91 |
| 52 | 25.77 → 25.00 | 29.40 → 28.84 | 29.28 → 28.88 |
| 130 | 63.46 → 65.00 | 73.26 → 74.58 | 73.48 → 73.73 |

Construction latency stayed close to the baseline on these workloads. The 130-epoch run took approximately 0.25–1.54 ms longer, depending on input form.

An instrumented 130-epoch load per input form measured open descriptors and scratch files immediately after each FITS extension opened, and again while the complete cube was retained. Each fresh process began with three descriptors. Scratch was on tmpfs. The table shows Phase 7D → Phase 7E values. RSS is in MiB and temporary allocated space is in KiB. [Resource probe](benchmarks/fits_resources.py) · [Phase 7D resources](benchmarks/results/phase7e-resource-before.json) · [Phase 7E resources](benchmarks/results/phase7e-resource-after.json)

| Input | Max descriptors during | Descriptors with cube live | Max temporary files during | Temporary files with cube live | Max allocated scratch, KiB | Allocated scratch with cube live, KiB | Peak / live RSS, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Path | 4 → 4 | 3 → 3 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 113.44 / 113.44 → 113.42 / 113.42 |
| BytesIO | 134 → 4 | 133 → 3 | 130 → 1 | 130 → 0 | 3640 → 28 | 3640 → 0 | 114.41 / 114.41 → 113.33 / 113.33 |
| FileStorage | 134 → 4 | 133 → 3 | 130 → 1 | 130 → 0 | 3640 → 28 | 3640 → 0 | 114.61 / 114.61 → 113.45 / 113.45 |

Peak logical scratch for both stream forms fell from 3,290.625 KiB to 25.3125 KiB. All forms returned to three descriptors after discard. These measurements cover a local filesystem and resident inputs. Each concurrently active stream constructor can have its own staged file, and eager cube loading still retains materialized arrays. Aggregate request sizing and process termination remain deployment concerns.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.run --section fits --reps 5 --output benchmarks/results/phase7e-replay.json
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.fits_resources --count 130
```

### Verification

The complete SALSA suite gave **176 passed and two expected failures** with frozen offline astronomy. The lifecycle tests hold the CFITSIO owner and failure traceback while checking closure, exercise a partially read stream failure and successful recovery, and keep three 130-epoch upload cubes live with no extra descriptors or scratch files. The concurrent upload test checks that each cube remains independently writable and that scratch is empty before either cube is discarded. Slicing tests cover both input forms, reversed inclusive bounds, independent sample arrays, empty results and Phase 7D warnings or errors on the selected data. [Lifecycle and slicing tests](tests/test_fits_lifecycle.py) · [Concurrent isolation](tests/test_concurrency.py) · [Full SALSA log](benchmarks/results/phase7e-salsa.log)

The frozen science suite gave **22 passed**. All **868 arrays** matched the Phase 7D fingerprints byte-for-byte and met the original frozen tolerances. The same 854 arrays from both builds matched the historical snapshots bitwise on this host. SHA-256 checks passed for the 12 reference NPZ files, 21 immutable inputs, four decompressed astronomy snapshots and DE430. [Phase 2 manifest](tests/data/regression/manifest.json) · [Science log](benchmarks/results/phase7e-science.log)

All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with CPython 3.12.13 and the commit-pinned Phase 7A fork. The historical revision remains unavailable. The on-off archive and two boundary sources in this checkout matched the manifest hashes. [SSDDR integration log](benchmarks/results/phase7e-ssddr.log)

## Phase 7F RAW and FITS import isolation

The Phase 7E package entry point imported both feature stacks. The RAW branch leads from `scan_set` to `scan`, `scan_merged` and `_raw_archive`. The FITS branch leads from `fits_cube` to `fits_spectrum`. Neither branch needs to import the other. NumPy and Astropy are shared dependencies. Phase 7A already deferred barycorrpy and its astronomy initialization until the first RAW correction. A FITS reduction already worked offline with an empty astronomy cache, although importing its entry point also loaded the RAW Python modules.

The package now resolves top-level classes and exceptions on first access through module `__getattr__` and keeps the resolved objects in its namespace. Top-level and direct submodule imports return the original classes. Public names remain visible to `dir()`, star imports and static type checkers. Star imports request both feature stacks by design. A FITS spectrum import leaves even the FITS cube module unloaded until requested. A RAW reduction in a fresh process left the SALSA FITS modules, fitsio, pandas and Werkzeug unloaded. A FITS read loaded neither the SALSA RAW modules nor mpmath or barycorrpy. RAW and FITS constructors worked in both orders in one process. This changes import timing within one installed package. The dependency list and astronomy initialization policies are unchanged. [Entry point](ncu_salsa_rt4/__init__.py) · [Isolation tests](tests/test_import_isolation.py) · [Offline lifecycle tests](tests/test_astronomy_lifecycle.py)

### Fresh-process measurements

Five fresh CPython 3.11.18 processes per scenario and build ran on the Phase 7E Linux host with one native numerical thread and socket access denied. Package-only and FITS processes had an empty astronomy cache. The FITS constructor read one historical Cep A spectrum. RAW processes loaded the 20-scan February 26 archive using the verified Phase 2 cache. The harness pinned the UT1 table after timing the import and before the first RAW constructor. That separate preparation left barycorrpy and DE430 unopened. The first RAW constructor therefore includes the normal lazy correction setup. The warmed constructor sample is an immediate second load of the same input. Times below are medians, and RSS is the resident process footprint at the stage boundary. Module counts include everything added since the harness entered the worker, including dependencies. [Runner](benchmarks/import_isolation.py) · [Phase 7E samples](benchmarks/results/phase7f-before.json) · [Phase 7F samples](benchmarks/results/phase7f-after.json)

| Scenario | Import wall, ms | Import RSS, MiB | Modules added on import | First constructor, ms | Subsequent constructor, ms |
|---|---:|---:|---:|---:|---:|
| Package only | 322.70 → 1.67 | 102.95 → 13.54 | 956 → 5 | — | — |
| FITS only | 315.31 → 224.77 | 102.91 → 84.43 | 956 → 685 | 1.25 → 1.34 | 0.61 → 0.66 |
| RAW only | 325.79 → 222.16 | 102.98 → 67.65 | 956 → 574 | 643.48 → 625.53 | 274.56 → 285.24 |

Importing only the package defers both stacks. Clients that use both eventually load both. A dedicated FITS client avoids importing the RAW stack entirely. Its measured median from import entry through the first spectrum fell from 316.55 to 226.11 ms, and RSS after that read fell from 104.76 to 86.68 MiB. For RAW, median UT1 preparation was 294.86 → 310.95 ms, and median elapsed time across import, preparation and first reduction fell from 1,260.84 to 1,170.55 ms. RAW RSS after first reduction was **175.30 → 182.57 MiB** despite only 908 modules added by that point, down from 1,282. The measured improvement is startup latency and pre-reduction footprint. These runs did not establish a lower post-reduction RAW RSS or a gain in repeated reduction speed.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.import_isolation --reps 5
```

### Verification

The complete SALSA suite gave **183 passed and two expected failures** with frozen offline astronomy. The focused run gave **10 passed**, including direct and top-level imports, class identity and pickling, FITS-only startup with an empty cache and blocked sockets, the existing astronomy lifecycle cases, and both orders of mixed RAW and FITS construction. [Focused log](benchmarks/results/phase7f-focused.log) · [Full SALSA log](benchmarks/results/phase7f-salsa.log)

The frozen science suite gave **22 passed**. All **868 arrays** matched the Phase 7E fingerprints byte-for-byte and met the original tolerances. The same 854 arrays from both builds matched the historical snapshots bitwise on this host. SHA-256 checks passed for the 12 reference NPZ files, 21 immutable inputs, four decompressed astronomy snapshots and DE430. [Phase 2 manifest](tests/data/regression/manifest.json) · [Science log](benchmarks/results/phase7f-science.log)

All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with CPython 3.12.13 and the commit-pinned Phase 7A fork. The historical revision remains unavailable. The on-off archive and two boundary sources in this checkout matched the manifest hashes. [SSDDR integration log](benchmarks/results/phase7f-ssddr.log)

## Phase 7G explicit RAW astronomy readiness

`initialize_astronomy()` is an optional, offline worker startup API. The Phase 7A fork still imports at the first barycentric correction on the automatic RAW path, with its existing named DE430 selection and IERS B getter. An application can continue to construct `ScanSet` directly. FITS reads require neither initialization nor a prepared astronomy cache. [Initializer and diagnostics](ncu_salsa_rt4/astronomy.py) · [Automatic correction path](ncu_salsa_rt4/scan.py)

The initializer resolves prepared, local files before publishing process-wide state. It reads the IERS A input and merges it through Astropy's `IERS_Auto` implementation, loads the pinned fork's separate polar-motion and pole-offset table from IERS B, and installs the chosen leap-second data in ERFA. The leap-second setup retains ERFA's earlier offsets where the supplied list starts later. Astropy's one-time UTC check runs offline before installation of the selected table. DE430 must match the SHA-256 of NAIF's full official file. The initializer opens and closes it for validation and obtains coverage for the segments used by the correction. Explicit RAW calls pass the validated local pathname for that same kernel. The ordinary per-call SPK ownership remains in Astropy.

IERS B supplies both PINT and the IERS A merge by default. Some reproducibility setups use two distinct B files. An explicit `ut1_iers_b` selects the merge input in that case, as in the Phase 2 test environment. The startup adapter supplies the selected polar-motion table to the pinned fork's existing private table slot. It does not change the fork source, its interpolation, or the correction formulas. The initializer rejects a process whose fork has already bound an automatic table. [Fork pin](pyproject.toml) · [Phase 2 astronomy setup](tests/regression/environment.py)

### Deployment and recovery

Set the Astropy cache location before starting the process. A read-only prepared cache works for the no-argument call. Installation looks for the configured `iers_auto_url` and `iers_leap_second_auto_url`, Astropy's `IERS_B_URL`, and the canonical NAIF `de430.bsp` URL. Each omitted path uses only that exact cache key. The deployment can supply absolute or relative local paths in any combination with cached inputs. Keep the kernel and any required RAW scratch paths available to the worker. Prepare, verify and roll out resources outside request processing.

```python
from ncu_salsa_rt4 import ScanSet, initialize_astronomy

# Use a prepared read-only Astropy cache selected at process startup.
diagnostics = initialize_astronomy()
observation = ScanSet("observation.tar.bz2")
print(diagnostics.ut1_mjd, diagnostics.polar_motion_mjd)
```

With a deployment-managed directory, the alternative is to call the initializer with the local files.

```python
from pathlib import Path
from ncu_salsa_rt4 import initialize_astronomy

resources = Path("/srv/rt4/astronomy")
diagnostics = initialize_astronomy(
    iers_a=resources / "finals2000A.all",
    iers_b=resources / "eopc04.1962-now",
    leap_seconds=resources / "Leap_Second.dat",
    de430=resources / "de430.bsp",
)
```

Run initialization once at startup, before any RAW request, thread pool or other code using mutable astronomy settings. It disables Astropy internet access and automatic IERS downloads process-wide. The same normalized configuration returns the same immutable report. A different configuration requires a fresh process. Missing, unreadable or invalid resources raise `AstronomyInitializationError` with the resource and failed lookup or path. The initializer leaves inputs unbound on preflight failure, so deployment can fix the missing or invalid file and retry. A worker spawned independently runs its own initializer. A POSIX worker may inherit the initialized state from a single-threaded pre-fork master after initialization returns, with no live kernel handle. The report's `initialized_pid` then identifies the master. Avoid forking while threads are running or initialization is in progress.

The report includes IERS coverage in UTC MJD, the IERS A predictive threshold and age setting, leap-list expiration, and DE430 coverage in TDB JD. Use a representative reduction to check readiness at the dates the deployment will admit. Coverage is diagnostic. PINT still uses endpoint values outside its B table, Astropy retains its IERS interpolation and predictive-age checks, and DE430 still errors outside its usable segments. The initializer performs no background updates or live resource replacement. Its pinned-fork table-slot integration and the selected Astropy cache URL keys require re-verification if those dependencies change.

### Verification

The complete SALSA suite gave **189 passed and two expected failures** with frozen offline astronomy. The focused initialization and lifecycle run gave **nine passed**. Fresh processes covered offline FITS startup, explicit preparation from a read-only cache and from local paths with an empty cache, missing or corrupt resources and retry, idempotence, configuration rejection, and single-threaded POSIX preload. A matched 20-scan reduction produced the same fingerprint in independent automatic and explicitly initialized workers using the same prepared resources. Network calls were blocked in the new probes. [Initialization tests](tests/test_astronomy_initialization.py) · [Automatic lifecycle tests](tests/test_astronomy_lifecycle.py) · [Focused log](benchmarks/results/phase7g-focused.log) · [Full SALSA log](benchmarks/results/phase7g-salsa.log)

The frozen science suite gave **22 passed**. All **868 arrays** matched the Phase 7F fingerprints byte-for-byte and met the original tolerances. The same 854 arrays from both builds matched the historical snapshots bitwise on this host. SHA-256 checks passed for the 12 reference NPZ files, 21 immutable inputs, four decompressed astronomy snapshots and DE430. [Phase 2 manifest](tests/data/regression/manifest.json) · [Science log](benchmarks/results/phase7g-science.log)

All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with CPython 3.12.13 and the unchanged Phase 7A fork. The historical revision remains unavailable. The on-off archive and two boundary sources in this checkout matched the manifest hashes. [SSDDR integration log](benchmarks/results/phase7g-ssddr.log)

## Phase 7H dependency cleanup and packaging boundaries

The default SALSA wheel continues to install both RAW and FITS support. Runtime metadata now lists Astropy once, drops the unused `validators` dependency, and declares PyERFA and jplephem directly because the Phase 7G initializer imports them. Pytest and pandas-stubs are in the `dev` dependency group. That group requires Astropy 7.2 or newer for repository diagnostics that use newer cache-path helpers. This development floor is separate from the wheel's runtime requirement. The exact barycorrpy fork pin remains `3251953265fe65344a8fa3e4e8ee374ce883a955`. SciPy and astroquery remain dependencies of the fork. SALSA still imports mpmath for legacy rounding and Werkzeug for the FITS input API. [Dependency declarations](pyproject.toml) · [Worker imports](ncu_salsa_rt4/astronomy.py) · [FITS imports and integration](ncu_salsa_rt4/fits_spectrum.py)

The runtime floors are Python 3.11, NumPy 2.0 for `np.trapezoid`, Astropy 6.1, pandas 2.2.2, fitsio 1.3, PyERFA 2.0.1.3 and jplephem 2.24. The Astropy, pandas and PyERFA floors account for NumPy 2 compatibility. Fitsio 1.3.0 was verified with its binary wheel. An exploratory fitsio 1.2.3 install attempted a source build, whose bundled CFITSIO failed on this host's GCC 16. The jplephem floor is the verified version for the initializer's context-managed SPK read. Existing reference and SSDDR environments satisfy all floors. [NumPy integration API](https://numpy.org/doc/2.2/reference/generated/numpy.trapezoid.html) · [Astropy NumPy 2 compatibility](https://docs.astropy.org/en/stable/whatsnew/6.1.html) · [pandas NumPy 2 compatibility](https://pandas.pydata.org/pandas-docs/version/2.2/whatsnew/v2.2.2.html) · [PyERFA releases](https://github.com/liberfa/pyerfa/releases)

### Installation boundaries

Phase 7F isolates imports, so RAW and FITS can execute independently. Standard extras add dependencies to a single wheel's base requirements. Installing the full set on a bare install while allowing an extra to omit one branch requires default extras, which are still a draft. The wheel therefore keeps the full default and SSDDR's existing bare dependency declaration, with no separate installation profiles. A selective profile can be revisited once the packaging tools used by downstream clients support default extras. Runtime-only installations omit the development group. [PyPA extras specification](https://packaging.python.org/en/latest/specifications/pyproject-toml/#dependencies-optional-dependencies) · [PEP 771 status](https://peps.python.org/pep-0771/)

```sh
python3 -m pip install .
uv sync --no-dev
uv sync
```

The first two commands install the full runtime package. The last includes the development group for testing. A FITS process still starts with an empty astronomy cache, and RAW workers can opt into [explicit initialization](#phase-7g-explicit-raw-astronomy-readiness).

### Clean installs and regressions

Built the wheel from a scratch copy of the source tree. Its contents were the SALSA package, license and distribution metadata. Three isolated non-editable Python 3.11 environments passed `uv pip check`: the recorded Phase 7G versions, the declared numerical dependency floors, and a fresh unconstrained full resolution. The floor run used NumPy 2.0.0, Astropy 6.1.0, fitsio 1.3.0, pandas 2.2.2, PyERFA 2.0.1.3 and jplephem 2.24. The unconstrained smoke run resolved NumPy 2.4.6 and Astropy 8.0.3 in its disposable environment. All three checks imported from the installed wheel outside the checkout, confirmed the exact fork commit, verified that pytest, pandas-stubs and validators were absent, integrated a FITS spectrum with an isolated empty cache, and explicitly initialized and reduced the 20-scan RAW archive with network calls blocked. These are installation and smoke checks, with scientific comparisons performed in the recorded Phase 7G environment. [Recorded-version install](benchmarks/results/phase7h-full-install.log) · [Floor install](benchmarks/results/phase7h-minimum-install.log) · [Unconstrained install](benchmarks/results/phase7h-default-install.log)

The complete SALSA suite gave **189 passed and two expected failures** with frozen offline astronomy. The science suite gave **22 passed**, with all **868 arrays** matching Phase 7G byte-for-byte and meeting the frozen tolerances. SHA-256 verification covered 12 scientific NPZ files, 21 immutable inputs, four decompressed astronomy snapshots and DE430. All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with the unchanged fork. The historical revision remains unavailable. Its on-off archive and two boundary sources matched the manifest hashes in the available checkout. [SALSA log](benchmarks/results/phase7h-salsa.log) · [Science log](benchmarks/results/phase7h-science.log) · [SSDDR log](benchmarks/results/phase7h-ssddr.log)

## Phase 7I RAW ACF text parsing

The parser uses a mapped split, second-column selection and Python `float()` conversion for each of the four 4,097-row blocks. This avoids a Python-level validation loop on valid input and checks finiteness once on the resulting NumPy array. A lexical failure retains the successfully converted prefix. The parser checks that prefix for nonfinite values before reporting the failed token, preserving the first invalid sample and its one-based BBC slot and row. It validates counts and sample values before the historical BBC 4 replacement. The four lists of Python floats remain available separately from the NumPy array. Direct calls with byte-string rows fall back to their own `split()` method. Header parsing, decoding, time precision, accepted extra columns, and the existing opaque-trailer rule retain their Phase 7C semantics. [ACF parser](ncu_salsa_rt4/scan.py) · [Parser equivalence tests](tests/test_raw_parser.py)

A single-scan microbenchmark on the 20-scan February 26 archive measured about 2.17 ms for the Phase 7H converter, 1.78 ms for mapped Python conversion and validation, 1.98 ms for joining the sample tokens for `np.fromstring`, and 1.07 ms for unchecked column selection with `np.loadtxt`. The latter two matched the test scan bitwise but rejected valid Python numeric tokens such as `1_000` and Unicode digits. `np.fromstring` also parsed `nan(payload)` differently from Python, and its incomplete-parse behavior cannot serve as row validation. A guarded `np.loadtxt` prototype with a Python float converter, ASCII framing checks and a count check took about 2.32 ms. A plain list comprehension with NumPy validation was close to mapped conversion but did not retain the successfully converted prefix for diagnostics. These alternatives were kept out of production. [Parser experiments](benchmarks/results/phase7i-parser-alternatives.log) · [Guarded experiment](benchmarks/results/phase7i-guarded-parser.log) · [Python loop comparison](benchmarks/results/phase7i-python-parser.log)

### Matched profile

Each archive ran in five fresh CPython 3.11.18 processes per build on the Phase 7H Fedora host, with one native numerical thread, identical frozen astronomy resources and warm input pages. The instrumentation measures text `readlines()`, header parsing outside the timestamp method, DATE/UTST parsing plus time initialization, ACF conversion and validation, the complete parser, and the complete constructor. These spans are nested, so their times should not be added together. The table shows median wall / process CPU milliseconds, Phase 7H → Phase 7I. [Runner](benchmarks/raw_parsing.py) · [Phase 7H samples](benchmarks/results/phase7i-before.json) · [Phase 7I samples](benchmarks/results/phase7i-after.json)

| Scans | File read | Other headers | Timestamp and time metadata | ACF parsing | Complete parser | Complete constructor |
|---|---:|---:|---:|---:|---:|---:|
| 20 | 6.70 / 6.70 → 6.53 / 6.47 | 0.77 / 0.75 → 0.76 / 0.76 | 3.98 / 3.94 → 3.86 / 3.86 | 45.80 / 45.67 → 38.53 / 38.36 | 60.34 / 59.38 → 52.13 / 51.89 | 282.01 / 280.86 → 273.84 / 272.30 |
| 30 | 9.61 / 9.55 → 9.54 / 9.48 | 1.11 / 1.10 → 1.12 / 1.11 | 7.22 / 7.18 → 7.17 / 7.17 | 68.13 / 67.67 → 58.10 / 57.95 | 89.70 / 89.16 → 80.23 / 79.82 | 423.07 / 421.63 → 416.11 / 414.63 |
| 40 | 12.73 / 12.65 → 13.17 / 13.15 | 1.45 / 1.44 → 1.45 / 1.44 | 8.96 / 8.94 → 8.74 / 8.73 | 89.75 / 89.49 → 76.74 / 76.53 | 117.71 / 117.37 → 105.20 / 104.89 | 577.89 / 570.50 → 547.25 / 545.30 |
| 60 | 19.02 / 18.85 → 18.97 / 18.94 | 2.21 / 2.19 → 2.07 / 2.06 | 12.89 / 12.67 → 11.82 / 11.81 | 138.16 / 136.78 → 114.66 / 114.36 | 179.50 / 177.50 → 154.72 / 154.33 | 874.94 / 866.09 → 828.81 / 825.94 |

| Scans | ACF wall speedup | Complete parser speedup | Constructor speedup | Peak / retained RSS, MiB |
|---|---:|---:|---:|---:|
| 20 | 1.19× | 1.16× | 1.03× | 179.95 / 179.95 → 179.91 / 179.91 |
| 30 | 1.17× | 1.12× | 1.02× | 198.69 / 198.69 → 198.65 / 198.65 |
| 40 | 1.17× | 1.12× | 1.06× | 217.38 / 217.38 → 217.41 / 217.41 |
| 60 | 1.21× | 1.16× | 1.06× | 255.20 / 255.20 → 255.23 / 255.23 |

Constructor ranges overlapped for the 20- and 30-scan cases. Results reflect the tested archives, host and five samples per build. File, timestamp and reduction differences outside the parser are measurement variation. RSS includes the prepared worker and live observation, and stayed essentially the same. Intermediate-buffer lifetime is outside Phase 7I.

The malformed diagnostics returned identical fields and reasons in all matched runs. Each worker timed batches of 25 calls on in-memory invalid rows. The typical second-row lexical failure rose from about 1.7–1.8 µs to 3.7–3.9 µs in wall time. Final-row lexical failures fell from 1.90–1.96 ms to 1.82–1.86 ms, and final-row nonfinite failures fell from 1.88–1.95 ms to 1.80–1.83 ms. A truncated block remained about 1 µs. Process CPU timings are in the raw samples.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.raw_parsing --reps 5
```

### Verification

An independent Python `float(row.split()[1])` oracle matched **7,210,720 ACF samples across 440 scans** bitwise, before and after the BBC 4 replacement. This covered all bundled RAW archives and the 40-scan SSDDR on-off archive. The focused cases cover signed zero, subnormal and rounding-boundary values, accepted Unicode and underscore tokens, byte-string rows, extra fields and ordered failures. All four profiled constructor fingerprints also matched across builds. [Archive bit audit](benchmarks/results/phase7i-acf-bits.log) · [Focused parser tests](tests/test_raw_parser.py)

The complete SALSA suite gave **195 passed and two expected failures** with frozen offline astronomy. The scientific suite gave **22 passed**, with all **868 arrays** matching Phase 7H bit-for-bit and passing the original tolerances. The SHA-256 checks verified 12 reference NPZ files, 21 immutable inputs, four decompressed astronomy snapshots and DE430. [Complete suite log](benchmarks/results/phase7i-salsa.log) · [Scientific comparison](benchmarks/results/phase7i-science.log) · [Phase 2 manifest](tests/data/regression/manifest.json)

All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with the unchanged fork. The historical revision remains unavailable. The on-off input and two boundary sources in the available checkout matched the manifest hashes. [SSDDR integration log](benchmarks/results/phase7i-ssddr.log)

## Phase 7J RAW intermediate-buffer ownership

`ScanSet` retains its existing diagnostic attributes by default. Callers that need the reduced observation can opt in to compact memory on each construction. Both scalar and optimized reduction support the option, including the existing threaded scan processing.

```python
from ncu_salsa_rt4 import ScanSet

observation = ScanSet("observation.tar.bz2", compact_memory=True)
observation.save_to_file_json("spectra.json")
```

| Buffer | Default ownership | Compact lifetime |
|---|---|---|
| `bbc1I` through `bbc4I` | Four lists of Python floats per scan, separate from the parsed ACF ndarray | Released after parsing and validation. |
| `auto` | Parsed, corrected and windowed arrays replace one another. The final windowed `(4, 4097)` float64 array remains live. | Released after temperature calibration, the last stage that reads it. |
| `auto0tab`, `zero_lag_auto`, `zero_lag_auto_raw` | In the optimized path, the column views keep the full bias-subtracted ACF allocation live. The two zero-lag views alias the same values. | The optimized path copies the two distinct columns into a 64-byte parent and keeps the aliases. Scalar stats retain their original storage. |
| `auto_prepared_to_fft`, `spectr_bbc` | The `(4, 8192)` complex128 FFT input and `(4, 8192)` float64 output remain live. | Released when the FFT stage returns. |
| `spectr_bbc_final` | The selected half is copied into its own `(4, 4096)` float64 buffer before calibration. | Retained with independent storage in both modes. |
| `MergedScan.pols`, `backupPols`, `tsys` | The two polarization buffers are separate writable arrays. The pair's temperature list refers to its constituent scans' arrays. | Same ownership in both modes. |

After compact construction, the four parsed lists, `auto`, `auto_prepared_to_fft` and `spectr_bbc` are absent. Use the default mode for post-reduction access to those diagnostics or workflows that inspect intermediate scan stages on a retained object. Final spectra, scan and pair metadata, archive order, pair timestamps, JSON export and pair editing remain available. The SSDDR observation adapter, FITS export and pair editing code use the retained products and metadata. The private extraction and per-scan hook signatures are unchanged. The scientific capture harness snapshots the requested stages before release, including parsed, corrected and windowed ACF, rotated FFT input and both FFT outputs. [RAW reduction](ncu_salsa_rt4/scan_set.py) · [Pair ownership](ncu_salsa_rt4/scan_merged.py) · [Scientific capture](tests/regression/capture.py) · [SSDDR observation adapter](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py) · [SSDDR pair edits](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/dataClass.py)

### Matched memory and latency measurements

The Phase 7I source copy and Phase 7J compact mode ran in five fresh processes per archive and mode. Runs alternated control and compact on CPU 6 of the same Fedora i7-13650HX host, with CPython 3.11.18, one native numerical thread, identical checksum-verified offline astronomy files and warm input pages. Constructor time includes extraction, parsing, reduction and merging. Linux RSS was sampled before construction, with the completed observation still live, and immediately after discarding it. The benchmark reset the process RSS high-water mark before construction. The prepared worker began at about 152 MiB RSS in both modes. Values are medians, Phase 7I → Phase 7J compact. [Interleaved samples](benchmarks/results/phase7j-interleaved.json) · [Benchmark runner](benchmarks/raw_memory.py)

| Scans | Unique NumPy buffers, MiB | Shallow Python containers, MiB | Parsed ACF lists and floats, MiB | Peak / live RSS, MiB | Post-discard RSS, MiB | Constructor wall / CPU, ms |
|---|---:|---:|---:|---:|---:|---:|
| 20 | 25.02 → 5.02 | 2.59 → 0.07 | 10.02 → 0 | 180.00 / 180.00 → 155.09 / 155.09 | 158.77 → 155.09 | 419.44 / 413.11 → 443.34 / 436.73 |
| 30 | 37.53 → 7.53 | 3.89 → 0.11 | 15.03 → 0 | 198.82 / 198.82 → 155.09 / 155.09 | 163.80 → 155.09 | 617.41 / 610.67 → 652.13 / 644.37 |
| 40 | 50.03 → 10.03 | 5.19 → 0.14 | 20.05 → 0 | 217.61 / 217.61 → 155.04 / 155.04 | 161.19 → 155.04 | 875.42 / 861.46 → 829.64 / 820.39 |
| 60 | 75.05 → 15.05 | 7.78 → 0.22 | 30.07 → 0 | 255.26 / 255.26 → 159.33 / 159.33 | 167.12 → 159.45 | 1,708.14 / 1,690.40 → 1,651.48 / 1,634.82 |

For 60 scans, the compact option releases 30 MiB of complex FFT inputs, 15 MiB of full FFT outputs and 15 MiB across windowed ACF and the optimized statistic parents. The retained spectral arrays account for 15 MiB across final scans, merged spectra and independent pair backups. The buffer audit counts directly held NumPy allocations once, following array bases. Container bytes count shallow dictionaries, lists and tuples on the observation, scan and pair objects. The parsed ACF list estimate overlaps the shallow list count and includes the float objects, with three repeated references per scan after the BBC 4 replacement. These figures are partial object-graph measurements. RSS also includes allocator pages, dependencies and astronomy state. Compact and control timing ranges overlap, and median wall changes range from about 6% slower to 5% faster across the cases.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 6 .venv/bin/python -m benchmarks.raw_memory --reps 5 --control-source /path/to/phase7i
```

### Repeated requests and disposal

The existing natural-GC lifecycle mixed 20- and 30-scan RAW reductions, FITS cubes and intentionally broken RAW archives. The benchmark opened and discarded one observation at a time in each warm worker. RSS and weak references were sampled after each request. The final explicit collection and glibc trim were benchmark-only diagnostics, run after the last sample. Values are Phase 7I → Phase 7J compact, in MiB. [60-request control](benchmarks/results/phase7j-before-60.json) · [60-request compact](benchmarks/results/phase7j-compact-60.json) · [300-request control](benchmarks/results/phase7j-before-300.json) · [300-request compact](benchmarks/results/phase7j-compact-300.json)

| Requests | Worker peak RSS | Highest post-discard RSS | Final post-discard RSS | After diagnostic GC | After diagnostic trim |
|---|---:|---:|---:|---:|---:|
| 60 | 203.25 → 176.14 | 161.30 → 159.84 | 156.62 → 154.50 | 156.62 → 154.50 | 148.61 → 134.00 |
| 300 | 203.35 → 178.50 | 201.29 → 158.35 | 201.29 → 154.70 | 201.29 → 154.70 | 150.09 → 135.72 |

Every request left three open descriptors and zero live weak references to the tracked observation, scan and pair objects or FITS spectra. All 55 successful requests in each 60-request run and all 275 in each 300-request run matched their worker's first-product checksums bitwise. Five and 25 malformed requests respectively raised the expected recoverable archive error and subsequent requests succeeded. Extraction scratch paths were removed. The final collection had no measurable effect on RSS, while trimming returned pages. These runs point to allocator retention as a contributor to post-discard RSS on this host. They exercise sequential disposal and provide a snapshot of allocator behavior under the tested mix. Compact mode still parses all ACF arrays before reduction and retains required final spectra and backups for the application's chosen observation lifetime.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.concurrency --section lifecycle --lifecycle-policy natural \
    --requests 300 --compact-memory --output /tmp/salsa-compact-lifecycle.json
```

### Verification

Three focused ownership cases passed across scalar, optimized and threaded reduction. They verify bitwise final products, independent observations, the optimized zero-lag alias and its small parent allocation, shared pair temperatures, writable pair rows, backup restoration and JSON export. [Ownership tests](tests/test_raw_compact_memory.py) · [Test log](benchmarks/results/phase7j-focused.log)

The complete SALSA suite gave **198 passed and two expected failures** with frozen offline astronomy. The expected failures cover RAW pairing metadata and concurrent writes to a shared JSON destination. [Complete SALSA log](benchmarks/results/phase7j-salsa.log)

The scientific suite gave **22 passed in each mode**. All **868 reference arrays** matched Phase 7I byte-for-byte in both default and compact mode, including diagnostic arrays captured before release. Both modes met the frozen tolerances and reproduced the same 854 bitwise matches to the historical goldens. SHA-256 checks verified 21 immutable inputs, 12 reference NPZ files, four decompressed astronomy snapshots and DE430. [Manifest](tests/data/regression/manifest.json) · [Default science log](benchmarks/results/phase7j-science.log) · [Compact science log](benchmarks/results/phase7j-compact-science.log)

All **94 available SSDDR integration cases** passed on revision `11a901936af2901e91baa877381b234e0df34176` with the Phase 7A fork. Eight focused SSDDR cases also passed with compact mode enabled through the test harness, covering both observation modes, archive reference products and concurrent extraction instrumentation. The historical SSDDR checkout remains unavailable. Its on-off archive and two boundary sources matched the manifest hashes in the available checkout. [Complete SSDDR log](benchmarks/results/phase7j-ssddr.log) · [Compact SSDDR log](benchmarks/results/phase7j-compact-ssddr.log)

## Phase 8 final integration audit

The production tree under review is `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, which was already the local `main` and `origin/main` tip when the audit began. The original implementation is `401ff26360ce2358d5ebc1b7147a6e92bcafdb09`. Phase 8 changed benchmark and test instrumentation only. The existing project version is `0.2.0`.

### Matched performance and memory

The control used the exact Phase 1 production files and the upstream barycorrpy 0.4.4 wheel. The candidate used barycorrpy 0.5.0 from fork commit `3251953265fe65344a8fa3e4e8ee374ce883a955`. Both used the same CPython 3.11.18 interpreter on Fedora 44 x86-64 on an i7-13650HX, with NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2, pandas 3.0.5 and the rest of the same installed dependency environment. This is a whole-build comparison that includes the barycorrpy change. The same checksum-verified Phase 2 IERS A, separate PINT and UT1-merge IERS B tables, leap seconds, and DE430 served both RAW builds offline. Timings use warm input pages, tmpfs scratch and one native numerical thread. The host used the `powersave` CPU governor and also ran verification jobs. The single-request measurements alternate builds on a pinned core to reduce timing drift. [Matched runner](benchmarks/final_audit.py) · [Raw, stage and startup samples](benchmarks/results/phase8-single.json) · [Resource manifest](tests/data/regression/manifest.json)

RAW construction is optimized sequential. Values below are medians, in milliseconds. Constructor measurements use five fresh workers per mode and input with astronomy prepared before timing. Each stage profile uses a separate instrumented process in three repetitions per build. The parser span includes reading scan files and metadata, and the ACF span is within it. All four final-product fingerprints matched across the three builds.

| Scans | Constructor wall, Phase 1 / default / compact | Constructor CPU, Phase 1 / default / compact | Extraction, Phase 1 → default | Full parser, Phase 1 → default | ACF conversion, Phase 1 → default |
|---|---:|---:|---:|---:|---:|
| 20 | 441.1 / 334.1 / 318.9 | 437.9 / 329.1 / 316.3 | 217.8 → 113.1 | 53.8 → 52.1 | 40.2 → 38.5 |
| 30 | 653.5 / 491.9 / 492.8 | 646.2 / 484.0 / 482.2 | 337.2 → 175.7 | 82.3 → 78.5 | 61.6 → 57.7 |
| 40 | 955.8 / 647.1 / 605.2 | 939.6 / 633.3 / 595.7 | 471.2 → 239.9 | 114.7 → 107.5 | 83.5 → 78.2 |
| 60 | 1,345.0 / 922.4 / 881.9 | 1,330.3 / 904.9 / 871.2 | 727.2 → 384.0 | 168.9 → 164.0 | 125.7 → 118.9 |

Default construction took 24–32% less wall time. Extraction fell 47–49% and accounts for most of the measured stage improvement. The validated ACF conversion took 4–6% less time than the original unchecked parser on these files. Compact timing ranges overlap default on several archives. Treat compact mode as a memory option.

| Scans | Peak RSS, Phase 1 / default / compact | Live RSS, Phase 1 / default / compact | Post-discard RSS, Phase 1 / default / compact | Live NumPy buffers, Phase 1 / default / compact |
|---|---:|---:|---:|---:|
| 20 | 186.0 / 192.5 / 193.2 | 174.1 / 177.3 / 162.9 | 180.5 / 170.0 / 163.0 | 25.02 / 25.02 / 5.02 |
| 30 | 190.3 / 196.2 / 192.3 | 190.3 / 196.2 / 162.0 | 199.8 / 175.1 / 162.1 | 37.53 / 37.53 / 7.53 |
| 40 | 209.2 / 215.1 / 192.4 | 209.2 / 215.1 / 162.0 | 214.3 / 178.3 / 164.3 | 50.03 / 50.03 / 10.03 |
| 60 | 247.1 / 252.8 / 192.6 | 247.1 / 252.8 / 162.9 | 254.8 / 179.6 / 166.2 | 75.05 / 75.05 / 15.05 |

Memory figures are in MiB. Peak RSS is Linux `VmHWM`, reset just before the constructor and still bounded below by the resident preparation footprint. Phase 1 workers began construction at roughly 177–180 MiB and present workers at 192–193 MiB. Live and post-discard RSS are point samples. Post-discard follows a checksum and ownership inspection so the earlier peak can be lower than the later post-discard sample. Phase 1 retained all immediately discarded observation, scan and pair objects in this probe, versus zero in both current modes. Compact releases about 80% of the counted NumPy bytes and the four parsed Python-float lists per scan. At 60 scans those lists and floats account for another 30.07 MiB. [Buffer definitions](#phase-7j-raw-intermediate-buffer-ownership)

### Startup

Each value is the median of five fresh processes on the same core, using the same offline prepared cache even for package and FITS import so Phase 1 can start. First RAW construction includes any lazy initialization remaining after the harness pins the frozen UT1 table. RSS and module counts are sampled immediately after import. Module counts include dependencies added by the measured import.

| Entry point | Import wall, ms | Import RSS, MiB | Modules added | First constructor, ms | Next constructor, ms |
|---|---:|---:|---:|---:|---:|
| Package | 724.58 → 1.76 | 129.82 → 13.51 | 1,233 → 5 | — | — |
| FITS spectrum | 727.36 → 228.67 | 129.82 → 84.47 | 1,233 → 685 | 1.11 → 1.25 | 0.56 → 0.64 |
| RAW | 710.78 → 219.22 | 130.88 → 68.23 | 1,233 → 574 | 425.30 → 610.13 | 400.17 → 277.00 |

FITS import through the first read took 728.47 → 229.98 ms. RAW import, UT1 fixture preparation and first reduction together took 1,387.65 → 1,145.25 ms. The current first RAW constructor absorbs work done by the original eager import. In a separate empty-cache probe on the same host, the control failed at the IERS B lookup for both package and FITS entry points. The candidate imported the package and read FITS successfully. [Import samples](benchmarks/results/phase8-single.json) · [Empty-cache probe](benchmarks/results/phase8-empty-startup.log) · [Import harness](benchmarks/import_isolation.py)

### FITS loading and cube operations

The FITS benchmark used the 13 compatible Cep A spectra, repeated in the 130-epoch load, with warm paths and pre-read payloads for streams. Fresh workers on CPU 10 entered the FITS feature without preparing RAW astronomy. Phase 1 still uses the shared prepared cache at its eager import. The table shows wall milliseconds, Phase 1 → current, using medians across three workers with seven timed samples each. Compact mode affects only RAW. [FITS samples and resource probes](benchmarks/results/phase8-fits.json)

| Load | Path | BytesIO | FileStorage |
|---|---:|---:|---:|
| `FitsSpectrum` | 0.452 → 0.506 | 0.542 → 0.588 | 0.548 → 0.591 |
| `FitsCube`, 1 epoch | 0.637 → 0.682 | 0.653 → 0.750 | 0.647 → 0.709 |
| `FitsCube`, 13 epochs | 6.219 → 6.939 | 6.978 → 8.066 | 7.051 → 7.858 |
| `FitsCube`, 130 epochs | 61.090 → 70.747 | 69.934 → 80.771 | 70.069 → 80.967 |

| Cube epochs | Stokes I matrix | Mean spectrum | Integrated flux | Light curve |
|---|---:|---:|---:|---:|
| 13 | 0.027 → 0.160 | 0.102 → 0.262 | 1.025 → 1.049 | 0.020 → 0.159 |
| 130 | 0.317 → 1.690 | 0.478 → 2.058 | 10.225 → 10.682 | 0.066 → 1.488 |

FITS load validation adds measurable time. Matrix, mean and light-curve calls check live compatibility arrays on each operation, adding about 1.37–1.58 ms at 130 epochs. Flux integration uses each spectrum's own grid and its timing stayed close to baseline. For a live 130-epoch stream cube, descriptors fell from 133 to 3 and retained scratch fell from 130 files (3,640 KiB allocated) to zero. During construction, the stream probe saw up to 134 → 4 descriptors and 130 → 1 temporary files. File reads and owner cleanup complete before returning each spectrum. The three forms used similar observed memory. Peak/live/post-discard RSS for BytesIO was 132.65/132.65/132.65 → 106.44/106.44/100.92 MiB. The smaller FITS-only footprint includes deferring the RAW dependencies.

### Concurrent requests

On four physical cores, the existing Phase 5 request harness ran three eight-request same-archive waves and three twelve-request mixed waves per configuration. Each mixed wave contained four RAW reductions and eight FITS cube requests. The measurement includes request-local loading, science checksums, and disposal. Each mode used one native numerical thread and sequential scans within each RAW request. Throughput is the median across waves. Peak is the highest sampled aggregate RSS across waves, including the coordinator and counting shared pages per process. PSS is aggregate proportional memory after the last mixed wave. All request and cross-build fingerprints matched bitwise. [Concurrency samples](benchmarks/results/phase8-concurrent.json)

| Execution | Same RAW, requests/s, Phase 1 / default / compact | Mixed, requests/s, Phase 1 / default / compact | Mixed peak RSS, MiB | Final mixed PSS, MiB |
|---|---:|---:|---:|---:|
| Sequential | 2.47 / 3.57 / 3.55 | 4.00 / 5.63 / 5.78 | 1,502.5 / 221.4 / 172.0 | 1,205.1 / 140.2 / 132.0 |
| Four threads | 3.64 / 5.04 / 5.34 | 7.02 / 8.26 / 7.42 | 1,088.8 / 379.9 / 219.1 | 931.6 / 234.9 / 184.6 |
| Four spawned workers | 8.82 / 12.75 / 13.99 | 12.69 / 17.91 / 18.59 | 2,153.3 / 773.0 / 673.4 | 2,033.7 / 543.1 / 495.1 |

Mixed p95 end-to-end latency for the four spawned workers was 0.945 / 0.670 / 0.645 seconds, taking the median of each wave's p95. The compact threaded mixed result also shows that lower memory does not guarantee higher throughput. The waves are a capacity comparison on this host. Queue lengths, request sizes and worker lifetimes in deployment will affect throughput and memory.

For replay, extract `ncu_salsa_rt4/` from the Phase 1 commit into a separate directory and unpack the upstream barycorrpy 0.4.4 wheel there. Run the benchmark with the Phase 2 resources and a new output path for each section.

```sh
taskset -c 6 .venv/bin/python -m benchmarks.final_audit --section single \
  --phase1-source /path/to/phase1 --output /tmp/salsa-final-single.json
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.final_audit --section concurrent \
  --phase1-source /path/to/phase1 --output /tmp/salsa-final-concurrent.json
```

### Repeated requests and disposal

One worker per mode processed the same 60- and 300-request mixes on CPU 6 with natural garbage collection. The 300-request mix contained 100 20-scan reductions, 100 30-scan reductions, 75 FITS cube requests and 25 malformed archives. Every successful request matched the common checksums. Every malformed archive raised the expected read error, and later requests continued. At the request boundaries descriptors stayed at three and extraction directories were gone in all modes. RSS values below are MiB, Phase 1 / default / compact. [Lifecycle samples](benchmarks/results/phase8-lifecycle.json)

| Requests | Worker peak RSS | Highest post-discard RSS | Final post-discard RSS | Tracked objects still live at final sample |
|---|---:|---:|---:|---:|
| 60 | 1,504.80 / 204.10 / 176.62 | 1,490.84 / 160.50 / 159.68 | 1,214.86 / 156.73 / 152.48 | 246 / 0 / 0 |
| 300 | 1,904.09 / 204.30 / 180.38 | 1,901.80 / 201.11 / 158.30 | 1,863.88 / 201.11 / 154.62 | 1,293 / 0 / 0 |

The current modes had zero live tracked objects at every request boundary. At 300 requests, a diagnostic collection cleared the control's remaining object references and lowered its RSS to 1,660.02 MiB. A subsequent allocator trim reduced it further to 376.69 MiB. Collection left both current modes' RSS unchanged. The diagnostic trim reduced default to 150.12 MiB and compact to 135.59 MiB. This distinguishes the control's delayed cyclic collection from allocator retention after current observations are freed. Neither diagnostic runs during requests. The bounded trial measures normal disposal under the replay workload.

### Science and compatibility verification

- Full SALSA runs passed **198 tests with two expected failures** per mode. The compact harness enabled opt-in for in-process RAW constructors while preserving explicitly tested mode choices and fresh-process startup tests. The concurrency checks now inspect independent retained buffers and assert release of compact diagnostics. The first compact run exposed two test assumptions about retained diagnostics, which the revised assertions cover in both modes. The separate concurrent benchmark also passed the compact flag into independently spawned workers. [Default suite](benchmarks/results/phase8-salsa-final.log) · [Compact suite](benchmarks/results/phase8-compact-salsa.log) · [Concurrency assertions](tests/test_concurrency.py)
- The frozen science suite passed **22 tests per mode**, comparing **868 arrays in each**. All hashes matched Phase 7J and the two Phase 8 modes matched each other. Both matched 854 historical arrays bitwise and all 868 passed the original tolerances. The SHA-256 checks verified 21 immutable inputs, 12 reference NPZ files, four decompressed astronomy snapshots and DE430. The independent February 2026 C04 excerpt also matched its Phase 3 hash. [Default science](benchmarks/results/phase8-science.log) · [Compact science](benchmarks/results/phase8-compact-science.log) · [Manifest](tests/data/regression/manifest.json)
- All **94 available SSDDR integration cases passed in each mode** on SSDDR `11a901936af2901e91baa877381b234e0df34176` with CPython 3.12.13 and the exact fork. This exercised the historical and current adapters, private extraction instrumentation, overlapping loads, writable merged spectra, on-off and frequency-switch products, and current FITS export. It used the candidate source in the integration process. The historical SSDDR checkout `c44cf546...` was unavailable. The on-off archive and two boundary sources in the available checkout matched the frozen manifest. [Default SSDDR](benchmarks/results/phase8-ssddr.log) · [Compact SSDDR](benchmarks/results/phase8-compact-ssddr.log)

### Clean installations

Built `ncu_salsa_rt4-0.2.0-py3-none-any.whl` from an archived copy of the clean candidate tree using the declared setuptools backend. Wheel SHA-256 was `90ae12f661b66e884c8e41e436c2c5cd0779644fad481a6ff9e2576e80b56362`. Standard pip 26.0.1 and uv 0.11.7 each resolved and installed the wheel with dependencies into a separate fresh CPython 3.11.18 environment. Both dependency checks passed. The installed wheel metadata contained the standard PEP 508 VCS requirement and the installed fork recorded the exact pinned commit. Development dependencies were absent. This resolution used NumPy 2.4.6, Astropy 8.0.3, fitsio 1.4.2, pandas 3.1.2 and mpmath 1.4.1. Frozen numerical regression used the recorded benchmark environment. [Build](benchmarks/results/phase8-build.log) · [pip install and check](benchmarks/results/phase8-pip-install.log) · [uv install and check](benchmarks/results/phase8-uv-install.log)

Each installed environment ran from outside the checkout with sockets blocked. FITS started with an empty astronomy cache. Automatic RAW initialized with a prepared cache and the frozen UT1 merge. Explicit RAW initialized from that read-only cache, returned the same readiness report on repeat, and reduced the observation in compact mode. The four automatic/explicit 20-scan output checksums matched across both installers. A cold environment resolving the VCS dependency needs access to the pinned Git object and the other dependency artifacts. [pip smoke](benchmarks/results/phase8-pip-smoke.log) · [uv smoke](benchmarks/results/phase8-uv-smoke.log)

### Production review and integration conditions

- Top-level and direct import paths, original positional constructor arguments, default full RAW diagnostics, SSDDR reduction stages and pair editing contracts survive the production diff. The new archive budgets, FITS strictness and compact memory settings are keyword-only. `Scan.read_data` now names its argument `lines`, so a direct caller using the old `a=` keyword needs to pass rows positionally. The SSDDR checkout has no caller of that method. Stream-backed `FitsSpectrum.fits_input` still reports the staged pathname, whose file is now gone when construction returns. Callers that need the input afterward own their original stream or file.
- The two expected failures remain deliberate follow-up items. RAW pairing uses adjacent encounter order and can silently pair mismatched source, tuning or BBC slots. Concurrent JSON writes to the same destination can overwrite each other. Use trusted instrument ordering and a unique explicit JSON destination per request. Use a request-specific FITS catalog or flags policy to control which path inputs are filtered.
- Instrument evidence is still needed for pair identity and phase rules, BBC IDs, ACF lag or flag encodings, the first-scan LSR pointing, integer-MHz rest matching, shared LO and quarter-band shift, negative-temperature fallback and exact scalar/optimized Van Vleck boundary differences. The barycorrpy epoch argument and out-of-coverage polar-motion endpoint behavior remain documented scientific questions. The February 2026 covering-table replay measured a small effect for those observations. For deployments, check observation-epoch coverage against the selected IERS and leap resources before admitting RAW work. Frozen regression characterizes behavior on these inputs.
- Use strict FITS grid validation when physical channel compatibility is required. Resolve unknown historical units separately. Permissive mode combines existing channel indices and can return scientifically inequivalent results. SSDDR retains folding and source-specific reduction responsibilities. The validation and ownership probes cover Linux and the available Python versions, with filesystem and deployment conditions outside those observations still requiring local checks.
- SSDDR's declared and locked dependency still targets `401ff26360ce2358d5ebc1b7147a6e92bcafdb09`. Integration requires an explicit candidate pin, a refreshed SSDDR lock and an installed-environment smoke on the target deployment. Keep compact mode opt-in through that rollout. Use prepared astronomy resources before starting long-lived RAW workers. Set archive and upload budgets at admission and bound concurrent work against scratch and memory capacity. Cleanup after abrupt worker termination remains the deployment's responsibility. The four-worker spawn result provides a measured starting point for the throughput and memory trade-off. [SSDDR pin](../simpleSingleDishDataReductor/pyproject.toml#L36) · [SSDDR lock](../simpleSingleDishDataReductor/uv.lock#L652)

**Verdict.** Ready for SSDDR integration testing at the candidate pin. Refresh the SSDDR lock and run its installed-environment smoke before rollout. The reviewed reduction and FITS contracts passed both mode suites, the frozen scientific comparisons and the clean installation checks.
