# NCU SALSA RT4 maintainer notes

## RT4 VO Git workflow

- Before editing, run `git status --short --branch` and `git fetch origin`. Preserve existing work. Use a separate worktree if switching branches would mix unrelated changes.
- For each new task, create a dedicated branch from the freshly fetched `origin/main` with `git switch --no-track -c <task-branch> origin/main`. If the fetch fails or the remote tip cannot be verified, report the problem before starting from a stale checkout.
- For follow-ups, continue on the existing PR branch. Check it against its remote and fast-forward if behind. Preserve local commits and report any divergence before rewriting history.
- Push the task branch and open or update its PR against `main`. Never push directly to `main`. Merge only after explicit PI approval for that PR.

## Permanent scientific preservation constraint

Architecture, storage, API, performance and dependency work must preserve
established scientific algorithms, numerical precision, coordinate and
polarization conventions, masking, RMS and uncertainty estimators, RAW
processing, FFT/rotation/folding, and the numerical outputs of existing
scientific pipelines. Audit findings, historical discrepancies, proposed
formulas, analytical models and compatibility recommendations **do not
authorize scientific corrections**. Any intentional scientific change
requires a separate, explicit maintainer decision with independently
validated evidence, named/versioned semantics and regression coverage.
Do not regenerate historical references to hide numerical changes. S.1
does not alter reconstruction, Hanning, Stokes, RMS, resampling or RAW
science. The separately approved informational amplitude-unit policy
permits diagnostics but no unit-based rejection, exclusion, inference
or conversion, and does not authorize changing arithmetic.


The RT4 E.4.1 maintainer decision explicitly authorizes migration of random
noise to [pooled within-region standard deviation](docs/noise-estimation.md).
That documented exception covers noise and its downstream uncertainties.
The scan-stage correction keeps historical residual RMS and edge-based SNR
as the default for individual scans and running-stack review. Final reduced
spectra use pooled noise through SALSA's explicit final-stage APIs. Stage
selection is by the calling workflow. Existing selection policies, automatic
reduction decisions, ONNX features and explicit legacy results are preserved.
Keep algorithmic RMS in baseline processing and scaling fixed, including
caller-selected windows, arithmetic order and precision.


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
| [SSDDR `g111p25_20170318.tar.bz2`](../simpleSingleDishDataReductor/tests/sample_data_k/g111p25_20170318.tar.bz2) | PI-confirmed FS acquisition. The frozen on-off path is a computational stress test. 40 scans, 20 pairs, 22,235.080 MHz rest frequency and 8 MHz bandwidth. Capture full 4,096-channel downstream residuals. |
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

## Phase S.0 — scientific and architectural audit (9 December 2026)

**Subsequent decision:** [Phase S.0.1](#phase-s01--spectral-coordinate-verification-9-december-2026) supersedes S.0 recommendations about rejecting missing or conflicting amplitude units and resolves nominal bandwidth versus center-span spacing. Preserve the following S.0 historical findings and measurements as recorded.

**Status: audit complete; stop for maintainer review before S.1.** This is a new
baseline, not a replacement for Phases 1–8. SALSA 0.2.0 at
`4be8bd2bdfc1f549493a51cc616b4959abb8ff22` was compared with RT4SV++ Desktop
2.0 at `5f90fe98564a672da874307a522ab8088f883bed` (the dereferenced
`v2.0` tag). SSDDR was inspected at
`421f70b80b619b5427fa7eeb2994cce332c99934`; the Online checkout,
`../rt4-simple-fits-viewer`, was inspected at
`7401a7dcad54fb6aea198a1ad65d2e0eb8484c9b`. Desktop is the workflow and
historical numerical reference, not an authority that overrides physical
coordinate metadata or independent science. No implementation, dependency,
version, original observation, historical audit documentation, or sibling
checkout was changed. All new generated material is in ignored
[`build/s0/`](build/s0/) (about 1 GiB, mostly disposable FITS copies).
The [audit manifest](build/s0/audit-manifest.json) identifies revisions,
fixture hashes and captured artifacts. Earlier tracked numerical and
performance references were left intact.

### S.0 architecture and public API inventory

SALSA should be usable from an ordinary Python program without a GUI,
web request, model, archive service or user session. Its domain is ingest,
validation, observation identity/metadata, native spectral data and datasets,
scientific selection, computation, reduction, calibration and scientific
serialization. Local input resolution and scientific quality-mask application
are domain utilities; deployment-wide storage, selection authorization, archive
catalogs, resource quotas, HTTP/binary transport, session/transaction ownership,
visualization, model discovery/download/inference and automatic segmentation
are application responsibilities. Consume explicit validated masks, proposals
and plans, not model objects. Do not make Qt, Flask, ONNX Runtime, a database,
or an application server dependencies of the scientific core.

| Current surface | Contract and ownership |
|---|---|
| [Package exports](ncu_salsa_rt4/__init__.py) | Lazy `ScanSet`, `FitsSpectrum`, `FitsCube`; `initialize_astronomy`, `AstronomyDiagnostics`, `AstronomyInitializationError`; `ArchiveLimits`, `ArchiveLimitError`, `ScanLoadError`, `FitsLoadError`, `SpectralGridError`, `SpectralGridWarning`. Direct submodule imports also work. |
| [RAW observation](ncu_salsa_rt4/scan_set.py) | Eager path constructor, ordered scans and mergedScans, on/off flag, optimized/scalar and threaded/sequential settings, keyword-only archive limits and compact memory. `read_scans_from_filenames`, `proceed_scans`, `proceed_scans_sequential`, `merge_scans`, `save_to_file_json`. Context-managed per-observation extraction; source paths in scans point to released scratch. JSON is per-scan four BBC arrays in mK (no physical axis), caller should supply unique destination. |
| [Scan](ncu_salsa_rt4/scan.py) / [MergedScan](ncu_salsa_rt4/scan_merged.py) | Fixed-position headers and four ACF blocks; staged mutable correction, taper, rotation, statistics, temperature, FFT and calibration. Pair arithmetic in K, pair time second raw scan, observation MJD mean raw times. Retain pair order, `pols`, independent `backupPols`, aliased constituent Tsys and metadata; `fit_cheby`, `remove_channels`, `cancel_remove` are existing edit APIs (polynomial, not Chebyshev). No safe idempotent general-purpose rerun contract. Compact mode removes intermediate arrays, not final pair arrays. |
| [Reduced FITS](ncu_salsa_rt4/fits_spectrum.py) | HDU 1 scalar real Pol 1/2, RT4-specific required cards, eager string-path or seekable stream/FileStorage input; explicit close/unlink, stream remains caller-owned at EOF. Independent observations own mutable LHC, RHC, I, V, velocity arrays. L/R are reversed views of whole decoded table backing allocation; I/V are separate and may become inconsistent after caller edits. Filename only, string-valued rounded `get_header_data`, public `read_data_from_header`, `get_dataframe` (Velocity, I, LHC, RHC, V), `get_integrated_flux_density` ([MJD,I,V,LHC,RHC]), `make_slice` copies selected arrays but preserves original RMS/metadata. No AVR reader, generic FITS WCS ingestion, frequency-array public getter, typed metadata record, or FITS writer. |
| [Dataset](ncu_salsa_rt4/fits_cube.py) | `FitsCube(cat_with_source=".", fits_files=None, *, strict=False)`, catalog glob or ordered input list, basename flags for paths only, stable ascending MJD, duplicate entries retained. Exposed mutable spectra list, first live velocity array, MJD array, `get2_ddata_array` (channels × observations, Float64), `get_mean_spectrum` (Velocity,I,V,LHC,RHC), per-epoch integrated array or DataFrame, `get_light_curve` (MJD followed by I,V,LHC,RHC each with RMS), inclusive physical/time `make_slice` copies data. Empty handling differs by operation; strict validation checks live mutable arrays at joint use rather than admission. No AOV interval, peak, VI/FI/χ², configurable RMS, typed uncertainties or transactional dataset replacement API. |
| [Astronomy](ncu_salsa_rt4/astronomy.py) / [archive budgets](ncu_salsa_rt4/_raw_archive.py) | Explicit checksum-prepared offline resource initialization and diagnostics, lazy RAW dependency, validated bounded archive extraction. Preserve the known RAW astronomy and pairing limitations in historical notes; science regression is still behavior characterization. |

Current dependencies are NumPy >=2.0, Astropy >=6.1, fitsio >=1.3, jplephem
>=2.24, PyERFA >=2.0.1.3, pandas >=2.2.2, mpmath, Werkzeug and the
commit-pinned barycorrpy fork. setuptools >=61 and Python >=3.11 are
declared; pytest and pandas-stubs are development-only. NumPy, CFITSIO
(fitsio), Astropy/PyERFA and transitive SciPy use native code. Pandas belongs
at result adaptation, Werkzeug at stream adaptation rather than the model.
Retain installer compatibility and offline FITS startup. No new runtime
dependency is justified by this audit.

**Desktop architecture to learn from.** [Observation](../rt4svpp/data/observation.h)
is a record of native rows, typed metadata, exact double axes, RMS,
normalization and file identity. [SampleRow/SharedAxis](../rt4svpp/data/spectral_storage.h)
keep unscaled E circular samples compact, promote edits and science to
double, and share immutable identical axes. [Observation IO](../rt4svpp/data/observation_io.cpp)
decodes direct CFITSIO handles or fixed-format AVR, resolves lists relative
to their source and stages verified edits; [spectral_container](../rt4svpp/data/spectral_container.cpp)
loads and validates into a separate vector (bounded parallel decoding only
if CFITSIO reentrant), stably sorts records and publishes on success. Its
const scientific API is separated from GUI plot buffers. Native
[VelocityGrid](../rt4svpp/data/velocity_grid.h) describes midpoint bin
edges, nearest covered centers and inclusive center intervals without
rectangular resampling. Preserve these useful separations in Python, not
Desktop GUI state, QSettings, dialogs, calibration-download code, plot
caches or file-writeback defaults. Desktop has Qt-independent
spectral_analysis and time_series_analysis (GLS, spectral window, FAP,
phase/model; dedup only for prepared periodogram inputs). Scientific
period analysis can be a later library module with separate references.

**Downstream compatibility.** Online pins the audited SALSA commit
`4be8bd2b...` in its [pyproject](../rt4-simple-fits-viewer/pyproject.toml). Online's
[datasets.py](../rt4-simple-fits-viewer/src/rt4_simple_fits_viewer/datasets.py)
constructs individual spectra, records original metadata separately,
freezes arrays, owns a tuple in a dataset revision, and creates a strict
empty cube then assigns a subset of spectra without redecoding. Preserve
native arrays, filenames, timestamps, stable ordering, error types,
string header fields and legacy matrix/DataFrame schemas until a migration
adapter is adopted. [services.py](../rt4-simple-fits-viewer/src/rt4_simple_fits_viewer/api/services.py)
adds source-label warnings and stronger known/unknown unit guards,
converts an already-created Float64 matrix to Float32 for transport,
reports selected channels, and rejects out-of-range velocities.
[analysis.py](../rt4-simple-fits-viewer/src/rt4_simple_fits_viewer/api/analysis.py)
calls SALSA mean and exclusive integration, uses a private compatibility
check, and implements independent-noise errors with the duplicate Desktop
RMS routine in [desktop.py](../rt4-simple-fits-viewer/src/rt4_simple_fits_viewer/api/desktop.py).
Some Online light curves still use SALSA RMS. Move these scientific
calculations behind a public SALSA result API only after parity fixtures
exist; leave RT4B, HTTP, resource reservations, revision IDs, archive
publication and authorization in Online. Native ragged grids will require
an explicit per-epoch representation or chosen regrid policy, not a hidden
matrix substitution. Preserve old clients and avoid exposing raw mutable
datasets across users. The Online [historical architecture audit](../rt4-simple-fits-viewer/docs/architecture_audit.md)
was read and not modified; current code, not its historical route sketches,
defines current behavior.

### S.0 method and differential scientific findings

Compiled a fresh Qt-independent C++17 executable with GCC 16.2.1, -O2,
directly from the Desktop 2.0 data sources (CFITSIO 4.6.3, local CCfits).
The old existing prebuilt Desktop executable reported 1.53 and was not
used as a reference. [Reference harness](build/s0/desktop.cpp) emits
17-digit native values, metadata, integrated values/errors, AOV/nearest
native selection, AOT, peaks and variability; a
[second harness](build/s0/desktop_extra.cpp) exercised actual exporters.
[Fixtures](build/s0/fixture-manifest.json) include five copied real Cep A
observations, deterministic asymmetric rows of 1,024/2,048/8,192/22,000
channels, E and D precision, stable duplicate timestamps, shifted grids,
unknown/Jy/K/partial declarations, missing interior/edge/RMS samples,
modern per-BBC mismatch, short spectra and calendar boundaries. Each
case has [Desktop TSV, SALSA NPZ, analytical NPZ and diagnostic JSON](build/s0/reference/).
Additional [probes](build/s0/extra-probes.json) cover finite Float32 overflow,
absent Tsys and a same-length shifted grid. The analytical fixtures are
computed from stored FITS rows using independent axis, arithmetic, time,
trapezoid-weight and noise expectations. They separately describe each
historical convention; agreement with either is not proof of physical
correctness. [Analytical checks](build/s0/analytical-verification.json)
matched both readers' intended arrays and RMS, homogeneous real and
synthetic AOT, native AOV and integration, selected peaks and independent
vector expressions for the historical variability calculations. No
standards or uncertainty changes were applied.

Severity: **critical** incorrect physical pairing/unit or unsafe scientific
result; **high** potentially material scientific or lifecycle effect;
**medium** compatibility/metadata/estimator/policy issue. Classification:
**D** implementation defect, **C** intentional convention, **H** historical
compatibility, **A** scientifically ambiguous/maintainer decision.

| Topic | Actual differences, evidence and disposition |
|---|---|
| Frequency/velocity and Doppler — high, A/H; explicit-card mismatch D | Both reconstruct a relativistic center from `VSYS+DOPP_VTO` using `fc=f0*sqrt((1-beta)/(1+beta))` and radio velocity `c(1-f/f0)`, with FREQ Hz, FRQ_RANG MHz, km/s, c=299792.458. SALSA centers run from `fc-B/2` to `fc+B/2` inclusive (B/(N−1)); Desktop starts at `fc-B/2` and takes N centers spaced B/N, ending one step short of upper edge. Both reverse rows, so their largest velocity is equal and low-velocity endpoints differ by one Desktop channel, not a constant half-channel shift. At 6,668.518 MHz, B=2 MHz, N=2,048, max difference 0.043902719 km/s; N=1,024: 0.087805438; N=8,192: 0.010975680; N=22,000: 0.004086944. DFT sample spacing naturally B/N for full sampled bandwidth, but SSDDR explicitly exports FRQ_BEG/END as first/last row centers and FRQ_RANG as their difference: B/(N−1) exactly reconstructs those grids. Neither reader uses those endpoint cards as authoritative WCS; neither validates RESTFRQ vs FREQ or checks FRQ_BEG/END against reconstructed centers. Do not blindly replace denominator; define semantics by product provenance, use explicit validated coordinates where available, and separately decide legacy fallback and true instrument channel-center placement. RAW Doppler is a different stage (radio shift with barycentric/LSR corrections); no applying the raw corrections again to already corrected FITS. |
| Metadata — medium, C/A | Both use equivalent source cards, UTC DATE-OBS, positive FREQ/BW, arithmetic TSYS1/2 with TSYS fallback. Desktop also reads FRQ_BEG/END, DOPP_VSU/VOB, retains JD/decimal year/elevation; SALSA reads modern per-pol FREQ/FRQ/VEL mismatch and GRIDMATCH, Desktop ignores them. Desktop defaults absent AZ/Z and Tsys to 0; SALSA requires AZ/Z, missing Tsys NaN, fallback for nonfinite. Missing Tsys fixture reproduced NaN vs 0 K; zero is not a measured physical system temperature. Define typed nullable metadata, preserve original header values and time roles. SSDDR uses first-raw ISO for DATE-OBS, not observation mean MJD. |
| Polarization and edges — high, C/H/A | Both reverse Pol 1→LHC, Pol 2→RHC and compute I=(L+R)/2, V=(R−L)/2. SALSA zeroes exactly 25 each end; Desktop 24 (AVR has 2,000 recorded values padded to 2,048 and retains independent I/V, milli-units divided by 1,000). Thus channels 25 and N−24 differ in 1-based output. Edge zeros are synthetic masks, not valid measured zeros; new model should keep raw stored values plus quality mask and legacy masked view. Do not assume the historical circular-sign convention is independently physically verified; consult instrument and IAU convention before changing it. SSDDR currently exposes V=R−L in its combined view, twice reader V, a high-priority cross-application convention decision, not justification to double reader V. |
| Arithmetic — high, D/H | SALSA uses input dtype for arithmetic (E big-endian Float32, D Float64, integers admitted); I/V, squares and means on E can round or overflow *before* promotion to Float64 in result frame. Real common unmasked rows deviated by up to 3.05176e−5 from double science. Finite E L=R≈2.55424e38 produced infinite I and RMS in SALSA; Desktop double I≈2.55424e38 and finite RMS. Integer sums/products can similarly wrap. Desktop stores circular E in Float32 losslessly where possible, but promotes to double for science. Adopt Float64 calculation in new API, keep native storage only after scale/offset/null/exactness validation; freeze legacy dtype and numerical differences until approved migration. |
| RMS — high, D/C/H/A | SALSA `[25:300]` and `[-300:-25]`: 550 values, divides sum squares by 549. Desktop inclusive one-based 100–400 and 1648–1948 for shortest width ≥1948: 602 values, denominator 601; scales both windows from shortest width otherwise. Neither subtracts mean: this is zero-baseline noise estimate, not conventional sample standard deviation. For wider grids Desktop fixed windows may land far from right edge; heterogeneous shortest-grid windows do not represent identical physical noise intervals. Five real spectra show I residual RMS differences −0.02994 to +0.00633 in undeclared amplitude units. For 100 channels SALSA accepts, windows each contain 75 values with 50 overlapping, zeros included, fixed denominator 549; example I RMS 1.286 versus 3.043 on actual 50 disjoint unmasked values with denominator 49. Desktop scaled windows entirely within masked edges yield 0. Both are invalid noise choices for that example. Support explicit nonoverlapping valid windows, actual count, mask and estimator identity. Choosing absolute, fractional or physical bounds, about-zero vs centered RMS and denominator is a decision, not a performance optimization. |
| Units — critical, D/H | Neither performs K/Jy conversion. Desktop demands identical per-pol declared units (actual named column TUNITn, BUNIT fallback) and rejects known/unknown mixture at dataset admission. SALSA reduces declarations to a set, loses per-pol unknown status and accepts known/unknown or one known plus one undeclared even in strict mode; K/Jy warns permissively, rejects strict joint operations, but per-scan Stokes already computed. Fixtures reproduced all three. Historical all-unknown is legitimate, not evidence of Jy; all 18 checked-in FITS have no TUNIT/BUNIT. Preserve declarations per row, normalize only verified equivalent units and prohibit combining incompatible/unknown-vs-known without explicit policy; no guessing calibration. |
| Missing/invalid samples — high, C/D/A | SALSA rejects any NaN/Inf even in masked edges. Desktop CFITSIO maps null to NaN, masks 24 edges, accepts interior missing outside RMS, rejects invalid RMS/support, carries NaN through interval means and AOT; peak and variability wrapper reject incomplete observations. Edge-null and interior-null fixtures reproduced differences; RMS-null rejected both. SALSA only validates stored pol finiteness, not derived overflow; later mutations invalidate earlier checks. Distinguish missing, flagged, structural edge and out-of-coverage masks, define operation-specific reject/propagate/exclude policy plus valid counts and coverage; never implicitly replace missing with zero or nanmean. Integer TNULL/scaled FITS, Inf and negative/zero Tsys need explicit policy and tests. |
| Observation order and duplicate MJD — medium, C/H | Both stable sort MJD and retain duplicates (fixture input later, duplicate, first becomes duplicate, first, later). No implicit merge or de-dup; Desktop unique MJD cells display first stable record, but all original observations remain selectable and AOT/AOV use all. Periodogram dedup first valid exact MJD is analysis-specific. SALSA identity is list position plus basename; Desktop absolute path and file revision, Online revision+observation ID. New scientific observation identity must not be time or basename alone. Coordinate precision can turn nearly simultaneous observations into ties. |
| Heterogeneous and incompatible grids — critical, D/C/H | Native heterogeneous records load in both. SALSA rectangular matrix and AOT reject different sizes, but same-size shifted grids are index-paired with a warning by default; strict rejects. SALSA light curve resolves one first-axis index, reuses it at every epoch, can clamp out-of-range or fail for short epoch, warns in permissive mode. It does not find native nearest channels. Whole-cube integration bypasses strict compatibility even for GRIDMATCH=False or conflicting units. Desktop uses native midpoint bins/per-epoch nearest (higher physical midpoint tie, missing outside half-bin extents), inclusive physical center ranges and local-channel AOV; AOT, peak and variability require matching counts/coordinates (tolerance min(1e−6 km/s, 0.001 local spacing)). SALSA uses 1e−6 km/s fixed plus rest-card tolerances (100 Hz for legacy, 1e−5 Hz modern); stronger modern mismatch checks detect cases Desktop accepts. Matched 1 km/s shift, 4-width ragged and GRIDMATCH=False fixtures reproduced. Use explicit native or strict shared-grid operation; no implicit index pairing/resampling, no velocity clamping masquerading as coverage. Define grid identity/frame/rest policy and separate physical/source identity from FITS OBJECT. |
| AOV — high, C/A | SALSA has only nearest-index light curve and slice, no AOV mean. Desktop local inclusive bounds valid on shortest grid, or inclusive per-epoch native centers within velocity interval, or interval derived from chosen reference epoch/channel centers. Equal sample mean, not width-weighted, partial coverage accepted and native provenance returned; no coverage yields NaN. RMS column is *input per-epoch channel RMS*, not standard error of AOV. Native interval and nearest tests matched analytical selections and means. Need approval for per-channel vs width weighting, coverage threshold and distinct uncertainty label. |
| AOT — medium/high, C/A | SALSA equal epoch-weight arithmetic mean, typed temporary stack per pol; result no uncertainty, uses first grid. Desktop equal epoch mean in double, propagated independent-epoch noise `sqrt(sum sigma_i²)/M` and no missing exclusion. For overlapping/repeated observations independent-epoch noise may be false. Both retain duplicate epochs; weighting by Tsys, exposure, uncertainty or inverse variance is a new explicitly named method, not a default change. Verify original masks and grid before aggregation. |
| Integration and bounds — high, C/H/D | Both trapezoidal using actual center spacing. Desktop inclusive 1-based bounds a..b, positive widths even for descending axis; SALSA strictly excludes a/b (101..120 samples 102..119, Desktop samples 101..120). SALSA silently returns zero if fewer than two selected samples/reversed/outside bounds, integrates native grids separately, signed width if mutable slice reverses axis. Desktop validates exact ascending channel ordinals, singleton zero, per-pol uncertainty sigma × Euclidean norm of trapezoid weights (independent channels). Online currently exposes exclusive bounds, adds independent-noise propagation. Keep old schema and bounds explicitly versioned; choose inclusive public scientific convention and documented Python half-open indexing for new methods only after review. Separate physical interval integration and cell-weighted quantities from center trapezoid. |
| Peak light curve — medium/high, H/A | No SALSA API. Desktop sorts Stokes I samples using historical pairwise swaps, selects up to three brightest (not necessarily adjacent), averages their velocities and all four pol values on same channels. O(k²) range sort; preserve tied selection or define intentional new deterministic tie behavior before optimizing. Rejects heterogeneous/incomplete spectra at wrapper boundary. Reports input RMS, not peak mean uncertainty; selected top samples are biased order statistics, independent-average formula would not describe it. |
| Variability — high, H/A | No SALSA API. Desktop VI lower/upper emission-only extrema adjusted by error `hypot(RMS,r·flux)`, max >3σ and corrected difference >0.1 (amplitude-unit-dependent), otherwise zero. FI uses historical weighted moment `sum(w f(f−mean))`, excess `(moment/(M−1)−1)M/sum(w)`, sqrt/positive arithmetic mean, requires mean≥3 mean RMS and positive excess. Reduced χ² uses arithmetic (not weighted fitted) mean and residual/error, divides M−1; e.g. f=(1,3), σ=(1,2) gives 1.25 rather than χ²=0.8 for weighted fitted mean. Zero error disables FI/χ²; singleton or nonfinite result may be indistinguishable from physical zero, negative V ignored by VI. These are reproducible historical definitions, not universal correctness, and fixed 0.1 is not unit-invariant. Preserve named compatibility profile; require scientific review of estimator, signed signals, thresholds, missing/error states, calibration correlations and weighting. |
| Time and decimal year — high, D/H | SALSA Astropy Time UTC MJD, ISO original card; RAW also decimalyear; no FITS decimal year result. Desktop JD arithmetic ordinary fractional 86400-day and historical Julian/Gregorian switch, ISO preserved for FITS, AVR ISO truncates fractional seconds. On ordinary real dates Desktop MJD differed from Astropy by ≤23.3 μs (JD then subtract large offset). Leap fixture 2016-12-31T23:59:60 differs by ≈0.999988 s; historical desktop UTC arithmetic places it at next midnight. Desktop legacy decimal formula counts Jan 1 as day one, uses 365.25/366.25 and incorrect century predicate `year%4==0 && (year%100!=0 || year%400!=0)`. Jan 1 2000 is already ~0.9993 day ahead of Astropy decimalyear in 365-day equivalent; March 1 1900 ~1.79 days ahead. Presentation top axis in Desktop 2.0 uses correct Gregorian zero-based year fraction, independent from export legacy value. New authoritative time should use explicit scale, Astropy UTC with fractional/leap handling, distinguish acquisition/aggregate timestamp, retain old decimal export only in legacy profile. |
| Exports — medium, H | SALSA returns DataFrames/raw arrays and RAW JSON; not a Desktop scientific file-export equivalent. Desktop DAT/TXT/CSV in classic locale, one-based inclusive bounds, MJD/year, optional ISO, alternating I,V,LHC,RHC value/error and declared unit (integrated unit × km/s); AOV provenance includes reference/native bounds, actual coverage/mean velocity, observation number/path, mode. Actual captured [exports](build/s0/export-reference/) include AOV/AOT, integration, peak, VI/FI/χ², RMS, Tsys, single-spectrum and legacy DAT. Desktop fixed text often 7 decimal digits; internal numeric fixtures retain 17. AVR write-back edits verified files, FITS preserves other HDUs and masked original edges; no automatic write-back in new SALSA. SSDDR FITS exporter uses reversed Float32 circular rows and modern LHC-reference metadata, explicit per-pol grid and calibration provenance. Preserve byte/text compatibility where needed and expose typed results plus optional explicitly requested export; never modify archives in place by default. |

Additional architectural risks: mutable aliases make cached grid/RMS and Stokes
validity unreliable, and repeated per-operation validation costs O(total
samples). String headers and unit sets are lossy, stages mix decoding,
calculation and presentation, path flags depend on CWD even with explicit list,
large FITS loads have no library-level allocation admission estimate,
and eager copies/stacks/rectangular matrices create avoidable working memory.
A new dataset should be an immutable validated native-record snapshot with
controlled transformations returning independent results, read-only views and
explicit ownership; don't quietly freeze the writable compatibility class
used by clients. Preserve atomic replace/failure semantics at calling layer.
Resolve path/list/flags explicitly (Desktop flags beside first input vs
SALSA default CWD); input order/record identity stable within ties. No
process-global observation store.

### S.0 Hanning and spectral-response audit

[RAW stage order](ncu_salsa_rt4/scan_set.py#L161) calls
[`Scan.hanning_smooth`](ncu_salsa_rt4/scan.py#L471) once after Van Vleck
correction (both paths), before fractional linear-phase rotation,
Hermitian reflection, FFT real-part and half selection. It multiplies
`auto[:,1:]` by `cos²(pi*(j-1)/8192)`, j=1..4096. The omitted raw
index 0 is not the first FFT lag. With k=0..4095 placed in the FFT input,
zero Nyquist lag at index 4096, conjugate mirror for negative lags, the
effective full periodic weight is exactly
`w[k]=cos²(pi*k/8192)=1/2+1/2*cos(2*pi*k/8192)`. The real even
periodic weight commutes with the phase rotation on the full mirrored
array. Its normalized DFT has only `W[0]=1/2, W[±1]=1/4`.
Multiplication in ACF domain is therefore circular convolution in the
full 8,192-bin spectral domain with `(1/4,1/2,1/4)`, **not an
additional smoothing pass on the final 4,096 or folded 2,048 bins**.
The actual Scan window was exercised on an isolated ACF, and a fractional
phase reflected FFT was compared to the convolution: max absolute
difference 7.11e−14, off-kernel weight ~1.11e−17. [Derivation replay](build/s0/actual-taper-verification.json).
The selected-half endpoints have neighbors from outside that half;
do not blindly use zero padding, circular roll within the half, or
renormalized endpoints. Folding, interpolation, baseline subtraction and
pair arithmetic are downstream of this operation.

For an ideal white independent equal-variance full spectral input
`sigma0² I`, this kernel has amplitude response to a bin-centered
line (0.25,0.5,0.25); Hann lag-window equivalent noise bandwidth 1.5
native FFT bins (`N*sum(w²)/sum(w)²`), nominal amplitude half-maximum
width two bin spacings (not equal to channel spacing or ENBW). Actual
instrument resolution requires full analog/digital instrumental response,
Doppler and fold convention; don't infer it solely from FITS N and BW.
For independent input noise away from boundary effects, the convolution
covariance at lags 0,1,2,>2 is `sigma0²*(3/8,1/4,1/16,0)`;
normalized correlations 1, 2/3, 1/6. Noise samples are not independent.
Mean/integral/profile uncertainties depend on `wᵀ C w` (where w are
analysis weights); assuming diagonal C is not generally valid. For a
long uniform average, using measured post-taper RMS as if independent
would underestimate ideal standard error by approximately sqrt(8/3).
This is a conditional mathematical model, not a measured covariance
matrix for RT4 observations. Hermitian dependence, digitization, switching,
baseline fit (longer-range correlations), flag interpolation, spectral
fold, calibration and correlated epochs all affect real covariance.
Future profile fits should accept response kernel and covariance model,
require provenance, and test simulated line widths/flux recovery and
noise before altering reported uncertainties. No uncertainty formulas
were changed or reapplied in S.0.

SSDDR's [numerics](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/numerics.py)
fits a polynomial on explicit continuum support (mandatory default 1%
baseline-edge exclusion, not a taper), subtracts and folds frequency-switch
halves `(first−second)/2`, leaves on-off unfolded, stacks equal-weight
accepted pairs, interpolates selected channels and final-fits/calibrates.
No second Hann or spectral smoothing found in this path. Desktop and SALSA
reduced readers only mask edges; they do not apply Hann. All 18 bundled
historical FITS lack explicit applied-window/kernel/resolution provenance
(MYLOVE SOFTWARE, version or placeholder, SCAN_TYP=FINAL are insufficient).
Current SSDDR exports calibration and grid provenance but no explicit
lag-taper history. **Do not smooth archival reduced observations again.**
Propose explicit per-product/per-pol provenance states: `applied`
(verified processing stage/algorithm/version, lag N, parameters, order,
response and nominal spacing, upstream hashes), `not_applied` (verified
chain omits taper), `assumed_applied` (documented reduction-history
evidence, not proof, assumption source and author), `unknown` (default
for historic products without evidence). Keep applied edge masking separate,
record folding and interpolation, and attach response/covariance model with
assumptions and limitations; provenance must travel through averaging,
physical selection and export. Never promote assumption to verified
application automatically.

### S.0 performance baseline

[Environment](build/s0/benchmark-environment.json): Fedora 44 x86-64,
Linux 7.3.7, glibc 2.43, i5-11400F (6 physical cores/12 logical CPUs),
31.2 GiB RAM (~22 GiB available at setup), NVMe workspace; CPython
3.11.18, NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2, pandas 3.0.5,
barycorrpy 0.5.0, mpmath 1.4.0, jplephem 2.24, PyERFA 2.0.1.5,
Werkzeug 3.1.8, SciPy 1.17.1, pytest 9.0.2. Single native numerical
thread, fresh process per case, 12-CPU affinity, performance governor
observed, no concurrent benchmark during SALSA sweep. This is a new
host/workload, not a matched comparison with Phase 8. One sample per
case/cache mode (not a median/p95); wall stage instrumentation overhead
included. Explicit path selection, one extra flagged file per synthetic
load, unique physical files copied from deterministic templates, equal
MJD duplicate epochs intentional. Heterogeneous cycle 1024/2048/8192/22000
channels (average 8,316 at multiples of four); real series = first 128/512
distinct Desktop Cep A paths copied and hash-verified, plus five SALSA
real Cep A files. Warm: pre-read all files. Evict: POSIX_FADV_DONTNEED
on each input before opening; best-effort cold input-page-cache proxy
(no guarantee of cold filesystem metadata/device cache, no global cache
flush). Replacement is naturally warm; no cache configuration changes
to host. Fixture creation, process/import startup, explicit path-list
creation and cache preparation are excluded from constructor spans.
[Runner](build/s0/bench.py), [30 completed JSON cases](build/s0/measurements/),
[fixture hashes](build/s0/audit-manifest.json), [checkpoint](build/s0/benchmark-checkpoint.json).

All timings in milliseconds; RSS MiB. Construction times are warm / advisory
eviction. Live, lifetime peak (including replacement with old dataset
alive) and released RSS are warm case point samples/high-water mark
(Linux getrusage can slightly underreport relative to /proc point RSS).
AOT and matrix on heterogeneous shapes reject, not successful science.
Heterogeneous light curve is existing permissive **invalid physical
index reuse**, not a performance target for new native science. Integration
uses exclusive 101..120 on each epoch. Mean, curve, matrix and integration
were timed separately without serialization.

| Workload, epochs | Construct warm / evict | Live / peak / released RSS | Replacement | AOT mean | Integrate | Light curve | Matrix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real 5 | 5.3 / 14.2 | 96.6 / 97.1 / 97.4 | 4.4 | 0.43 | 0.52 | 0.13 | 0.09 |
| Real 128 | 130.2 / 135.8 | 103.1 / 110.0 / 106.3 | 122.2 | 4.32 | 13.63 | 3.07 | 3.22 |
| Real 512 | 469.3 / 590.3 | 122.9 / 149.5 / 125.1 | 417.4 | 13.97 | 51.77 | 9.14 | 15.21 |
| Homogeneous 5 | 6.0 / 14.7 | 98.4 / 98.9 / 99.2 | 4.8 | 0.58 | 0.66 | 0.33 | 0.11 |
| Homogeneous 128 | 105.1 / 124.8 | 104.5 / 110.9 / 107.4 | 109.5 | 4.00 | 13.13 | 2.34 | 3.90 |
| Homogeneous 512 | 437.5 / 548.7 | 124.0 / 149.5 / 125.2 | 420.4 | 14.77 | 52.33 | 9.48 | 17.05 |
| Homogeneous 1,000 | 859.4 / 1141.7 | 148.2 / 200.9 / 201.2 | 941.4 | 29.01 | 106.82 | 19.67 | 23.30 |
| Homogeneous 3,600 | 2740.0 / 3370.5 | 284.4 / 470.8 / 471.2 | 2585.5 | 90.49 | 345.79 | 63.86 | 76.32 |
| Homogeneous 10,000 | 7302.0 / 8858.0 | 617.7 / 1135.4 / 1129.7 | 7111.7 | 249.83 | 910.43 | 170.96 | 198.80 |
| Heterogeneous 5 | 5.2 / 14.5 | 99.2 / 100.2 / 100.3 | 4.3 | reject | 1.26 | 0.12 | reject |
| Heterogeneous 128 | 110.6 / 137.1 | 124.1 / 148.8 / 129.0 | 98.9 | reject | 34.85 | 0.86 | reject |
| Heterogeneous 512 | 414.1 / 542.5 | 198.1 / 297.2 / 295.9 | 401.2 | reject | 141.20 | 3.42 | reject |
| Heterogeneous 1,000 | 796.2 / 1076.6 | 292.9 / 489.6 / 297.1 | 768.2 | reject | 267.35 | 6.70 | reject |
| Heterogeneous 3,600 | 2863.2 / 3931.3 | 803.2 / 1507.6 / 814.5 | 2738.2 | reject | 950.21 | 25.34 | reject |
| Heterogeneous 10,000 | 8309.3 / 11677.3 | 2057.6 / 4013.9 / 4002.3 | 8077.6 | reject | 2883.38 | 87.42 | reject |

Exclusive nested constructor stages (not additive with inclusive parent
timings); metadata includes header read/validation, typed-card access,
Astropy timestamp, unit/temperature checks and remaining glue. FITS
decode is table read, open/close includes extension selection; polar
validation/reversal/masking measured independently. Flag read and list
filter separate; stage JSON has all calls and remaining overhead.
[Catalog glob resolution](build/s0/path-resolution.json) alone took
~9.7–10.6 ms over 10,001 entries and ~0.50–0.81 ms over 513
(5 warm samples, no decoder). Explicit-list construction does not
canonicalize/stat paths; actual I/O resolves them at FITS open.

| Warm stage, ms | 128 homogeneous | 1,000 homogeneous | 10,000 homogeneous | 10,000 heterogeneous |
|---|---:|---:|---:|---:|
| Flag read + list filtering | 0.8 | 5.1 | 35.7 | 38.9 |
| FITS open/close | 17.5 | 139.6 | 1141.1 | 1208.0 |
| FITS table decode | 6.0 | 50.9 | 393.3 | 513.0 |
| Metadata/validation remainder | 66.5 | 544.5 | 4741.4 | 4978.5 |
| Coordinate reconstruction | 4.4 | 36.9 | 305.3 | 608.1 |
| Stokes | 2.3 | 19.2 | 150.5 | 339.5 |
| RMS (four calls/epoch) | 5.0 | 40.8 | 356.6 | 374.7 |
| Stable sort | <0.1 | 0.3 | 1.7 | 2.1 |

Per-observation metadata/time processing dominates, not FFT or
matrix science. Prioritize separating decode, typed metadata and
derived calculations, then profile specific timestamp/header costs;
batch only equivalent timestamp parsing with leap/fractional validation.
At 10,000 homogeneous E spectra the five logical arrays total 468.75 MiB;
retained process ~618 MiB, operation peak ~777 MiB. At 10,000
heterogeneous E spectra logical arrays 1903.38 MiB, ~2058 MiB live,
~2060 MiB operation peak. Replacement peaks ~1.11/3.92 GiB
respectively. Every case's old/released weakref count is zero and
release is timed separately in JSON; GC did not lower large retained RSS
(~1129.7/4002.3 MiB). This indicates allocator retention after object
disposal rather than proof of live dataset leakage; no malloc_trim
diagnostic or multi-cycle long-lived stress at these sizes in S.0.
Do not count freed Python objects as immediately returned OS memory.
Current mean builds full typed stacks, matrix allocates Float64
rectangle, integration creates Python range/boolean masks per epoch,
compatibility scans full coordinate arrays each call. Preserve scientific
semantics while considering immutable axis interning, lazy/explicitly
computed derived rows, blockwise Float64 accumulation, contiguous
layout chosen by usage, per-record interval indices and memory-bounded
results. Admission/replacement sizing must account for old plus new
snapshot and transient arrays; do not choose a fixed server/file-count
limit from these desktop measurements.

SALSA AOV intervals, peak and variability are **not implemented**; their
baseline entries are explicitly unavailable (not zero-cost operations).
For useful non-equivalent comparison, direct Desktop C++ core, same warm
synthetic inputs, one decoder worker, no GUI/export, separate measurements
of all six counts per workload. [Desktop measurements](build/s0/desktop-measurements/)
are illustrative single samples; not matched whole-app performance or
a promise for Python. AOT/peak/variability include grid validation,
peak/variability include full missing-sample check; peak bounds 101..120,
relative calibration error 0.05 for variability. Heterogeneous
AOT/peak/variability reject; native AOV succeeds. Values below ms.

| Homogeneous epochs | Desktop load | Local-channel AOV | Physical AOV | AOT | Peak | VI/FI/χ² |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 1.17 | <0.01 | <0.01 | 0.05 | 0.04 | 0.50 |
| 128 | 17.61 | 0.03 | 0.06 | 1.25 | 1.19 | 14.37 |
| 512 | 72.64 | 0.14 | 0.27 | 5.08 | 5.05 | 63.43 |
| 1,000 | 142.65 | 0.38 | 0.52 | 9.70 | 10.25 | 126.31 |
| 3,600 | 531.88 | 1.47 | 2.21 | 38.80 | 37.39 | 811.09 |
| 10,000 | 1385.88 | 3.60 | 5.20 | 96.70 | 98.02 | 2620.92 |

Desktop heterogeneous 10,000: load 2890.21 ms, local AOV 4.44 ms,
physical AOV 13.20 ms. This identifies useful native-selection performance
headroom, not requirements to port C++ wholesale. Profile matched
scientific operations after a new API exists. Preserve and rerun on
same host and fixture bytes with repeated randomized warm/evict cases
before asserting speedup. Stress 10,000 × 22,000 all-wide was not
necessary: the required heterogeneous mix already exercised ~4 GiB
replacement peak, and target workload choices should be memory-aware.

### S.0 verification and checkpoints

The existing SALSA suite covers frozen RAW stages, scalar/optimized edge
branches, current FITS products/path/stream parity, strict/permissive
grid diagnostics, malformed inputs, archive budgets/recovery,
astronomy lifecycle, concurrency, slicing and compact memory. Desktop
has standalone observation, numerical, velocity-aware, CLI and
time-series tests (including independent Astropy time-series fixtures)
and modernization/parallel-loading/velocity/time-series benchmark
runners in [tests](../rt4svpp/tests/). Online has analysis, binary,
resource, API and browser tests and measurements; SSDDR has integration
and unit tests for manual/programmatic/automatic workflows, calibration
and exports. The previous SALSA regression suite remains the RAW
migration gate. No new tracked tests were added in audit-only S.0; the
ignored analytical fixtures and harnesses establish the candidate test
scope for S.1+.

Full SALSA run using `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q -o addopts= -p
no:cacheprovider`: 196 passed, 2 xfailed, 2 failures in 120.98 s (73
warnings, principally existing ACF warnings). Both failures are
manifest checksum verification of the *current* SSDDR observation.py
against historical pinned bytes, not a numerical mismatch. The exact
`c44cf546...` source blobs are now available locally; recovered two
historical files via read-only git show into ignored
`build/s0/historical-ssddr`, validated hashes against the unchanged
manifest and copied the matching on-off input. Ran only the failed
boundary tests using `SALSA_SSDDR_ROOT` pointing at that directory:
2 passed (12 existing warnings) in 2.76 s. Thus all 198 non-xfail
cases passed across the original and corrected-input replay, not a
claim of one clean full run with current SSDDR source. Two xfails remain
RAW pairing identity and shared JSON destination. [Original run](build/s0/salsa-tests.log),
[historical source replay](build/s0/historical-boundaries.log). The
current SSDDR revision is not the historical boundary; future migration
needs fresh tests against that revision, not a golden reset.

Resumption: [milestone checkpoint](build/s0/checkpoints.json),
[reference checkpoint](build/s0/reference-checkpoint.json),
[benchmark checkpoint](build/s0/benchmark-checkpoint.json),
[real-series checkpoint](build/s0/additional-checkpoint.json),
[Desktop comparison checkpoint](build/s0/desktop-extra-checkpoint.json)
and [test checkpoints](build/s0/tests-checkpoint.json) identify completed
work. Each expensive benchmark wrote a start checkpoint, atomically
published a case JSON after completion, then wrote a completion checkpoint.
Reference case summary is the completion marker. Existing valid cases
are skipped by runners. The manifest verifies input bytes and hashes
reference/result artifacts; do not rerun fixture creation on valid
observations or replace historical results. All synthetic files are
disposable. For replay in a new directory copy the scripts, use the
recorded toolchain and hashes, and set PYTHONPATH to SALSA root
(`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`).
Use the source commits recorded above, not future Desktop or SSDDR tips.

### S.0 SSDDR reduction migration boundaries

Current pinned SALSA `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f` in
[SSDDR pyproject](../simpleSingleDishDataReductor/pyproject.toml);
[observation](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py)
constructs compact ScanSet, provides per-BBC diagnostics, inclusive
frequency grid and radio velocities; [dataClass](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/dataClass.py)
owns a mutable Qt-independent reduction session, per-pol/BBC selection,
edited scan state, accepted residuals and final/calibration revisions.
[numerics](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/numerics.py)
is isolated pure computation. [programmatic](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/programmatic.py)
uses explicit plans/providers, [review](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/review.py)
defines proposals, [automation](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/automation.py)
interprets classifier results and proposals; ML and model repository
are outside SALSA. [exports](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py)
constructs FITS and JSON, stages output and handles publication. Move
science only, in small independently verified functions: native RAW
metadata/grid/diagnostics, validated one-based range/mask adapter,
interpolation with finite anchors, polynomial baselines with edge
exclusion and rank check, residual/fold, stack/mean/RMS, final baseline,
calibration factor application/table interpolation, I/V derivation,
typed reduction results and science FITS/JSON serialization. Keep explicit
calibration method/checksum/coverage, temperature units, on-off vs
frequency-switch, both BBC slots and reported hardware IDs, calibration
reversibility, backup and scan-edit semantics. Maintain currently
exposed arrays and scalar compatibility in adapters. Validate mixed
grid and per-pol intensity provenance before combination; do not
silently align or convert. The current SSDDR FITS writer's endpoint,
per-pol grid, first-scan DATE-OBS and Float32 export contract deserves
a round-trip fixture. Do not move display, workspace/revision/publication
policy, decision thresholds from ML, ONNX inference, segmentation,
download/authentication, model-bundle management, cache ownership or
application orchestration. Externally supplied plans/masks are data,
validate their units, shape, coefficients, coordinate system, index
convention, version, support and origin at the boundary. Use
checksum-pinned science fixtures for both modes and separate current
SSDDR integration tests; avoid simultaneous downstream migrations.

### S.0 implementation sequence and decisions for review

Recommended staged sequence (not implementation authorization):

1. **S.1** public model and input contracts: immutable scientific
   observation record, typed units/time/axes/masks/provenance and
   dataset storing native records with stable identity, explicit input
   resolution/flags and failures; separate reader and calculations
   behind compatibility adapters. Add tests for identity, release,
   stream ownership, metadata, dtype, unit declarations, invalid samples
   and ragged/explicit-grid geometry. Initially preserve existing
   numerical outputs in the legacy API and require explicit named
   scientific policy for changed values. No web, UI or ML dependency.
2. **S.2** scientifically reviewed reading/precision/RMS profiles:
   authoritative explicit coordinate cards and legacy fallback,
   Float64 calculations, missing/edge masks and independent scientific
   fixtures. AVR support only with representative original AVR samples
   and unit/header verification. Keep legacy products stable and
   quantify every changed value.
3. **S.3** native velocity-aware nearest and AOV, AOT, trapezoid
   integration, peak and variability as validated pure functions with
   typed result units, selection provenance, counts, and explicit
   uncertainty method. Validate incompatible grids before shared
   arithmetic. Separate historical Desktop/SALSA policy from
   independently validated physical expectations. No blanket regrid.
4. **S.4** spectral-response and covariance-aware operations, controlled
   fitting and optional time-series analysis; validate against independent
   synthetic truth and measured/instrument evidence. No additional
   smoothing of reduced measurements.
5. **S.5** performance and lifecycle: profile metadata path, compact
   lossless storage, share only immutable exact axes, bounded decoder
   concurrency, streaming/blocked reductions and predictable replacement
   footprint. Rerun S.0 cases without overwriting them; enforce numerical
   parity and long-lived resource tests before deployment. Performance
   is a constraint throughout, not a reason to reorder science.
6. **S.6** migrate discrete deterministic SSDDR scientific steps and
   writers with on-off/frequency-switch and calibration/round-trip
   goldens, then explicit-plan APIs. Integrate Online scientific
   adapters separately, retain old contracts until consumer tests and
   versioned migrations pass. Runtime dependency and packaging review
   only when supported by measurements and maintainer decision.

**Approvals needed before implementing changed science** (do not conflate
agreement with Desktop and scientific correctness):

- Choose coordinate authority per product: explicit row centers/valid
  WCS versus inferred legacy B, actual center alignment and
  N vs N−1 fallback; establish instrument-side rest/velocity conventions,
  modern per-pol mismatch, tolerances and source/transition identity.
- Decide whether 24 or 25 edge channels (or validated mask from provenance)
  and whether masked channels may contribute to any result; confirm
  Stokes V definition/sign and SSDDR factor-of-two migration.
- Approve Float64 calculation with compact verified native storage and
  separately named legacy dtypes/tolerances; define integer/scaled/null
  FITS and overflow validation; choose known/unknown/unit-equivalence
  combination policy and whether explicitly documented assumptions are
  allowed. Do not invent unit conversions.
- Choose RMS windows per observation or common physical interval,
  zero-baseline vs centered estimator, divisor/count and invalid-window
  behavior. Decide whether missing values reject, propagate or are
  excluded for each operation, including how to report valid coverage.
- Approve native interval/nearest midpoint, local channel, epoch and
  physics selection conventions (new inclusive one-based external,
  internal zero-based half-open recommended; legacy exclusive retained),
  out-of-coverage behavior and duplicate epoch handling; whether
  regridding is ever allowed and under what explicit physical/flux-
  conservation contract.
- Confirm AOV/AOT weighting, integration units/endpoints/orientation,
  peak sample/tie/line definition, variability significance/negative
  flux/zero-error meaning, weighted vs legacy χ². Distinguish input
  per-channel RMS from uncertainty of an estimate; independent-noise
  formulas must be labeled, not silently applied to correlated Hann or
  baseline residuals. Approve provenance states and independent
  instrument/response/covariance validation before formula changes.
- Choose authoritative UTC/MJD and observation timestamp roles (first
  scan/mean/midpoint and leap seconds), Gregorian decimal year for new
  outputs vs legacy export. Preserve versioned text/CSV/FITS contracts
  and units, explicit reference/native ranges and original header/time
  information, no write-back without authorization.
- Approve the new observation/dataset ownership model, compatibility
  adapters, optional read-only shares, explicit masks/plans and staged
  consumer migrations. Resolve RAW pairing identity/phase rules,
  astronomy coverage and other earlier instrument questions separately;
  S.0 found no new instrument evidence to close them.

**Exact first action after maintainer review (S.1):** record the accepted
decisions above in AGENTS.md, then promote a minimal subset of the S.0
matched fixtures and independent assertions to a repeatable test matrix
in the repository (or deterministic generation for large data), with
source/fixture hashes. Add typed immutable observation metadata and
native-grid/quality-mask records, a read-only dataset snapshot and
adapters for existing FitsSpectrum/FitsCube without changing their
legacy numerical behavior. Start with the homogeneous 2,048 E fixture,
one 1,024 + 2,048 ragged pair, known/unknown polarizations, edge/null,
duplicate MJD and differing explicit centers. Require that legacy
regression and the new metadata/ownership/physical-coordinate tests
pass before refactoring any numerical estimator or changing a
scientific default. Stop S.0 here; review and approval are required
before beginning implementation.

## Phase S.0.1 — spectral coordinate verification (9 December 2026)

**Status: complete; stop for maintainer review before S.1.** This
follow-up supplements S.0; its confirmed sample-count/spacing facts and
amplitude-unit decision supersede the earlier open questions on those
specific subjects. The remaining absolute instrument-frequency conventions
are explicitly unresolved. SALSA and SSDDR revisions remain
`4be8bd2bdfc1f549493a51cc616b4959abb8ff22` and
`421f70b80b619b5427fa7eeb2994cce332c99934`. Desktop is now **2.0.1**
at `6ac7a4c23c1f1b0e5df9cde60612580f7ce216f8`. Its
[coordinate generator](../rt4svpp/data/observation_io.cpp#L183) is unchanged
from 2.0, but its amplitude-unit behavior has changed. This is an audit,
not an implementation or release. All new artifacts are under ignored
[`build/s01/`](build/s01/); S.0 artifacts and original observations are
preserved. See [manifest](build/s01/manifest.json) and
[checkpoints](build/s01/checkpoint.json).

### S.0.1 confirmed sampling geometry

The maintainer confirms the MYLOVE DAT layout: 4,097 values per BBC are
one auxiliary amplitude-related value followed by 4,096 genuine ACF
samples, including lag zero. The first recorded index is therefore not
the zero lag. This agrees with `correct_auto` and the FFT input
construction; a comment describing the optimized first and second
values as tau=0 and tau=1 is misleading.
[Parser and preprocessing](ncu_salsa_rt4/scan.py#L82) ·
[Scalar preprocessing](ncu_salsa_rt4/scan.py#L352) ·
[Optimized preprocessing](ncu_salsa_rt4/scan.py#L422).

Let H=4096, L=2H=8192, B be the nominal selected-half bandwidth
(from raw BW, in MHz), M be the reduced channel count, and d=B/H
be the **native channel spacing**. The nominal width of a reduced
M-channel band is Md; the center-to-center span is (M−1)d. Folding
pairs bins separated by H/2; it does not average neighboring bins,
decimate the grid spacing, or create a new FFT. In ordinary frequency
switching M=H/2; on-off M=H.

| Mode | FFT length | Native half | Reduced M | Raw nominal B | Native d (Hz) | Reduced nominal Md (MHz) | Center span (MHz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard frequency-switch | 8192 | 4096 | 2048 | 4 MHz | 976.5625 | 2 | 1.9990234375 |
| Reviewed on-off fixture | 8192 | 4096 | 4096 | 8 MHz | 1953.125 | 8 | 7.998046875 |

This resolves **the spacing denominator**: use B/H before or after
folding, equivalently nominal reduced bandwidth/M, or actual first-to-last
channel-center span/(M−1). The two expressions agree when the
numerator has the right meaning. The remaining issue is the absolute
location of those centers, not the denominator alone. With an even M,
the geometric midpoint of the first/last sample centers is between
two channels; it need not be the reference frequency.

### S.0.1 FFT order, rotation and independent reference-tone derivation

The [stage order](ncu_salsa_rt4/scan_set.py#L161) is correction, lag
taper, Doppler rotation, FFT, calibration and adjacent-pair difference.
Neither the mode flag nor the temperature scaling changes channel
order. Define H and L as above, T=1024, and use zero-based **selected
array index j** consistently in the derivation. FITS row numbers and
public legacy channels are separately one-based.

1. SALSA reads nominal raw LO, BBCFR, BW, FREQ, FREQA, REST, VLSR.
   It substitutes certain rest-frequency templates by integer-MHz
   matching, computes barycentric and solar-LSR terms Vdop=baryvel+lsrvel,
   and defines the desired **topocentric tracking frequency**
   Ftop=R[1−(Vsys−Vdop)/c], R=matched rest MHz, c=299792.458 km/s.
   This is a linear radio-frequency convention, not the fully
   relativistic Doppler formula. FREQ and FREQA are parsed but are
   not used to derive the rotation; the inputs are REST, VLSR,
   Vdop, LO, BBCFR and BW.
2. The implementation takes LO[0] for all four BBCs, subtracts
   BW[0]/4, and uses I=Ftop−LO_adjusted,
   Vvideo=I−copysign(BBCFR,I). Here Vvideo is a signed
   **frequency**, not velocity. Define the signed continuous bin
   coordinate x=Vvideo/d. This computed reference x describes the
   software's assumed mixer model; the true oscillator settings of
   each acquisition are not independently recorded in these headers.
3. The rotation multiplies the genuine lag samples k=0..H−1 by
   exp(−2πi A k/L), where A=fcBBC+1.
   For x≥0 the q formula gives A=H−x−T; for x<0 it gives
   A=−x−T+1. The remaining L−H−1 negative lags are conjugate
   mirrors (lag −H is represented by the zero at FFT index H).
   With NumPy's negative-exponent FFT, a real cosine at sampled
   signed bin x_s contributes shifted components centered at
   full FFT bins (−x_s−A) mod L and (+x_s−A) mod L.
   The former is the component targeted by the existing rotation.
   The latter is the other image of the real ACF; it is not in
   general removed by Hermitian reflection or by a half selection.
4. For x>0 SALSA returns full bins H..L−1, in that order
   (signed FFT bins −H..−1, no fftshift or reversal).
   For x≤0 it returns bins 0..H−1. Substituting x_s=x gives:

   | Computed reference video | Continuous intended full bin | Actual selected j | One-based selected channel | Folded FITS row (M=2048) |
   |---|---:|---:|---:|---:|
   | Positive | H+T = 5120 | **1024** | **1025** | 1024 |
   | Negative | T−1 = 1023 | **1023** | **1024** | 1025 |
   | Exactly zero | H+T = 5120 | not in selected lower half | undefined | undefined |

   **One-channel branch asymmetry confirmed.** At a fractional
   reference tuning the same result holds; A is continuous, not
   rounded. Zero is a separate confirmed branch inconsistency:
   q uses the nonnegative expression while the FFT selector uses
   the lower half. Do not assign a valid reference location at
   this boundary. For signed video −3072 bins, the non-target
   image also appears in the selected lower half at j=3071;
   near zero both components can overlap. Half selection alone
   is not a guarantee of an isolated physical sideband.
   For real data outside the validated interior band, treat image
   overlap, aliasing and coverage as scientific validation issues.
   The 480 BBC scan slots in the four frozen observations all
   exercise positive video; the negative and zero cases are synthetic.
5. For a physical tone displaced by δ MHz from the same reference,
   assuming a fixed mixer sign and no alias/crossing, x_s=x+δ/d.
   Its intended peak coordinate is j=j_ref−δ/d. Thus both
   branches give **decreasing RF frequency and increasing radio
   velocity in selected-array order**. Fractional displacements
   can lie between channel centers; nearest sampled maximum is not
   proof of an integer-channel reference. `kanalf`, `kanalv`,
   `v1024f` and `v1024v` use historically rounded channel
   estimates (including the floor/int and one-based reversal),
   not an independently valid coordinate axis. In particular,
   `targetChan=1024` does not establish that the positive-branch
   line lands at one-based channel 1024.

[Rotation implementation](ncu_salsa_rt4/scan.py#L548) ·
[FFT implementation](ncu_salsa_rt4/scan.py#L635).

**Independent analytical verification.** [Synthetic harness](build/s01/synthetic.py)
constructs an auxiliary sentinel followed by sampled cosine lag values
with integer or fractional input oscillator frequencies. It exercises
the actual SALSA taper, private rotation stage and FFT after correction
(the tests deliberately bypass Van Vleck and live astronomical
calculation to isolate coordinate physics). An independent finite
cosine/Dirichlet sum predicts the complete L-bin response: sum over
lags −4095..+4095 with zero Nyquist lag, evaluate the two shifted
components and apply the mathematically verified Hann convolution.
Across **98** full-FFT cases (positive/negative video, exactly zero,
near zero, image overlap, positive/negative first IF, several half-bin
and full-bin offsets, 4 and 8 MHz), maximum absolute difference
7.83e−10 in uncalibrated synthetic FFT units. In the unambiguous
interior cases the selected peak agrees with the predicted continuous
index to within half a bin; exact half-bin ties may choose either
adjacent bin. The zero-video tone is outside the selected half, as
predicted, not a successful tracking case. Synthetic arrays are kept
in [NPZ](build/s01/synthetic_spectra.npz) with
[diagnostics](build/s01/synthetic.json).

### S.0.1 switching, raw metadata and absolute frequency

A real pair in SALSA is (first_mK/1000−second_mK/1000)/2. SSDDR
[fits a baseline and folds](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/numerics.py#L83)
the residual as (first half−second half)/2 in frequency-switch
mode; it retains all H channels in on-off. A frequency-switch
model where the same physical tone appears in the two acquisitions
at signed sampled frequencies separated by −B/2 (−2048 bins)
places the tone at j_ref in the first and j_ref+2048 in the second
with the shared software rotation. Their positive/negative pair
features become a single aligned feature after folding. Folding
does not reverse either half. The physical axis of the folded
result is the common aligned spectral coordinate, not the average
of two distinct RF axes of one acquisition.

Verified **16** synthetic folds through actual MergedScan and SSDDR
baseline/fold, including offsets ±1 and +0.5 bin and both signs.
For zero offset positive video: peaks at 1024, 3072 and folded
1024. For negative video: 1023, 3071 and folded 1023.
The fold agrees with the independent half-difference of the pair,
to 1e−10 absolute tolerance; constant baseline cancels. This is a
valid synthetic frequency-switch convention, not proof of instrument
phase labels. The second phase is encoded in synthetic sampled
frequencies, not in a fabricated instrument flag.

**Real tuning evidence.** Reused hash-verified optimized frozen
captures for g30p398 (30 scans), g111p25 (40), g23p207 (30) and
g32p74 (20). In all 120 scans and four BBC slots, recomputed Ftop,
signed video and continuous rotation from recorded tuning/corrections
agree with reference arrays. In every capture:
- FREQA = LO[0] + BBCFR + BW/2 exactly at the recorded precision;
  this is strong evidence for the nominal tuning center on the
  reviewed positive first-IF configurations.
- Matching adjacent scans have identical FREQ, FREQA, LO, BBCFR,
  REST, BW and VLSR. Headers alone do not reveal actual switched
  LO, RF signal path or on/off phase. The software's 1/4-BW
  adjustment makes the nominal reference about 3/4 of B in video
  frequency, even for on-off. FREQ is close to the computed
  topocentric tracking frequency (approximately −1.90 to +1.46 kHz
  across observations/epochs); its precision and meaning are not
  adequate to resolve half-channel alignment.
- In the 4 MHz g32p74 observation the raw REST=6668.519 MHz is
  replaced by 6668.518 MHz, about one native channel. Confirming
  rest-frequency calibration is distinct from confirming the FFT
  spacing. Do not silently change template matching in this phase.
- The uncalibrated coordinate proof uses the reference arrays,
  not an assumed line centroid. Mean raw-pair spectra of g32p74
  show positive features at j1091, negative at j3139 (separation
  2048). The labelled 8 MHz on-off g111p25 case also has strong
  features separated by about 2048 in some BBCs (e.g. BBC1 j909 and
  2957). They do not establish the mode or absolute RF of the
  features; they could be switching-like features, additional
  lines, baseline structure or interference. The repository
  integration suite labels that archive on-off and exercises
  the 4096-channel path, but it is not an independent instrument
  mode log or RF calibration source.

[Raw metadata and observed features](build/s01/raw-metadata.json).
Under the existing additive radio convention, a physical Ftop
tracking tone corresponds to the **absolute LSR reference model**
Fref = Ftop − R·Vdop/c = R(1−Vsys/c). This follows from
v_radio=c(1−f/R) and v_LSR=v_top+Vdop, not from either reduced
reader's choice of band center. Combining the independent FFT
bin derivation and this relation gives:

`f_LSR(j) = Fref + (j_ref − j)d` (decreasing-frequency array order),
`v_radio(j) = Vsys + (j − j_ref)c d/R`.

For the first g30p398 raw scan, R=6668.518 MHz,
Vsys=98.2 km/s, Vdop≈36.61956894 km/s, LO=5900 MHz,
BBCFR=765.150 MHz. Ftop=6667.14821833 MHz, adjusted LO=5899,
computed video=2.99821833 MHz (x≈3070.17557), A≈1.82443 bins.
Assuming that signed effective mixer frequency actually applies to
the positive tracking phase, reference j=1024 and
**Fref=6666.333660634131 MHz** in the folded array; the high and
low center frequencies are Fref+1 MHz and
Fref−0.9990234375 MHz. This is not the midpoint of these
endpoints. With this same model the physical band midpoint of
center coordinates is Fref+d/2; a symmetric nominal edge-centered
grid would instead place Fref between two central samples.
Negative video gives j=1023 and the center midpoint Fref−d/2.
For the standard folded grid, a half-step is 488.28125 Hz and
a full step 976.5625 Hz; for the reviewed on-off grid these
are 976.5625 and 1953.125 Hz. Neither is a reason to apply a
half-channel shift to every FITS product. These are independently derived **conditional** coordinates,
not a measurement of MYLOVE's absolute RF standard.

**On-off is an important unresolved anchor question.** The
quarter-band LO subtraction and T=1024 occur without a mode
conditional in SALSA. Suppose the actual effective sampled
frequency in the on phase is that calculated with the adjusted
LO. Then the reference remains j=1024 (positive) / 1023 (negative)
of 4096, not at the middle. Alternatively, suppose the true
on-off acquisition uses the unadjusted reported LO. Provided
the first-IF sign is unchanged, its signed sampled frequency is
x−1024, and the same phase rotation puts the reference at
j=2048 / 2047. That latter model is compatible with approximately
central on-off coordinates. Eight synthetic on-off residuals
(4 integer/fractional tunings × 2 oscillator-origin models) produced
exactly these predicted reference channels and retained 4096
channels. No folding or other smoothing applied. For the 8 MHz
g111p25 first scan, R=22235.080 MHz, Vsys=−38.5 km/s,
Vdop≈2.10188106 km/s, LO=21525, BBCFR=709.090;
Ftop=22238.09137020 MHz, Fref=22237.93547737162 MHz.
The two origin hypotheses differ by **1024 bins = 2 MHz =
26.965719 km/s** at this rest frequency. Neither the identical
tuning cards nor the real observed feature locations establish
which model applies. Require instrument LO/phase and acquisition
mode logs or injected reference-tone records before changing
this origin. Do not assume that an on-off T of 2048 in code,
omitting the quarter-band correction, or changing B alone will
fix all on-off observations.

For all of these absolute frequencies, verify the actual
VLSR definition (radio, optical or relativistic speed) and
Doppler correction convention with instrument evidence. The
additive model reproduces the current RAW tracking algorithm.
It is not a new general relativistic velocity correction.
Changing this convention would require a consistent upstream
rotation and downstream frame conversion, not just a different
formula in the reader.

### S.0.1 FITS reconstruction and measured discrepancies

[Current SSDDR grid](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py#L72)
uses the first scan's per-BBC rest and VSYS, sets reduced nominal
width W=B for on-off or B/2 for folded, and generates
`linspace(C−W/2, C+W/2, M)` in increasing FITS row order.
Here C=R sqrt((1−β)/(1+β)), β=Vsys/c. Working velocities reverse
the frequency rows, giving ascending radio velocities. The current
[writer](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py#L69)
reverses the working data to match those rows and stores scalar
Float32 circular columns. This orientation is verified, but the
current SSDDR grid is not derived from the actual rotated bin
anchor. It uses W as a center span even though W was obtained
as nominal bandwidth.

| Header card(s) | Current interpretation / finding |
|---|---|
| FREQ, RESTFRQ | Both rest frequency in Hz (SSDDR writes identical values); do not treat as tracking/sky/center frequency. Readers use FREQ; preserve both declarations and diagnose disagreement. |
| VSYS | Systemic km/s. RAW treats it by a linear radio shift; existing reduced grid interprets VSYS+DOPP_VTO through a relativistic frequency ratio, then labels radio velocity. At Vsys=98.2 the relative-vs-radio center offset is +357.633882 Hz (−0.016078 km/s); at −38.5 and 22.235 GHz it is +183.376855 Hz (−0.002472 km/s). This is independent of the channel count issue. |
| FRQ_BEG/END/MID | Modern SSDDR describes first/last FITS row centers and their arithmetic mean in MHz. Historical headers have the same numeric full-width span but no demonstrated row-center semantics. Both SALSA and Desktop reconstruct instead of using these cards. Desktop retains BEG/END as metadata. |
| FRQ_RANG | Modern writer computes last minus first center, but these endpoints generated from nominal width have an artificially large span. Historical cards all examined have 2.0, the nominal folded width. No unconditional interpretation based on name alone. |
| DOPP_VOB/VSU | First raw scan barycentric and solar projection km/s, retained as provenance; not a residual correction to be applied to an already aligned LSR spectrum. |
| DOPP_VTO | Current SSDDR writes zero, describing the residual on already reconstructed LSR grid. Legacy readers use VSYS+DOPP_VTO in the relativistic center, not VOB+VSU. All real historical FITS checked have VTO=0, so nonzero historical residual semantics remain unverified. S.0 synthetic nonzero VTO semantics characterize the current readers, not instrument truth. |
| VEL_BEG/END and FREQ1/2, FRQ_MIN/MAX1/2, VEL_MIN/MAX1/2, GRIDMATCH | Modern writer documents LHC reference and separate settings, frequency/velocity bounds and grid-match status, including explicit non-match histories. These can describe an incompatible pair; never treat shared LHC coordinates as verified RHC coordinates. SALSA currently diagnoses some mismatch cards, Desktop does not use them for reconstruction. |

[Historical header inventory](build/s01/historical-fits.json): all 18
SALSA FITS and 512 already-copied S.0 distinct Desktop Cep A samples
have M=2048 and FRQ_RANG=2 MHz; FRQ_END−FRQ_BEG=2 MHz exactly at
stored precision, endpoint midpoint matches the relativistic center
to <2e−6 Hz, and no VEL_BEG/END. They do not encode the expected
1.9990234375 MHz center span. Therefore the headers alone cannot
distinguish nominal edges, historical endpoint interpretation or
a genuine centered grid. No historical product was reinterpreted.

Both current readers use C from VSYS+DOPP_VTO, W=FRQ_RANG.
In their increasing-velocity array order the assigned frequencies are:
- SALSA: `f(j)=C+W/2−j W/(M−1)`.
- Desktop 2.0.1: `f(j)=C+W/2−(j+1) W/M`.
Their endpoints differ by one nominal channel at j=0 and
agree at j=M−1 (a linear ramp in difference, not a uniform
shift). Desktop uses the native step if W is nominal, but puts
the exact relativistic center at j=M/2−1, so misses the positive
reference by a full bin; conversely it is aligned to the
negative-branch reference under the relativistic, not radio,
center convention. SALSA has the relativistic center between
the two middle bins and distributes a one-bin span error over
M−1 intervals. A symmetric edge-based reference grid with d/2
offset has yet another anchor; it is not the verified FFT
reference at an integer j. If W really is the center span,
SALSA has the correct spacing, Desktop's W/M is too small, and
both still reconstruct the anchor from other cards.

| Current nominal W, M | SALSA/SSDDR step (Hz) | Desktop step (Hz) | Step error SALSA (Hz) | Maximum SALSA–Desktop difference |
|---|---:|---:|---:|---:|
| 2 MHz, 2048 | 977.039570 | 976.562500 | +0.477070 | 976.5625 Hz / 0.043902719 km/s at 6.668518 GHz |
| 8 MHz, 4096 | 1953.601954 | 1953.125000 | +0.476954 | 1953.125 Hz / 0.026333710 km/s at 22.235080 GHz |

Actually reduced both representative RAW archives with frozen
checksum-verified astronomy and asserted complete optimized
Phase 2 snapshots. Used the **current** SSDDR observation grid,
baseline/fold and FITS writer on the selected first two scan
pairs (BBC slots 3 and 2); wrote disposable round-trip files.
Also passed synthetic folded/on-off tones through the real writer
and actual SALSA and Desktop 2.0.1 FITS readers. Desktop scientific
coordinate reader was compiled directly from 2.0.1 C++ sources,
not reused from an older executable. Both readers agreed with
their analytical formulas. Six native reference/phase hypotheses
were separately captured. Below, the first value is the assigned
frequency minus the independently derived conditional radio Fref
**at the known synthetic reference peak** (Hz, signed). The second
is the maximum absolute error over the whole grid (Hz and radio
km/s). These are model-dependent discrepancies, not measured sky
errors.

| Mode, signed reference and true origin hypothesis | j_ref | SALSA anchor error / maximum error (Hz; km/s) | Desktop anchor error / maximum error (Hz; km/s) |
|---|---:|---:|---:|
| 4 MHz FS positive | 1024 | −130.886 / 618.929; 0.027825 | −618.929 / 618.929; 0.027825 |
| 4 MHz FS negative | 1023 | +846.154 / 1334.196; 0.059981 | +357.634 / 357.634; 0.016078 |
| 8 MHz on-off positive, reported raw LO | 2048 | −793.424 / 1769.748; 0.023861 | −1769.748 / 1769.748; 0.023861 |
| 8 MHz on-off negative, reported raw LO | 2047 | +1160.178 / 2136.502; 0.028806 | +183.377 / 183.377; 0.002472 |
| 8 MHz on-off positive, adjusted LO | 1024 | +1999694.976 / 2000183.377; 26.968191 | +1998230.252 / 1998230.252; 26.941858 |
| 8 MHz on-off negative, adjusted LO | 1023 | +2001648.578 / 2002136.502; 26.994525 | +2000183.377 / 2000183.377; 26.968191 |

Velocity error has opposite sign to frequency error:
Δv=−c Δf/R when using matching units. For example, the positive
FS anchor assigned by SALSA is +0.005884 km/s above Vsys and
Desktop +0.027825; the negative FS counterpart is −0.038040 /
−0.016078 km/s. A proposed explicit-center test product with
1.9990234375 MHz span and correct positive FS reference row
still reads incorrectly by both old readers (SALSA constant
−130.647 Hz at all channels; Desktop reference −618.452 Hz,
max error 1106.733 Hz). This proves that merely changing
FRQ_RANG or the endpoint cards in the writer would not establish
compatibility: readers must use explicit coordinates.

[Frequency-switch round-trip](build/s01/frequency_switch/summary.json) ·
[On-off round-trip](build/s01/on_off/summary.json) ·
[Proposed records and row-order verification](build/s01/proposed-contract-verification.json).
The latter six files keep the same numerical spectral samples
and use correct native spacing, explicit reference row and
first/last centers. Independently reconstructed coordinates
match all explicit cards and the known synthetic reference
velocities within 1e−10 MHz / 1e−9 km/s. Both readers preserve
unmasked circular samples; neither adds smoothing. Legacy edge
mask differences remain as recorded in S.0.

### S.0.1 recommended common coordinate contract (new products)

One authority should be shared by SALSA, SSDDR and the viewer,
not three independent guesses based on VSYS and bandwidth.
The following is the proposed representation; the *actual
instrument anchor and frame convention* still need approval.

- Represent per-BBC/per-pol spectral coordinates as an explicit
  immutable axis in Hz (with physical frequency reference frame
  and radio velocity convention separately identified). For a
  linear grid use N channels, signed center spacing, reference
  frequency and reference channel/row as independent quantities.
  Record nominal sampled width N·|step| and center span
  (N−1)·|step| **separately**; these are not interchangeable.
  Use Float64. Include explicit coverage edges derived from
  center ±d/2 only when midpoint bin geometry is appropriate.
  Allow native irregular axes as explicit ordered centers.
- Preserve working-array order (decreasing frequency, increasing
  radio velocity for the verified interior mapping). For FITS
  increasing-frequency row i=1..M, i_ref=M−j_ref, the coordinate
  is `f(i)=Fref+(i−i_ref)d`; first center Fref−(i_ref−1)d,
  last center Fref+(M−i_ref)d, MID=(first+last)/2.
  In the tested linear radio model use
  `Fref=R*(1−Vsys/c)` with the correct measured/verified j_ref
  for the actual acquisition phase. Do not assume the reference
  pixel is the midpoint or assign it from the variable name
  targetChan. If the instrument supplies a verified different
  reference convention, represent it explicitly and derive
  coordinates consistently in rotation and export.
- New versioned FITS product: store exact explicit center axis
  or appropriate validated spectral WCS/reference pixel, value,
  increment and frame; rest frequency separate from observed
  reference frequency. Prefer a standard WCS verified with
  independent reader tests; the audit's illustrative local
  cards `CHAN_BW` (MHz), `NOM_BW` (MHz), `REF_CHAN`
  (one-based FITS row), `REF_FREQ` (MHz) demonstrate the
  contract, not an adopted FITS standard. Under a **versioned**
  new convention, FRQ_BEG/END are actual first/last centers,
  FRQ_MID actual midpoint, FRQ_RANG exact center span (matches
  present SSDDR's intended endpoint semantics). Add separate
  nominal width and native step. Cross-check consistency
  against M, reference and WCS/explicit centers; never trust
  a contradictory scalar range over validated axes. FREQ and
  RESTFRQ rest Hz; VSYS systemic metadata, not the default
  authority for pixel centers. Explicit LSR frame and radio
  definition, acquisition time/aggregation, astronomy resource
  provenance, values/signs of all applied corrections. DOPP_VTO
  residual zero for an already corrected new product unless
  a documented unapplied correction is intended; do not silently
  apply VOB/VSU again. Preserve original DAT header tuning,
  LO used for DSP separately from actual recorded per-phase LO,
  raw/normalized rest settings, BBC/IF signs, FFT length, sideband,
  rotation/reference index, phase pairing/fold and taper state.
- Per-polarization axis is authoritative. If two native axes
  differ, keep them separable, expose both coordinate arrays
  and grid diagnostic; any index-wise Stokes computation must
  explicitly report the grid difference, reference/index policy,
  and not claim a physically co-registered result. Enforce
  coherent coordinate interpretation for operations requiring
  aligned physical samples. Do not confuse that requirement
  with amplitude unit metadata. Do not silently resample.
- Historical FITS: preserve bytes and original cards; retain
  named legacy SALSA and Desktop coordinate policies and
  recorded historical values by default where compatibility
  requires them. A verified explicit-axis product may use its
  authoritative declared pixel centers; do **not** retroactively
  classify a header's nominal 2 MHz as a center span or correct
  all endpoints by half/full channels from filename, producer,
  or M alone. Report a diagnostic that the grids differ, provide
  explicitly chosen interpretation with provenance when the
  reduction convention is established, and keep unknown anchor/
  frame status where it is not established. No rewrite, automatic
  correction, silent reinterpretation, or mixing of coordinate
  profiles in joint physical analysis.
- First capture/reference tests for the explicit new product;
  implement matching reader/axis model and downstream adapter
  before making new FITS output the default. Old readers ignore
  reference/endpoint cards and cannot in general recover the
  new anchor, even if the native spacing is stored correctly.
  Retain explicit legacy-output option if interoperability
  requires it. Ship coordinate changes only once physical
  conventions and round-trip tests are approved.

### S.0.1 updated maintainer decision — amplitude units

**This is an accepted architecture requirement, not an open S.0
decision.** RT4SV++ 2.0.1 and the maintainer explicitly supersede
S.0's proposed restrictive policy for known/unknown or conflicting
amplitude units. Unit declarations are informational metadata.

- Preserve original TUNITn at actual polarization columns, BUNIT,
  absent/blank/conflicting/malformed declarations and effective
  declaration provenance separately; no inferred unit or automatic
  conversion. Derived polarizations and scientific results carry
  clear known, undeclared, uncertain or mixed metadata. Propagate
  non-blocking diagnostics for missing or conflicting declarations,
  including results combining such observations; clarify that raw
  arithmetic may not represent a physically homogeneous amplitude.
- **Never reject an observation or scientific operation solely
  because of amplitude-unit metadata.** This includes strict
  grid mode, mixed K/Jy or unknown/known declarations, and
  inconsistent circular-column declarations. Always calculate
  Stokes I and V from numerically valid circular samples using
  the authorized polarization formula, with metadata diagnostics,
  regardless of unit declarations. Numerical finiteness,
  availability, coordinate validity and actual requested
  calibration or transformation prerequisites are separate.
  Unit policy alone does not resolve physical grid mismatch
  or the historical Stokes V factor-of-two issue.
- Keep inter-epoch and per-pol diagnostics visible to consumers,
  do not label mixed arithmetic as calibrated Jy or K, and
  do not manufacture physical meaning of the output.
  Independent position/time/frequency unit validation is not
  relaxed by this amplitude metadata policy.
- Source confirmation:
  [Desktop Observation](../rt4svpp/data/observation.h) stores
  differing circular declarations, summarizes missing/conflicting
  information; [reader](../rt4svpp/data/observation_io.cpp) no
  longer throws for unequal declarations, and
  [dataset](../rt4svpp/data/spectral_container.cpp) no longer
  rejects mixed amplitude units at admission. A freshly built
  [2.0.1 probe](build/s01/desktop-units.log) loaded five S.0
  derivative/copy observations with identical valid samples
  and homogeneous Jy, undeclared, homogeneous K, partial
  and Jy/K circular declarations. All five loaded; Stokes I
  and V at index 100 were identical (3.475341796875,
  −0.426025390625), AOT succeeded with the same values and
  emitted conflict/missing diagnostics. This is a metadata
  policy test, not a calibration equivalence claim.
- Current SALSA strict unit rejection and lossy set of declarations,
  Online unit guards, and SSDDR's existing calibration-related
  combination rules are historical code findings, not desired
  unit-only admission behavior for the new SALSA model. Migrate
  those rules/adapters with explicit compatibility tests and
  no implicit conversions. S.0 observations and baselines remain
  intact; the proposed stricter unit admission recommendations,
  classifications based only on permissiveness, and pending
  approval request about mixed amplitude metadata are superseded.
  Storage precision, physical coordinate and estimator decisions
  still require review. No production change made during S.0.1.

### S.0.1 spectral response, verification and gate

Preserve S.0's actual Hann ACF verification: convolution
(1/4, 1/2, 1/4) on the full periodic FFT, not a second pass on
reduced channels. Frequency-switch native spacing 976.5625 Hz,
ideal Hann ENBW 1464.84375 Hz and nominal amplitude half-maximum
width 1953.125 Hz are distinct. For the 8 MHz on-off case they
are 1953.125, 2929.6875 and 3906.25 Hz. Real resolution and noise
covariance depend on instrument, selected half, fold, baseline
and calibration. Keep ideal correlations 1, 2/3, 1/6 (lags
0,1,2) conditional on independent white input, not an assumed
measured covariance. No extra smoothing or uncertainty formula
changes. Unknown applied-window history remains unknown.

Checkpoints and reproduction in ignored build directory:
- [Synthetic](build/s01/synthetic.py), [full response and fold output](build/s01/synthetic.json).
- [RAW + writer + actual reader replay](build/s01/real_roundtrip.py),
  [per-case checkpoint](build/s01/real-checkpoint.json), [log](build/s01/real-roundtrip.log).
  Checks complete optimized raw snapshots for both modes with
  original regression tolerances and checksum-verified astronomy.
  Current SSDDR functions loaded read-only from sibling sources;
  exported files are created only in SALSA ignored directory.
- [Metadata inventory](build/s01/header_audit.py),
  [native explicit-contract tests](build/s01/verify_contract.py).
  Desktop C++ probes use same Fedora 44 / GCC 16.2.1, CFITSIO 4.6.3
  and recorded Python scientific dependencies as S.0, no new
  runtime dependencies. No production source modified.
- Additional focused existing regression replay (historical inputs
  pinned and verified from S.0):
  `SALSA_SSDDR_ROOT="$PWD/build/s0/historical-ssddr" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider tests/regression/test_raw.py -k '(scalar and (frequency_switch or on_off)) or ssddr_boundary'`.
  **4 passed, 6 deselected, 12 existing warnings in 6.78 s**.
  This covers scalar and historical SSDDR boundary checks in
  addition to the two optimized snapshot replays. [Log](build/s01/scalar-boundary-regression.log).
  No repeat of unrelated S.0 benchmarks or full test suite.

**Remaining instrument decisions/evidence:** absolute effective
LO/BBC mixing and frequency sign in each phase (including negative
sideband and on-off), exact RF-to-lag time sampling/bin-origin
calibration, intended one-based reference channel and whether
the observed ± branch asymmetry is historical or unintended,
frequency-switch phase identity/order/throw, and observational
mode provenance. Obtain a documented known RF line/tone or
instrument calibration with phase-resolved LO settings and
trusted observed-frequency coordinates (ideally one positive
and one negative sideband, one 4 MHz switch and one on-off);
verify recovered reference centers, offset response and fold
alignment. Establish rest template matching and VLSR/Doppler
physical convention, then decide whether the absolute radio
reference model above is accepted, needs an explicit offset,
or requires a consistent frame/rotation change. Review the
nominal-width vs span and explicit-axis writer/reader versioning
scheme. Do not declare the on-off quarter-band difference an
observed instrument error or universally apply a 0.5/1-channel
offset. These unresolved items cannot be solved by moving FITS
endpoints until two existing readers agree.

**S.1 entry gate:** maintainer review of the proposed coordinate
contract and unresolved calibration evidence. The sample layout,
native spacing and amplitude-unit policy are already decided.
After approval, start with the S.0/S.0.1 immutable metadata/native
coordinate and ownership fixtures, including conditional signed
reference and on-off alternatives, explicit center span versus
nominal width, duplicate epochs and non-blocking unit diagnostics.
Legacy behavior remains versioned; introduce an authoritative
explicit-coordinate API and verify round-trip before any scientific
default, DSP phase or historical coordinate change. Stop this
audit here, before implementing S.1.


### Maintainer clarification — intentional FFT compensation

The phase increment:

    self.fr = -(self.fc + 1) * 2.0 * pi / self.NN

was deliberately introduced by the original SALSA developer
to compensate for differences between the Fortran A2S and
NumPy FFT implementations.

Preserve the negative sign, the +1 correction, Hermitian
reflection, FFT bin ordering and half-spectrum selection.

This is intentional historical behavior, not an off-by-one
defect to be corrected during modernization.
## Phase S.1 — data architecture modernization (9 December 2026)

The maintainer authorized the architecture work, **not** the scientific
corrections proposed in S.0/S.0.1. The permanent preservation constraint
at the beginning of this file governs future phases. S.1 retains the
current SALSA 0.2.0 science, not the alternate Desktop or proposed
coordinate formulas. No changes to RAW, Van Vleck, lag taper, FFT,
Doppler rotation, switching/folding, Stokes, edge masking, RMS, time
arithmetic, integration bounds, grid compatibility tolerances or
measurement precision. The already approved amplitude-unit policy is
the only intentional change to scientific-operation admission:
declarations are informational, not a numerical filter. No dependency,
version or sibling application change.

### S.1 public native data model and compatibility

New lazy package exports live in [observation.py](ncu_salsa_rt4/observation.py)
and [dataset.py](ncu_salsa_rt4/dataset.py); use the same imports from the
package root. The existing writable types remain callable with their
original positional arguments and defaults.

| API | Contract |
|---|---|
| `ObservationIdentity` | Per admitted input occurrence: unique UUID string, input ordinal (including skipped inputs in a native load), original basename, absolute local source path or None for a stream. Not a source ID, time key or content fingerprint. Separate loads allocate new IDs; selection and record↔adapter conversion preserve identity. Repeated paths, basenames and exact MJD are not deduplicated. |
| `ObservationMetadata`, `HeaderCard` | Frozen typed RT4 metadata, UTC ISO/MJD, rest Hz, declared FRQ_RANG MHz (no nominal/center-span reinterpretation), Vsys and DOPP_VTO km/s, coordinates/equinox/pointing, temperature K, molecule, per-pol original unit declarations, existing grid mismatch fields. Preserves the scalar cards and comments from the original HDU 1 in order, including coordinate/provenance cards not used by the legacy reader. `header_value` returns last matching card. `coordinate_policy="legacy_salsa"`, `time_scale="UTC"`, `taper_provenance="unknown"`. Modern explicit endpoint/reference cards are metadata only; this phase does not reinterpret them. The stored rows reflect the existing 25-zero-per-edge decode; no second taper. |
| `UnitDeclaration`, `AmplitudeUnitDiagnostics` | Actual named-column TUNITn and BUNIT declarations with present/absent status, original values, effective explicit fallback, source card, malformed and contradictory fallback diagnostics. Aggregation gives known declarations, missing/malformed counts, mixed/uncertain/undeclared label and messages. No inferred conversion, numerical exclusion or unit-only rejection. |
| `NativeVelocityAxis` | Immutable exact 1D finite increasing centers in km/s, constructed from current legacy velocity values. Each access has its own read-only ndarray header over immutable bytes. Shape/dtype changes to a returned view cannot alter the record or other views. A dataset shares the same axis object for identical dtype and byte sequence only, never a tolerance match. |
| `NativeSpectrum`, `PolarizationRms` | Frozen record with identity, typed metadata, axis, four native polarization rows and stored legacy RMS. `from_fits` accepts path/PathLike/seekable stream/FileStorage. `samples("I"|"V"|"LHC"|"RHC")`, `velocity`, `stokes_i`, `stokes_v`, `lhc`, `rhc`, `channel_count`, `sample_nbytes`, `unit_diagnostics`. Preserve decoded dtype and byte order, including Float32 where used, double or integer/scaled cases without downcasting. No lazy recalculation of Stokes or RMS, even for unusual historical finite inputs whose legacy arithmetic overflows. |
| `SpectralDataset`, `ExcludedObservation` | Immutable native record tuple, independently owned snapshot, stable ascending MJD, duplicate epochs retained in encounter order. Ragged channel counts and grids are first-class; no rectangle or common axis forced. `from_fits(sources, flagged_names=(), flag_file=None, max_workers=1)`, `from_directory` (sorted filename discovery), iteration, indexing and epoch slice (new snapshot sharing selected immutable records, still MJD sorted), `excluded`, `flagged_names`, `loading_workers`, `unique_axis_count`, `array_nbytes`, aggregated unit diagnostics. Direct construction from native records also interns exact axes and rejects duplicate occurrence IDs. Replacement is assignment of a successfully constructed new snapshot; old snapshot untouched on failure. |
| `FitsSpectrum.to_record()`, `FitsSpectrum.from_record(record, writable=True)` | Explicit legacy→native snapshot of live mutable arrays/metadata/RMS (zero or one-channel legacy slices also supported), not re-reduction. Native→legacy creates a writable independent copy by default, or an opt-in borrowed read-only view. Original rounded string-header schema remains. For a native stream record there is no retained temporary filename, so adapter `fits_input=None`; local adapter uses source path. Original direct stream constructor behavior is unchanged. |
| `FitsCube.to_dataset()`, `FitsCube.from_dataset(dataset, strict=False, writable=True)`, `dataset.to_fits_cube(...)` | Convert without I/O. Snapshot current exposed spectra; sorting uses native MJD and keeps equal-time order. Conversion into cube preserves per-occurrence identity and provides independent writable arrays by default; `writable=False` avoids copying numeric payload. Borrowed adapter itself is a legacy mutable wrapper (attributes can be reassigned), but its initial arrays cannot change the native record. Adapter flags reflect the recorded names and are not reapplied. Existing mean, matrix, light curve, integrated flux, headers and slicing functions remain the implementation of calculations. |

Example, using new architecture without numerical changes:

```python
from ncu_salsa_rt4 import SpectralDataset

dataset = SpectralDataset.from_directory(
    "/path/to/local/fits",
    flag_file="/path/to/flagged_obs.dat",
    max_workers=1,
)
for observation in dataset:
    print(observation.identity.observation_id, observation.metadata.mjd)
    print(observation.channel_count, observation.unit_diagnostics.messages)
    samples = observation.samples("I")  # read-only native array
    velocity = observation.velocity   # same native grid, no resampling

# Use established SALSA calculations without a second numeric payload copy.
cube = dataset.to_fits_cube(strict=True, writable=False)
# Only call common-grid operations when compatible, as before.
# Legacy callers that need in-place edits use writable=True (the default).
```

### S.1 numerical/ownership implementation boundaries

The existing [FITS decoder](ncu_salsa_rt4/fits_spectrum.py) remains the
single authoritative implementation of the legacy calculations. New
record construction runs that reader once, then captures exact decoded
polarization arrays, derived arrays, RMS and coordinates. Immutable
storage uses one contiguous immutable bytes allocation per row with
the original dtype, not a mutable NumPy owner with just its WRITEABLE
flag turned off. A returned view cannot enable writes; changing its
ndarray shape does not change the private storage. The copy at the
mutable-to-immutable ownership boundary is intentional. No second
persistent copy of the decoded table, scratch file, CFITSIO handle or
writable adapter is retained by a native record. A read-only adapter
borrows the bytes; writable adapter copy is explicit. Slicing datasets
shares selected records; snapshotting a mutable cube legitimately
copies its current numerical values. Full contiguous views over
already immutable bytes are reused on borrowed adapter round trips;
changed or sliced values are captured as appropriate. Exclusion
provenance survives the adapter round trip. The axis pool is local to the
dataset under construction, keyed by complete exact dtype and bytes
(equality verifies content, not only a hash). It interns as each
record arrives, so identical full axes need not accumulate during
loading. It is not a process-wide cache or a scientific grid match.
Independent datasets have independent buffers. Exact sharing is
distinct from the existing 70 Hz legacy rest-card tolerance or
velocity compatibility checks.

The typed model stores reduced results only. It does not define
new AOV, peak, variability, weighted averages, covariance formulas,
native-nearest semantics or coordinate correction; those need
separate scientific authorization. For ragged datasets, retrieve
each native record/axis. The compatibility cube's current matrix
and mean rejection for unequal dimensions, strict grid rejection
and historical permissive channel-index behavior are intentionally
retained. In particular **permissive heterogeneous light-curve
index reuse is a historical behavior, not a correct physical
native-velocity operation**. Do not present it as native-grid
science or silently switch it to a new algorithm. Keep previous
scientific findings and future decisions distinct from S.1.

Legacy `FitsSpectrum` and `FitsCube` now retain original unit
declarations and header cards, with the private `_amplitude_units`
set preserved as a compatibility view of effective declarations.
Missing, mixed and malformed units can be inspected through public
`unit_diagnostics` on both APIs. Contradictory known declarations
emit `AmplitudeUnitWarning` (subclass of existing
`SpectralGridWarning` so existing consumers catching legacy
warnings still work) during existing joint grid operations;
strict mode rejects grid/rest/shape conflicts, **not amplitude
metadata alone** (a caller may explicitly promote warnings to exceptions). Undeclared and malformed details are structured
diagnostics, even when no joint operation is called. Stokes,
calibration and aggregate arithmetic do not consult unit metadata.
Existing test expectation of strict rejection for mixed amplitude
units was updated only for this authorized policy; other strict
mismatch assertions are unchanged. Online's and SSDDR's own
application-side rules remain outside this change; sibling
repositories have not been modified.

**Loading and scope.** New flags are opt-in, not resolved from
the process CWD: a caller-supplied iterable of basenames and/or
explicit flag file (whitespace-separated names, # comments,
missing explicit file is an error). Both paths and named streams
can be explicitly flagged; omitted records are reported by input
ordinal/name/path and reason. New local directory loading is
deterministic. Old cube's catalog/explicit-list flag semantics,
including path-only filtering and its optional CWD flag file,
remain unchanged. No archive catalog infrastructure or server
state is introduced.

`max_workers` is an explicit integer 1..32; default 1. Shared
[loader](ncu_salsa_rt4/_fits_loading.py) calls the actual fitsio
binding's `cfitsio_is_reentrant()`, not a separately installed
system CFITSIO. On this host fitsio 1.4.2 reports CFITSIO 4.060
and reentrant=True. If the runtime capability is absent or not
affirmed, serial fallback and a shared in-process decode lock
protect non-reentrant FITS opens; no assumption based on version.
Parallel decode is only for string paths, independent handles,
bounded submitted futures (at most requested worker count),
results consumed in input order before stable time sort. Streams
cause serial fallback including repeated/aliased FileStorage,
preserving seek/EOF and caller ownership. Exceptions propagate
in input order; outstanding work is cancelled where possible
and running tasks close their handles before returning failure.
No partial dataset is published. No automatic worker pool,
process-global observation store or application admission quota.
Per-call bounded concurrency is not a server-wide concurrency
limit. Existing legacy cube supports the same keyword-only
`max_workers` opt-in. Runtime path tested on this specific backend;
other hosts may safely fall back, not automatically gain speedup.

### S.1 measured loading performance and memory

[Resumable runner](build/s1/bench.py) and
[53 case artifacts](build/s1/measurements/). Reused all fifteen
S.0 real/synthetic count/workload combinations, warm and advisory
eviction, and matched fresh legacy controls on the same input
bytes using the exact original production code archived from HEAD
into ignored build/s1/baseline. Same Fedora 44/i5-11400F,
Python/NumPy/Astropy/fitsio/Pandas versions and performance
governor as S.0; ~17 GiB available at setup. One numerical native
thread; fresh worker per case, no other test/benchmark running.
Uninstrumented constructor and CPU timings, one sample per case
(not a median or guarantee), same S.0 cache methodology (read
pages for warm, POSIX_FADV_DONTNEED advisory eviction proxy,
not a guarantee of fully cold device/filesystem caches). Imports,
path-list generation, cache preparation and compatibility operations
are outside constructor timing. One flagged additional file per
synthetic/real-series case. Native operations use the borrowed
adapter; its creation and memory are measured separately.
[Environment](build/s1/benchmark-environment.json) ·
[Checkpoint](build/s1/benchmark-checkpoint.json).

| Workload, epochs | Native serial warm / eviction (ms) | Live RSS warm (MiB) | Retained array payload (MiB) | Exact axes | Borrowed adapter (ms) |
|---|---:|---:|---:|---:|---:|
| Real 5 | 6.0 / 14.9 | 97.1 | 0.17 | 1 | 0.06 |
| Real 128 | 132.6 / 167.0 | 103.0 | 4.02 | 1 | 0.96 |
| Real 512 | 508.4 / 571.8 | 122.4 | 16.02 | 1 | 3.12 |
| Homogeneous 5 | 5.2 / 14.1 | 98.8 | 0.17 | 1 | 0.06 |
| Homogeneous 128 | 106.3 / 131.5 | 102.5 | 4.02 | 1 | 0.81 |
| Homogeneous 512 | 423.2 / 503.6 | 120.1 | 16.02 | 1 | 3.54 |
| Homogeneous 1,000 | 831.8 / 994.3 | 141.2 | 31.27 | 1 | 6.43 |
| Homogeneous 3,600 | 3038.7 / 3590.8 | 261.1 | 112.52 | 1 | 23.47 |
| Homogeneous 10,000 | 8578.9 / 10122.7 | 531.4 | 312.52 | 1 | 169.81 |
| Heterogeneous 5 | 6.0 / 15.4 | 100.0 | 0.78 | 4 | 0.06 |
| Heterogeneous 128 | 121.1 / 165.5 | 116.5 | 16.50 | 4 | 0.83 |
| Heterogeneous 512 | 474.0 / 613.0 | 169.6 | 65.22 | 4 | 3.62 |
| Heterogeneous 1,000 | 978.4 / 1206.0 | 236.9 | 127.15 | 4 | 6.25 |
| Heterogeneous 3,600 | 3443.0 / 4400.7 | 595.5 | 457.07 | 4 | 24.77 |
| Heterogeneous 10,000 | 9494.6 / 12644.2 | 1479.0 | 1269.17 | 4 | 172.85 |

Matched fresh warm constructor wall milliseconds, original legacy
vs current legacy vs new native (serial and 4 decoder workers),
not a comparison of different numerical methods:

| Workload, epochs | Original legacy | Current legacy | Native w1 | Native w4 |
|---|---:|---:|---:|---:|
| Real series 512 | 411.8 | 453.8 | 508.4 | 549.9 |
| Homogeneous 128 | 93.9 | 101.4 | 106.3 | 133.5 |
| Homogeneous 1,000 | 722.0 | 765.2 | 831.8 | 974.9 |
| Homogeneous 10,000 | 7437.6 | 7894.9 | 8578.9 | 10977.1 |
| Heterogeneous 128 | 107.7 | 114.9 | 121.1 | 146.6 |
| Heterogeneous 1,000 | 860.4 | 913.2 | 978.4 | 1229.4 |
| Heterogeneous 10,000 | 8475.4 | 8804.3 | 9494.6 | 10914.6 |

Two-worker 1,000-epoch native results were 1032.8 / 1094.9 ms
(homogeneous / heterogeneous). Parallel loading is supported
and verified, but **slower in every measured parallel workload**
on this Python/fitsio stack. Keep sequential default; do not
advertise a wall-time speedup or choose automatic parallelism
from these measurements. The Python decoding/metadata
and immutable-copy overhead matters. Current legacy retains
additional typed header cards; native adds boundary freezing
and record validation, so matched load time increases 12–15%
at 10,000 versus the original legacy code. This is a measured
memory/ownership improvement, not a decoder-throughput improvement.

| 10,000 warm case, MiB | Original legacy | Current legacy | Native w1 |
|---|---:|---:|---:|
| Homogeneous array payload | 468.75 | 468.75 | 312.52 |
| Homogeneous live RSS | 617.66 | 674.75 | 531.36 |
| Homogeneous replacement peak | 1134.77 | 1248.67 | 961.32 |
| Heterogeneous array payload | 1903.38 | 1903.38 | 1269.17 |
| Heterogeneous live RSS | 2057.95 | 2114.53 | 1479.05 |
| Heterogeneous replacement peak | 4014.15 | 4127.25 | 2853.93 |

Exact axis sharing eliminates about a third of the counted
array bytes in these workloads. Live RSS drops 14.0% / 28.1%
from matched original legacy; replacement peak drops 15.3% /
28.9%. Current legacy keeps independent mutable coordinates,
so retaining additional metadata raises its RSS. Native record
payload is not the entire live footprint: headers, Python
metadata/identity objects, dependencies, transient decode
and allocator overhead remain. Borrowed adapter adds only
wrappers and ndarray headers, measured ~9 MiB at 10,000;
no second spectral/axis buffers. Existing homogeneous mean,
integration (bounds 101..120 exclusive), single-velocity
curve and matrix took 230.21, 958.54, 166.10 and 198.15 ms
respectively at 10,000. Legacy heterogeneous matrix/mean
reject; native per-record integration through the borrowed
adapter took 2777.91 ms. Permissive legacy light curve at
87.12 ms is the previously identified nonphysical index
reuse; not a native velocity implementation or optimization
target. No alteration of these algorithms or use of incremental
summation to change rounding. Other requested S.0 algorithms
not implemented remain out of scope.

All 53 cases released every weak-referenced record/dataset
and every measured replacement released the old one. Native
10,000 post-release RSS remained ~878 / 2703 MiB before GC
(~849 / 2672 MiB after); allocator retention is not proof
of live dataset leakage. Test ordinary repeated replacement
and external views when planning deployment. Counts and peak
values are per process, not a server admission limit. No global
memory pool or resource reservation service added.

### S.1 verification and next gate

Historical replay compared all 23 accepted S.0 record occurrences,
3 rejected malformed/missing-sample occurrences, 90 aggregate result
arrays (including permitted mixed-unit strict results against
the saved permissive numerical outputs), and 14 S.0.1 FITS
products. Every accepted sample/velocity array and captured
legacy value/dtype/header/RMS matched; no coordinate profile
switch, new smoothing or reference regeneration.
[Replay](build/s1/replay.json) · [Script](build/s1/replay.py).
Tracked [native dataset tests](tests/test_native_dataset.py)
cover dtypes (E/D/J/scaled E), exact sample/metadata/RMS
parity, borrowed/writable independence, immutable bytes and
view-shape isolation, exact vs one-ULP-different axes,
identity/order/ragged data and flag handling, streams and
alias fallback, bounded decode and runtime serial fallback,
ordered failure recovery/handle release, mixed/missing/malformed
units, actual named-column fallback, directory discovery,
independent concurrent datasets and old empty/singleton
slice ownership. [Focused run](build/s1/focused.log) initially
119 passed and 2 expected failures; the final complete runs
below include additional focused cases.

Final suite verification and artifact integrity are recorded
in the completion checkpoint at the end of this section.

**Suite results.** To avoid the known mismatch between current SSDDR
sources and the frozen historical boundary fixture, ran the complete
non-regression suite with the current sibling checkout and the
regression suite with S.0's verified historical fixture directory:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider --ignore=tests/regression
SALSA_SSDDR_ROOT="$PWD/build/s0/historical-ssddr" \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider tests/regression
```

195 passed, 2 expected failures (42 warnings) in 109.22 s with
current downstream sources; 22 passed (31 historical warnings)
in 13.19 s with pinned frozen inputs. Both exit codes zero;
217 passed, 2 xfailed across the two disjoint suites.
[Current suite](build/s1/suite-current.log) ·
[Frozen suite](build/s1/suite-regression.log).
The remaining xfails are unchanged RAW pairing and shared JSON
destination behavior. No full-suite failure or reference regeneration.
After the complete runs, made an isolated adapter-ownership refinement:
borrowed full immutable byte views are reused when snapshotted,
exact axes are interned during cube snapshot construction, and native
excluded-observation provenance survives conversion. Additional
tracked test exercises this reuse and an edited borrowed row.
The final focused rerun gave **49 passed in 1.54 s**, including
the added case; [log](build/s1/adapter-followup.log). Final
S.0/S.0.1 replay matched the previous replay JSON exactly;
[final replay](build/s1/replay-final.json).
All tests were exercised across the full runs and this final
focused follow-up; the isolated follow-up did not require a
second RAW reduction suite.

The final code's representative 10,000-epoch warm serial
[repeat](build/s1/final-measurements/) (new artifact, first
measurements retained) gave 8605.9 / 9788.4 ms load
(homogeneous / heterogeneous), 540.35 / 1478.40 MiB live,
969.73 / 2853.09 MiB replacement peak, identical numeric
payload sizes and no live old or released objects. This
confirms the memory trend with the final adapter refinement;
single-run timing variation is not a statistically verified
speed comparison. No new optimization to scientific arithmetic.

[Integrity manifest](build/s1/manifest.json) and
[verification log](build/s1/integrity.log) verify unchanged
222 S.0 and 67 S.0.1 artifact hashes, all 20,002 synthetic
copies, 512 real-series copies and all S.0 fixture hashes,
all historical NPZ hashes, and AST identity of 16 legacy
FITS calculation/accessor methods. RAW/astronomy/archive
production sources and dependency configuration are byte-
identical to HEAD. Both Desktop and SSDDR (and the local
Online checkout) remain clean. All 136 hashed S.1 artifacts,
including the original and follow-up measurements, are in
ignored build/s1; no historical output overwritten. The
[completion checkpoint](build/s1/checkpoint.json) marks the
finished audit/implementation/verification milestones.

**Verdict: S.1 complete.** Adopt the native dataset when immutable
ragged records, explicit identity, memory sharing and diagnostics
are useful; use writable legacy adapters where contracts need
mutation. Keep sequential loading as default. Historical
coordinate, unit-related numerical interpretation, on-off
reference, uncertainty and other scientific questions are not
resolved by this architecture change. Stop after S.1 verification.
Future code changes require their own review; the permanent
scientific preservation constraint applies even if an audit
identifies a possible defect.

## Phase S.2 — scientific contracts and historical compatibility (10 December 2026)

The maintainer authorized descriptive scientific contracts only. The S.2
instruction supersedes S.0's proposed scientific corrections and migration
sequence wherever those would change results. Historical consistency of
long-term monitoring observations takes priority. S.1 control is
`48821cc2ab1952332dce51253f2effc6df334909` (SALSA 0.2.0).
No version, dependency, FITS product, historical reference or sibling
repository change. No S.3 operation or new reduction formula is introduced.

### S.2 implemented contract and ownership

[scientific_contracts.py](ncu_salsa_rt4/scientific_contracts.py) provides
frozen, slotted dataclasses and string enums, lazily accessible from the
package root. `ScientificProfile`, `CoordinateConvention`,
`RmsConvention`, `ProfileId`, `SpacingRule`, `BandwidthMeaning`,
`IntegrationBounds`, and `Evidence` distinguish the implemented
calculation, legacy interpretation, and evidence concerning physical
provenance. `SCIENTIFIC_PROFILES` is an immutable tuple of four shared
descriptions; `SALSA_RAW`, `SALSA_FITS`, `DESKTOP`, and `SSDDR`
are the individual named descriptions. Profile IDs are versioned
identifiers, not calculation selectors. No loader or analysis method
takes a profile argument. Profiles contain only scalars, strings, enums
and frozen nested records. For example:

```python
from dataclasses import asdict
import json
from ncu_salsa_rt4 import SCIENTIFIC_PROFILES, NativeSpectrum

print(json.dumps([asdict(p) for p in SCIENTIFIC_PROFILES], indent=2))
record = NativeSpectrum.from_fits("observation.fits")
print(record.scientific_profile.id)
print(record.metadata.upstream_provenance)
print(record.metadata.declared_range_mhz, record.axis.geometry)
```

| Public surface | Meaning and ownership |
|---|---|
| `ObservationMetadata.scientific_profile`, `NativeSpectrum.scientific_profile` | Shared legacy SALSA FITS reader contract; describes decoding and historical analysis, not which program produced the file. S.1 strings coordinate_policy, time_scale and taper_provenance and all original header cards/units remain intact. Profile does not guarantee that writable adapter edits preserved the original Stokes/edge relationships. |
| `ObservationMetadata.upstream_provenance` / `FitsUpstreamProvenance` | Shared immutable explicit unknown producer, acquisition mode, taper, resource, nominal width and acquisition timestamp role. A header card is a preserved declaration, not independent proof. Do not infer mode/producer from extension, filename, count, apparent symmetry or units. |
| `NativeVelocityAxis.geometry` / `NativeGridGeometry` | On-demand measured scalars: count, first/last velocity centers, center-to-center span (km/s), min/max consecutive spacing (km/s), increasing orientation. No spacing for zero/one samples, no endpoints/span on empty. Nominal frequency bandwidth is explicitly unknown, not inferred from FRQ_RANG or N. Geometry reflects actual stored values, including slices, irregular spacing and mutable adapter snapshots; original declared range is still separately available in metadata, even for a slice. No new frequency axis, no reconstruction or coordinate conversion. These are descriptive scalars, not a coordinate authority or grid-match tolerance. Temporary diff only when requested; no retained numerical buffers. |
| `ScanSet.reduction_provenance` / `RawReductionProvenance` | Immutable record of the successful constructor's requested mode, scalar/optimized Van Vleck, FFT length 8192, four BBCs of 4096 selected channels, unchanged adjacent-pair sign and absence of downstream folding. Original RAW bandwidths, BBC order, tuning and selected rows remain available on scans; no new physical coordinate arrays. The mode is a request, not verified physical acquisition phase. |
| `RawReductionProvenance.configured_astronomy` | Retains the existing immutable `AstronomyDiagnostics` object if explicit initialization was active at construction entry; None on the automatic path. Contains configured paths, timing coverage, leap expiry, age and initialization PID (possibly pre-fork parent). Does not claim proof that global tables/files were not replaced, actual coverage at every call, or instrument validity. No new resource opens, hashing, cache changes, or network activity. Resource-use evidence remains unverified. |

Evidence values distinguish verified implementation (code/replay, not
physical correctness), historical behavior (including maintainer-reported
intent), assumed interpretations, unknown, unverified and not applicable.
The FITS/SSDDR LSR interpretation is an assumption about physical frame;
the mathematical radio-velocity labels and relativistic center construction
are verified implementation behavior. Physical reference anchors remain
unverified. The S.0.1 Hann ideal periodic convolution is conditional theory
verified on synthetic inputs, not a measured response or approved covariance
model. No second taper is executed.

S.1 record, identity, dataset, axis interning and adapter ownership remain
unchanged. Descriptions need no per-record copies of samples or coordinate
arrays. The readonly adapters continue to borrow the immutable bytes;
writable adapters copy as before. Duplicate observations and ragged grids
are retained. No payload or algorithm changes to the FITS decoder, cube,
dataset, Scan, MergedScan or archive extractor. ScanSet only captures
provenance around its existing constructor; astronomy only exposes its
already configured immutable diagnostics. Amplitude declarations remain
**informational only**: neither missing, malformed nor conflicting values
reject, exclude, infer, convert or alter arithmetic. S.1 warnings and
structured diagnostics survive. Coordinate compatibility checks are separate
and unchanged.

### S.2 named historical compatibility descriptions

These profiles document their own implementation revisions. Desktop and
SSDDR are references, not alternative SALSA execution paths.

| Contract | SALSA RAW legacy v1 | SALSA FITS legacy v1 | RT4SV++ Desktop 2.10 | SSDDR reduction/export v1 |
|---|---|---|---|---|
| Center/spacing | Matched REST, radio topocentric Fsky with barycentric + solar LSR correction; native d=BW/4096 | Relativistic center VSYS+DOPP_VTO, inclusive N centers, declared range/(N−1) | Same center, starts at center−range/2 with N centers at range/N | VLSR relativistic center, nominal half/full reduction width/(N−1), exports last−first center as FRQ_RANG |
| Width meaning | B nominal selected-half width, native center span (N−1)d distinct | Treats FRQ_RANG as span; archival physical meaning unknown | Treats FRQ_RANG as width; archival physical meaning unknown | Header range is actual span of its reconstructed grid; reconstructs using nominal input width |
| Reference/orientation | Historical target 1024; conditional positive j=1024, negative j=1023, zero undefined; upper for positive video, lower otherwise | Reverse FITS rows; increasing radio velocity; even-length center between two middle channels | Reverse FITS rows; increasing radio velocity; even-length center at j=N/2−1; native analysis also supports descending ordered axes | Working increasing velocity, export reversed circular rows in increasing frequency; even-length geometric midpoint, not verified FFT anchor |
| Polarization | Four BBC slots, no Stokes conversion | I=(L+R)/2, V=(R−L)/2 | Same for FITS; AVR retains independent I/V | Combined I=L/2+R/2, V=R−L; export circular rows only |
| Edge treatment | Historical preprocessing and lag taper, no FITS edge zeroing | 25 zeros/edge on circular rows before I/V | 24 zeros/edge on FITS; AVR pads 2000 to 2048 | Baseline edge exclusion (default 0.01 fraction in current numerics), no separate reader edge zeroing at export |
| RMS | RAW ACF statistics, not reduced spectrum RMS | About-zero sum squares; [25:300], [-300:-25], fixed denominator 549, even for short/overlapping windows | Default inclusive 100–400 plus 1648–1948 (602 samples, denominator 601); scales windows for shortest width <1948; custom disjoint windows, count−1, scaled overflow fallback | Edge RMS [20:400], [-400:-20], count 760 for N≥1024, else −1; fit RMS uses all residuals / N |
| Precision | Float64, complex128 FFT, int64 discrete stats; preserve scalar and optimized differences | Native dtype, byte order and operation order; Float64 velocity; historical overflow retained | Compact lossless E circular storage where possible, double science/derived data | Float64 reduction; scalar Float32 circular FITS |
| Integration/aggregation | Adjacent archive members, (first mK/1000−second mK/1000)/2; same for both requested flags | Exclusive one-based channels, np.trapezoid on existing per-epoch velocity; no uncertainty output; historical permissive index reuse elsewhere | Inclusive one-based channels or native physical center interval/full native, positive velocity widths, independent trapezoid weights | Baseline polynomial on selected points; frequency-switch fold (first half−second half)/2, on-off retain full; not a SALSA analysis API |
| Time | Astropy UTC with truncated microseconds, JD/MJD/calendar decimal year; pair second scan, observation mean raw MJD | DATE-OBS UTC MJD, physical time role unknown; no decimal-year calculation | Calendar JD, MJD=JD−2400000.5, legacy decimal year includes one-based day divided by 365.25 or 366.25 | FITS DATE-OBS first scan, filename observation mean MJD |
| Taper/astronomy | Cosine-squared ACF lag window, applied once before rotation; DE430, IERS/ERFA, FK5 solar projection | Taper/resources upstream unknown; no new astronomy correction | Taper/resources upstream unknown; retains correction cards | Inherits RAW taper; first scan DOPP_VSU/VOB, DOPP_VTO=0 residual; no repeat correction |

The Desktop release source is verified at tag `2.10`, annotated tag object
`be2f48a53ef8e4647302aeb98bdc6b64555a114d`, dereferenced commit
`ef979aec254ad3bb1f7ef3a2a93d9dc50507891f`, with VERSION.txt exactly 2.10.
Current SSDDR source inspection is at
`f03d0649b7ab2f425179beec6e2b130ee2a1b05d`; see its
[data/observation.py](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py),
[numerics.py](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/numerics.py),
[dataClass.py](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/dataClass.py)
and [exports.py](../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py).
Calibration declarations/coefficient requirements in SSDDR remain its
own rules; do not turn them into SALSA unit-only rejection. SSDDR's
modern FITS cards retain endpoint, per-BBC grid and rest settings,
GRIDMATCH, per-pol temperature, calibration method/coefficient, and
where available calibration table identity/checksum/time provenance.
The current SALSA reader still preserves rather than reinterprets those
declarations.

### A2S provenance and unresolved physical evidence

No original Fortran A2S source was found in the local repository/workspace
or local document/ download searches for A2S and Fortran source files.
No independent A2S executable or trusted instrument reference was
available for a differential comparison. SALSA's own
[scalar Van Vleck implementation](ncu_salsa_rt4/scan.py#L728) identifies
K. Borkowski's Fortran77 program as its one-to-one port, and the clip
level helper credits the original A2S. These are provenance claims in
the source, not verified line-by-line Fortran correspondence.

- **Verified SALSA implementation:** stage order, signed video and
  shared adjusted LO model, lag window, phase rotation, conjugate
  reflection, FFT bin selection and array order, native spacing, pair
  sign and SSDDR folding are characterized by S.0.1 analytical and
  frozen observational tests. Conditional tone reference locations
  are not direct measurements of the instrument's RF zero point.
- **Intentional historical compensation:** the maintainer's
  clarification following S.0.1 establishes
  `self.fr = -(self.fc + 1) * 2.0 * pi / self.NN` as a deliberate
  A2S-to-NumPy FFT compensation. Sign, +1, exact arithmetic, reflection
  and bin order preserved. No claim of independent Fortran equivalence
  without source/executable. Not an ordinary off-by-one defect.
- **Observed discrepancies distinct from causes:** the SALSA-vs-Desktop
  endpoint/spacing ramp, reference convention, radio-vs-relativistic
  center and conditional signed-video asymmetry are documented in
  S.0/S.0.1. No blanket half/full-channel adjustment is justified.
  The maintainer reports a systematic approximately **40–60 m/s**
  difference between single-dish products and VLBI measurements.
  This is an observational report requiring independent verification,
  not a confirmed defect. Its sign, cause, universality, and any
  correction value are unknown here. Agreement with a hypothesized
  bin shift is not evidence of causation.
- **Independent physical expectations vs assumptions:** the DFT
  spacing and finite-lag/window response agree with analytic synthetic
  conditions (S.0.1); absolute RF/BBC mixing/LO phase identity, reference
  pixel, switch throw, on-off origin, rest-template match, velocity
  frame, polarization sign/normalization, negative-temperature fallback,
  astronomy endpoint/epoch behavior and true instrument response
  still require independently validated evidence.

Retain the observational history as reduced, and acquire phase-resolved
instrument logs, known RF tones or suitable trusted reference reduction
and matched single-dish/VLBI line data with uncertainty and frame/epoch
provenance before proposing any scientific migration. Do not infer a
sign or correction from the 40–60 m/s report.

### S.2 RT4SV++ 2.1 scientific reference inventory (tag 2.10)

The Qt-independent tagged [data source snapshot](build/s2/desktop/data/)
and [test sources](build/s2/desktop/tests/) were extracted with git archive,
not copied from Desktop's current branch or a prebuilt application.
GCC 16.2.1, C++17 -O2, system CFITSIO 4.6.3, CCfits; independent
Astropy 7.2.0 / NumPy 2.4.2 time-series reference generator.
The scientific inventory below supersedes earlier Desktop behavior
descriptions only for this verified release.

| Scientific scope / tagged source | Implementation and reference boundary |
|---|---|
| observation_io, observation, spectral_storage, spectral_container | FITS/AVR native rows; immutable exact shared axes; stably ordered duplicate MJD; dtype/row and convention differences as above. FITS nulls map to NaN (edge mask replaces edge values), RMS/support validation rejects invalid noise/metadata; no blanket interior-missing rejection; informational unit summary. No regrid at ingestion. Default RMS windows depend on shortest dataset width. |
| velocity_grid | Strictly ordered native centers, ascending or descending. Nearest uses midpoint bins including outer edges; ties higher physical velocity; no clamping outside coverage. Physical intervals include centers at both bounds exactly (no tolerance), report no selection if none. Open interval bin-overlap routine exists for viewport/display, not for integration. |
| integrate.cpp, spectral_analysis::integrate / integrationNoise | Legacy channel range inclusive, validates common grid. FullNative selects all centers separately for each epoch; VelocityInterval selects each epoch's inclusive physical center interval without interpolation, extrapolation or bin-edge weighting. Sum abs(delta-v)*((y0+y1)/2); RMS times sqrt(sum of squared trapezoid weights), endpoint half-widths, interior sum of adjacent half-widths. Independent noise assumption, not Hann covariance. Empty coverage flux/error NaN; one selected center zero integral/error (no interval); missing values propagate per pol over included segments, RMS-only errors can remain finite. Partial coverage integrates only included centers, does not normalize or fill. |
| averovervelocity.cpp | Legacy inclusive local channel-index mean (bounded by available counts) can use heterogeneous axes; distinguish it from actual physical interval. AOV physical selection or reference channel→physical bounds uses local native centers per epoch. Nearest uses per-epoch midpoint-bin index. Arithmetic mean, unchanged per-epoch RMS (not divided by sqrt(N)), no-coverage NaN flux with retained original RMS. Record first/last/count and actual min/max/mean velocity, identity, timestamps and units. |
| averovertime.cpp, spectral_analysis::averageOverTime | Common-grid selected epochs, arithmetic mean, propagated RMS sqrt(sum rms²)/N (one epoch returns its own RMS, scaled overflow fallback); missing passes through arithmetic. Common-grid tolerance min(1e−6 km/s, 0.001 local spacing), same channel counts/IDs. No automatic mixed-grid resampling. |
| extractlcs.cpp, spectral_analysis::peakMean | Common grid, complete observations. Select up to three brightest Stokes I channels with historical strict comparison/tie order; same selected indices for all pols and mean velocity; export original RMS. Not three independently selected polarization peaks. |
| spectralindex.cpp, spectral_analysis::variability | Complete shared-grid subset; per-pol arithmetic mean, error hypot(RMS, relative calibration*flux); VI emission-only extrema, significance/cut thresholds (max>3*maxError and adjusted extrema difference>0.1). FI uses weighted moment with arithmetic mean, positive mean≥3 mean-RMS and positive excess variance. Chi-square residual about arithmetic mean /(N−1); count<2/invalid paths and zero-error guards retain historical zero outputs. Not a new covariance, weighted-mean or physical validation claim. |
| time_series_analysis | Explicit inclusive MJD bounds; finite time and amplitude, positive effective uncertainty for weighted mode, unweighted can retain unavailable RMS. Optional quadrature calibration fraction; filter before first-valid exact-MJD deduplication only for this analysis, stable index mapping. At least four unique valid times and positive baseline; weighted/unweighted floating-mean standard GLS with normalized weights, ordinary and weighted spectral windows, Baluev FAP/thresholds, ranked peaks, phase/model and fold. Constant/singular/invalid trial handling and bounded scan grid are explicit. Independent Astropy cases include duplicates/invalid first occurrence, seasonal/irregular/noise/uniform/long-low/boundary signals. Preserve source curve/selection and actual prepared membership; do not deduplicate entire dataset. |
| export_table, integrate, averovervelocity, averovertime, extractlcs, spectralindex, time_series_analysis exporters | Legacy text and chosen text/CSV schemas; I,V,LHC,RHC ordering, MJD/legacy decimal year and optional ISO, flux/error columns; AOT per-channel velocity/error; peak mean velocity and original RMS; VI/FI/chi2 columns. Integration optional native mode, requested and actual bounds (17 significant digits), native count and coverage full_native/covered/partial/unavailable, science display precision 7 decimals; units/provenance warnings and mixed rows. AOV optional observation number/path, mode, reference epoch/path and channels, requested interval, local first/last/count and sampled bounds/mean. Periodogram/window/folded exports retain source/pol/unit/selection and prepared statistics, frequency/period, power/window/FAP, phase/time/amplitude/model fields as applicable. |

The integration revision cache, selective invalidation after edits,
asynchronous cancellation/worker scheduling, GUI viewport bins, plot
renderer/cache/downsampling, color normalization, labels, dialog presets,
timeline and file chooser behavior are application implementation details.
The three integration modes, actual selections, fluxes, errors and
coverage are scientific contracts independent of caching. No UI state,
Qt, renderer or Desktop algorithm has been added to SALSA.

**Prepared S.3 reference fixtures.** Freshly built tagged
`velocity_fixtures`, `test_velocity_aware`, `test_numerical` and
`test_time_series` succeeded. Native fixture suite covers 8 FITS
observations, 80/96/128/256-channel grids, E/D, exact duplicate date,
subchannel and one-channel shift, disjoint and partial coverage,
one actual null, mixed/missing units, and analytical ascending/
descending irregular and singleton selection cases. Numerical tests
exercise integration modes with irregular/descending axes, variability,
AOT, and export contracts. Time-series verification passed 18 independent
cases, max abs power 1.10e−14, window 6.83e−15, FAP 7.90e−14,
threshold 5.83e−16, phase 0; worker-count deterministic checks passed.
These are behavior and independent mathematical comparisons, not a
validation of instrument calibration.

- [Tagged velocity fixtures and exports](build/s2/desktop/fixtures/),
  [numerical exports](build/s2/desktop/numerical/),
  [independent time-series inputs/expected results and tagged exports](build/s2/desktop/reference/),
  [velocity test](build/s2/desktop/velocity.log),
  [numerical test](build/s2/desktop/numerical.log),
  [time-series test](build/s2/desktop/time-series.log).
- [Capture harness](tests/s2/desktop_reference.cpp) calls the tagged
  public API/independent scientific functions and records 17-digit
  samples, native axes, RMS, MJD, decimal-year, JD, AOV/nearest
  (including local and reference-channel modes), full, physical,
  exact and nominal single-center, disjoint and legacy integration/error,
  AOT/RMS, peak and VI/FI/chi2 on a complete compatible subset;
  no new Python implementations. Captures for
  [8 native-grid fixtures](build/s2/desktop/capture-native-v2/) and
  [13 real Cep A AVR FITS](build/s2/desktop/capture-real-v2/).
  Legacy channel integration rejects heterogeneous grids; local channel
  AOV succeeds, as expected. Physical interval captures demonstrate
  partial and unavailable coverage, null propagation separately from
  noise, and exact one-center interval=0 rather than clamp/interpolate.
  Actual exported CSV accompanies the unrounded numerical TSV. Earlier
  capture attempt stopped on the required legacy-grid rejection; final
  harness records rejection without treating it as a successful result.
- [Reproduction script](tests/s2/prepare_desktop.sh) verifies tag,
  archives exactly the tagged sources and compiles/runs in a new
  destination (development toolchain only):
  `bash tests/s2/prepare_desktop.sh build/s2/desktop-replay`.
  Do not regenerate references to accommodate a new implementation;
  compare new captures to the manifest and distinguish absolute-path
  export columns from numerical fields.

### S.2 verification and next gate

S.0/S.0.1/S.1 ignored build directories referred to above were absent
at S.2 entry on this checkout. Their recorded historical audit text and
tracked artifacts were preserved; the absent local artifact hashes
cannot be rechecked against missing files. Instead use the exact
committed S.1 production tree and verified frozen historical inputs
for a fresh matched comparison; it does not replace the previous
audit's unavailable output files.

The historical SSDDR revision c44cf546474b50a7046ab2fc8a2011c7e494dffd
is unavailable locally (also remote GitHub returned no commit). Found
byte-identical required historical observation.py at
`1cc8baaaf92b4f65565da6761e3a0abd03dddd55` and numerics.py at
`6e9368acfdf22483b6a9a617fbc7cc0f041d98e5` in local sibling path
history. The on-off archive from current sibling is byte-identical
to the manifest. Staged only the verified historical modules and
archive under [build/s2/historical-ssddr](build/s2/historical-ssddr/).
All 21 historical input hashes, 12 NPZ hashes, four decompressed
astronomy snapshots and the local DE430 kernel match the original
manifest. No test skip for missing historical sources in the frozen suite.
No historical reference or tolerance modification.

Matched S.1 and S.2 in separate processes with exact same environment
and frozen astronomy, using [capture_s1.py](tests/s2/capture_s1.py)
against the independently archived S.1 tree and working S.2.
All **868** captured legacy arrays (all RAW modes/stages, SSDDR
boundaries, Van Vleck edges, FITS inputs path/BytesIO/FileStorage,
RMS/integrals/matrices/means/light curves) had identical shape, dtype
and bytes; 16 native record occurrences (duplicate and heterogeneous
axes included) had identical rows, axes, MJD, RMS, integrals, input
ordering and retained payload bytes (573440 bytes, three exact axes).
Fingerprint JSON SHA-256 is identical for both:
`4bc04153649af935451bdfb9f4e3a060b321c011fa6be9df4bd45a4005e3a8b2`.
[Control](build/s2/s1-fingerprints.json) ·
[Candidate](build/s2/s2-fingerprints.json).
This proves repeatability on the tested inputs, not independent science.
New [tests](tests/test_scientific_contracts.py) cover typed/serialized
version IDs, immutable metadata/geometry, known vs assumed/historical/
unverified/unknown conventions, zero/one/irregular axes, no new buffer
ownership, mixed declarations and ragged/duplicate inputs, slices and
borrowed/writable adapters, requested RAW modes and explicit prepared
astronomy provenance. Focused final suite (contract + native dataset +
import isolation) gave 33 passed with 6 existing warnings.

Final complete suite (both exit codes zero):

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider --ignore=tests/regression
SALSA_SSDDR_ROOT="$PWD/build/s2/historical-ssddr" \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider tests/regression
```

| Suite | Outcome |
|---|---|
| SALSA non-regression with current downstream fixture | [202 passed, 2 xfailed, 48 warnings, 84.78 s](build/s2/suite-current-final.log) |
| Frozen historical SALSA | [22 passed, 31 warnings, 10.18 s](build/s2/suite-regression-final.log) |
| Current SSDDR unit and selected integration | [298 passed, 1 skipped, 12 deselected, 70 warnings, 13.90 s](build/s2/ssddr.log) |
| RT4SV++ Online 7401a7dcad54fb6aea198a1ad65d2e0eb8484c9b (analysis, binary, viewer) | [42 passed, 5.04 s](build/s2/online.log) |
| Desktop tagged | [Velocity-aware](build/s2/desktop/velocity.log), [numerical](build/s2/desktop/numerical.log), [18 independent time-series cases](build/s2/desktop/time-series.log) passed |

SALSA total **224 passed, 2 expected failures**. The expected failures
are the existing RAW pairing metadata and shared JSON destination
issues; documented ACF warnings remain. SSDDR and Online ran with
SALSA working tree first on PYTHONPATH, their own existing Python
environments and bytecode/cache writes disabled. SSDDR selection
excluded GUI/offscreen, asynchronous/calibration, model-driven,
automatic GUI/CLI, batch/reopen/mixed workspace and older pinned
comparison workflows; included unit, observational reduction,
reference products, concurrent observations and headless archive cases.
This is compatibility evidence, not a claim of exhaustive application
verification or permission to modify either app. No sibling source
or Git state changed.

[Reference inventory](tests/s2/reference_inventory.json) anchors the
new unrounded Desktop science artifacts and inputs to the tag;
the wider [run manifest](build/s2/manifest.json) has environment,
reference and export hashes. The portable scripts stage only
disposable output; old reference directories are never overwritten.

**S.3 implementation prerequisites (separate maintainer review):**

1. Approve API/result semantics and the exact Desktop 2.10 behaviors
   to adopt as named additive operations. The old SALSA exclusive
   integration, first-axis compatibility light curve, native dtype,
   RMS and aggregate methods remain unchanged; no silent migration.
2. Start from the immutable native records and verified Desktop
   outputs. Define native physical center selections, actual per-epoch
   coverage/identity, duplicate order, no-coverage vs partial vs missing
   samples, nonfinite results and metadata diagnostics. Do not assume
   a rectangular matrix or clamp physical requests. Keep strict
   shared-grid operations separate from native-grid operations.
3. Establish regressions before implementation for all three integration
   modes, one/zero selected centers, descending/irregular and ragged
   grids where supported, missing data and independent trapezoid
   noise, AOV/nearest, shared-grid AOT/peak/variability and their
   result/export schemas. Keep native exact axes and nonblocking units;
   OP-specific selection/deduplication must never mutate the dataset.
   Match the tagged science reference and independently checked
   expectations at declared tolerances, not GUI display values.
4. Decide explicitly which uncertainty/RMS semantics are additive
   Desktop compatibility and which would constitute new science.
   Preserve existing SALSA estimators and rounding. No inferred
   calibration or unit-based rejection. Time-series preparation,
   GLS/window/FAP/fold and any time semantics need their own
   review and fixtures before migration. Keep application scheduling,
   caching, renderer, viewport and session behavior out of core.
5. Physical frame and reference-channel verification, the reported
   VLBI discrepancy, A2S source validation, absolute on-off/switch
   anchors, Stokes factor/sign interpretation and actual taper/noise
   covariance remain separate scientific decisions requiring
   independently validated evidence and explicit authorization.
   No half/full-channel correction, default coordinate reconstruction
   change or historical FITS rewrite in S.3 by implication.

**Verdict: S.2 complete, stop for maintainer review.** Descriptive
contracts are available without changing existing numerical results.
No S.3 analytical implementation, SSDDR migration, version bump,
commit, push or release.

## Phase S.3 — native spectral analysis and RT4SV++ scientific parity (10 December 2026)

### Maintainer-approved SALSA 1.0 roadmap

The target is full scientific functional parity with RT4SV++ Desktop 2.1,
followed by migration of deterministic SSDDR science and RT4SV++ Online
integration. This updates the earlier proposed sequence without revoking
the permanent scientific preservation constraint.

| Phase | Scope |
|---|---|
| S.3 | Native spectral analysis: selections, AOV, AOT, integration, peak curves, variability, scientific exports |
| S.4 | Time-series analysis: GLS, spectral window, FAP, phase folding and corresponding exports |
| S.5 | Intensive performance and memory optimization |
| S.6 | Migration of deterministic SSDDR scientific functionality |
| S.7 | RT4SV++ Online scientific integration |
| S.8 | Final integration, scientific regression, performance audit and SALSA 1.0 release preparation |

SALSA 1.0 remains **Python, NumPy and the existing scientific dependency
stack**. No custom compiled extensions, Rust, C++, Cython, Numba or GPU
computation during the 1.0 development cycle. Existing tagged Desktop C++
reference source and captures are comparison artifacts, not a new backend.
After 1.0, independently evaluate a native backend only if measured
performance limitations justify it. Rust and C++ are candidates; no
language decision has been made.

#### Additional S.5 astronomy optimization backlog (not implemented)

- **Solar LSR:** preserve the historical solar apex speed 20 km/s,
  FK5 B1900 direction and first-RAW-pointing policy. Investigate
  transforming that apex to FK5 J2000 once and taking the scalar
  product of the fixed solar velocity vector with the source direction
  in the same frame/equinox. Assess avoiding repeated per-scan
  precession and coordinate-object construction, preferentially with
  observation-local reuse. Broader reuse requires exact direction and
  convention identity, not source-name or approximate-coordinate
  matching. Compare against the historical per-scan calculation across
  all frozen RAW cases and additional representative directions/epochs,
  retaining existing numerical tolerances, FFT/rotation and downstream
  RAW/SSDDR products. Do not substitute Astropy's standard LSRK vector
  without demonstrated equivalence to the historical FK5 convention.
  Do not alter the LSR definition, pointing policy or interpretation.
- **Barycentric correction:** investigate batched/vectorized evaluation
  preserving each scan's own timestamp, pointing, astronomy resources,
  formulas and numerical precision; investigate safe DE430 kernel-handle
  reuse and invariant astronomy setup. Verify resource ownership,
  thread/process safety, offline operation, cache and worker lifecycle.
  Measure each optimization independently and in combination.
- These are future performance investigations only. S.3 does not
  change astronomy, RAW reconstruction, taper, calibration, FFT,
  pairing/folding or any science outside the explicit additive API.

### S.3 public API and selection semantics

Implementation in [spectral_analysis.py](ncu_salsa_rt4/spectral_analysis.py)
and [scientific_exports.py](ncu_salsa_rt4/scientific_exports.py). Modules
are public and lazy-loadable from the package; no new runtime dependencies,
GUI, server, archive or session objects. Accept `SpectralDataset`
directly; choose epochs by passing an immutable subset (for example
`dataset[10:20]` or a separately constructed dataset of selected records).
Stable MJD order and duplicate observations are retained; no time
deduplication. Observation IDs describe occurrences, not source or MJD keys.
No automatic transformation or generic convention switch. All algorithms
are additive, tagged-Desktop-2.10-compatible operations on existing SALSA
arrays; `algorithm_profile` identifies the **analysis convention**, not
the reader or producer. Each participating record retains original metadata,
including coordinate policy, timestamps, units and grid diagnostics.

```python
from ncu_salsa_rt4 import SpectralDataset
from ncu_salsa_rt4.spectral_analysis import (
    ChannelInterval, VelocityInterval, ReferenceChannels, FullNative,
    light_curve_at_velocity, average_over_velocity, average_over_time,
    integrated_flux_density, peak_light_curve, variability,
)
from ncu_salsa_rt4.scientific_exports import (
    serialize_result, write_result, VariabilityStatistic,
)

dataset = SpectralDataset.from_fits(paths)
nearest = light_curve_at_velocity(dataset, 1.2)
interval = average_over_velocity(dataset, VelocityInterval(-2, 4))
reference = average_over_velocity(
    dataset, ReferenceChannels(dataset[0].identity.observation_id, 101, 120)
)
integrated = integrated_flux_density(dataset, FullNative())
print(integrated.rows[0].flux.i, integrated.rows[0].integration_uncertainty.i)
print(interval.rows[0].selected.count, interval.rows[0].selected.coverage)

# These require the chosen subset's native velocity grids to be compatible.
subset = dataset[:10]
mean = average_over_time(subset)
peaks = peak_light_curve(subset, ChannelInterval(101, 120))
indices = variability(subset, relative_error=0.05)
print(mean.flux.i, mean.rms.i, indices.vi.i, indices.flags.i)
csv_text = serialize_result(integrated)
write_result(indices, "vi-result.csv", statistic=VariabilityStatistic.VI)
```

| Selection | Contract |
|---|---|
| `NearestVelocity(v)` | Independently choose covered midpoint bin on each increasing native axis, exact midpoint tie to higher physical velocity, both outer edges included. Outside coverage unavailable, no clamping. Singleton standalone grid follows Desktop's ±0.5 km/s bin rule; empty axis unavailable. |
| `VelocityInterval(lower, upper)` | Finite ordered inclusive exact center bounds using binary search; no tolerance, fractional bin weighting, interpolation or extrapolation. Partial iff at least one center selected and requested bound extends past native center span. |
| `ChannelInterval(first, last)` | One-based inclusive integer bounds, require positive ordered range available in every selected observation; local AOV allows heterogeneous axes, integration and peak additionally validate common grids. |
| `ReferenceChannels(observation_id, first, last)` | Resolve an occurrence ID in the selected dataset, map requested reference channels to exact physical center bounds, then select independently for each native axis. Used by AOV; use explicit VelocityInterval for physical integration. |
| `FullNative()` | Every stored center, including existing masked edge zeros; applicable to AOV and independent integration. Empty native axis unavailable. |

`select_channels(axis, local_selection)` returns `SelectedChannels`:
zero-based half-open start/stop (internal/slice), one-based inclusive
first/last (None if unavailable), count, actual min/max/mean velocity
(Float64 scalar), `Coverage` (covered, partial, full_native, unavailable).
The request and reference identity are retained separately in
`ResolvedSelection` on a result. Unavailable selection contains no
channels and NaN sampled coordinates, not a measured zero. An entirely
empty dataset explicitly raises ValueError, matching the Desktop
nonempty analysis contract. S.1 empty/one-channel slice representation
remains valid; full/physical curves handle them without modifying the
record. A common-grid operation requires a nonempty reference axis;
comparison of multiple axes requires at least two centers, following
Desktop compatibility. A single nonempty epoch may be analyzed,
including singleton integration.

`compatible_velocity_grids` uses exact shared axis fast path or the
tagged count and channel-local tolerance min(1e-6 km/s, 0.001 × reference
spacing, preceding neighbor except first channel). Compare every
candidate to the first selected epoch. `IncompatibleGridError` rejects
nonmatching grids; no resampling, stacking by unequal counts or
implicit alignment. This is the Desktop shared **stored velocity axis**
check, not independent proof of physical frame/rest/polarization-grid
agreement. Original SALSA per-pol grid/rest diagnostics remain available
on result metadata; historical legacy strictness/tolerances remain in
the old cube, unchanged. Do not represent index-aligned results as
independently calibrated physical co-registration. Increasing native
axis validation remains unchanged; no new descending record support.

### S.3 numerical, uncertainty and missing-data semantics

All new science uses Float64 calculation with the exact existing
stored sample arrays and RMS, not Desktop's decoder, edge mask,
coordinate reconstruction, Stokes derivation or RMS windows.
No spectral smoothing or coordinate conversion. The legacy FITS
and RAW modules, storage, S.2 descriptions, amplitude policy and
exclusive integration API remain unchanged.

| Operation | Historical compatibility convention |
|---|---|
| `average_over_velocity`, `light_curve_at_velocity` | Equal arithmetic sample mean within actual centers for each of I,V,LHC,RHC, singleton directly returns stored sample promoted to double. Missing values propagate within the selected row; no coverage NaN flux plus unchanged original channel RMS. The channel RMS is **not** standard error of the mean. |
| `average_over_time` | First compatible native axis; equal arithmetic epoch weighting, sequential accumulation in dataset order. Preserve duplicate epochs. Original RMS for singleton observation, otherwise sqrt(sum sigma_i²)/N with scaled hypot fallback when squares overflow, matching reference. Missing/nonfinite results propagate, no omission. Invalid-flux and invalid-RMS diagnostic accessors. |
| `integrated_flux_density` | Three modes: inclusive local channels with common-grid check, full native per epoch, exact inclusive physical interval per epoch. Positive widths from adjacent selected centers; sequential accumulation of width × (y0+y1)/2. Empty coverage flux and uncertainty NaN, exactly one selected center returns zero/zero (no trapezoid), partial integrates only available centers, NaN propagates on covered segments and RMS-only uncertainty can remain finite. |
| Integration uncertainty | Independent-channel propagation: sigma × sqrt(sum w²), trapezoid weights half adjacent interval width at endpoints, sum adjacent half-widths in interiors. RMS weights not inferred from samples or units. Independent-channel assumption is historical Desktop compatibility, **not** a measured RT4 noise covariance or approved Hann correction. |
| `peak_light_curve` | Complete compatible observations required, inclusive channel interval. Up to three brightest I channels; historical strict nested-exchange comparison/tie order, highest to lowest in final permutation. Same indices for all polarizations and mean velocity; retain selected one-based peak channels and original channel RMS. Unique top values can use exact partition/sort; all-equal values reverse encounter order; tied cases use strict swap sequence, not stable argsort or arbitrary tie break. |
| `variability` | Complete shared-grid samples required by tagged wrapper. Arithmetic-mean flux, per-epoch error hypot(stored RMS, relative calibration fraction×flux); nonnegative emission extrema with first occurrence on ties. VI adjusted extrema, strict max>3×maxError and adjusted difference>0.1. FI weighted moment about arithmetic mean with positive mean≥3 mean RMS, positive sum weights/excess; reduced chi-square residual about arithmetic mean /(N−1). Preserve reference's zero-error guard, singleton zero, invalid error zero results, nonfinite arithmetic, significance thresholds and original operation order; no fitted weighted mean or new significance criterion. |

For variability, the immutable uint8 flag series records
`VariabilityFlag` independently of numeric values:
insufficient epochs, invalid input/error, zero error, VI cut, FI cut,
nonfinite result, invalid weight. Thus numerical zero can mean a
historical cut/undefined estimate rather than a measured non-variable
signal. Flags can be combined. Peak/variability reject incomplete
observations (nonfinite samples even outside selected peak range),
as Desktop's operation wrapper does; AOV/AOT/integration propagate
their nonfinite values. Existing SALSA FITS reader itself still rejects
invalid stored circular samples but derived overflow may enter a native
record. Do not substitute zero, nanmean, interpolation, or silently
exclude epochs. Stored invalid errors are diagnosed, not recalculated.

S.1/S.2 informational amplitude policy is unchanged: no unit-based
admission, exclusion, inference, conversion or arithmetic changes.
Result-level aggregate and per-observation unit diagnostics and original
declarations are retained; conflicting raw arithmetic is not evidence of
physical equivalence. Integration adds km/s algebraically to an explicit
amplitude label; unknown/mixed units remain unknown/mixed. Variability
formulas, including fixed amplitude threshold 0.1, are historical
compatibility, not generally unit-invariant statistical estimators.

### Results, ownership and scientific export

`CurveResult.rows` is a tuple of frozen `CurveRow` records (identity,
metadata, local selection, four-value Float64 `PolarValues`, original
`PolarizationRms`, optional integration uncertainty and selected peak
channels/velocity). `TimeAverageResult` contains first native axis,
four immutable Float64 rows, propagated RMS and selected observation
metadata. `VariabilityResult` contains VI/FI/reduced-chi-square and flag
series; `PolarizationSeries.samples("I"|"V"|"LHC"|"RHC")` obtains a
fresh read-only ndarray view; no writable backing or shared header
mutation. Array accessors i/v/lhc/rhc give the same contract. All result
records are frozen. Shared axis is borrowed by reference, observation
metadata is shared without retaining sample buffers, curve outputs
are scalar metadata, AOT/variability own only the new result arrays.
Each call has local selection and scalar noise-factor memoization keyed
by exact axis object, not global cache. Float64 ordered channel
accumulation uses bounded per-selected-row scratch; AOT and variability
vectorize over channels with sequential per-epoch updates, not a full
epoch×channel duplicate matrix. Integration reuses last-axis widths,
bounded to one axis; peak ties retain exact selection even where slower.
No persistent duplicate dataset or implicit DataFrame.

`serialize_result` returns CSV (default) or TSV (delimiter tab);
`write_result` accepts explicit local destination (exclusive-create by
default, overwrite only caller opt-in). No default shared output or
archive edit. Separate science computation and text serialization.
Desktop-compatible numerical prefix, I,V,LHC,RHC order with alternating
value/error fields, MJD/legacy decimal-year ISO columns (ISO optional),
seven decimal display values, 17-digit native coordinate provenance.
The legacy decimal-year label is derived **only for export** from ISO
using tagged calendar rule (one-based day / 365.25 or 366.25); native
SALSA MJD and timestamp semantics are unchanged. The generic Desktop
error column is labeled by separate uncertainty_model, specifically
original_channel_rms_not_mean_uncertainty vs independent_channel_trapezoid_weights
vs independent_epoch_rms. Peak includes selected channels; curves include
actual bounds/count/coverage, requested selection, original occurrence ID,
reference ID, path/ordinal, unit status and original metadata provenance.
AOT and variability include a JSON-lines comment preamble with selected
observation identities and original units; data columns follow tagged
ordering, variability appends flags. Choose VI, FI or chi2red explicitly
for each exported statistic. This is compatible scientific column
ordering/precision with additive provenance, **not** a byte-identical
legacy Desktop fixed-width text or GUI file naming contract. Results
retain full precision independently of output. Do not pass comment
preamble to CSV header parser without skipping comment lines.

### Reference verification: algorithm parity versus reader parity

S.2 reference tag `2.10` resolved again to
`ef979aec254ad3bb1f7ef3a2a93d9dc50507891f`. Used S.2's archived
data sources and exact hashed captures, not the development branch.
[Inventory](tests/s2/reference_inventory.json);
[identical-input test](tests/test_desktop_analysis_parity.py);
[independent tests](tests/test_spectral_analysis.py);
[comparison harness](tests/s3/compare_readers.py);
[quantified comparison](build/s3/reader-comparison.json).

For the eight Desktop heterogeneous fixtures (including duplicate MJD,
partial/disjoint coverage and a FITS null) and thirteen real Cep A AVR
observations, recreate the exact captured input arrays, axis, stored RMS
and epoch order as immutable test records (compact E where representable).
For AOT/variability/peak use matching complete subset exactly as the
tagged harness. Tests require matching actual selected first/last/count,
min/max/mean, masks and double results with new algorithm tolerance
2e-12 absolute and relative; original frozen legacy tolerances unmodified.
**Every compared finite value was identical** (maximum absolute difference
0 in both datasets for AOV, selected coordinates, all integration modes
and uncertainty, AOT and propagated RMS, VI/FI/chi², peak flux/velocity).
No selection or finite-mask differences. Expected legacy-channel
integration rejection on heterogeneous cases. Confirm export prefix,
rounded values, requested/actual provenance and legacy decimal-year
against tagged full-native CSV. Independent tests explicitly exercise
irregular trapezoid weights, zero/single/partial/unavailable selection,
exact midpoint/bounds, duplicate identities, shifted grid tolerance,
missing/overflow values, Float32/Float64, mixed and malformed declarations,
strict peak swaps exhaustively across all length 1–7 three-valued rows,
VI cuts including exact thresholds, FI/RMS/zero error guards, no input
mutation, concurrent independent analyses and text ownership.

Separate **end-to-end reader comparison** on the same thirteen real
FITS products, both using the new algorithms but one using the historical
SALSA reader and one the tagged Desktop captured inputs. Maximum
absolute difference per quantity over epochs/polarizations/channels
as applicable (amplitude units undeclared; no conversion):

| Quantity | Maximum SALSA vs Desktop difference |
|---|---:|
| Native velocity center | 0.0439027186 km/s |
| MJD | 2.6921e-10 day (~23.26 µs) |
| I/V/LHC/RHC sample values | 0.44410 / 0.40620 / 0.70410 / 0.50300 |
| I/V/LHC/RHC stored RMS | 0.26583 / 0.09568 / 0.34798 / 0.19084 |
| Nearest 1.2 km/s flux | 1.49e-8 (same indices for 13/13) |
| Physical AOV −2..4 km/s | 0.94346 (different selected indices in 13/13) |
| Local AOV 25..60 | 0.01791 |
| Full-native integrated flux / error | 0.43867 / 0.69168 |
| Physical integrated flux / error −2..4 | 6.22514 / 0.17686 |
| Local inclusive integrated flux / error 25..60 | 0.01417 / 0.08981 |
| AOT flux / propagated RMS | 0.13264 / 0.01255 |
| Peak flux / velocity | 0.14633 / 0.35215 km/s (different peak channels in 2/13) |
| VI / FI / reduced chi² | 0.63370 / 1.00831 / 44.49301 |

All compared real-output finite masks match. Differences originate in
the preserved reader conventions: N vs N−1 coordinates, different
edge zeroing (24 vs 25), input/native arithmetic vs Desktop double,
different RMS windows and date conversion. Physical interval selection
can change by a center even when rows are otherwise numerically close.
Do not modify SALSA FITS reconstruction, Stokes, masks or RMS to
force end-to-end parity. The original eight Desktop synthetic FITS
lack required AZ; SALSA's unchanged reader rejects each with the AZ
card error. The synthetic interior missing case is exercised in
identical-input tests; do not rewrite historical products or bypass
legacy admission. Complete numerical parity pertains to **identical
inputs**, not interchangeable historical readers.

### S.3 initial performance and memory baseline (S.5 input)

[Runner](benchmarks/s3_analysis.py), [initial run](build/s3/benchmarks/),
[final run](build/s3/benchmarks-final/), [log](build/s3/benchmark-final.log).
Run a new destination (never overwrite older measurements):

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.s3_analysis --output build/s3/benchmark-replay
```

The current host is Fedora 44 x86-64 / Linux 7.3.8 / i7-13650HX
(20 logical CPUs), Python 3.11.18, NumPy 2.4.2, Astropy 7.2.0,
fitsio 1.4.2, pandas 3.0.5. This is not the S.0/S.1 i5 host.
One numerical thread, fresh process per workload, one measurement
per operation, no concurrent benchmark/test suite in final sweep.
Distinct immutable Float32 synthetic rows, deterministic changing
amplitudes, four pols, explicit RMS, exact shared Float64 axes.
Homogeneous 2048 channels; heterogeneous cycle 1024/2048/8192/22000
channels (matching S.1 size pattern, not its science bytes), shifted
native axes. Construction is in memory and excluded from operations;
no disk or renderer in operation time. Channel AOV/integration/peak
101..120 inclusive, reference AOV first epoch same channels,
physical AOV/integration −2..4 km/s, nearest 1.2 km/s, variability
relative error .05. Heterogeneous common-grid operations reject, not
zero-cost operations. Per-operation process CPU, wall time, retained
numeric payload, RSS before/live/peak and separate serialization
wall/CPU/peak/text-bytes recorded in JSON. Linux VmHWM reset worked
for every measurement. Since repeated sequential analyses and text
exports run in one worker per workload, later peak RSS includes
allocator-retained earlier allocations; not incremental allocation
or a memory-leak claim. See raw records for baseline and reset values.

Wall milliseconds (final sweep), MiB input payload and maximum RSS
across numerical operations:

| Grid / observations | Payload MiB | Nearest | Local AOV | Physical AOV | Ref AOV | Full int. | Physical int. | Channel int. | AOT | Peak | VI/FI/chi² | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hom 128 | 4.02 | 0.8 | 1.4 | 1.8 | 1.4 | 5.7 | 2.8 | 2.4 | 1.4 | 4.3 | 21.4 | 93.9 |
| Hom 1000 | 31.27 | 5.6 | 10.1 | 13.0 | 9.7 | 43.6 | 21.0 | 16.9 | 9.6 | 31.3 | 158.5 | 127.3 |
| Hom 3600 | 112.52 | 20.2 | 35.4 | 45.7 | 35.1 | 151.6 | 74.8 | 59.9 | 33.3 | 107.7 | 549.1 | 228.8 |
| Hom 10000 | 312.52 | 56.3 | 98.3 | 126.9 | 96.9 | 427.7 | 210.5 | 165.1 | 92.7 | 298.1 | 1488.6 | 478.8 |
| Het 128 | 16.50 | 0.9 | 1.4 | 2.9 | 1.5 | 18.1 | 5.1 | — | — | — | — | 105.8 |
| Het 1000 | 127.15 | 5.6 | 9.8 | 20.9 | 11.6 | 130.8 | 37.9 | — | — | — | — | 221.5 |
| Het 3600 | 457.07 | 20.0 | 35.3 | 75.4 | 40.8 | 488.0 | 127.1 | — | — | — | — | 566.2 |
| Het 10000 | 1269.17 | 55.7 | 96.8 | 205.1 | 113.6 | 1364.1 | 364.3 | — | — | — | — | 1415.4 |

10k homogeneous process CPU milliseconds nearest/full integration/AOT/
peak/variability 56.16/426.81/92.44/297.42/1485.81; heterogeneous
nearest/full integration/physical integration 55.60/1360.01/363.51.
The curves have no additional retained numerical ndarray payload;
per-epoch scalar Python results have metadata/wrapper cost measured
by RSS. Homogeneous AOT owns 65,536 bytes of Float64 output,
variability 204,800 bytes (3×four Float64 output rows and four
uint8 flag rows), each borrows the 16,384-byte existing axis.
10k pre-analysis live RSS 450.6 MiB homogeneous, 1387.9 MiB
heterogeneous. Measured result/allocator overhead remains small
compared with existing input payload; no epoch×channel output
rectangle or repeated coordinate arrays. Serialization max peak
478.8/1415.4 MiB at 10k (strings included); exact row/result payload
and memory accounting in the individual artifacts.

Separate 10k serialization wall/CPU milliseconds: nearest
430.13/429.24 (hom), 431.03/430.28 (het); full integration
418.81/417.95 (hom), 426.23/425.50 (het); AOT 200.87/200.53;
peak 443.42/442.66; all three variability CSV exports together
595.17/594.25. Rich per-epoch original metadata provenance explains
substantial text costs; not an identical schema to legacy DataFrame
conversion. The per-size JSON records all other serialization times.

Comparison context, **not matched speedups**:
- S.1 10k homogeneous legacy operations: mean 230.21 ms,
  exclusive integration 958.54 ms, first-axis light curve
  166.10 ms (old i5, different input/operation and schema).
  Heterogeneous exclusive integration 2777.91 ms and permissive
  index-reuse curve 87.12 ms. New native nearest is physically
  different and never silently reuses first-axis index.
- S.0 Desktop 2.0 tagged core at 10k (old host/fixture):
  local AOV 2.07, physical AOV 6.20, AOT 96.70,
  peaks 98.02, VI/FI/chi² 2620.92 ms; heterogeneous physical
  AOV 13.20 ms. New Python implementation not a matched speed test.
- Desktop **2.10** tagged AGENTS.md controlled native integration
  measurements report 3,600 homogeneous/heterogeneous full-native
  science 10.64/11.93 ms, 10,000 26.17/28.22 ms, with native
  parallel computation inside the application and GUI backend
  labeled GPU (not evidence of GPU science calculation).
  Different grids (1024..3072 heterogeneous near equal mean width),
  threading and environment from this synthetic Python baseline.
  Tagged earlier 10k velocity-aware measurements report nearest
  snapshot 3.35/3.98 ms, physical AOV 3.89/9.69 ms on different
  bounds/widths. These are optimization context, not validated
  speed ratios. S.5 should perform matched reference-input,
  repeated measurements and optimize only where parity remains.
  No native backend or automatic parallelism added.

### S.3 preservation verification and S.4 entry gate

Baseline S.2 commit `d0ed289389c62884d69efa287caffea0c60a93f4`.
Verified all original 21 historical inputs (including the historical
SSDDR modules and on-off input staged in S.2), 12 frozen NPZ, four
decompressed astronomy snapshots and the DE430 kernel. Verified all
159 S.2 artifact hashes and 55 tagged source hashes, all S.2
tracked inventory input and numerical TSV hashes. Original historical
AGENTS.md prefix unchanged. Old S.0/S.0.1/S.1 ignored files unavailable
as described in S.2; no reference regeneration. All original scientific
and dependency source bytes unchanged (only additive modules and
lazy public module exposure). The S.2 legacy fingerprint
[replay](build/s3/legacy-fingerprints.json) is byte-identical:
`4bc04153649af935451bdfb9f4e3a060b321c011fa6be9df4bd45a4005e3a8b2`.
All 868 legacy arrays plus 16 native occurrences across frozen
RAW/FITS and SSDDR boundaries match. No reference tolerance changes.
The identical-input Desktop comparison covers 36,578 scalar results/
coordinates/errors including missing masks (2,662 synthetic, 33,916
real), maximum finite absolute delta zero. New focused final tests
11 passed. Archived runs and comparison are in [build/s3](build/s3/).

| Suite | Final verification |
|---|---|
| SALSA non-regression with current downstream fixture | [213 passed, 2 xfailed, 48 warnings, 83.38 s](build/s3/suite-current-final.log) |
| Frozen historical SALSA | [22 passed, 31 warnings, 9.71 s](build/s3/suite-regression-final.log) |
| SSDDR f03d0649... selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings, 13.27 s](build/s3/ssddr.log) |
| Online 7401a7dc... analysis/binary/viewer | [42 passed, 4.82 s](build/s3/online.log) |

Combined SALSA **235 passed, 2 existing expected failures**, RAW
pairing metadata and shared JSON destination. Existing ACF warnings
remain. Separate suites with historical SSDDR fixture (same command
as S.2; `SALSA_SSDDR_ROOT="$PWD/build/s2/historical-ssddr"` for
`tests/regression`, `--ignore=tests/regression` for current fixture).
Sibling tests used candidate SALSA first on PYTHONPATH, offscreen
SSDDR and respective environments with bytecode/cache writes disabled;
same selected workflows and exclusions as S.2. No sibling source or
Git state changed. Both downstream checks exercise existing APIs,
not integration of new S.3 APIs. [S.3 manifest](build/s3/manifest.json).
Absent local Desktop reference captures on another checkout cause
explicit test skip with reproduction instructions; no such skips in
this run. S.2 reconstruction tool and checked inventory remain in
place. No network or source change was needed.

**S.4 entry gate:** review this additive API and Desktop parity,
including exact coverage and missing-value semantics and the observed
reader differences. Use immutable curve rows (source occurrence,
MJD, ISO, sampled velocity/coverage, original RMS, unit diagnostics)
as inputs to separately authorized Desktop 2.10-compatible time-series
preparation and result/export records. Validate tagged first-valid
exact-MJD deduplication only inside time-series preparation, selected
epoch bounds, effective noise/calibration weighting, minimum sample
count, constant/singular signals, GLS normalization, ordinary/weighted
window, Baluev FAP, peak ordering and folding against the 18 independent
Astropy cases prepared in S.2 before implementation. Do not deduplicate
datasets, infer units, alter timestamps or change existing S.3 noise
models. Preserve historical RAW and FITS baselines and S.3 result
semantics. S.5 backlog remains unimplemented. A2S source/absolute
reference-channel and on-off/switch origin, physical polarization and
the reported 40–60 m/s VLBI discrepancy remain unresolved; no scientific
coordinate migration authorized.

**Verdict: S.3 complete; stop for maintainer review before S.4.**
No GLS, phase folding, scientific migration, intensive optimization,
new dependencies, version bump, commit, push or release.

## Phase S.4 — time-series analysis and periodicity detection (10 December 2026)

S.3 accepted; implementation is additive. The permanent scientific
preservation constraint, SALSA 1.0 roadmap and S.5 astronomy backlog
above remain in force. No RAW, FITS, S.1–S.3 science, uncertainty,
storage, amplitude-unit or time convention change. No new runtime
dependency or native backend. Production time-series code is Python,
NumPy and standard library; tagged Desktop C++ probes are development
reference tools only and never linked into or installed with SALSA.

### S.4 public API and ownership

[time_series_analysis.py](ncu_salsa_rt4/time_series_analysis.py) is a
standalone module with frozen, typed input/configuration, preparation,
grid, model and result records. No FITS ingestion required and no
GUI, HTTP, archive, application-session or database object. Example
using existing S.3 immutable curve results:

```python
from ncu_salsa_rt4 import SpectralDataset
from ncu_salsa_rt4.spectral_analysis import light_curve_at_velocity
from ncu_salsa_rt4.time_series_analysis import (
    TimeSeries, TimeSeriesSelection, prepare_time_series,
    suggested_periods, make_frequency_grid, generalized_lomb_scargle,
    phase_fold, spectral_window, fit_periodic_model, evaluate_periodic_model,
)
from ncu_salsa_rt4.scientific_exports import write_result, TimeSeriesExportKind

dataset = SpectralDataset.from_fits(paths)
curve = light_curve_at_velocity(dataset, 1.2)
source = TimeSeries.from_curve(curve, "I", label="Cep A 1.2 km/s")
prepared = prepare_time_series(
    source, TimeSeriesSelection(source.times.min(), source.times.max(),
                                weighted=True, calibration=True,
                                calibration_fraction=.1)
)
min_period, max_period = suggested_periods(prepared)
grid = make_frequency_grid(prepared, min_period, max_period, samples_per_peak=5)
result = generalized_lomb_scargle(prepared, grid, max_peaks=10)
best = result.peaks[0]
folded = phase_fold(prepared, best.period, prepared.origin, fit_model=True)
print(best.period, best.power, best.fap)
write_result(result, "periodogram.csv")
write_result(result, "weighted-window.csv",
             time_series_kind=TimeSeriesExportKind.WEIGHTED_WINDOW)
write_result(folded, "folded.csv")
```

Standalone explicit arrays, with no uncertainty inference:

```python
import numpy as np
from ncu_salsa_rt4.time_series_analysis import (
    TimeSeries, TimeSeriesSelection, FrequencyGrid, prepare_time_series,
    generalized_lomb_scargle,
)
t = 60000 + np.arange(100.)
y = 2 + 3*np.cos(2*np.pi*(t-t[0])/13.7)
source = TimeSeries.from_arrays(t, y, polarization="I")
p = prepare_time_series(source, TimeSeriesSelection(t[0], t[-1], weighted=False))
r = generalized_lomb_scargle(p, FrequencyGrid.from_bounds(.01, .4, 1000))
```

| Public surface | Contract |
|---|---|
| `TimeSeries.from_curve(curve, polarization, label=...)` | Copies scalar MJD, amplitude and uncertainty of every S.3 nearest/AOV, integration or peak occurrence in existing order. Retains original identity, ordinal, ISO, source, original LHC/RHC declarations, selected polarization's declarations, native coverage and actual bounds, peak channels/velocity, coordinate/time policy, requested/reference selection and uncertainty semantics. No native record/axis/sample buffer references; the retained ResolvedSelection contains scalar reference metadata only. |
| `TimeSeries.from_arrays(times, amplitudes, uncertainties=None, ...)` | Float64 scalar MJD values without sorting, finite filtering or deduplication. Missing uncertainties stored as NaN. Optional polarization, label, common explicit unit or per-row unit sequence, or explicit `TimeSeriesObservation` provenance. No time scale or unit inferred from values; caller-supplied uncertainty model is labeled separately. |
| `prepare_time_series(source, TimeSeriesSelection(...))` | `PreparedTimeSeries` retains original scalar source once, admitted source indices, inverse membership mapping, effective uncertainties and normalized weights, rejected occurrences/reasons, statistics, origin, weighted centered time variance and admitted-unit diagnostics. `times/amplitudes/input_uncertainties` return fresh immutable projections; no second persistent copy of source columns. |
| `FrequencyGrid.from_bounds/from_frequencies`, `suggested_periods`, `make_frequency_grid` | Explicit actual evaluated trial coordinates. No implicit Astropy/default GUI grid. See exact limits below. |
| `generalized_lomb_scargle` | `PeriodogramResult`: prepared input, shared immutable grid, power, FAP, uint8 trial status, optional ordinary and weighted window (included by default), significance-level tuple, ranked peak tuple and best model. Optional explicitly requested probability levels and max peak count. |
| `spectral_window` | `SpectralWindowResult`: prepared input, actual frequencies and both window definitions, independently of fit/constant signal. Can evaluate the scan grid, single frequency including zero, or nonnegative explicitly supplied frequency array. |
| `false_alarm_probability`, `false_alarm_level`, `rank_periodogram_peaks` | Standalone scalar/vector FAP, inverse search-wide significance threshold, ordered structured peaks including original zero-based trial index. |
| `fit_periodic_model`, `evaluate_periodic_model` | `PeriodicModel` with prepared provenance, offset, cosine/sine coefficients, origin MJD, frequency/period, derived amplitude and phase in radians, power and trial status. Evaluate at explicit timestamps or phases plus explicit reference MJD. No refit when evaluating. |
| `phase_fold(p, period, reference_mjd, fit_model=False)` | `FoldedTimeSeries` sharing prepared membership, immutable phase array in stable source order and optional fitted model and its evaluated folded samples. Original amplitudes, uncertainties, observation identity and timestamps available through prepared/source mapping. Set fit_model=True for tagged folded-model export behavior. |

All numeric storage uses the existing immutable bytes representation.
A returned view cannot enable writes or reshape internal storage. New
standalone calculated arrays from evaluation/FAP are independent
values; no mutable backing retained. Source stores three scalar Float64
columns (24N bytes); prepared adds indices, inverse mapping and two
Float64 columns (32N bytes if all admitted); observation metadata
is tuple of frozen scalar records. Window and scan share grid storage;
scan retains four Float64 result columns when window included
(power,FAP,ordinary,weighted), one uint8 status column and one Float64
frequency column (41 bytes/trial), plus structured peaks/models.
No references to complete native spectral sample buffers, no unbounded
global cache or per-session state. Independent concurrent calls
operate on local scratch. No GUI dependency or hidden file write.

### Preparation, weighting and exact duplicate handling

The tagged algorithm scans encounters in **original source order**.
First reject nonfinite MJD (counts invalid_time and invalid even if
outside requested interval; cannot compare NaN against interval).
Then apply inclusive finite bounds, count selected, validate finite
amplitude and effective uncertainty when weighted, then deduplicate
exact floating-point MJD. First valid encounter is retained; rejected
first occurrence never suppresses a later valid one. No sorting,
approximate time grouping, dataset mutation or source curve mutation.
The source array/record tuple remains intact, including duplicates
and all rejected occurrences. `source_indices` maps prepared index to
original zero-based index; `original_to_prepared` uses −1 for excluded
occurrences. `RejectedObservation` records invalid_timestamp,
outside_interval, invalid_amplitude, invalid_uncertainty, duplicate_mjd,
and duplicate_of prepared index for duplicates. Statistics include
source, interval, invalid, invalid_time, duplicates, unique,
valid=unique+duplicates and baseline max(valid MJD)−min(valid MJD).
Origin is the first admitted MJD, not necessarily minimum.

The default selection is weighted, calibration disabled, fraction .1;
bounds must be explicitly finite and ordered, calibration fraction
finite and nonnegative even when disabled. Effective noise is
hypot(original uncertainty, calibration fraction × amplitude) when
enabled, hypot(original uncertainty, 0) otherwise, only if original
uncertainty is finite and nonnegative and amplitude finite. Invalid
noise becomes NaN. Weighted mode requires finite positive effective
noise. Zero input RMS can become positive with the optional calibration
contribution; invalid original RMS is not repaired by calibration.
Unweighted mode retains valid finite time/amplitude regardless of
unavailable/zero/negative original uncertainty, still records effective
noise and gives equal weights. No rejection based on sign/significance
of amplitude or declarations. For weighted preparation compute
(min valid effective error / effective error)², reject if a ratio
squares to zero, then normalize by sequential sum; unweighted gives
1/N. Compute normalized weighted variance of offsets about their
weighted time center. Do not rescale uncertainties to observed residuals.

For nearest/AOV/peak curves the input error is **original channel
RMS accompanying that estimate**, not standard error of AOV/peak.
Integrated flux uses its S.3 independent-channel trapezoid propagation
uncertainty, never substituted original RMS. Source uncertainty model
is explicit in result and exports. No independent measurement of
RT4 channel covariance, no new weighting, no calibration correlation
or Hann correction. Unit diagnostics aggregate the admitted selected
polarization declarations (I/V summarize both originals, LHC/RHC
their own), preserve all original declarations in the source, never
exclude/infer/convert. Unitless or mixed source arithmetic is not
evidence of physical equivalence.

Preparation itself allows empty or short/zero-baseline results for
diagnostics; periodogram, fitting, suggested periods and grid
construction require at least four distinct valid timestamps and
finite positive baseline. Folding/window do not require four points
(window requires at least one; fold can return empty), model fitting
still does.

### Frequency grid and numerical conventions

- Frequencies are cycles per day, periods days. `suggested_periods`
  sorts a temporary copy of timestamps/gaps and suggests lower period
  twice the upper median gap, upper period total baseline; lower
  falls back to baseline/2 if not less. It is a suggestion, not
  an automatic scan or a source sort. No GUI preset selected.
- `make_frequency_grid(p,minPeriod,maxPeriod,samples_per_peak)`:
  positive finite strictly ordered periods and positive finite spp.
  Low f = 1/maxPeriod, high f = 1/minPeriod;
  intervals=max(1,ceil((high−low)×baseline×spp)),
  count=intervals+1, step=(high−low)/intervals.
  Inclusive endpoints: low+i×step except last exactly high. Bounds
  constructor also permits explicit integer count. Explicit frequency
  arrays must be strictly increasing, finite positive, same limits;
  can be nonuniform (additive explicit grid input, no regrid).
- Scan limits: 2..200001 trials, no more than 250 million
  sample-frequency evaluations, fmax×baseline ≤1e12 cycles, strictly
  distinguishable centers in double precision. Standalone fitting and
  window evaluate finite nonnegative frequencies, fit at zero has
  unavailable power, window at zero = 1. Window vector evaluation
  also bounded by trial/work limits. No automatic Astropy frequency
  grid or implicit frequency refinement.

**GLS:** exact tagged one harmonic, floating mean, standard
normalization. Work with offsets t−origin, phase angle
2π×IEEE remainder((t−origin)f,1) (nearest integer reduction ties even),
scaled amplitude y/max(abs(y)) (scale=1 if all zero), normalized
weights with explicit weight-sum normalization and weighted mean
removed. Weighted centering of cosine/sine (removes fitted intercept)
gives cc=Σw x², ss=Σw z², sc=Σw xz, yc=Σw y_centered x,
ys=Σw y_centered z. det=cc ss−sc²; high=(cc+ss+hypot(cc−ss,2sc))/2.
Require high>0, det>0, det/high²>1e−12. a=(ss yc−sc ys)/det,
b=(cc ys−sc yc)/det; power=(a yc+b ys)/Σw y_centered².
Power bounds guard [−1e−10,1+1e−10], then clip to [0,1].
Multiply a,b by signal scale; offset=(scaled weighted mean−a c−b s)
×scale. Fit model offset+cosine cos(angle)+sine sin(angle) at
origin; optional derived amplitude hypot(cosine,sine), phase atan2(sine,
cosine) for A cos(angle−phase). No additional fitted parameter or
harmonic. Preserve sequential accumulation in Float64; NumPy vector
operations in bounded frequency blocks reproduce tagged arithmetic
within established tolerances. Constant or undefined variance rejects
scan; standalone fit returns unavailable model status. Singular,
nonfinite or invalid trial retained as NaN gap (and explicit TrialStatus:
zero_frequency, undefined_variance, singular, invalid_power,
invalid_model, valid). All-undefined scan rejects. Do not hide invalid
bins, interpolate or classify automatically.

**Window:** ordinary |Σexp(iθ)/N|², weighted
|Σw exp(iθ)/Σw|² on same prepared membership/time origin and remainder
phase. These are distinct sampling windows, not GLS power; independent
window evaluation works even when constant/one sample and fit is
undefined. No alias/harmonic suppression.

**FAP:** historical Baluev alias-free approximation, conservative
search 0..fmax (not low..high interval width), independent Gaussian
noise assumption. N unique prepared samples, nh=N−1, nk=N−3,
varianceTime weighted centered time variance. factor=
sqrt(2/nh) exp(lgamma(nh/2)−lgamma((nh−1)/2)) fmax
sqrt(4π varianceTime). For power z in (0,1):
L=log1p(−z), single=exp(nk L/2),
tau=factor exp((nk−1)L/2) sqrt(nh z/2),
FAP=−expm1(−tau)+single exp(−tau).
Exact 0→1 and 1→0 when significance factor is valid; invalid power,
nonfinite factor, nonpositive fmax/time variance or N<5 → NaN (four
samples can fit GLS but have no FAP). Threshold via 64 bisection steps
on [0,1]; probability must strictly lie within (0,1) or unavailable.
Default probabilities .1,.01,.001, explicit iterable accepted.
This is an approximate search-wide statistical false-alarm probability,
**not the probability a physical periodic signal exists**. No naive
independent trial count, alternative FAP, bootstrap or uncertainty
rescaling.

**Peaks/folding:** one strict maximum per contiguous equal-power
plateau, choose first frequency bin of plateau, boundary maxima
allowed, NaN/nonfinite bins are gaps. Rank descending power,
stable earlier-frequency ties, optional max_count/max_peaks truncates
only the final ranked list. No separation, frequency interpolation,
harmonic rejection or alias classification. Fold only **prepared**
membership, preserving order and original index, cycles=(MJD−reference)/
period; phase=cycles−floor(cycles), wrap >=1 to 0, require finite
positive period, finite explicit reference, |cycles|≤1e12. Negative
offsets and exact phase boundaries retained; not phase sorted or binned.
Phase model evaluate uses angle=2π remainder(phase+
(reference−origin)×frequency,1). Timestamp evaluation uses same origin
directly. No hidden reference, normalization, smoothing or binning.

### S.4 scientific export

Extends [scientific_exports.py](ncu_salsa_rt4/scientific_exports.py)
with S.4-only dispatch in [_time_series_exports.py](ncu_salsa_rt4/_time_series_exports.py).
Existing S.3 branches untouched numerically and text schemas preserved.
`serialize_result` or `write_result` accepts new time-series result types
and optional `TimeSeriesExportKind` (prepared, periodogram, ordinary_window,
weighted_window, peaks, significance, folded, model).
CSV/TSV with 17-significant-digit numeric values matching tagged
time-series export precision, no rounding of typed numerical storage.
Explicit destinations, exclusive-create default, overwrite caller opt-in.
Invalid kind rejected before opening path. No shared filename, archive
modification, GUI dialog or implicit fit during serialization.

Periodogram/window prefix columns match tagged frequency_day^-1,
period_days, GLS_standard_power/Baluev_FAP or window_power.
Periodogram appends trial status, peaks append index/rank; significance
explicit probability, power and fmax; model coefficients and origin.
Folded prefix includes ordinal, 1-based source snapshot index, source
path, MJD, phase, amplitude, original error, effective error, fit weight,
model amplitude and sampled velocity/actual channel selection. Original
RMS named original_RMS only when appropriate; integrated error
explicitly named original_integration_uncertainty; standalone errors
original_uncertainty. No model if fold was requested without fit;
model column NaN. Additive coverage/ID/optional ISO/unit status and
strict JSON per-original-occurrence comment preamble (all input
membership/rejections and optional scalar provenance; nonfinite
metadata values null, numerical columns retain NaN). Also record
requested selection/ref, weighting, normalization, counts/baseline,
FAP approximation/default and explicit levels, grid and chosen period/
reference for fold. This is compatible numerical column ordering and
precision with additive provenance; not byte-identical legacy Desktop
fixed-width formatting or GUI export state. Skip comment preamble
when reading data rows.

### S.4 independent Astropy and tagged Desktop parity

Reference tag `2.10` resolves to exactly
`ef979aec254ad3bb1f7ef3a2a93d9dc50507891f`.
Verified original hashes of the 18 independent S.2 Astropy cases
and tagged source archive before formal comparisons. The
[reference-only probe](tests/s4/desktop_reference.cpp) was compiled
directly against the verified archived data sources (GCC 16.2.1,
C++17 -O2, system CFITSIO 4.6.3; no runtime SALSA compiled code).
Freshly captured all seven tables per case: trials, prepared membership
and weights, statistics, coefficients, folded data, full ranked peak
indices, and significance levels. The
[direct capture inventory](tests/s4/desktop_inventory.json) pins 126
TSV hashes; [actual capture](build/s4/desktop/captures/). The exact
tagged test_time_series executable was also compiled and independently
rerun on a disposable copy of the 18 reference directories (it writes
its own test exports), without regenerating or overwriting the original
S.2 inputs, outputs or reference hashes. [Tagged test log](build/s4/desktop/independent-test.log).
To replay in a new directory:

```sh
bash tests/s4/reproduce_desktop.sh build/s4/desktop-replay
SALSA_TIME_SERIES_REFERENCE="$PWD/build/s4/desktop-replay/captures" \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -o addopts= -p no:cacheprovider tests/test_time_series_parity.py
```

If S.2 local reference directory is unavailable, reproduce S.2 in
a fresh directory first (see its script), pass SALSA_DESKTOP_REFERENCE
pointing to that directory. Tests verify pinned hashes, never use
new SALSA output as a golden. Explicit missing-reference skips
include reproduction instructions; none in this run.
[Independent/parity tests](tests/test_time_series_parity.py);
[edge/ownership/real-curve tests](tests/test_time_series_analysis.py);
[comparison harness](tests/s4/compare_time_series.py);
[full numeric differences](build/s4/parity-comparison.json).

All 18 cases (6 uniform/irregular-duplicates/seasonal/long-low/noise/
boundary signals × weighted, weighted+calibration, unweighted+
calibration) pass. 7,218 evaluated trials, 2,385 prepared scalar
occurrences, 54 significance levels. Independent tolerance policy
matches the tagged tests: frequency abs 1e−15 day⁻¹, power/window
abs 2e−9, FAP abs 2e−8, level abs 1e−8, effective error relative
1e−12 with abs 1e−12 floor, phase abs 2e−12, model residual
relative to maximum model magnitude 2e−9, peak period abs 1e−8 day.
Direct weights/stats/coefficients also checked at Float64
precision-appropriate tolerances. No changes to frozen S.2 or
historical SALSA tolerance policies. Maximum absolute/relative
differences (relative maximum restricted to |reference|>1e−10,
as tagged reporting; model separate scale below):

| Quantity | Independent Astropy max abs | Tagged Desktop max abs | Independent max rel | Tagged max rel |
|---|---:|---:|---:|---:|
| Frequencies | 0 | 0 | 0 | 0 |
| GLS standard power | 1.10e−14 | 3.47e−17 | 1.16e−11 | 4.20e−15 |
| Ordinary window | 2.97e−15 | 0 | 1.22e−10 | 0 |
| Weighted window | 6.83e−15 | 2.78e−17 | 1.23e−10 | 4.95e−15 |
| Baluev FAP | 8.45e−14 | 4.16e−14 | 4.09e−13 | 1.14e−13 |
| Significance levels | 7.77e−16 | 9.44e−16 | 6.75e−15 | 1.21e−14 |
| Effective error | 5.55e−17 | 5.55e−17 | 1.87e−16 | 1.87e−16 |
| Normalized weights | not captured independently | 3.47e−18 | — | 2.95e−16 |
| Folded phases | 0 | 0 | 0 | 0 |
| Model amplitudes | 1.96e−12 | 2.22e−16 | 7.72e−12 | 1.12e−14 |

Max model residual relative to max model magnitude per case
6.66e−14 (Astropy), 1.66e−16 (direct tag); direct model coefficient
max abs 1.11e−16, max rel 1.74e−16. Exact membership and
admission order, all independent best peak indices, all direct
tagged full ranked peak indices, and all compared finite masks
matched. Direct-tag small differences are Float64 roundoff
(hypot/libm gamma/exponential evaluations and associated operations),
far below established tolerances, not evidence of different estimators.
No numerical disagreements at declared tolerances. Also compare
the original tagged dedup test exporter folded, weighted-window,
periodogram prefix columns and 17-digit values, including singular
folded-model NaN. Focused tests cover invalid RMS/time/amplitude,
invalid-first duplicate, stable unordered input, weighted/unweighted,
zero RMS and calibration, weight dynamic range, constant/nearly
constant/zero/singular fits, limits and explicit nonuniform grid,
boundaries, peak ties, FAP boundaries and inverse, long/negative
phase offsets, mixed/unknown units, all four S.3 curve types and
polarizations, immutable headers/backing and independent concurrency.

**End-to-end reader distinction.** Real 13-epoch Cep A SALSA-native
S.3 nearest, physical AOV and full-native integration curves,
all four polarizations exercised; I weighted with calibration off
compared to corresponding curve from Desktop-captured decoder
arrays, on common explicit 401-point frequency grid .001.. .05
day⁻¹. Both prepared all 13. [Real comparison](build/s4/parity-comparison.json)
reports max absolute differences (amplitude units undeclared):

| I source | Δ amplitude | Δ input uncertainty | Δ GLS power | Δ weighted window | Δ FAP | Best grid period (both, days) |
|---|---:|---:|---:|---:|---:|---:|
| Nearest 1.2 km/s | 1.49e−8 | .26583 | .29188 | .07249 | .48291 | 53.29780 |
| AOV −2..4 km/s | .92540 | .26583 | .17275 | .07249 | .38167 | 22.29406 |
| Full native integrated flux | .42008 | .52841 | .15919 | .07249 | .58996 | 26.23467 |

MJD max difference 2.6921e−10 day, ordinary window max abs
difference 1.183e−11; all finite masks match. Reader grid,
mask, arithmetic, RMS and time conventions explain differences
in inputs/weighting and thus analysis. These grid maxima are
behavior comparisons, **not scientific periodicity detections or
alias classifications**. No reader/RMS change to force agreement.
Existing A2S, physical reference anchor, polarization and
reported 40–60 m/s VLBI discrepancy remain unresolved.

### S.4 initial staged performance and memory baseline

[Runner](benchmarks/s4_time_series.py), [initial sweep](build/s4/benchmarks/),
[final sweep](build/s4/benchmarks-final/),
[final log](build/s4/benchmark-final.log). Six workload combinations,
eight final runs (repeat 128×1000 and 1000×10000). Fedora 44
x86-64/Linux 7.3.8-200.fc44, i7-13650HX, 20 logical CPUs,
Python 3.11.18, NumPy 2.4.2, Astropy 7.2.0, existing stack,
OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, one fresh SALSA
process per case/repeat. Seed 726141+N, finite synthetic scalar
series with irregular gaps or seasons of 60 observations across
365.25-day seasons, heteroscedastic finite positive errors and
amplitude/calibration fraction .1. Samples/config exported at
17 significant digits and read back byte-identical for both
Python and tagged Desktop. Fixed inclusive grid .0001.. .45
cycles/day. All observations admitted. No native or GPU backend.
GLS engine, independent window, combined engine (the same production
function with windows enabled), FAP+3 levels, rank, model fit,
fold without model and all serialization variants timed separately.
Result reconstruction for export excluded from the stage times
and folded model provided explicitly for its export. One-worker tagged
probe uses the actual tag's science, same source rows, weighting
and grid, checks best bin and power at declared tolerance; reports
scan time **including both windows**, FAP, rank, preparation and
fold times separately. No GUI or rendering timing. Reproduce:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.s4_time_series \
    --output build/s4/benchmark-replay \
    --desktop-executable build/s4/desktop-replay/capture
```

Final sweep wall milliseconds (first run for repeated cases;
other runs retained in JSON):

| N × trials | Weighted / sampling | Prep | GLS only | Window only | Combined GLS+window | FAP+levels | Rank | Fit | Fold | Tagged combined scan one worker |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 × 1,000 | yes / irregular | .27 | 5.69 | 3.79 | 6.44 | 1.89 | .57 | .16 | .04 | 4.17 |
| 1,000 × 10,000 | yes / seasonal | 1.51 | 458.74 | 262.54 | 503.42 | 2.29 | 5.68 | .21 | .05 | 264.41 |
| 3,600 × 10,000 | no / seasonal | 5.30 | 1699.87 | 959.50 | 1862.72 | 2.16 | 7.02 | .36 | .07 | 960.57 |
| 10,000 × 1,000 | yes / seasonal | 15.05 | 460.63 | 262.57 | 535.96 | 2.00 | .77 | .70 | .08 | 268.14 |
| 128 × 100,000 | no / irregular | .28 | 439.38 | 259.66 | 490.50 | 4.87 | 38.89 | .20 | .04 | 319.00 |
| 1,000 × 100,000 | yes / seasonal | 1.55 | 4014.77 | 2574.31 | 4427.05 | 5.03 | 40.89 | .22 | .06 | 2632.04 |

Repeat combined scan 6.25/510.12 ms (tagged 4.11/264.94)
for first two cases. Matched single-worker backend comparison
shows combined Python time ~1.5–2.0× tagged times in these
particular cases, not a claim for all data or platforms; GUI and
historical multi-worker timings are non-equivalent. Python
GLS-only CPU milliseconds 5.63 / 454.90 / 1675.55 / 452.56 /
430.27 / 4001.91; JSON records wall, CPU and throughput for
every stage/repetition. GLS-only throughput ~175,853 / 21,799 /
5,883 / 2,171 / 227,592 / 24,908 evaluated frequencies/s
respectively. Do not extrapolate unbounded scans; 10,000×100,000
exceeds the existing 250 million reference work limit and was not run.

| N × trials | Retained scalar/periodogram payload KiB (includes prepared source) | Max computational RSS MiB | Periodogram serialization ms / bytes | Max serialization RSS MiB |
|---|---:|---:|---:|---:|
| 128 × 1,000 | 47.04 | 39.20 | 5.78 / 142840 | 39.68 |
| 1,000 × 10,000 | 455.08 | 41.31 | 45.81 / 1213184 | 44.48 |
| 3,600 × 10,000 | 597.27 | 50.31 | 99.84 / 2559093 | 49.68 |
| 10,000 × 1,000 | 586.91 | 55.08 | 212.94 / 5237500 | 60.03 |
| 128 × 100,000 | 4010.91 | 48.24 | 265.96 / 7439690 | 68.42 |
| 1,000 × 100,000 | 4058.59 | 48.18 | 280.90 / 7496365 | 69.96 |

RSS is process-wide, includes dependencies, Python metadata and
retained earlier allocations; VmHWM reset succeeded each stage,
not incremental allocation or peak lifetime of all runs. Full
operation live/before/peak RSS and serialization CPU/bytes for
prepared, periodogram, ordinary/weighted window, rank, significance,
folded and model exports in JSON. One block at most 64 trials
and target 262,144 sample-frequency cells (if N exceeds target,
one O(N) trial), per-matrix ~2 MiB scratch on these workloads;
several trig/covariance/ordered accumulators coexist, bounded
independently of total trial count. No prerequisite N×F matrix.
Source columns retained once, scalar results/grid shared as above.
Largest 100m sample-frequency evaluation case fit within 48.18 MiB
computational RSS, despite full Float64 matrix alone being ~763 MiB.
Serialization preamble preserves all original scalar provenance,
so export cost scales with source size as well as output rows;
write_result can stream to explicitly supplied file rather than
returning an entire string. Measurements are initial optimization
baseline, not service admission or a guarantee.

### S.4 preservation verification and S.5 entry gate

S.3 accepted baseline `7932d6e41388d26a851b1ee7003eaa1fa80e6bb8`.
[Legacy fingerprint replay](build/s4/legacy-fingerprints.json)
is byte-identical to S.3 (SHA-256
`4bc04153649af935451bdfb9f4e3a060b321c011fa6be9df4bd45a4005e3a8b2`):
all 868 legacy arrays and 16 native occurrences unchanged.
Fresh [S.3 comparison replay](build/s4/s3-comparison.json)
matches S.3 final comparison JSON byte-for-byte, including all
36,578 numerical values, coordinates, errors/masks and the
reader-difference inventory. No changes to existing science,
frozen tolerances, dependency files or S.1/S.2/S.3 result implementation;
S.3 scientific_exports gains only new type dispatch.
Original S.0/S.0.1/S.1 ignored artifacts remain unavailable as
previously documented. All available historical S.2/S.3 artifacts
and tagged scientific reference hashes verified, including the
historical on-off SSDDR inputs, 12 frozen NPZ, four decompressed
astronomy snapshots and DE430. Historical AGENTS.md prefix preserved.

| Suite | Verification |
|---|---|
| SALSA non-regression with current downstream fixture | [259 passed, 2 xfailed, 48 warnings, 85.70 s](build/s4/suite-current-final.log) |
| Frozen historical SALSA | [22 passed, 31 warnings, 9.65 s](build/s4/suite-regression-final.log) |
| SSDDR selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings, 12.90 s](build/s4/ssddr.log) |
| RT4SV++ Online analysis/binary/viewer | [42 passed, 4.45 s](build/s4/online.log) |
| Fresh compiled tagged Desktop independent tests | [18 cases pass](build/s4/desktop/independent-test.log) |

Combined SALSA **281 passed, 2 expected historical failures**.
Xfails remain RAW pairing metadata and shared JSON destination;
existing ACF warnings retained. Full suites separated current
downstream source and frozen historical fixture as in S.3;
`SALSA_SSDDR_ROOT="$PWD/build/s2/historical-ssddr"` for
`tests/regression`. No missing-reference skips in SALSA.
SSDDR skip: [PowerShell 7 is required for Windows version verification](build/s4/ssddr-skip-reason.log);
12 deselections same scoped GUI/model/async/older comparison
workflow exclusions as S.3. Both sibling suites used working
SALSA first on PYTHONPATH, no source/Git changes, no claim of
new downstream integration. Following final full runs and benchmark,
an isolated provenance refinement retains the original selected channel
RMS scalar on curve-derived TimeSeriesObservation even for integration,
separate from the actual integration uncertainty used in preparation.
Standalone array inputs still omit absent channel RMS in the JSON
preamble; same numerical path and standalone output schema. Final
focused S.3+S.4 rerun [57 passed](build/s4/focused-final-v2.log) and
[S.4 comparison replay](build/s4/parity-comparison-final.json)
byte-identical. [Completion manifest](build/s4/manifest.json)
records reference revisions, environment, integrity and hashed artifacts.

**S.5 entry gate and candidates (not implemented):**

1. Review S.4 numerical/ownership contracts and reference tolerances;
   treat all existing legacy, S.3 and S.4 behavior as preservation
   gates. Independent identical-input parity is excellent, but do
   not confuse it with scientifically verified reader coordinates or
   measured noise covariance.
2. Profile matched repeated workloads on actual deployments, preserving
   fixed thread environment and separating I/O, scalar preparation,
   trig/covariance scans, FAP/ranking, serialization and native
   record/data ownership. Use S.1/S.3/S.4 performance and memory
   baselines (different host/inputs where noted) without conflating
   non-equivalent workloads. No new backend before 1.0 and no
   relaxation of existing resource/scientific constraints.
3. S.4 scan dominates large cases; investigate bounded block-size
   tuning, reuse of scratch arrays, reducing repeated temporary
   trigonometric/centering/covariance materialization, preserving
   sequential reduction order and singularity/normalization guards.
   Reuse already-computed windows when requested with a periodogram;
   avoid duplicate scans at caller layer. Consider exact vectorized
   plateau/gap ranking for 100k grids and efficient streaming
   provenance exports, measure separately. Verify all changes against
   direct tag, 18 Astropy cases, branch-edge tests and real curves;
   no implicit grid conversion, alternative FAP, trial removal or
   estimator change. No unbounded N×frequency allocation.
4. Preserve and investigate the **existing S.5 astronomy backlog**
   from S.3 (historical FK5/B1900 solar vector and first-RAW-pointing
   policy, observation-local exact reuse, batched barycentric calls,
   DE430 ownership, offline/thread/process lifecycle and frozen RAW
   comparison). Separate performance investigations from independently
   authorized scientific changes. No A2S/FFT/coordinate correction,
   changed window/RMS/covariance, calibration assumption or periodicity
   classification by implication.
5. All other roadmap stages remain as in S.3. S.6/S.7 migration and
   S.8 final 1.0 preparation need separate gates.

**Verdict: S.4 complete; stop for maintainer review before S.5.**
No intensive performance refactoring or astronomy optimization, new
scientific coordinate/uncertainty convention, native backend, additional
smoothing, automatic periodicity/alias classification, SSDDR/Online
migration, version bump, commit, push or release.

## Phase S.5A — performance, memory and dependency audit (10 December 2026)

### Maintainer-approved optimization policy and release gates

The priority order for desktop **and concurrent server** workloads is:
scientific reproducibility/correctness; bounded and predictable peak
memory; low retained memory and stable long-lived workers; concurrent
throughput/CPU utilization; operation-specific absolute latency; and
serialization efficiency. Minimize peak and retained memory while
meeting workload-specific absolute latency and throughput needs.
A few additional milliseconds can be an excellent memory trade-off;
an additional ten seconds can be unacceptable. Percent improvement is
supplementary, never the primary acceptance criterion. Do not trade
scientific behavior for any of these performance goals.

The S.5 sequence supersedes the undivided S.5 entry in the S.3 roadmap:

| Gate | Scope |
|---|---|
| S.5A | Performance, memory and dependency audit (this section). |
| S.5B | Solar LSR and redundant precession optimization. |
| S.5C | Barycentric correction, batching and DE430 resource ownership. |
| S.5D | FITS ingestion, metadata processing and native data ownership. |
| S.5E | Native spectral analysis optimization. |
| S.5F | GLS and spectral-window optimization. |
| S.5G | Scientific serialization and streaming. |
| S.5H | Concurrent workloads, long-lived worker verification and final optimization audit. |

Each implementation gate requires **separate explicit maintainer
authorization**, matched measurements and scientific preservation
verification. SALSA 1.0 remains Python, NumPy and the existing
scientific stack; no custom compiled extension, C++, Rust, Cython,
Numba or GPU backend. Tagged Desktop C++ is a reference only. S.6–S.8
retain their separate gates. S.5A changes neither production code nor
dependency declarations, versions, scientific algorithms, APIs,
tolerances, precision, deployment configuration, or sibling projects.

### S.4 control and measurement protocol

Primary control: accepted S.4 source at
`d2c531e51d8bee89ca95342446f0f5034b2390ad` (initial worktree clean;
source declaration 0.2.0). [Environment and production hashes](build/s5a/environment.json);
[actual declaration](build/s5a/declared-dependencies.json).
Source is loaded from this checkout; do not infer the control version
from the **stale editable distribution metadata** in the reused venv
(0.1.4, with obsolete requirements). That metadata was observed, not
reinstalled or used as the source dependency specification. Pinned
barycorrpy 0.5.0 direct URL records commit
`3251953265fe65344a8fa3e4e8ee374ce883a955`. Frozen input resources
and checksums remain those in the Phase 2 manifest, including DE430
119,741,440 bytes, SHA-256
`6e1b277c5f07135a84950604b83e56b736be696a7f3560bcddb1d4aeb944fca1`.
UT1 merge and separate PINT B table, leap seconds and IERS endpoint
behavior unchanged. Historical SSDDR inputs use the verified S.2
staging checkout. No regenerative capture of the historical goldens.

Host: Intel i7-13650HX, 14 physical/20 logical cores, affinity
0–19 (not a dedicated pinned-core run); Fedora 44 x86-64, Linux
7.3.8-200.fc44, glibc 2.43, CPython 3.11.18. 31.0 GiB RAM,
approximately 13–14 GiB available at measurement start, workspace
NVMe Btrfs compressed with zstd:1, tmpfs scratch. Cgroup ancestors
reported no hard memory or CPU quota; this is a shared IDE workstation,
not production server hardware. Full governor, memory, cgroup, storage,
allocator and dependency snapshots are in the environment artifact.
NumPy 2.4.2 uses wheel OpenBLAS 0.3.31.dev ILP64, Astropy 7.2.0,
fitsio 1.4.2, pandas 3.0.5, PyERFA 2.0.1.5,
jplephem 2.24, SciPy 1.17.1, Astroquery 0.4.11.
One native numerical thread (OPENBLAS/OMP/MKL/BLIS/NUMEXPR) except
explicit four-native-thread concurrency experiments; record actual
thread counts in the process probes. No new threadpoolctl dependency.
Do not treat historical pinned host/core or Desktop reader comparisons
as matched across different input sizes, hardware or operations.

[Audit scripts and staged checkpoints](build/s5a/scripts/);
[machine-readable results](build/s5a/measurements/);
[historical context extract](build/s5a/historical-benchmarks-extract.md).
All detailed artifacts are ignored under `build/s5a/`. Stage drivers
run sequentially (no competing benchmark jobs); fresh subprocess per
case or configuration, repeated samples as recorded; fixture
construction, preparation, import and separately instrumented profiles
are not folded into warm kernel times. Wall and process CPU time
separate. Linux VmHWM reset immediately before each measured span,
VmRSS and smaps_rollup at boundaries, aggregate RSS sampled within
bursts, PSS/USS where measured, FD/map counts and weak references.
Aggregate RSS double counts shared pages; PSS provides a better
approximation, sampled peaks can miss transient allocations. Python
object graph estimates count unique reachable dataclass/tuple/string/
bytes/scalar objects and ndarray headers, not allocator arenas or every
native allocation. VmHWM after reset is bounded below by pre-existing
resident memory: zero incremental high water does **not** mean zero
scratch allocation. Instrumented spans overlap; do not sum inclusive
parent and child durations. cProfile exclusive function times and
scoped wrappers are diagnostic, not interchangeable with uninstrumented
wall/CPU timings. No explicit collection/trim in production or normal
lifecycle requests; diagnostic controls run outside those requests.
Warm storage is pre-read, advisory eviction uses POSIX_FADV_DONTNEED
and is not guaranteed physical cold storage. Benchmarks use the
existing workload generators and guard sizes; no hidden full spectral
matrix construction. Repetitions are small sample pilot measurements,
not distribution-tail estimates. Report min/median/max where available;
small-burst nominal p95 fields in historical harness are effectively
maxima, **not** reliable server SLO evidence.

### S.5A RAW memory and astronomical stage attribution

Existing optimized sequential reader, 20/30/40/60 scans, frequency
switch except pinned 40-scan on-off. Warm file pages, frozen astronomy
already prepared in each worker. Three fresh-process samples per mode.
Wall/CPU ms (medians), payload and RSS MiB. Raw reference fingerprints
unchanged. Detailed per-field retained arrays, parsed list overhead,
before/peak/live/post-discard/time ranges:
[default](build/s5a/measurements/raw-default.json),
[compact](build/s5a/measurements/raw-compact.json).

| Scans | Wall ms default / compact | CPU ms default / compact | Peak/live RSS default / compact | Retained ndarray payload default / compact | Parsed lists default / compact |
|---|---:|---:|---:|---:|---:|
| 20 | 275 / 264 | 273 / 263 | 180 / 153 | 25.02 / 5.02 | 10.02 / 0 |
| 30 | 413 / 406 | 411 / 404 | 199 / 152 | 37.53 / 7.53 | 15.03 / 0 |
| 40 | 571 / 539 | 568 / 537 | 218 / 154 | 50.03 / 10.03 | 20.05 / 0 |
| 60 | 833 / 835 | 824 / 825 | 255 / 159 | 75.05 / 15.05 | 30.07 / 0 |

Baseline after offline table preparation was about 150 MiB RSS.
The 60-scan compact choice is already capacity-efficient; its near
identical timing is not grounds for rejecting it. Keep default
diagnostic access intact, retain explicit compact option; no new
default chosen here. Largest 60-scan constructor still exceeds the
proposed 500 ms target but satisfies 1.5 s acceptable time. Extra
profiling of first vs subsequent loads in a single prepared process
gives 20 scans 272/268 ms, 30 413/407, 40 555/549, 60 852/856
(first / median of three). These are first calculations after
frozen initialization, not cold networking or cold IERS download;
existing startup/missing-resource tests below cover explicit readiness.

[RAW stage measurements](build/s5a/measurements/raw-profile-large.json)
and [additional wall/CPU stages](build/s5a/measurements/raw-stages-large.json)
include extraction allocation count, SPK opens, time and profile
overhead; equivalent artifacts for the other three archive cases.
Example optimized 60-scan instrumented spans: extraction 402 ms,
file parsing/metadata 157 ms (includes ACF text), astronomical
correction 201 ms (barycorrpy 140, LSR 58), Doppler tuning/rotation
22, FFT 22. Distinct scoped profile: correction 177 ms inclusive,
barycentric 121 (BCPy 107), LSR 53, FK5 setup 14, SkyCoord transform
52 (includes source and apex), Time construction 13, time-scale
conversion 18, UT1 interpolation 8, PINT ITRF→GCRS 26, B/TDB/TT
conversion 8, body ephemerides 61 including lookup/open 25.
Four planetary requests per scan: Earth PV 60, other bodies 180;
240 SPK opens/closes with explicit ephemeris. NumPy PINT interpolations
240 calls ~0.5 ms. Profile labels identify inclusive and exclusive
of instrumented children; particularly the LSR, coordinate, Time,
kernel and body spans overlap. Metadata conversion retains UTC
microsecond and signed-zero semantics. Compare qualitatively with
Phase 8 finding: extraction remains biggest absolute span, time
objects/coordinate/ephemeris work are the best specifically
astronomical candidates; no equivalence implied across hosts.
Do not optimize already-fast FFT at expense of memory/precision.

### S.5B experimental solar LSR (not production)

[Isolated experiment](build/s5a/scripts/astro.py);
[440 individual historical scan measurements and dense grid](build/s5a/measurements/lsr.json).
Construct the exact historical 20 km/s solar apex FK5/B1900
(radians from 18 h and +30°), precess once into FK5/J2000,
and project in Float64 with a Cartesian dot product against the
first RAW source pointing in FK5/J2000. The reference is the actual
current `Scan._Scan__lsr_motion` result per scan, including
the current source transform to the scan's J-equinoctial frame.
No modern LSRK vector, no changed epoch input or sign. All 14
tracked archives plus the pinned 40-scan on-off observation:
440 scans, including every frozen RAW case. Candidate is not
injected into any reduction. Dense synthetic 73×37 RA/Dec grid
plus apex, anti-apex, near-zero and wrap directions (2,707 directions),
eight epochs 1900/1950/1980/2000/2013.5/2026.15/2050/2100:
21,656 actual historical scalar method evaluations with corresponding
FK5 frame transformations.

| Comparison | Max absolute km/s | RMS km/s | p50 / p95 / p99 absolute km/s | Max m/s |
|---|---:|---:|---:|---:|
| Historical | 1.244e-14 | 3.931e-15 | 1.776e-15 / 7.105e-15 / 1.066e-14 | 1.244e-11 |
| Synthetic | 2.543e-14 | 4.780e-15 | 3.331e-15 / 1.066e-14 / 1.421e-14 | 2.543e-11 |

Every tested difference is below the unchanged 1e-9 km/s
astronomy tolerance. Maximum reference within-observation range
2.310e-14 km/s; fixed direction across epochs 4.108e-14 km/s;
near-zero max candidate error 1.358e-14 km/s. Full scalar LSR
evaluation of synthetic mesh took ~16.54 s (source transform
measured separately), Cartesian projection on all candidate directions
~0.212 ms (excludes source/apex construction). This is a demonstration
of invariance of a scalar product under a common orthogonal FK5
precession, not an end-to-end speedup claim. Besselian B1900 vs
Julian J2000 are preserved using the exact existing Astropy frames;
tiny differences consistent with Float64 rotation/normalization,
spherical vs Cartesian and operation order. Same source must be used
for LSR only, not per-scan barycentric. No tolerance changes.

**S.5B prerequisites:** after explicit approval, scope invariant
apex/source projection to an observation (no cross-user cache).
Maintain any exposed initial JNOW/galactic metadata. Keep the
historical scalar function as experimental/reference test input
until independently validated. Repeat all archive and synthetic
cases with staged before/after tests of LSR and barycentric terms,
Vdop, fsky, frequency/rest matching, channel/phase (`fr`), rotation,
both FFT halves, raw calibrated and paired arrays (mask, dtype,
branch, independently selected absolute/relative tolerances),
SSDDR selected BBCs/baseline/fold and frequency/radio axis products.
Preserve all 868-array and 16-record comparisons and S.3/S.4 parity.
Tiny nonzero LSR differences mean existing bitwise fingerprint
comparisons may detect a difference; do not conceal it by regenerating
references, and require the maintainer to review any tolerance-bounded
but non-bitwise downstream result. Measure absolute time/RSS and
RAW concurrent throughput for default and compact, preserve worker
failure/recovery; stop if any established science tolerance fails.

### S.5C barycentric feasibility and resource boundaries

[Scalar/vector, station and resident-kernel pilot](build/s5a/measurements/barycentric.json)
uses the 60-scan g22 archive and exact frozen tables. All 60 production
corrections match replay exactly. Times median of three (four baseline
scalar samples); units ms. Public vector API retains one pointing
and **loops BCPy** over times, not a batched complete scientific
calculation. Station inertial position changes each scan even
though EarthLocation/geodetic XYZ is invariant. Source nominal
RA×15/DEC, epoch=2000, zero-default proper motion/parallax/RV
are part of the reference. Never substitute observation-constant
barycentric corrections or interpolate velocities. Same-pointing
vector case is a comparison only; actual per-scan RA/DEC preserved.

| Experiment | Scalar wall / candidate wall | Numerical check |
|---|---:|---|
| Public API vs reused EarthLocation + BCPy | 112.4 / 95.6 ms | exact correction |
| Public API same-pointing scalar vs vector | 109.6 / 98.2 ms | exact correction for identical pointing only |
| TT/TDB/UT1 JD1/JD2 scalar vs batched | 17.87 / 1.04 ms | exact components |
| Explicit repeated DE430 vs scoped resident kernel | 112.4 / 73.9 ms | exact correction |

[Additional distinct-pointing and batched component experiment](build/s5a/measurements/bary-extra-batch.json)
uses the same real timestamps with deterministic distinct synthetic
RA/DEC (not a change to recorded observation). Scalar vs batch:
PINT GCRS position/velocity 25.9/2.64 ms, FK5 transforms
33.3/1.44 ms, four planetary states explicit 55.4/2.12 ms,
resident 19.7/1.12 ms; exact component arrays. Each is an isolated
single run, not an additive pipeline benefit. Actual code path:
`utc_tdb.JDUTC_to_JDTDB` → Astropy TT/TDB; PINT uses UT1,
ERFA xys00a/c2ixys/sp00/pom00/era00, table interpolation/existing
endpoint behavior, geocentric state; Astropy JPL Earth PV +
Sun/Jupiter/Saturn; stellar direction/proper motion and parallax,
relativistic addition, gravitational/Shapiro correction and redshift.
Station/source quantities can only be reused if exactly identical.
Timestamp-dependent TDB/TT/UT1, station GCRS, ephemerides and final
relativistic terms cannot be held constant. Zero defaults and
historical epoch behavior remain; no new corrections inferred.

**Ownership caution:** Astropy explicit ephemeris calls open/read
SPK then close the underlying file, while jplephem maps coefficient
data lazily. In a resident prototype, Astropy ScienceState context exit
restores the nominal value but does **not necessarily close** its
cached kernel: observed FD 3→5→5, explicit state revalidation to
builtin and collection returned FD count to 3. Do not simply
use a global context around production requests or share a mutable
file handle across sessions. Four threads reading a pre-warmed
resident kernel returned exact correction across 60 distinct pointings
(~119 ms wall; no throughput gain over sequential resident).
[Spawn experiment](build/s5a/measurements/bary-extra-spawn.json)
and [pre-fork experiment](build/s5a/measurements/bary-extra-fork.json)
use two independent worker-owned handles (fork before opening
any resident kernel), exact outputs; worker FDs increased by two
and returned to initial count after explicit cleanup. Setup-inclusive
wall 1.18/0.74 s; not comparisons of warm kernel efficiency.
The file mapping is shared only at the OS page-cache level; jplephem
may have mutable lazy map/segment caches and has its own close
semantics. S.5C must investigate safe explicit worker lifecycle,
failure handling, locking and post-fork initialization, stable
coverage diagnostics, checksums and current read-only cache
contract. A scoped worker-local successor, not a process-global
observation store, may be viable. No change to current astronomy
configuration or correction equations is made in S.5A.

### Long-term Astropy-free runtime feasibility (investigation only)

[Declared requirements](build/s5a/declared-dependencies.json),
[installed distribution graph and three fresh imports per module](build/s5a/measurements/dependencies.json).
No Astropy module is imported by the lightweight package, S.3 native
analysis, S.4 time-series computation or scientific export in a fresh
process. Import wall ms / live PSS MiB (medians, includes the small
measurement harness; not additive module-private memory):
package 0.35/14.5; NumPy 23.85/25.1; Astropy 36.8/26.6;
Astropy Time 101.7/38.5; coordinates 176.3/53.7; barycorrpy
347.0/66.5; SALSA FITS 207.7/76.1; RAW 199.7/59.2;
native spectral 45.5/27.5; time series 53.5/28.7;
exports 57.2/29.6. FITS also imports fitsio/Pandas; RAW first reduction
additionally initializes tables and barycentric dependencies.
Subtracting two feature imports is not a matched measurement
of removing Astropy.

| Direct or transitive path | Required functionality / cost evidence | Potential eventual alternative, risk and regression prerequisites |
|---|---|---|
| fits_spectrum.py:144–218, Time(isot, scale=utc).mjd | Header UTC→MJD; 128 Time constructions ~9 ms plus conversions; Time import above | Standard-library calendar parsing + ERFA UTC two-part JD and preserved leap policy, **not** naive POSIX timestamps. Leap second, precision, malformed ISO, format and historical FITS/stream/slice parity; medium/high complexity. |
| scan.py:264–268, Time, JD/MJD/decimalyear | Parsed fractional UTC truncated in microseconds; per-scan time retained; 60-scan metadata ~14 ms inclusive | ERFA dat/UTC conversion with exact two-part-day and historical decimalyear semantics; validate leap/year boundaries, NaN/error policy, scan header signs, frozen astronomy timestamps. High risk. |
| scan_set.py:108–176, FK5/SkyCoord/units/Time | First pointing J2000→JNOW, galactic longitude/latitude, sexagesimal fields; each scan epoch transformed; FK5 and transform spans ~14/52 ms inclusive | S.5B removes redundant projection work, not the exposed initial transforms. PyERFA precession/frame rotations only after deriving exact FK5/Besselian/Julian conventions and Galactic representation. High complexity. |
| scan.py:690–720, historical solar apex | FK5 B1900→J-year, spherical 20 km/s projection, ~53–58 ms/60 scans | Invariant J2000 scalar projection above, still needs historical frame definition; verify downstream arrays/SSDDR. Lower-level fixed vector only after separately documented validation. |
| astronomy.py:114–206, Astropy data, IERS, Time; jplephem.SPK | Cache paths/coverage, explicit worker readiness/frozen leap/UT1 merge; readiness ~0.9 s/worker; prepared runtime ~150 MiB RSS | Explicit verified resource readers + ERFA leap data, exact A/B merge and coverage/status; preserve lifecycle, recovery, PID isolation, checksums. High complexity. |
| barycorrpy utc_tdb.py:173 TT/TDB; PINT_erfautils.py:47 UT1, units, table, EarthLocation | TT/TDB ~8 ms, UT1 interpolation ~8; PINT GCRS ~26 ms/60; batched probes above | PyERFA UTC/TAI/TT/TDB/UT1, two-part JD, geodesy/rotation; preserve interpolation data/units and existing endpoint behavior. Time scales and station velocity are blockers to simple migration. Very high complexity. |
| barycorrpy barycorrpy.py:147–390, EarthLocation/Time, ephemerides | Stellar per-scan relativistic, gravitational, Shapiro, motion/parallax/redshift correction; BCPy ~107 ms/60; body PV ~61 ms | Reuse station and batch intermediates first. jplephem SPK directly can read DE430 but frame chain, units, segment pairing, time scales, position/velocity conversion and arithmetic must match. No simplification. Very high risk. |
| PhysicalConstants.py, Astropy constants/units; utils.py coordinates; SolarSystemBC.py and other utc_tdb.py routines | Fork imports constants, catalog/solar-system utilities, test/sample modules and Astroquery even on stellar path. Catalogue/site and reflected/Solar target modes not exercised by SALSA explicit stellar coordinates. | Pin exact constants/units and distinguish unused upstream features. A narrower runtime requires separate design, ownership/license policy and independent science validation. |
| barycorrpy → Astroquery → Astropy; Astroquery → PyVO → Astropy | Full graph includes requests/HTTP, HTML parsers, keyring/cffi/crypto; not required for explicit offline source/location lookup, but mandatory dependency still imports Astropy. | Decouple mandatory catalogue/solar-system paths or replace dependency only after approval. Removing SciPy/Pandas/other deps not implied; measure actual net import/runtime/PSS. |
| Astropy → PyERFA, Astropy IERS data, NumPy, PyYAML, packaging | Lower-level routines/data through Astropy wrapper; metadata graph confirms paths. | PyERFA and jplephem already declared; resource/time conventions are science. Keep Astropy as dev/reference oracle and independent tagged Desktop verification. |

Four distinct migrations: (1) remove Astropy from individual
execution paths (already achieved S.3/S.4, not FITS ingestion);
(2) remove mandatory installation only after resolving all
dependency chains; (3) remove entire production runtime including
the pinned fork; (4) retain development/independent scientific oracle.
Preferred long-term destination (3)+(4), not automatic in 1.0.
Reimplementing astrometry merely for smaller imports has no proven
net benefit. Scientific verification and memory dominate. A
dedicated migration needs fuller boundary fixtures and separate
maintainer approval. Nothing removed or replaced in S.5A.

### S.5D FITS ingestion and immutable ownership

[Runner](build/s5a/scripts/fits_audit.py);
[fixture hashes](build/s5a/fits-fixtures/sha256.json);
[512 distinct Desktop Cep A copied/read-only source hashes](build/s5a/desktop-fits/sha256.json).
Real SALSA 13 Cep A AVR spectra plus repeated occurrences;
distinct real Desktop 128/512 inputs, original headers.
Synthetic admitted spectra cycle 2,048 channels (one shared exact
axis) or 1,024/2,048/8,192/22,000 with 128 shifted axis templates,
IEEE Float32/Float64 decoded storage preserved (including byte
order), equal MJD duplicates retained. Warm, eviction, stream
and replacement paths. One worker, three samples per case.
Fixture preparation and graph inspection excluded from constructor.
Repeated physical templates do not model distinct-file storage.

Median wall/CPU ms; numeric and full reachable object graph MiB;
maximum absolute RSS peak; median live PSS; RSS after all discards.
For replacement the subsequent two samples retain the first
dataset, payload/graph describes one dataset, not overlap.

| Case | Axes | Wall/CPU ms | Numeric / graph MiB | Peak RSS MiB | Live PSS MiB | Final release RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| Cep A 13 path | 1 | 8/8 | 0.4/0.5 | 94 | 86 | 94 |
| Cep A 128 occurrences path | 1 | 76/76 | 4.0/5.2 | 101 | 94 | 101 |
| Cep A 128 occurrences stream | 1 | 90/89 | 4.0/5.2 | 102 | 94 | 102 |
| Desktop real 128 distinct warm/evict | 1 | 78/77; 97/84 | 4.0/5.2 | 102 | 94 | 102 |
| Desktop real 512 distinct warm/evict | 1 | 303/301; 404/345 | 16.0/20.7 | 124 | 116 | 123 |
| Shared Float32 1,000 | 1 | 617/614 | 31.3/40.6 | 143 | 135 | 127 |
| Shared Float32 3,600 | 1 | 2282/2271 | 112.5/146.2 | 267 | 252 | 164 |
| Shared Float32 10,000 | 1 | 6463/6415 | 312.5/406.1 | 554 | 544 | 548 |
| Mixed Float32 128 | 128 | 86/85 | 24.4/25.6 | 122 | 115 | 122 |
| Mixed Float32 1,000 | 128 | 730/721 | 135.0/144.4 | 248 | 240 | 248 |
| Mixed Float32 3,600 | 128 | 2562/2541 | 464.9/498.6 | 619 | 612 | 619 |
| Mixed Float32 10,000 | 128 | 7069/7000 | 1277.0/1370.6 | 1515 | 1506 | 1511 |
| Mixed Float64 128 | 128 | 93/93 | 40.6/41.8 | 138 | 130 | 126 |
| Mixed Float64 1,000 | 128 | 745/735 | 261.9/271.3 | 377 | 369 | 377 |
| Mixed Float32 3,600 replacement | 128 | 2741/2708 | 464.9/498.6 | 1121 | 1114 | 1113 |
| Shared Float32 10,000 replacement | 1 | 6526/6495 | 312.5/406.1 | 1003 | 995 | 811 |

[Largest homogeneous](build/s5a/measurements/fits-shared32-10000-path.json),
[largest mixed](build/s5a/measurements/fits-mixed32-10000-path.json),
[replacement](build/s5a/measurements/fits-mixed32-3600-path-replace.json).
Peak dominated by retained four polarization arrays, not a giant
temporary matrix, and old/new datasets during transactional replacement.
No pressure/OOM tests: use smaller Float64 instances; do not run
10k all-distinct-axis mixed Float64 replacement (two sets of
sample rows alone ~5 GiB, axes another ~1.24 GiB, plus
metadata/allocator/other workers). This is an intentionally
omitted expensive combination, not a measured failure.

[128-occurrence inclusive spans](build/s5a/measurements/fits-real-128-path.json)
and [cProfile](build/s5a/measurements/fits-profile.txt):
read/open/decode ~77 ms parent, HDU data and metadata read ~65
child, header decoding 23.2, Time construction 9.0, typed
validation (header values 2.5, temperature/units/grid additional),
record conversion 4.2, table read 4.0, 512 RMS calculations 3.4,
CFITSIO object open 2.9 plus close/HDU enumeration, 4,992
HeaderCard creations 2.8, axis reconstruction 2.3, polarization
decoding/reversal/zeroing 1.3, Stokes 1.0, immutable capture 1.2
(inside to_record), identity and interning/sort below parent spans
and recorded separately. Time conversion not fully represented by
constructor span; cProfile covers lookup/parsing/MJD. Path/flag
admission/stable sorting visible in function-level profile; edge
mask within polarization span, no isolated edge-mask timing claimed.
Dominant non-sample ingestion costs remain header and time/metadata
processing, qualitatively consistent with S.0, not a matched S.0
speedup. 10k homogeneous misses 5 s acceptable budget even for
repeated warm physical files.

128-real graph contains exactly 4,992 cards but only 109 distinct
(keyword, value representation, comment) combinations. At 10k
homogeneous ~93.6 MiB graph beyond numeric bytes, including 48.3 MiB
upper-bound equal strings and ~21.8 MiB HeaderCard bodies; typed
metadata, identity/path/UUID, tuples, scalar/units, storage/dtype
headers counted separately in JSON. Not guaranteed savings:
order/value/comment/identity semantics must remain. Dataset-local
exact value sharing with bounded overhead merits S.5D, not
unbounded global interning. Identities remain unique and duplicate
epochs stable. One 2,048 float64 axis 16 KiB instead of ~156 MiB if
retained separately for 10k shared axes. Axis pool already interns
exact storage in loading and dataset construction; investigate
redundant capture/hash pass without approximate axis matching.
Native arrays borrow immutable bytes via transient ndarray headers.
Four polarization rows preserve dtype/order (I/V overflow and
rounding included). Lazy derived values, downcasting or metadata
deletion not authorized.

[Legacy adapter probes](build/s5a/measurements/adapters-3600-0.json),
[mixed](build/s5a/measurements/adapters-1000-1.json):
3,600 shared read-only adapter 16.6 ms, ~3.8 MiB incremental RSS,
zero owned Stokes I array bytes; writable 72.5 ms, ~169 MiB
incremental RSS including independent row/axis copies. Mixed
1,000 20.6 ms/~1 MiB vs 67.7 ms/~189.5 MiB. Prefer read-only
borrowing when mutation not needed; preserve writable adapters.
Stream copies closed/unlinked before returning; no retained
descriptors in these probes. Flag/exclusion semantics explicit.

### S.5E native spectral analysis

All four polarizations, matched deterministic in-memory S.3
datasets, exact 2,048 shared axis or heterogeneous four sizes
1,024/2,048/8,192/22,000. Counts 128/1k/3.6k/10k. Local
inclusive channels 101–120; physical [-2,4] km/s; reference
interval mapped from first axis; nearest 1.2 km/s.
Three fresh runs per workload; returned result only.
Incompatible grid rejections intended, not failed performance.
[Samples](build/s5a/measurements/),
[representative profile/ownership/stream experiments](build/s5a/measurements/spectral-repeat-1000-0.json).

| Count/grid | Numeric MiB | Nearest ms | Local/physical/ref AOV ms | AOT ms | Full/physical/channel integration ms | Peak ms | VI/FI/chi2 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 shared | 4.0 | 0.8 | 1.4/1.7/1.3 | 1.3 | 5.8/2.8/2.3 | 4.2 | 21.5 |
| 128 mixed | 16.5 | 0.8 | 1.4/2.8/1.6 | reject | 18.1/5.2/reject | reject | reject |
| 1,000 shared | 31.3 | 5.7 | 9.9/13.0/9.7 | 9.5 | 43.2/21.7/16.3 | 29.8 | 156.9 |
| 1,000 mixed | 127.1 | 5.7 | 9.8/21.3/11.5 | reject | 141.1/37.3/reject | reject | reject |
| 3,600 shared | 112.5 | 21.1 | 35.8/46.3/36.0 | 33.5 | 157.0/73.7/59.8 | 109.6 | 543.2 |
| 3,600 mixed | 457.1 | 20.8 | 37.1/75.9/41.5 | reject | 498.1/136.5/reject | reject | reject |
| 10,000 shared | 312.5 | 56.4 | 97.1/127.4/95.4 | 91.4 | 424.0/202.1/161.5 | 293.7 | 1491.8 |
| 10,000 mixed | 1269.2 | 56.4 | 97.2/210.9/115.2 | reject | 1394.5/373.8/reject | reject | reject |

Wall medians; CPU near wall. Time ranges and peak/live/ownership
in JSON. 1k shared nearest 5.5 ms, local AOV 9.8, AOT 9.4,
peak 30.5, full integration 41.5, variability 154.7 in separate
three-sample repeated study; ≤0.6 MiB incremental measured peak
over warmed dataset (not zero scratch). Already fast; no priority
for speculative latency refactor. 10k heterogeneous full integration
and 10k compatible variability heavier. Profiles distinguish Python
iteration/result creation, _infos/_resolve/_common_grid, native
view access, _ordered_sum, Float64 conversion, _widths/_noise_factor,
_peak_indices and channel accumulation. Common-grid validation
preserves physical equality and order. Per-operation axis selection/
noise-factor cache already avoids repeat searches, so reordering
globally not warranted. Scoped exact-selection and widths memo
prototypes compare complete records (Float64 values/masks and
metadata, not only rounded export). On 1k shared 5.5→5.4 ms
nearest, 9.8→10.0 AOV, 41.5→40.9 full integration; negligible
practical benefit. Mixed exact-axis width reuse only with explicit
byte bound; retain last-axis scratch when many distinct axes.
A 64×22,000 Float64 block is 10.74 MiB per matrix times live
scratch buffers; full 10k×22k Float64 is 1.64 GiB per polarization
per temporary. Reject full-dataset vectorization merely to accelerate
desktop benchmarks. Bounded per-observation conversion, scratch
reuse, compact result records/provenance merit study. Preserve
ordering, signed values, ties, masks, uncertainties and sequential
sums. Result rows borrow metadata, not spectra.

### S.5F GLS/window and S.5G scientific exports

[Matched S.4 source/grid configurations and per-run hashes](build/s5a/measurements/s4/).
Six matrix cases, three SALSA fresh runs; original matched
one-worker tagged Desktop benchmark verified peak index and
power on exact same serialized input per case. S.4 guards
unchanged (250 million sample-frequency evaluations; max 64
trials per block, target 262,144 cells). Times ms medians; combined
scan HWM increase maximum across runs in MiB, not nominal array size.

| Input n × trials | Weighting | Prepare | GLS | Both windows alone | Combined GLS/windows | FAP/levels | Rank | Peak increase MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128×1,000 | weighted | 0.3 | 5.9 | 3.8 | 6.3 | 1.9 | 0.6 | 0.0 |
| 1,000×10,000 | weighted | 1.6 | 467.8 | 265.3 | 509.1 | 2.2 | 5.7 | 2.7 |
| 3,600×10,000 | unweighted | 5.2 | 1777.4 | 980.3 | 2006.7 | 2.2 | 7.1 | 10.2 |
| 10,000×1,000 | weighted | 14.9 | 487.1 | 304.3 | 559.6 | 1.9 | 0.8 | 9.6 |
| 128×100,000 | unweighted | 0.3 | 432.9 | 263.1 | 495.4 | 5.2 | 40.0 | 1.5 |
| 1,000×100,000 | weighted | 1.5 | 4167.7 | 2656.9 | 4572.9 | 5.6 | 41.9 | 2.9 |

Preparation, grid construction, model fit/evaluation, phase fold
and FAP small next to trial scan.
[Stage profile 3,600×10,000 weighted](build/s5a/measurements/gls-stages-3600-10000.json):
instrumented combined 2.059 s; sine 207 ms, cosine 198,
phase reduction 136, weighted trig centering ordered sums 145,
ordinary windows 143, five covariance/normal ordered sums 360,
remaining _evaluate exclusive ~868 ms (array multiplies/temporary
creation, solve/status/validity). Overlap with other fitted model
calls exists; not additive uninstrumented timing. Ordered accumulation
on owned scratch, singularity thresholds and FAP cannot change.
GLS/window trig already reused when combined: 1k×100k combined
4.57 s vs 4.17+2.66 s separate; prefer combined caller path.
Plateau/gap ranking ~40–42 ms for 100k trials (not urgent; exact
tie/gap semantics required).

[Block-size pilot 1k×10k](build/s5a/measurements/gls-blocks-1000-10000.json),
[3.6k×10k weighted](build/s5a/measurements/gls-blocks-3600-10000.json).
Scoped constants only in audit process, max trials remains 64,
guard unchanged; power, status, ordinary and weighted window
arrays exactly equal across all tested blocks. Three samples each.
Weighted 1k: 32,768 cells/32 trials ~440 ms and 0.95 MiB max
incremental HWM vs 262,144/64 trials ~495 ms and 2.2 MiB.
Weighted 3.6k: 32,768/9 trials ~1.32 s and no new HWM over
baseline vs 262,144/64 trials ~1.934 s and up to 10.67 MiB.
65,536/18 trials ~1.669 s; 131,072/36 trials 1.768 s.
Above 262,144 little effect at 64 trial cap. Warm allocator
between runs; zero new HWM not zero scratch. Simultaneous phase,
cos/sin, centered cosine/sine and product/reduction buffers
mean several 8-byte matrices plus trial vectors; 262k single
block 2 MiB, measured ~10 MiB peak plausible. Smaller blocks
Pareto-promising on this host; retest fresh randomized/interleaved
blocks and concurrency, all 18 Astropy and direct Desktop cases
before choosing defaults. In-place scratch only when lifetime,
dtype, operation order permit. No approximate FFT, changed
norm/grid/FAP or summation.

Exports separate and often slower than interactive computation.
Exact byte comparison returned CSV text vs explicit file output
for each examined result ([S.3](build/s5a/measurements/spectral-repeat-1000-0.json),
[S.4](build/s5a/measurements/gls-blocks-1000-10000.json)).
1k shared nearest 5.5 ms compute vs output 1.05 MiB, returned
43.3/streamed 44.8 ms; local AOV output 1.12 MiB 43.5/46.7 ms.
10k S.3 near/physical curves ~10–12 MB; serialization ~0.4 s;
VI/FI/chi2 three outputs together ~21 MB. S.4 1k×10k prepared
0.626 MiB 26.3/27.6 ms; periodogram 1.157 MiB 46.5/49.4 ms;
ordinary/weighted windows 1.081/1.077 MiB and 42.0/43.3,
36.9/39.2 ms; ranked peaks/folded/model 22–30 ms.
3.6k×10k periodogram 2.44 MiB ~102 ms; folded 2.40 MiB
~100 ms. Provenance preamble contributes even for small scalar
results. Explicit file streaming avoids returned full text,
latency acceptable; further incremental provenance/chunked
encoding needs exact bytes/schema/destination/failure parity.
No default output paths or stripped provenance.

#### FITS distinct-file confirmation and lifecycle

The separate 10,000 **distinct physical paths** run used verified
copies of the 13 shared-axis synthetic templates (distinct occurrence
identities, duplicate timestamps intentional;
[10k input hashes](build/s5a/unique-fits/sha256.json)).
[Warm](build/s5a/measurements/fits-distinct32-10000-path.json):
6.331 s wall / 6.304 s CPU median, 566 MiB maximum RSS,
554 MiB live PSS. [Advisory eviction](build/s5a/measurements/fits-distinct32-10000-evict.json):
8.601 s / 7.300 s, 565 MiB max RSS, 553 MiB live PSS.
Cold page-cache storage adds measurable wait; evict is best effort,
not a guaranteed cold device. The primary warm ingestion budget
is missed even with one shared axis.

[Separate graph-free repeated native FITS loads](build/s5a/scripts/fits_lifecycle.py):
three independent 10k shared Float32 datasets returned maximum
553 MiB RSS, post-release 312/522/360 MiB. All dataset and
record weakrefs immediately dead; diagnostic GC 340 MiB,
allocator trim 170 MiB. [Mixed-32 10k](build/s5a/measurements/fits-lifecycle-mixed32-10000.json):
peak ~1,501 MiB, post-release 1,285/1,456/1,474 MiB with
all weakrefs dead, GC 1,459 MiB, trim 174 MiB.
[Shared result](build/s5a/measurements/fits-lifecycle-shared32-10000.json).
This is strong evidence of allocator high-water retention rather
than live scientific datasets; no claim of an unlimited-duration
leak-free worker. Ingestion and replacement need byte admission
based on peak plus worker resident history, not just live-array
counts. Do not install GC/trim in request handling. Test realistic
long-lived allocator behavior at S.5H.

Mixed spectral width/selection experiment
[corrected bounded pilot](build/s5a/measurements/spectral-repeat-3600-1.json):
3.6k mixed full native integration 488→453 ms median,
physical 134→124 ms (exact records). ~35/10 ms possible
benefit; limited benefit for other selections. The first mixed
profile attempted peak on incompatible grids and correctly raised
IncompatibleGridError; log preserved, repeated with the unsupported
operation omitted as in the primary matrix. This is an intentional
contract rejection, not a scientific discrepancy.

### Memory-oriented storage and session ownership

Retained samples dominate large FITS datasets; metadata overhead
is especially relevant on small-channel spectra. Axis exact
sharing and immutable borrowed views already work. Further
lossless metadata interning needs dataset-owned, byte-bounded
pools, collision/equality tests, exact header-card ordering and
special scalar/NaN/unit declaration handling. A compact design
must count logical numerical bytes, physical resident bytes,
private per-worker bytes, live temporary scratch and
post-disposal retained allocator arenas separately. Borrowing
read-only NumPy views may preserve arrays without copies;
mutating legacy consumers still require independent storage.
Do not replace dtype or derived Stokes arithmetic by implication.

[File-backed experiment](build/s5a/measurements/mmap.json)
and [cgroup repeat](build/s5a/measurements/mmap-cgroup.json),
a 10k×4×2,048 float32 immutable numerical layout (312.5 MiB,
not a full NativeSpectrum implementation, no shape change to
production). Read-only memmap creation ~0.2 ms, RSS 43 MiB;
deterministically random channel reads across all epochs took
121 ms and faulted 4,974 minor/109 major pages, raising RSS
to 358 MiB/PSS 350 MiB. Bytes read ~117 ms, same resident size,
random access 2.2 ms. Sequential reduction ~32 ms after warmup
for either layout, checksum same. Cgroup confirm: mapped random
access increased shared IDE cgroup file charge by ~328 MB
and file_mapped ~329 MB; reading whole bytes then added ~327 MB
anonymous charge while file cache remained. Cgroup readings include
other IDE processes, indicative not exclusive accounting.
mmap postpones residency and enables page-cache sharing, not
zero physical memory. Random access may fault virtually the
whole dataset. S.5D/H should evaluate an explicitly owned,
immutable backing with lifetime/close/unlink and authorization
at the application layer; preserve dtype/endian/alignment,
views/borrows and failure semantics. Shared physical pages vs
private copy accounting; file-backed cache still charged to
cgroup. No process-global dataset catalog or implicit cross-user
cache inside SALSA. Application owns admission, ownership,
per-user authorization, eviction, quotas and aggregate budgets.
Caller-controlled budgets may later provide explicit bounded
scratch and storage policy; never silently resample or exclude
observations to meet a limit.

### S.5H concurrent service and long-lived workers

[RAW/FITS baseline](build/s5a/measurements/concurrency-1.json),
[2 workers](build/s5a/measurements/concurrency-2.json),
[4](build/s5a/measurements/concurrency-4.json),
[8](build/s5a/measurements/concurrency-8.json);
[compact 4](build/s5a/measurements/concurrency-compact-4.json);
[native and nested extras](build/s5a/measurements/concurrency-extras.json).
Each bounded burst contains eight independent astronomy RAW
requests or 12 mixed (four RAW 30/40, eight FITS cubes);
sequential raw scan loop, one native thread except explicitly
noted. All request science digests match. Raw/FITS warmup uses
read-only prepared frozen resources and checks explicit readiness.
Table entries are one burst per configuration — not tail SLOs;
time/queue/service/end-to-end, per-process CPU/RSS/PSS/thread/FD
and fingerprints in JSON. Mixed peak sampled aggregate RSS
counts shared pages repeatedly; final aggregate PSS is a boundary
sample, not peak PSS. Times measured on shared workstation.

| Model | Workers | Same RAW req/s | Mixed req/s | Mixed peak agg RSS MiB | Mixed final PSS MiB |
|---|---:|---:|---:|---:|---:|
| sequential representative | 1 | 3.62 | 5.29 | 205 | 148 |
| threads | 2 | 4.54 | 7.22 | 256 | 184 |
| threads | 4 | 4.70 | 7.29 | 423 | 274 |
| threads | 8 | 4.92 | 7.35 | 416 | 316 |
| spawn | 2 | 6.85 | 8.26 | 383 | 270 |
| spawn | 4 | 12.46 | 14.88 | 752 | 522 |
| spawn | 8 | 19.84 | 16.15 | 1336 | 1018 |
| fork (independent init) | 2 | 7.15 | 8.94 | 373 | 262 |
| fork | 4 | 13.06 | 14.54 | 724 | 519 |
| fork | 8 | 18.92 | 15.87 | 1322 | 992 |
| preloaded fork | 2 | 7.27 | 8.58 | 504 | 328 |
| preloaded fork | 4 | 13.49 | 15.22 | 832 | 482 |
| preloaded fork | 8 | 17.77 | 14.68 | 1420 | 698 |
| compact threads | 4 | 4.81 | 7.15 | 208 | 178 |
| compact spawn | 4 | 12.50 | 15.34 | 671 | 520 |
| compact fork | 4 | 13.82 | 15.77 | 661 | 502 |

Separate bursts; between-run variation possible. Compact improves
peak strongly for thread workloads. Processes offer higher CPU
parallelism for RAW, but increasing worker count costs memory and
mixed throughput saturates earlier than same-case throughput.
Preloaded fork shares dependencies (PSS advantage at 8) but
requires proven single-threaded preparation and supported platform;
no production fork policy chosen. Four spawned workers with native
thread limit four yielded 13.61/14.58 RAW/mixed req/s versus
12.46/14.88 at one; no consistent mixed win. Four preloaded workers
with nested scan threads yielded 11.60/12.77 req/s and 996 MiB
peak aggregate RSS: no default nested parallelism recommended.
Missing IERS B or DE430 failed offline with expected resource
errors rather than silently downloading or switching ephemerides.

Additional bounded application-style S.3/S.4 request harness:
[script](build/s5a/scripts/server.py), shared 1,000×2,048
Float32 data, 1,000×10,000 weighted GLS with windows, nearest,
local AOV, AOT, full native integration, all variability statistics,
GLS, text export, small 128-spectrum FITS construction while old
dataset stays alive, malformed request and subsequent success.
30 requests per burst, ≤2×worker count outstanding; memory
admission estimates before launch, sampled process-tree RSS,
PSS, USS, FD and thread counts. Thread shared vs independent
datasets, independently spawned vs pre-fork immutable dataset.
No HTTP dependency, no shared server global introduced in SALSA;
process global variables are **benchmark harness only**.
Workers different data in independent case means separate
snapshots with identical scientific content, not per-request
duplicated matrices; pre-fork tests inherited immutable data with
copy-on-write effects, not shared mutable dataset objects.

| Model | Workers / ownership | Req/s | Mean CPU cores | Ready PSS MiB | Peak RSS / PSS / USS MiB |
|---|---|---:|---:|---:|---:|
| threads | 1 shared | 11.75 | 1.02 | 121 | 134 / 128 / 128 |
| threads | 2 shared | 15.49 | 1.36 | 121 | 139 / 132 / 132 |
| threads | 4 shared | 13.83 | 1.41 | 121 | 141 / 136 / 135 |
| threads | 8 shared | 12.40 | 1.62 | 121 | 152 / 146 / 146 |
| threads | 4 independent plus harness dataset | 14.32 | 1.44 | 278 | 302 / 297 / 297 |
| spawned | 2 independent | 17.55 | 1.56 | 246 | 305 / 255 / 235 |
| spawned | 4 independent | 19.29 | 1.76 | 446 | 562 / 457 / 435 |
| pre-fork | 2 shared | 17.85 | 1.55 | 127 | 354 / 184 / 99 |
| pre-fork | 4 shared | 19.48 | 1.77 | 131 | 572 / 241 / 157 |

[Shared 4](build/s5a/measurements/server-threads-4-0.json),
[independent 4 threads](build/s5a/measurements/server-threads-4-1.json),
[spawn 4](build/s5a/measurements/server-spawn-4-1.json),
[pre-fork 4](build/s5a/measurements/server-fork-4-0.json).
Example 4-thread shared service medians: nearest 22, AOV 15,
AOT 184, integration 264, variability 570, GLS 589 ms;
four spawned independently held snapshots 6.5/10.7/11.6/
41.9/160.3/482.2 ms. Thread overhead/concurrent Python iteration
can severely affect CPU-bound operations; eight shared threads
AOT 699 ms, integration 990, variability 1429, GLS 859 ms.
These are few samples, queue/end-to-end measured separately,
not representative p95s. Do not prescribe production pool size
from this benchmark. Separate interactive vs background request
admission to avoid a slow batch of GLS or ingestion jobs delaying
a near-neighbor curve. Mixed long-lived read-only vs replacement
semantics tested outside production paths; do not assume Python
thread safety for arbitrary shared writable adapters.

[60](build/s5a/measurements/lifecycle-60.json) and
[300](build/s5a/measurements/lifecycle-300.json) RAW/FITS
natural-GC sequences: 300 = 100 × 20-scan + 100 × 30-scan +
75 FITS + 25 malformed archive read errors, all successful
digests exact, failures recoverable, FD 3, zero tracked live
scientific weakrefs at every boundary. 60/300 peak RSS
203.6/203.8 MiB; maximum released 160.5/201.5, final
156.7/201.5, diagnostic GC 156.7/201.5, trim 148.8/150.7.
Measured 300-request service p95 (nearest-rank; enough for pilot
p95, not stable p99): RAW20 279 ms (median 267), RAW30 425
(median 409), FITS 12 ms (median 11.5, max 129); serial
service not end-to-end under load. No evidence of tracked live
object leak in these bounded runs. Allocator retention and
highwater depend on working set; further repeated mixed large
dataset concurrency, worker lifetime/failure and deployment
admission must be verified in S.5H.

### Absolute latency and illustrative capacity decisions

Provisional interactive and ordinary science budgets below apply
to loaded immutable data (not ingestion or serialization):
1,000 observations, 2,048 shared Float32 channels, all four
polarizations, exact native selection above (20 channels for
local/peak, [-2,4] physical interval, full native integration),
variability combined. GLS is scalar I, 1,000 prepared observations
×10,000 trials = 10 million evaluations, weighted and both
windows; up to 100m evaluations expensive/background. Ingestion
10k distinct-path 2,048 Float32 shared axis, metadata and
transactional replacement inclusive when noted; RAW60 optimized
sequential default/compact on warm frozen resources. Export is
additional work, not hidden in computation threshold.
Suggested concurrent server p95 **end-to-end** budgets assume
admission-controlled ≤4 active representative requests, prompt
interactive scheduling and separately queued ingestion/background;
include a bounded queue, CPU/service and result delivery
(application networking not measured). These are discussion
targets, not commitments or measured p95. Revisit on real hardware.

| Operation | Target / provisionally acceptable | Current representative control | Proposed server p95 end-to-end |
|---|---:|---:|---:|
| Nearest | 10 / 50 ms | 5.7 ms | 150 ms |
| AOV (local, physical, reference) | 30 / 100 ms | 9.9 / 13.0 / 9.7 ms | 250 ms |
| AOT | 50 / 150 ms | 9.5 ms | 250 ms |
| Peak | 50 / 150 ms | 29.8 ms | 350 ms |
| Integrated flux (full native) | 100 / 300 ms | 43.2 ms shared; 141 ms mixed | 750 ms |
| VI/FI/chi-square | 500 ms / 2 s | 157 ms | 2.5 s |
| GLS + both windows | 1 / 5 s | 0.51 s (10m), 4.57 s (100m expensive) | 3 s (10m) / 10 s (100m) |
| RAW 60 | 0.5 / 1.5 s | 0.83 s | 3 s background reduction |
| FITS 10k | 2 / 5 s | 6.33 s warm; 8.60 s evict; ~6.53 s warm template overlap | 10 s warm / 15 s cold or replacement |
| Scientific export | separately budget size | ~43 ms 1k curve; ~0.4 s 10k | 1 s 10k curve; longer size-based background export |

For 3.6k/10k observation cases above, use proportional work and
absolute measured times, not indiscriminately the 1k table.
Small datasets and nearest/local AOV/AOT already meet target.
Large full mixed integration and GLS scans can be expensive,
but avoid latency gains via large scratch. S.5D ingestion is the
largest target miss. Cold astronomy readiness is a worker startup
cost, separate from RAW service and resource failures.

**Capacity model (illustrative, not production worker limits).**
Data-owning sessions are not equivalent to active computations,
and references to a shared immutable dataset don't replicate its
payload. Use measured PSS/USS (rather than RSS multiplied by
user count) and separately count active data and temporary
resource overlap. Four spawned RAW request group ~0.51 GiB
boundary PSS (including coordinator/astronomy); measured
four spawned spectral group ~0.44 GiB ready/peak with four
1k snapshots, pre-fork group ~0.13 GiB ready, ~0.24 GiB peak
PSS (COW on activity). The following conservative illustrative
envelopes assume four fixed active slots, not a recommended
configuration: 0.6 GiB base/shared dependencies + coordinator,
0.5 GiB allocator retained reserve, 0.75 GiB for concurrent
active scratch and export (up to four RAW60 default incremental
~0.42 GiB, four observed GLS scratch <0.05 GiB, returned output
buffers/provenance plus reserve). OS/app/service reserve
max(2 GiB, 25% RAM). App-level per-idle-session metadata is
unmeasured and must come from reserve or separate measured terms.
Per retained 10k shared-axis Float32 budget 0.5 GiB
(~0.40 GiB graph + resident slack); mixed Float32 1.5 GiB
(~1.34 GiB graph + slack), including per-occurrence metadata
~0.09 GiB/dataset. Charge the same again for one replacement
overlap; charge additional overlap and work per concurrent ingestion.
Allocator reserve may be inadequate after mixed loads in every
worker (each observed ~1.4 GiB retained after disposal); in that
case use actual high-water/retained PSS budget per worker and
reduce the envelope accordingly. Never assume RSS drops on del.

| Total RAM GiB | OS/app reserve GiB | Remaining after fixed 1.85 GiB (GiB) | Independent 10k shared datasets + one extra replacement (memory-only) | Independent 10k mixed datasets + one extra replacement |
|---|---:|---:|---:|---:|
| 8 | 2 | 4.15 | 7 | 1 |
| 16 | 4 | 10.15 | 19 | 5 |
| 32 | 8 | 22.15 | 43 | 13 |
| 64 | 16 | 46.15 | 91 | 29 |

Formula floor((remaining – one overlap) / per-dataset physical
budget), not a universal user count, not a throughput guarantee.
Hundreds of idle references to one shared dataset differ from
hundreds of independent snapshots. A 10k mixed Float64 many-axis
dataset or multiple concurrent 10k replacements must be charged
more heavily and may be deliberately refused by application
admission. PSS omits some kernel/cache/cgroup charges; include
file-backed pages, temp volume, concurrent process trees and
reserve, and actual measurable allocator growth before deployment.
No production limits chosen; no swap/OOM stress tests.

### Optimization candidates and recommended decisions

Absolute matched current measurements where available, estimates
explicitly marked. Risk columns scientific/API or resource
ownership; complexity reflects preserving existing semantics.
Memory numbers are operation HWM/live or measured increments,
not hypothetical reclaim gains.

| Phase / target | Bottleneck and current wall/CPU | Current memory | Potential benefit / throughput | Risk / complexity / decision |
|---|---|---|---|---|
| B scan/scan_set LSR | 53–58 ms inclusive per 60 scans (+ repeated source transforms), RAW60 833/824 ms | 255 MiB default /159 compact full request | Measured 440+21,656 comparisons within tolerance; estimated remove ~50–80 ms and repeated objects; lower CPU cost not main memory win | Medium science (Float64 difference), low API if preserve metadata; medium complexity. **First authorized experiment**, require full downstream arrays/SSDDR gate. |
| C astronomy/BCPy time and station batching | ~112 ms correction /60, isolated CPU close to wall | ~150 MiB prepared process; correction inside RAW working set | Station reuse 96 ms; vector time 1 vs 18 ms; batched PINT/ephemeris exact components substantially fewer objects; cannot add savings | High scientific, medium ownership, high complexity; validate per scan position/time/diagnostics and branch edges. |
| C explicit DE430 owner | ~112 ms explicit vs resident ~74 ms /60, 240 opens | resident +2 FDs while active, mapped pages, cleanup observed | ~38 ms measured single worker; possible concurrent fewer lookups/opens; threads not faster in pilot | High lifecycle/ownership, high science if changed ephemeris. Worker-local and process-safe cleanup investigation. |
| D fits_spectrum/dataset metadata | 10k shared 6.46/6.42 s, distinct cold 8.60/7.30, header/time dominant | 554 MiB RSS warm; metadata graph ~94 MiB over payload | Estimate up to ~48 MiB equal strings and ~22 MiB card body opportunities; faster repeated parsing/cache only if bounded and exact | High metadata/UTC fidelity; preserve card order/value/comments, identities, validations. High priority after B/C. |
| D immutable native storage/replacement | mixed10k 7.07/7.00 s; 3.6k replacement 2.74/2.71 s | 1,515 MiB and 1,121 MiB replacement; mixed release can retain 1.47 GiB RSS | Borrowed adapter saves ~165 MiB at 3.6k; exact sharing already working. mmap shifts physical memory and paging; no promised savings. | High ownership/API, medium science dtype/order, high complexity. Bound overlap and avoid unnecessary writable copies; investigate metadata and allocator. |
| E spectral native selection/reductions | nearest 5.7 ms, AOV 10–13, AOT 9.5, 1k VI 157; 3.6k mixed integration 488 ms | 1k ≤0.6 MiB incremental warmed; 3.6k mixed dataset ~457 MiB payload | Exact selection additional cache negligible; mixed widths 488→453 ms measured. Bounded scratch/record compactness may help. No full N×channels matrices. | Medium science arithmetic/order/covariance, medium ownership; defer already-fast paths. |
| F time-series block/scratch | weighted 3.6k×10k combined 1.934 s pilot, 100m ~4.57 s | ~10.67 MiB max incremental HWM (3.6k block) | 32k-cell candidate 1.32 s exact outputs, no new HWM in warm pilot. Strong Pareto candidate; fresh-process/concurrent measurements needed. | High science for evaluation/sums/validity/FAP, low API if internal. Medium complexity. |
| F peak ranking | ~40–42 ms 100k trials | scalar/vector/trial outputs O(f), bounded | Estimate relatively small absolute improvement; not a capacity driver | High exact plateau/gap/tie risk compared to gain. Defer. |
| G scientific_exports provenance/stream | 1k curve ~43 ms; 10k curve ~0.4s | 1.05 MiB/10–12 MB text plus preamble and temporary copies | Explicit streaming same bytes ~45 ms at 1k; avoid returned text buffer and potentially stream provenance without duplication | Medium format/ownership risk, preserve bytes and destination failures. |
| H worker architecture | 4 spawned ~15 mixed RAW/FITS req/s; 8 ~16; 8 threads ~7 | 4 spawn 752 MiB agg RSS/522 PSS; 4 compact 671/520; FITS retained after release | Independent slots for expensive work, shared immutable datasets, bounded queues, explicit failure/release checks | High deployment variability, API/resource safety. No global cache or prod configuration; measure deployment-specific. |
| Future Astropy migration | Time/FK5/PINT/ephemeris costs above; cold import 102/176ms etc | Inclusive imports 39–66 MiB PSS, prepared RAW larger | No net removal benefit proven. Narrowing isolated paths first. | Very high scientific and migration complexity; independent authorization, outside automatic 1.0 scope. |

The recommended order is B → C → D → E → F → G → H, with
D (FITS ingestion and resident/overlap) the largest workload-level
memory/latency target and F (smaller bounded trial blocks) a
promising memory/CPU co-benefit. B is first because it has strong
numerical evidence and contained scope, not because percent
speedup on a small operation dominates capacity. Preserve the
permanent scientific constraint for all later gates.

### Preservation verification, artifacts and stopping gate

The complete accepted control was verified before and after measurements.
Both suites use current downstream source for non-regression and the
verified historical SSDDR staging checkout for frozen references.
Existing warnings and expected failures were not suppressed in test
results. No test/golden/production dependency file edited.

| Verification | Before | After |
|---|---|---|
| SALSA non-regression | [259 passed, 2 xfailed, 48 warnings, 86.72 s](build/s5a/before/current.log) | [259 passed, 2 xfailed, 48 warnings, 83.59 s](build/s5a/after/current.log) |
| Frozen historical regression | [22 passed, 31 warnings, 10.78 s](build/s5a/before/regression.log) | [22 passed, 31 warnings, 10.60 s](build/s5a/after/regression.log) |
| SSDDR selected compatibility | [298 passed, 1 skip, 12 deselected](build/s5a/before/ssddr.log) | [298 passed, 1 skip, 12 deselected](build/s5a/after/ssddr.log) |
| RT4SV++ Online analysis/binary/viewer | [42 passed](build/s5a/before/online.log) | [42 passed](build/s5a/after/online.log) |
| 868 array + 16 occurrence legacy comparison | [before](build/s5a/before/legacy.json) | [after, byte-identical to before/S.4](build/s5a/after/legacy.json) |
| S.3 36,578 identical-input Desktop numerical results | [before](build/s5a/before/s3.json) | [after, byte-identical report](build/s5a/after/s3.json) |
| S.4 18 independent Astropy and direct tagged Desktop cases | [before](build/s5a/before/s4.json) | [after, byte-identical report](build/s5a/after/s4.json) |

Combined SALSA 281 passed, two expected historical xfails per
run (RAW pair metadata and shared JSON destination).
SSDDR skip PowerShell 7 unavailable; same prior 12 deselected GUI/
async/model/older numerical comparison workflows; no claim of
full downstream migration. No unavailable mandatory scientific
reference. Direct tagged Desktop executable recaptured **18 cases,
126 tables into new audit output**; all hashes identical to
original S.4 staged capture. This is verification, not a regeneration
of reference files. [Integrity record](build/s5a/after/integrity.json)
verifies unchanged 129 tracked files other than AGENTS, exact
source/dependency SHA-256, historical input hashes, matched direct
capture hashes and byte-identical three comparison reports.
Sibling Git worktrees are clean.

[Aggregate timing summaries (min/median/max, CPU and wall)](build/s5a/summary.json);
[completion manifest](build/s5a/manifest.json) hashes artifacts,
scripts and fixture manifests; raw input and native configuration
hashes recorded in environment/workload artifacts. Resumable
runner [measure_more.sh](build/s5a/scripts/measure_more.sh) skips
completed checkpoints; initial S.3/S.4 and RAW/FITS concurrency
matrices use existing benchmark modules, additional fresh repetitions
via repeat_matrices.py; logs record each staged invocation.
Replays should use a new output directory/configuration (or restore
a checkpoint with matching hashes), not overwrite earlier controls.
Historical S.0/S.1 ignored artifacts not present in this checkout
are described by AGENTS historical measurements, not assumed
current; S.2/S.3/S.4 available preservation artifacts used directly.
No cross-host comparison interpreted as matched benchmark.
No exhaustive Cartesian/pressure matrix, production p95 guarantee,
Astropy replacement or optimized full BCPy pipeline is claimed.

**Verdict: S.5A complete, stop for maintainer review.** Recommended
next decision: separately authorize S.5B, scoped to the historical
invariant solar LSR/precession optimization and its full downstream
scientific/ownership regression and matched benchmark. No S.5B
implementation activated. S.5C–H, S.6–8 and longer-term Astropy
migration require separate gates. Only AGENTS.md changed among
tracked files; audit outputs/scripts live in ignored build/s5a.
No release, version bump, commit, push or sibling modifications.

## Phase S.5B — solar LSR and redundant precession optimization (10 December 2026)

### Scope and accepted reference

Maintainer explicitly authorized S.5B only. Primary scientific and
performance control is accepted S.4 production revision
`d2c531e51d8bee89ca95342446f0f5034b2390ad` (S.5A used exactly
that code); accepted S.5A documentation revision at entry
`9aaa3bba0650c5979826440f3616d27c9fb8e5a7` differs from S.4
only in AGENTS.md. Worktree initially clean. [Archived control source](build/s5b/control/ncu_salsa_rt4/).
SHA-256 of the two control files:
scan.py `e9077e43443396a1ae01dc83cc66c7fb0595193fdf3e4c19eed798a6c10306af`,
scan_set.py `72b44a8b8123d24a49e753a8280ee3e93235593008fecbbcfc182d395782b48e`.
The independently executable [historical reference](tests/regression/lsr_reference.py)
retains the original source equinox transformation and scalar
spherical projection operation order, extracted from these files;
SHA-256 `c1ad28256ad57eda079a4493efc58ad8f98003ffdeed0cf32cfecec86b188c6d`.
The original production scalar formula also remains for standalone Scan
calls, **not** used to generate the optimized path's expectations.

Before editing production, verified all 431 S.5A artifact hashes,
all constituent FITS fixture hashes and every S.4 production/dependency
hash in the S.5A environment. [Fresh original experiment](build/s5b/before/lsr.json)
reproduced the 440 historical results, 2,707 directions × eight
epochs (21,656 comparisons) and their difference statistics exactly
(excluding timings/resources). Original S.5A artifacts not rewritten.
The audit uses the Phase 2 checksummed offline archive and astronomy
resources and the staged historical SSDDR checkout from S.2.

### Implementation and ownership

The historical convention remains **20 km/s, apex RA 18h, Dec +30°,
FK5 equinox B1900** (not FK4, not a standard modern LSRK vector).
Derive the apex in FK5 J2000 with the same explicit Astropy
Besselian/Julian time formats as S.5A. Store the resulting
20 × Cartesian direction as an immutable tuple of three binary64
Python floats, derived at first RAW projection, not hardcoded from
rounded diagnostic values. The dot product operates in NumPy Float64:

```
V_solar,J2000 = 20 * Cartesian(FK5(B1900, 18h, +30°) -> FK5 J2000)
V_lsr = dot(V_solar,J2000, Cartesian(first RAW pointing in FK5 J2000))
Vdop = baryvel + lsrvel
```

Implementation [fixed vector and projection](ncu_salsa_rt4/_solar_lsr.py),
[observation dispatch](ncu_salsa_rt4/scan_set.py),
[scan velocity path](ncu_salsa_rt4/scan.py).
A small lock protects first derivation and immutable tuple publication;
only the fixed physical vector is cached, not source coordinates,
epochs or observations. No resource downloads, IERS queries or
ephemeris opens for the fixed projection. Package/FITS-only imports
do not load the RAW helper. RAW-only import does not initialize the
vector. Concurrent independent observations share only that constant;
each computes its own projection before entering scan processing.
A supported single-threaded pre-fork worker inherits either the
immutable vector or its uninitialized state; no active-handle or
mutable observation cache. No new arrays proportional to scan count;
the projection scalar is passed by value/reference to the existing
scan dispatch (the threaded map already held per-scan argument
references). No additional persistent per-observation numerical storage.
Re-entering either existing proceed_scans method recomputes once from
the current source_J2000 rather than reusing a stale projection.

Only transformations used **solely** for solar LSR are removed:
per-scan source FK5 precession, per-scan apex construction and
precession to J-year, and spherical projection. Initial settings still
construct first RAW pointing FK5 J2000, first-epoch frame_now,
source_JNOW, l_ga and Galactic metadata and sexagesimal fields
exactly as before. Scan timestamp/pointing attributes and barycentric
arguments retain their existing values and ownership.

The public Scan.doppset five-argument signature and historical
standalone behavior remain unchanged. Internal Scan._doppset_with_lsr
feeds the scalar into the common velocity calculation; the rest
matching and Doppler rotation calls keep their order. The private
ScanSet._process_single_scan retains its positional arity and final
index (used by SSDDR instrumentation); internal observation
calls pass the scalar in the former source argument slot, while
a direct caller supplying the original SkyCoord takes the old
per-scan coordinate path. No public scientific API change.
The regression capture hook now observes the shared
_Scan__correct_doppler_shift stage rather than only doppset,
capturing the same numerical arrays for both paths.
Except for selection of the invariant LSR scalar, barycorrpy
call, epoch=2000, each scan's own RA×15/DEC and UTC Time,
station coordinates, DE430/IERS/leap configuration, subsequent
Vdop addition, tuning, ACF/FFT and pair arithmetic unchanged.
No S.5C batching or resident kernels.

### Numerical and discrete preservation

[New automated cases](tests/regression/test_solar_lsr.py) use the
independent reference, all 15 historical observations (440 scans),
dense S.5A direction mesh, eight epochs 1900–2100, poles,
wrap boundaries, apex/anti-apex/near-zero, signed-zero
declination. Test intentionally changes per-scan nominal pointing
(including duplicate timestamps): one projection of first RAW
pointing while each barycentric call receives its own precise
two-part UTC JD, distinct pointing and unchanged site/epoch,
in both sequential and threaded paths. Eight simultaneous first
projections for different sources initialize the vector exactly
once. Standalone historical formula matches reference. The existing
explicit epoch format test now checks cold and reused fixed vector
and required metadata equinox construction counts rather than
require eliminated per-scan operations. It does not relax
the historical numerical tolerance.

[Independent production comparison](build/s5b/measurements/synthetic-lsr.json)
and [full archived-control comparison](build/s5b/measurements/).
All differences tested against the unmodified 1e-9 km/s
absolute tolerance (no relative test near zero). S.5A used
20 × (unit vector dot source); S.5B represents the 20 km/s
Cartesian velocity explicitly as requested, so last-bit rounding
of the multiplication may differ; new production candidate
verified separately.

| Population | Evaluations | Bitwise identical / non-bitwise compliant | Max absolute km/s | RMS km/s | median / p95 / p99 absolute km/s | Max m/s |
|---|---:|---:|---:|---:|---:|---:|
| Historical 15 archives | 440 | 84 / 356 | 1.4211e-14 | 4.6945e-15 | 3.5527e-15 / 8.8818e-15 / 1.0658e-14 | 1.4211e-11 |
| Synthetic 2,707 × 8 epochs | 21,656 | 4,348 / 17,308 | 2.5868e-14 | 4.7713e-15 | 3.1086e-15 / 1.0658e-14 / 1.4211e-14 | 2.5868e-11 |

Candidate within-observation variation zero for every historical
observation; historical maximum range 2.310e-14 km/s.
Candidate fixed direction range zero across synthetic epochs,
historical maximum 4.108e-14 km/s. No scientific interpretation
changed; differences due to operation order and rotation rounding.
No claim of independently improved absolute LSR accuracy.

End-to-end audit [runner](build/s5b/scripts/compare_raw.py)
uses archived S.4 in independent subprocesses, verifies archive
hashes and captures **every scan's** corrected/windowed/rotated ACF,
entire FFT and selected half, in addition to all legacy stage fields
and calibrated/pair products (original frozen capture had
representative stage indices). New control arrays in ignored
build/s5b/control-arrays are comparison evidence only, not
replacement goldens. Sequential optimized default for all 15
observations; additional scalar default on four frozen archives
and both modes in compact/sequential, default/threaded and
compact/threaded: 43 candidate variants. Threaded capture compares
complete per-scan metadata and final/pair products without
the sequential stage hooks; full stage capture for both ACF
modes and compact/default sequential. All arrays meet the unchanged
quantity-specific tolerances and exact discrete/invalid-mask checks.

**Only two fields differ bitwise** across these variants:
scan_lsrvel and scan_Vdop, each max 1.4211e-14 km/s.
All other fields bitwise identical, including scan_baryvel, fsky,
f_IF, fvideo, signed sideband/FFT-half selection, integer
kanalf/kanalv, q, fc, fr (negative phase sign and intentional +1),
v1024f/v1024v, parsed/corrected/windowed ACF, rotated complex
FFT input and Hermitian mirror, full FFT, selected half,
calibrated mK spectra, K adjacent pairs, observation/scan times,
source coordinate fields and frozen SSDDR baseline/fold/stack
arrays and axes. Numerical difference after Vdop is **zero** on
verified cases. Nine focused comparisons surrounding zero video
frequency and positive/negative integer channel thresholds
(one representable value on either side, plus exact threshold)
preserve sign, mirrored channel indices and selected FFT output;
the separate existing closed-form FFT test covers positive,
negative and zero sideband. No discrete branch difference
observed on verified inputs; no changed tolerance or reference.

The 868-array legacy fingerprint report compares against S.5A:
852 array hashes identical, 16 non-bitwise arrays (LSR and
Vdop for eight frozen observation/mode combinations) pass
existing numeric reference checks; all 16 native-record occurrences
bitwise identical. [Candidate report](build/s5b/after/legacy.json).
S.3 identical-input comparison and S.4 independent/direct
Desktop parity reports are byte-identical to S.4.

### First-use ownership investigation (material qualification)

The first natural-GC matched 30-scan frequency-switch default
request exposed a timing-sensitive **pre-existing Astropy
first-UTC-conversion traceback cycle**. It retained the ScanSet,
30 Scan and 15 MergedScan weakrefs (46) at the first discard in
the optimized path, versus zero at that sample in S.4. The
next request naturally released all tracked objects; its RSS
high-water was temporarily higher because the first graph
was still allocated. This is not a new cache or a new cycle;
removing per-scan coordinate allocations changes natural
GC collection timing. Investigated before continuing to accept
any speed/memory claim.

[Diagnostic referrer census](build/s5b/measurements/retention-cold.json):
with GC suspended **only in an isolated diagnostic**, both
S.4 and S.5B retain exactly 46 objects and two failed Astropy
Time format probe traceback paths each. The traceback path is
LeapSeconds.from_erfa -> auto_open -> update_leap_seconds ->
_check_leapsec -> _set_scale -> JDUTC_to_JDTDB -> BCPy ->
get_BC_vel -> existing scan velocity call. The dependency path
exists in the control; does not involve the new vector helper.
After releasing diagnostic frame references and collecting,
both have zero tracked live objects. The ordinary unsuspended
cold candidate reproduced the delay; suspended GC never used
in production or normal benchmarks.

[Existing explicit offline initializer comparison](build/s5b/measurements/retention-explicit.json):
both versions initialize with existing checksum-verified resources
and the established first UTC check outside request handling.
Two 30-scan default requests in each version showed zero live
weakrefs at every discard, identical first/second HWM about
195.5/195.6 MiB, initializer wall ~0.56/0.57 s. No resource
contract change. Preserve automatic initialization compatibility,
report the transient cold memory penalty, and use the established
explicit initialization for server worker readiness when applicable.
Do not trigger new time conversions, change barycorrpy/leap
handling, force GC/trim or manufacture allocations in the
projection merely to alter the collection cadence. Long-lived
natural-GC measurements below are the further gate for retained
resource behavior.

### Matched constructor performance and memory

[Matched launcher](build/s5b/scripts/matched.py),
[benchmark configuration](build/s5b/benchmark-environment.json).
Same i7-13650HX reference workstation, CPython 3.11.18,
installed dependency stack and checksummed archive/astronomy
bytes; CPU affinity fixed to logical CPU 0 for both builds,
all native numerical thread limits one. Pre-read archive pages;
reference_astronomy prepares frozen resources outside measured
span. Different fresh process per role/case/mode/repetition.
Five alternating control/candidate worker pairs per
20/30/40/60-scan default and compact workload (80 workers,
160 measured constructors). Each worker measures first load
after preparation, discard, then subsequent load with warmed
fixed vector/astronomy state and natural collection. No test
or independent benchmark running simultaneously. Raw timings
below are uninstrumented medians in ms, not comparisons to
different hosts or historical benchmark timings. Two separately
instrumented worker pairs per configuration measure stage
counts and inclusive/exclusive spans, not comparable to
uninstrumented constructor timings.

| Scans/mode | First wall S.4 → B | First CPU S.4 → B | Subsequent wall S.4 → B | Subsequent CPU S.4 → B | Subsequent wall ms saved |
|---|---:|---:|---:|---:|---:|
| 20 default | 278.3 → 249.6 | 272.9 → 246.2 | 270.6 → 242.7 | 269.5 → 240.6 | 27.9 |
| 20 compact | 268.7 → 238.7 | 267.5 → 237.3 | 263.2 → 232.4 | 261.2 → 231.5 | 30.8 |
| 30 default | 436.8 → 380.7 | 430.3 → 374.9 | 413.7 → 374.0 | 412.1 → 371.5 | 39.7 |
| 30 compact | 412.4 → 366.4 | 406.0 → 365.1 | 403.3 → 356.8 | 397.9 → 353.1 | 46.5 |
| 40 default (on-off) | 561.2 → 498.8 | 556.6 → 496.8 | 553.2 → 492.8 | 550.5 → 486.4 | 60.4 |
| 40 compact (on-off) | 540.9 → 480.0 | 535.6 → 478.3 | 538.5 → 479.8 | 531.9 → 473.3 | 58.7 |
| 60 default | 865.3 → 756.7 | 862.2 → 749.3 | 843.2 → 747.8 | 835.0 → 740.8 | 95.4 |
| 60 compact | 819.9 → 736.5 | 812.6 → 729.2 | 819.0 → 722.0 | 811.3 → 717.0 | 97.0 |

Warm 60-scan reduction saves ~95–97 ms wall, still above
the provisional 500 ms target but below 1.5 s acceptable
budget; extraction and barycentric work remain. Improvement
quantified in absolute terms; no percentage acceptance rule.
Full wall/CPU min/median/max and process metrics in the
[summary](build/s5b/summary.json) and per-worker artifacts.

First measured baseline after fixture preparation approximately
150 MiB RSS. Table below subsequent median RSS high-water/live
(equal at measured constructor boundaries), PSS, USS, and
post-discard RSS in MiB. All tracked arrays and Python parsed
lists unchanged exactly in payload size; default vs compact
is the pre-existing mode distinction. Sampled PSS/USS are
not high-water values, allocator retention is not a live leak.

| Scans/mode | Peak/live RSS S.4 → B | Live PSS S.4 → B | Live USS S.4 → B | Released RSS S.4 → B | Retained NumPy / parsed lists MiB (both) |
|---|---:|---:|---:|---:|---:|
| 20 default | 180.8 → 180.7 | 167.1 → 167.1 | 161.2 → 161.1 | 160.7 → 158.0 | 25.0 / 10.0 |
| 20 compact | 152.8 → 152.7 | 139.1 → 139.0 | 133.2 → 133.1 | 152.8 → 152.7 | 5.0 / 0 |
| 30 default (cold-cycle overlap) | 199.6 → 256.1 | 186.0 → 242.5 | 180.0 → 236.6 | 161.1 → 205.2 | 37.5 / 15.0 |
| 30 compact | 152.9 → 152.7 | 139.3 → 139.1 | 133.3 → 133.1 | 152.9 → 152.7 | 7.5 / 0 |
| 40 default | 218.4 → 218.4 | 204.8 → 204.7 | 198.9 → 198.8 | 163.5 → 165.4 | 50.0 / 20.0 |
| 40 compact | 154.6 → 154.7 | 141.0 → 141.1 | 135.1 → 135.1 | 154.6 → 154.7 | 10.0 / 0 |
| 60 default | 256.1 → 256.0 | 242.5 → 242.5 | 236.5 → 236.5 | 171.0 → 169.3 | 75.1 / 30.1 |
| 60 compact | 160.0 → 159.9 | 146.3 → 146.2 | 140.4 → 140.2 | 160.0 → 159.9 | 15.1 / 0 |

30 default first peak 199.4 → 199.3 MiB, first discard
158.9 → 199.3 MiB; candidate had 46 live weakrefs after
cold discard and zero after subsequent discard for all five
workers, as investigated above. Other six case/mode positions
and 30 compact discard had zero tracked objects. This
~56.5 MiB transient subsequent HWM increase must not be
hidden by aggregating with other cases. The explicit initializer
comparison eliminates the overlap without touching production.
No retained buffer change; fixed vector memory is a constant
three-float tuple + lock (not multiplied per scan/observation).
All measured constructor arrays and parsed-list sizes
are recorded, along with Python container size estimates,
process descriptors and map counts. Source allocation effects
are primarily fewer transient coordinate/time objects, not
retained spectra.

#### Coordinate work removed — actual construction counts

Two scoped profile repetitions per case/mode, instrumented on
the same host/affinity. The first source transform and Galactic
transform remain; all per-scan source/apex transforms disappear
on the normal observation path. The counts include Astropy's
internal constructions within tracked spans, not only explicitly
written constructor calls. Time includes raw timestamp
construction and any first-use library work.

| Warm scans | Time constructors S.4 → B | FK5 constructors | SkyCoord constructors | Source FK5 transforms | Solar apex transforms | Historical LSR calls | Observation projection calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 82 → 22 | 166 → 6 | 63 → 3 | 21 → 1 | 20 → 0 | 20 → 0 | 0 → 1 |
| 30 | 122 → 32 | 246 → 6 | 93 → 3 | 31 → 1 | 30 → 0 | 30 → 0 | 0 → 1 |
| 40 | 162 → 42 | 326 → 6 | 123 → 3 | 41 → 1 | 40 → 0 | 40 → 0 | 0 → 1 |
| 60 | 242 → 62 | 486 → 6 | 183 → 3 | 61 → 1 | 60 → 0 | 60 → 0 | 0 → 1 |

Cold 60 first request: 245 → 67 Time, 486 → 11 FK5,
183 → 5 SkyCoord; 1 source/1 apex transform instead of 61/60.
On all four cold inputs, the candidate performs exactly one
vector derivation and one observation projection, and
subsequent requests use the immutable vector cache. A
60-scan default warm example removes 180 Time, 480 FK5,
180 SkyCoord constructions, 60 historical solar projections
and 120 redundant FK5 transformations. No repeated LSR
work merely relocated into another stage.

[60 control profile](build/s5b/measurements/matched-profile-large-default-control-0.json),
[60 candidate profile](build/s5b/measurements/matched-profile-large-default-candidate-0.json).
Default mode, two-profile median wall/CPU ms:

| Instrumented span | Control warm wall / CPU | Candidate warm wall / CPU |
|---|---:|---:|
| Source FK5 transformations (incl first public epoch) | 37.26 / 37.04 | 0.74 / 0.73 |
| Solar apex transformation | 36.37 / 36.12 | 0 / 0 |
| Historical LSR evaluation | 85.15 / 84.24 | 0 / 0 |
| FK5 construction | 21.10 / 20.72 | 0.30 / 0.30 |
| SkyCoord construction | 23.94 / 23.57 | 0.69 / 0.68 |
| Time construction | 19.07 / 19.00 | 6.65 / 6.61 |
| Observation-local projection | 0 / 0 | 0.17 / 0.17 |
| Per-scan astronomical correction (inclusive LSR for S.4) | 271.56 / 267.48 | 176.95 / 174.82 |
| Required observation metadata coordinate setup | 2.47 / 2.45 | 2.54 / 2.53 |

Cold candidate solar derivation (fixed vector access includes
lock, both explicit equinox constructions, transform and Cartesian
capture) 1.63/1.62 ms; entire projection 1.79/1.78 ms
(includes derivation), apex transform child ~0.89 ms.
Warm fixed vector access a few microseconds.
Counts and all wall/CPU spans (including exclusive of tracked
children) are recorded per case/mode in profile JSON.
Spans overlap: historical LSR includes apex and frame/time
construction, scan astronomy includes historical LSR, observation
metadata includes first source transform, projection includes
cold fixed-vector initialization. Do not add overlapping spans
or infer measured savings from their sums. Timers and
classification instrumentation inflate stage costs; use the
uninstrumented matched constructors for absolute latency.

### Matched concurrent requests and worker lifecycle

[Concurrent replay driver](build/s5b/scripts/concurrent.sh).
Same archived control and candidate with frozen prepared
offline read-only cache; four distinct physical P cores
(logical CPU 0,2,4,6), one native numerical thread, sequential
scans inside each request. Sequential, four request threads,
four independently spawned processes, four independent
fork workers, and supported single-threaded preloaded fork.
Both memory modes, two eight-request same-RAW bursts and
two twelve-request mixed bursts (four 30/40 RAW + eight FITS).
Aggregate CPU seconds per burst and PSS at boundaries,
sampled aggregate peak RSS (shared pages counted per process).
No change to worker configuration in production.
These are brief capacity pilots, not server latency SLOs;
host/drift and scheduler variation matter. Each version
verified its own exact payload fingerprint across workers
and request order; control/candidate numerical equivalence
separately established above.

| Mode / workers | Same RAW req/s S.4 → B | Mixed req/s | Same/mixed aggregate CPU seconds S.4 → B | Mixed max RSS MiB | Mixed boundary PSS MiB |
|---|---:|---:|---:|---:|---:|
| default sequential | 2.57 → 4.26 | 4.00 → 6.54 | 3.11/3.00 → 1.87/1.84 | 223 → 206 | 144 → 149 |
| default threads 4 | 5.25 → 6.42 | 7.88 → 9.93 | 2.49/2.45 → 2.17/2.15 | 396 → 396 | 255 → 267 |
| default spawn 4 | 12.24 → 12.78 | 13.82 → 16.75 | 2.37/2.42 → 2.08/2.22 | 738 → 712 | 522 → 508 |
| default fork 4 | 13.05 → 12.42 | 14.56 → 15.85 | 2.30/2.42 → 2.02/2.17 | 703 → 742 | 499 → 544 |
| default preloaded 4 | 12.79 → 11.53 | 14.18 → 17.77 | 2.26/2.49 → 2.00/2.24 | 827 → 861 | 487 → 505 |
| compact sequential | 3.85 → 4.39 | 5.98 → 6.74 | 2.06/1.99 → 1.82/1.78 | 175 → 169 | 132 → 132 |
| compact threads 4 | 5.37 → 6.52 | 8.50 → 10.16 | 2.46/2.33 → 2.15/2.11 | 215 → 210 | 193 → 182 |
| compact spawn 4 | 12.22 → 14.96 | 17.31 → 19.32 | 2.22/2.36 → 1.98/2.12 | 670 → 673 | 518 → 519 |
| compact fork 4 | 12.15 → 12.76 | 16.35 → 19.75 | 2.26/2.33 → 1.98/2.11 | 664 → 664 | 501 → 490 |
| compact preloaded 4 | 13.47 → 16.13 | 14.51 → 18.88 | 2.20/2.46 → 1.95/2.16 | 786 → 795 | 484 → 505 |

[Default control](build/s5b/measurements/concurrent-default-control-matrix-4.json),
[default candidate](build/s5b/measurements/concurrent-default-candidate-matrix-4.json),
[compact control](build/s5b/measurements/concurrent-compact-control-matrix-4.json),
[compact candidate](build/s5b/measurements/concurrent-compact-candidate-matrix-4.json).
Throughput and CPU are medians of two waves; RSS maximum
across waves; PSS median at sampled boundaries. CPU work
fell in every measured same/mixed case. Client-visible
throughput does not improve uniformly (default fork/preload
same-RAW waves are a counterexample); data do not justify
new server pool defaults. Some process memory samples
higher/lower due to allocator/scheduling and shared pages.
Compact mode retains its capacity advantage. Separate
natural-GC lifecycle probes distinguish process resident
history from live scientific objects; zero new global
observation cache.

Natural-GC lifecycle replay, both memory modes and both builds:
60 requests (20 RAW20, 20 RAW30, 15 FITS, five expected
malformed archive errors); 300 (100/100/75/25).
Service wall is sum of measured request spans; CLI CPU
is GNU time user+system seconds of the full benchmark
process tree, including preparation, warmup baseline and
diagnostics, not pure service CPU. Peak and final RSS MiB.

| Mode / request count | Service wall seconds S.4 → B | CLI CPU seconds | Peak RSS MiB | Final post-discard RSS MiB | Max live tracked refs |
|---|---:|---:|---:|---:|---:|
| default 60 | 13.85 → 12.43 | 17.47 → 15.91 | 204.3 → 204.4 | 156.6 → 160.4 | 0 → 0 |
| compact 60 | 13.49 → 11.98 | 17.04 → 15.50 | 180.3 → 176.6 | 152.3 → 152.9 | 0 → 0 |
| default 300 | 67.18 → 60.53 | 70.69 → 63.63 | 204.4 → 204.1 | 201.5 → 201.2 | 0 → 0 |
| compact 300 | 66.47 → 59.04 | 69.89 → 62.18 | 180.3 → 180.4 | 153.4 → 153.8 | 0 → 0 |

[Default 300 control](build/s5b/measurements/concurrent-default-control-lifecycle-300.json),
[candidate](build/s5b/measurements/concurrent-default-candidate-lifecycle-300.json);
[compact 300 control](build/s5b/measurements/concurrent-compact-control-lifecycle-300.json),
[candidate](build/s5b/measurements/concurrent-compact-candidate-lifecycle-300.json).
All 55/275 successful requests match their respective
role fingerprint exactly; all five/25 failed requests recover,
every request boundary has three FDs, extraction/temp cleanup
assertions pass, zero tracked scientific weakrefs before any
diagnostic collection. No new persistent graph retention in
the 60/300 request workloads. Final post-discard RSS not
necessarily returned to startup due to allocator arenas:
default 300 post-run diagnostic trim ~150.8/150.4 MiB.
GC/trim diagnostics only after whole sequence, never during
normal requests or production. The cold first-UTC cycle
qualification above is separate: real delayed release in one
automatic cold input, already present as a dependency cycle
in S.4, eliminated by the existing explicit worker initializer.
Do not claim that the optimization uniformly reduces peak RSS;
its demonstrated benefits are computing fewer objects and
lower CPU cost at essentially unchanged retained payload and
stable measured long-lived behavior.

### Complete preservation gate and integrity

[Suite driver](build/s5b/scripts/verify.sh). All final suites
run against final source (including preserving historical
NumPy Float64 scalar type for lsrvel), with existing S.4/S.5A
references and pinned historic SSDDR fixtures. Initial development
test failures diagnosed and test-only assertions corrected:
a spherical separation of independently constructed identical
RA/Dec objects need not be exactly zero (compare actual RA/Dec
directly); duplicate scan UTC timestamps cannot be used as unique
keys for the variable-pointing argument probe (compare full
occurrence multiset). No changed science tolerance.
Preliminary measurements are labelled under
build/s5b/pretype-pilot; final matched samples use the final
NumPy Float64 result type. Final benchmark aborted/resumed
at completed checkpoints for first-use ownership diagnosis
without changing measured source. Original historical
goldens remain read-only.

| Verification | Final result |
|---|---|
| SALSA non-regression | [259 passed, 2 xfailed, 48 warnings, 86.12 s](build/s5b/after/current.log) |
| Frozen historical and new LSR regression | [60 passed, 73 warnings, 36.99 s](build/s5b/after/regression.log) |
| Historical arrays and native occurrences | [868 arrays, 852 exact; 16 tolerance-compliant LSR/Vdop; 16 exact native records](build/s5b/after/integrity.json) |
| S.3 36,578 identical-input numerical values | [Byte-identical comparison report](build/s5b/after/s3.json) |
| S.4 all 18 independent Astropy/direct Desktop cases | [Byte-identical comparison report](build/s5b/after/s4.json), 126 fresh tagged capture hashes exact |
| SSDDR selected unit/integration incl actual archives and overlapping observations | [298 passed, 1 skipped, 12 deselected, 70 warnings](build/s5b/after/ssddr.log) |
| RT4SV++ Online analysis/binary/viewer | [42 passed](build/s5b/after/online.log) |

Combined SALSA **319 passed, two expected historical xfails**
(RAW pairing metadata and shared JSON destination); +38
new LSR regression cases. Existing optimized ACF warnings,
no new science failures. PowerShell 7 unavailable for
SSDDR Windows verification; 12 prior excluded GUI/async/model
and older numerical-comparison workflows intentionally not
claimed. No missing mandatory reference. Package/FITS-only
imports, RAW-only lazy constant, automatic and explicit offline
initialization/read-only cache, recovery, spawn and preload,
threaded mode and compact behavior covered. Fresh direct
tagged executable ran 18 cases into new ignored output;
126 tables match pinned S.4 hashes, not a historical
reference regeneration.

[Final integrity](build/s5b/after/integrity.json),
[reverification log](build/s5b/after/integrity-final.log):
21 frozen input hashes, all 15 original RAW archives,
12 historical NPZs, four decompressed astronomy snapshots,
verified DE430, 55 tagged Desktop source files,
S.2/S.3/S.4/S.5A artifacts (159/35/270/431),
three S.5A fixture manifests and 10,781 individual FITS
fixture hashes all match. No unavailable S.2–S.5A manifest
artifacts. 124 other tracked files including pyproject.toml
unchanged from entry; only scope-appropriate RAW source,
tests and this documentation differ, plus new helper
and reference/test files. Sibling worktrees remain clean.
[Summary](build/s5b/summary.json) includes all min/median/max
constructor wall and CPU, RSS/PSS/USS, stage counts and
timings, concurrency/lifecycle and numerical summaries.
[Manifest](build/s5b/manifest.json) hashes final source,
dependency declaration, historical control and 543 audit
artifacts. Preserve S.5A directory unchanged.

### Remaining Astropy scope and S.5C prerequisites

S.5B keeps Astropy mandatory: FITS UTC/MJD parsing, RAW
UTC/JD/MJD/decimalyear, required source J2000→initial JNOW
and Galactic metadata, one-time historical solar vector
derivation and standalone Scan compatibility, explicit
astronomy resource readiness/coverage/UTC scale handling,
barycorrpy's Time, EarthLocation, FK5/ERFA/IERS and JPL
ephemeris dependencies all remain. No dependency changes.
S.3/S.4 pure NumPy analysis remains isolated.

S.5C needs separate authorization and must retain each
scan's own UTC two-part JD and actual nominal pointing,
historical epoch/site and relativistic/gravitational/Shapiro
terms, distinct UT1 merge and PINT interpolation/endpoint
behavior, pinned DE430 checksum and explicit/automatic
readiness. Validate any vectorized time/station/ephemeris
intermediate against original per-scan correction; never
constant-approximate or temporally interpolate barycentric
velocities. Worker-local SPK ownership and explicit close/
map/FD lifecycle under threads/spawn/single-threaded preload
need evidence; no resident handle introduced here. The
existing first-use Astropy traceback-cycle observation is
an ownership consideration for future separately authorized
astronomy lifecycle work, not permission to change it now.
Retain the S.4 frozen references, S.5A and S.5B exact/tolerance
comparisons, full RAW/SSDDR boundary and discrete branch
checks, matched default/compact constructor and concurrent
memory/CPU comparisons. No new global observation store
or production worker setting.

**Verdict: S.5B implemented and verified, with the documented
transient automatic cold-start memory qualification; stop
for maintainer review.** Invariant solar projection replaces
per-scan transformations, required public coordinates and
standalone semantics preserved, no branch differences on
verified inputs, all scientific regression gates pass, no
new persistent memory retention observed in matched 60/300
sequences. Warm 60-scan absolute savings ~95–97 ms; compiled
backend, barycentric batching, DE430 lifetime changes, FITS/
spectral/GLS/export optimization, dependency removal and
downstream migration remain outside scope. Recommended next
decision is S.5C authorization only after acceptance of S.5B.
No version bump, commit, push or release.

## Phase S.5C — barycentric correction, batching and DE430 ownership (11 December 2026)

### Scope and controls

Maintainer authorized S.5C only. Immediate scientific/performance control:
accepted S.5B revision `4a949a646dde251cec0f2093efa2f26bcb7aa835`,
initial clean worktree; [archived package and dependency declaration](build/s5c/control/).
Independent S.4 control remains `d2c531e51d8bee89ca95342446f0f5034b2390ad`
([previous archived source](build/s5b/control/)), with the frozen
Phase 2 reference arrays and the separately accepted S.5B solar-LSR
rounding qualification. No reference regeneration. The
[preflight](build/s5c/before/preflight.json) checked S.5B's nine source
hashes, 543 artifacts, S.5A's 431 artifacts plus three fixture manifests,
10,781 individual FITS fixture hashes, S.2/S.3/S.4's 159/35/270 artifacts,
55 tagged Desktop sources, the 21 frozen inputs, 15 RAW archives,
12 NPZs and all five verified astronomy resources. S.0/S.0.1/S.1
unavailable ignored artifacts remain as previously documented. Dependency
versions and the available recorded dependency/source hashes matched;
pinned barycorrpy 0.5.0 commit
`3251953265fe65344a8fa3e4e8ee374ce883a955`, Astropy 7.2.0,
NumPy 2.4.2, jplephem 2.24, PyERFA 2.0.1.5, CPython 3.11.18.
The source declaration remains 0.2.0; no runtime dependency changes or
new worker-pool defaults. Local lockfile archived without modification.

[Replayed S.5A astronomy experiments](build/s5c/before/) use S.5B and
the same prepared resources, native numerical thread limits one.
The old public vector call still loops over scalar BCPy with a shared
pointing; it is not full vectorization. The prior Astropy ScienceState
resident-kernel experiments are isolated probes only, not production.
[Independent scalar dependency captures](build/s5c/before/scalar_intermediates.npz)
record every historical occurrence (440 scans) with both UTC JD parts,
nominal RA/DEC, TT/TDB/UT1, station and Earth states, planetary
states, source vectors, stellar-motion terms, relativistic composition,
observer beta/gamma, gravity and Shapiro terms, redshift and m/s result.
Captures were made before production edits from actual
`get_BC_vel`/BCPy returns, not from the candidate. The
[component experiment](build/s5c/measurements/components.json)
and [synthetic direction reference](build/s5c/before/directions.npz)
are new audit evidence, not historical goldens. The first equation
pilot analytically dropped zero-motion terms; although final
corrections were exact, some signed-zero mu/rhat/rhohat
intermediates were not bitwise identical. That shortcut was
not adopted: the final implementation evaluates the historical
zero-motion/epoch arithmetic, and its captured intermediates
are bitwise identical.

### Production astronomy hot path

[Observation-level implementation](ncu_salsa_rt4/_barycentric.py),
[dispatch](ncu_salsa_rt4/scan_set.py), [standalone scan compatibility](ncu_salsa_rt4/scan.py).
Preserve scan occurrence order (not timestamp keys), actual scalar UTC
Time attributes, microsecond truncation, per-scan RA × 15 and DEC,
the historical numeric epoch argument 2000 and zero proper motion,
parallax, radial velocity and measured redshift. No change to the
first-pointing invariant solar LSR policy: only barycentric quantities
are batched, final addition remains per-scan `baryvel + lsrvel`.
No source-name or timestamp correction cache, rounded time, interpolation
of correction velocities, approximate ephemeris or scientific reinterpretation.

One EarthLocation per observation (not a mutable cross-observation
object); vector UTC Time constructed from the exact two-part JD of
each occurrence, then Astropy TT/TDB and existing PINT UT1 conversion.
PINT's existing `gcrs_posvel_from_itrf` accepts the batch, preserving its
ERFA operations and separate IERS B interpolation with historical
endpoint behavior; do not substitute another Earth-orientation model.
Default transient block size 64, with one Float64 result per occurrence
for sequential/threaded dispatch. Temporary times, station arrays and
body states are not retained by ScanSet. Reprocessing recomputes from
the current inputs. No changes to caller-visible timestamp/pointing
objects, initial JNOW/Galactic metadata or S.5B solar scalar.
The private processing method retains positional arity and final index;
the internal source slot carries an LSR/barycentric pair, with original
SkyCoord and S.5B scalar direct-call compatibility. A supplied
non-UTC or located Time uses the historical scalar compatibility path.

Automatic initialization uses the exact old scalar public dependency
call for the first occurrence of each observation (preserving the
initial order of time conversions, PINT table setup and resource lookup);
remaining occurrences use batch calculations and the same Astropy
explicit `de430` lookups, four planetary calls per block rather than
per timestamp. No implicit resident handle and no change to automatic
cache/download compatibility. The explicitly configured worker uses
the verified direct owner for every occurrence. Standalone
`Scan.doppset` retains the original scalar barycorrpy implementation
and signature. The standalone reference is not routed through the
candidate.

Source and relativistic arithmetic: equation-based SALSA-specific
implementation of Wright & Eastman (2014), PASP 126, 838
([paper](https://arxiv.org/abs/1409.4774), equations 14–17, 27–28),
compared with the installed pinned barycorrpy stellar algorithm.
The historical source direction uses nominal RA/DEC trigonometry
and stellar-motion defaults, not the first-pointing FK5 LSR transform.
The zero-motion/parallax branch is evaluated with the historical
epoch arithmetic (the historical stellar elapsed-year term uses
JDTDB.jd as before; no ephemeris or time-scale evaluation
collapses the two JD components). Preserve Earth+station position, relativistic
velocity addition, source direction normalization, the four ordered
Sun/Earth/Jupiter/Saturn gravitational and Shapiro terms (existing
`PhysicalConstants` masses, speed of light and conversion constants),
gamma, non-predictive redshift=0 and final subtraction/m/s→km/s.
Do not simplify the final redshift subtraction or omit the Earth term.
No external function source is vendored and no upstream file changed;
the existing barycorrpy distribution declares GPLv3, the SALSA
project license remains MIT. Production still calls dependency
PINT and constants, and retains the scalar historical routine;
no licensing/relicensing or redistribution decision is made here.
Review applicable dependency/source licensing at the release gate.

### DE430 worker resource ownership

[Direct kernel owner](ncu_salsa_rt4/_de430.py) is used only with
the explicit offline initializer, which already verifies the official
119,741,440-byte DE430 SHA-256
`6e1b277c5f07135a84950604b83e56b736be696a7f3560bcddb1d4aeb944fca1`.
The resident owner's first open separately verifies the *same file
descriptor* before mapping, validates frame 1/type 2 and retains
exact segments (0,3)+(3,399) for Earth position and velocity,
(0,10), (0,5), (0,6) for Sun, Jupiter barycenter and Saturn barycenter.
These are the historical Astropy chains. Pass TDB JD1 and JD2
separately to jplephem, preserving km and km/day before historical
m and m/s conversion. No global solar_system_ephemeris changes.
A bounded mutex covers lazily opening/mapping/evaluating/closing one
kernel. No lock spans ACF/FFT work or entire requests. All results
own independent storage; no observation data or mapped-array view
is cached. Path identity (device/inode/size/mtime/ctime) is checked
per batch, and a changed path closes/reverifies instead of retaining
a stale mapping. Missing/corrupt and out-of-range resources remain
recoverable errors; keep prepared resources immutable/read-only during
use (concurrent file mutation/truncation is not supported).

A spawned worker initializes independently. Preload can initialize
immutable astronomical tables without opening the kernel. For
supported single-threaded Python pre-fork, the registered before-fork
callback closes an already active resident kernel **in the parent
before fork** and holds the owner lock across fork; parent and child
release it and each lazily opens/validates its own kernel next time.
An active mapping/descriptor is not inherited in this supported
path. Fork from a multithreaded master, arbitrary foreign/native
fork, concurrent reconfiguration of Astropy/IERS, and mutable
resource replacement during evaluation are not supported worker
configurations. No global astronomy ScienceState request context.
Explicit `from ncu_salsa_rt4.astronomy import close_astronomy_kernel`
releases the current kernel without changing readiness; later loads
reopen lazily. Repeated close is harmless. Normal interpreter
shutdown registers close; OS process exit releases remaining handles
even for multiprocessing exits that bypass Python atexit. No
unbounded handle/mapping cache. A separate retained-exception
probe exposed jplephem's unwound generator frame retaining its
coefficient memoryview even after SPK.close (3 FDs/0 maps →
5/1 active → 4/1 after close with an exception held). The
final owner clears dead traceback frame locals on an evaluation
exception, then re-raises unchanged type/message/traceback
locations. This releases the mapped views without GC or
discarding the caller's exception. [Reproduction and final probe](build/s5c/measurements/retained-exception-closure.log):
3/0 → 5/1 → 3/0 while the OutOfRangeError is still held.
The final fork/thread test retains that failure through close,
reopen, and subsequent parent/child lazy ownership. Resident
validation cost is paid
once per worker open (and after supported fork or explicit close),
not per scan. Automatic clients retain the prior no-resident-handle
contract.

### Numerical preservation

[Final production intermediates](build/s5c/measurements/production-components.json)
match the independent actual BCPy scalar intermediate arrays
bitwise on all 440 historical and eight calendar/leap/duplicate
synthetic occurrences (all finite component differences zero;
signed-zero motion products retained). UT1/TT/TDB/UTC JD1 and
JD2 exact; Earth position and velocity, Sun, Jupiter, Saturn states
individually exact, both automatic Astropy and explicit direct-SPK
paths. GCRS station position/velocity exact; r0hat/mu/elapsed/rhat/rhohat,
observer position/relative velocity, beta/gamma, summed potential,
Shapiro and gravity exact. Final correction measured against actual
scalar dependency, not a reconstructed projection: absolute/relative
difference zero on these inputs and the 4,096 distinct synthetic
directions at the same timestamp. [Conjunction sensitivity](build/s5c/measurements/conjunction.json)
compares 176 directions at/near Sun/Earth/Jupiter/Saturn in four
epochs; same finite results and nonfinite masks, not a scientific
correction of singularities. No changed 1e-9 km/s tolerance.
[New regression](tests/regression/test_barycentric.py) checks
calendar transitions, leap-second-adjacent Time values, historical
and recent IERS boundaries, identical timestamps with different
pointings, three bounded blocks, near-zero and signed integer
video channel thresholds (ULP neighbors), and direct kernel
missing/corrupt/out-of-range recovery. Existing S.5B standalone
LSR and threshold tests remain; argument probe now observes both
scalar initialization and batch occurrence inputs.

[Automatic complete production comparison](build/s5c/measurements/raw-comparison.log)
against fresh S.5B archived-control captures: 43 variants (all 15
archives optimized default, four frozen observation cases both ACF
paths and default/compact/sequential/threaded). All captured
arrays bitwise identical, including corrected/windowed ACF,
rotated complex input and Hermitian reflection, complete FFT,
selected FFT half, calibrated scan and pair arrays, both correction
terms, Vdop, fsky, f_IF, fvideo, kanalf/kanalv, q, fc, fr,
v1024f/v1024v, signs/branches and metadata, and pinned SSDDR
baseline/fold/stack and spectral coordinates. The intentional
negative phase increment and +1 compensation, positive/negative/
zero-video FFT selection and Hermitian mirror remain unchanged.
Threaded initial
capture compared metadata/final products; the separate
[explicit full-stage comparison](build/s5c/measurements/explicit-full-comparison.json)
captures intermediate arrays in all 43 variants including
threaded default/compact, with occurrence-indexed capture hooks
rather than completion order. 4,039 array-field comparisons, all
bitwise identical to S.5B. Original S.4 remains an independent
preservation gate; only the accepted S.5B LSR/Vdop historical
rounding difference remains, not an S.5C scientific difference.
No non-bitwise downstream science on the verified inputs. This
is repeatability against the frozen implementation, not independent
proof of astronomical accuracy. Cross-platform/other supported
dependency-version repeatability remains unmeasured.

### Future Astropy scope

Explicit resident path removes per-scan high-level Astropy
planetary lookup/open/Cartesian representation from the barycentric
hot path. Automatic uses four historical high-level body calls
per block. BCPy public/BCPy stellar loops remain for scalar
compatibility and automatic first-use only; vectorized math uses
NumPy, not a compiled extension. Astropy is still necessary for
RAW/FITS UTC/JD/MJD/decimalyear, EarthLocation, UTC→UT1/TT/TDB,
IERS A/B merge and leap readiness, required source J2000→JNOW and
Galactic metadata, S.5B solar projection setup, PINT, dependency
constants, legacy scalar and automatic ephemeris path. Direct
jplephem already evaluates exact DE430 in configured workers.
PyERFA could eventually handle geodesy and PINT transformations,
and NumPy/standard-library facilities could eventually handle
verified date/metadata operations only after the exact calendar,
two-part JD, leap-second/table coverage, frame, interpolation,
failure and worker-lifecycle gates. Barycorrpy is still required
in production (PINT/physical constants) as well as independent
scalar reference. Its Astroquery/catalogue/solar-target stack
is not used for SALSA explicit stellar inputs, but imports and
transitive dependency requirements remain. Removing a code path
or an import does not remove a runtime dependency; no dependency
removal or complete astronomy rewrite is authorized. The
historical epoch interpretation, first-pointing LSR, IERS
endpoint scientific impact, prior spectral coordinate/polarization
questions remain separately unresolved.


The expanded explicit full-stage Cartesian matrix additionally
covers all 15 archives in both ACF modes, both memory modes and
both sequential/threaded dispatch: [120 variants](build/s5c/measurements/explicit-matrix-120.json).
The additional S.5B scalar controls were captured independently
from the archived source for non-frozen inputs, without changing
Phase 2/S.4/S.5B files. All 11,156 array-field comparisons
remain bitwise identical (120 variants, 3,520 scan occurrences).

### Matched timing protocol and constructor results

[Environment](build/s5c/benchmark-environment.json),
[matched driver](build/s5c/scripts/matched.py),
[unabridged min/median/max summary](build/s5c/summary.json).
Same reference i7-13650HX workstation and dependency stack, CPU
affinity logical CPU 0 for all constructor and stage comparisons,
one native numerical thread, warm pre-read archive pages, separate
fresh subprocess each role/case/mode/repetition, five alternating
S.5B/candidate pairs at each size/mode/readiness. Prepared read-only
identical inputs; initialization outside measured constructor span.
Each worker measures first and subsequent constructor, live
payload and natural discard. Automatic here denotes the earlier
prepared-cache harness (not a live cold download). Explicit means
existing offline initializer and lazy resident kernel. Final table uses 160 workers and 320 measured constructors.
A second 80-worker explicit series is retained separately and
used for the final explicit figures after the exception-only
ownership cleanup; earlier automatic successful path never
loads the owner. No profile instrumentation in these samples. Shared workstation variability remains; one short
conjunction science probe ran on a different CPU during the
constructor series, and all reported comparisons use the actual
recorded repeated samples rather than suppressing unfavorable
times. Instrumented stage counts are separate. All values below
are observed medians, not server tail latency claims.

| Readiness / scans / mode | First wall ms S.5B → C | First CPU ms | Warm wall ms | Warm CPU ms | Warm wall saved ms |
|---|---:|---:|---:|---:|---:|
| explicit / 20 / default | 413.5 → 497.8 | 382.7 → 459.4 | 398.5 → 318.5 | 375.0 → 317.1 | 80.0 |
| explicit / 20 / compact | 522.4 → 607.6 | 508.7 → 576.0 | 568.3 → 462.6 | 558.9 → 446.3 | 105.7 |
| explicit / 30 / default | 605.0 → 645.9 | 597.0 → 623.9 | 577.3 → 520.1 | 574.7 → 500.4 | 57.2 |
| explicit / 30 / compact | 631.4 → 611.5 | 616.0 → 608.8 | 616.5 → 538.4 | 613.4 → 528.8 | 78.0 |
| explicit / 40 / default | 936.0 → 807.2 | 913.4 → 799.0 | 912.9 → 669.4 | 851.1 → 661.3 | 243.5 |
| explicit / 40 / compact | 792.2 → 810.2 | 782.5 → 801.9 | 853.2 → 651.3 | 804.3 → 647.4 | 201.9 |
| explicit / 60 / default | 1257.1 → 1147.7 | 1241.2 → 1138.5 | 1190.0 → 1044.3 | 1179.9 → 1030.3 | 145.7 |
| explicit / 60 / compact | 1228.7 → 1242.9 | 1213.0 → 1229.8 | 1220.9 → 1044.5 | 1161.8 → 1025.0 | 176.3 |
| automatic / 20 / default | 259.6 → 225.9 | 253.8 → 225.2 | 238.1 → 198.1 | 237.2 → 197.6 | 39.9 |
| automatic / 20 / compact | 247.9 → 213.1 | 247.1 → 209.6 | 239.9 → 196.1 | 239.0 → 195.6 | 43.8 |
| automatic / 30 / default | 386.4 → 325.3 | 383.0 → 320.9 | 365.9 → 303.5 | 363.7 → 302.0 | 62.5 |
| automatic / 30 / compact | 376.2 → 317.4 | 375.0 → 316.5 | 365.0 → 302.1 | 359.0 → 297.8 | 62.9 |
| automatic / 40 / default | 505.7 → 437.6 | 499.3 → 431.6 | 487.6 → 421.9 | 486.0 → 420.8 | 65.7 |
| automatic / 40 / compact | 507.9 → 419.9 | 496.3 → 418.8 | 471.8 → 405.3 | 470.1 → 400.3 | 66.5 |
| automatic / 60 / default | 784.8 → 680.6 | 772.3 → 673.8 | 780.1 → 653.4 | 772.5 → 646.7 | 126.7 |
| automatic / 60 / compact | 920.4 → 684.8 | 817.5 → 677.7 | 811.6 → 644.7 | 800.4 → 637.9 | 166.8 |

Initial explicit successful-path series (prior to the exception-only
cleanup) was measured at lower shared-host load: 60-scan warm
default 744.0 → 635.6 ms, compact 712.2 → 611.8 ms. The final
explicit recheck above uses new alternating S.5B/candidate pairs
under the conditions of that series; both roles can be slower
than earlier measurements. Do not compare absolute latency
across separate series as a matched causal effect.

The explicit first constructor pays an additional full checksum
read at owner open; the 20- and some 30-scan first calls can be
slower than S.5B. This is a deliberate integrity/ownership cost,
not a hidden warm-up dropped from latency. For warm 60 scans,
the measured explicit load remains above the provisional
500 ms target, within 1.5 s acceptable budget. Extraction and
RAW parsing now dominate. No extra numerical buffers retained.
The following memory values (MiB) are boundary medians, not
allocator allocation totals. VmHWM reset before each measured
constructor; PSS/USS at boundary, not peak; RSS double-counts
shared pages across workers. All payload counts refer to object
graph numerical storage, not virtual mappings.

| Readiness / scans / mode | Peak RSS S.5B → C | Live PSS | Live USS | Discard RSS | retained ndarray / parsed lists (both) |
|---|---:|---:|---:|---:|---:|
| explicit / 20 / default | 177.2 → 177.5 | 163.6 → 163.9 | 157.6 → 157.9 | 156.0 → 159.0 | 25.0 / 10.0 |
| explicit / 20 / compact | 152.8 → 152.4 | 139.2 → 138.7 | 133.3 → 132.8 | 152.8 → 152.4 | 5.0 / 0.0 |
| explicit / 30 / default | 196.0 → 196.2 | 182.4 → 182.7 | 176.5 → 176.7 | 156.4 → 156.1 | 37.5 / 15.0 |
| explicit / 30 / compact | 153.0 → 152.6 | 139.3 → 138.9 | 133.4 → 132.9 | 153.0 → 152.6 | 7.5 / 0.0 |
| explicit / 40 / default | 214.8 → 215.2 | 201.2 → 201.5 | 195.2 → 195.6 | 158.3 → 162.4 | 50.0 / 20.0 |
| explicit / 40 / compact | 152.7 → 152.5 | 139.1 → 138.8 | 133.2 → 132.9 | 152.7 → 152.5 | 10.0 / 0.0 |
| explicit / 60 / default | 252.4 → 252.7 | 238.9 → 239.1 | 232.9 → 233.2 | 161.3 → 159.8 | 75.1 / 30.1 |
| explicit / 60 / compact | 156.8 → 157.0 | 143.1 → 143.4 | 137.2 → 137.4 | 156.8 → 157.1 | 15.1 / 0.0 |
| automatic / 20 / default | 177.6 → 178.1 | 164.0 → 164.5 | 158.0 → 158.5 | 165.6 → 165.6 | 25.0 / 10.0 |
| automatic / 20 / compact | 159.1 → 158.7 | 145.5 → 145.0 | 139.6 → 139.1 | 159.1 → 158.7 | 5.0 / 0.0 |
| automatic / 30 / default | 196.0 → 196.0 | 182.3 → 182.4 | 176.4 → 176.4 | 167.2 → 166.2 | 37.5 / 15.0 |
| automatic / 30 / compact | 160.0 → 160.3 | 146.4 → 146.7 | 140.5 → 140.8 | 160.0 → 160.3 | 7.5 / 0.0 |
| automatic / 40 / default | 214.8 → 214.8 | 201.2 → 201.2 | 195.3 → 195.3 | 170.4 → 169.5 | 50.0 / 20.0 |
| automatic / 40 / compact | 159.3 → 159.1 | 145.7 → 145.5 | 139.8 → 139.6 | 159.3 → 159.1 | 10.0 / 0.0 |
| automatic / 60 / default | 252.4 → 252.4 | 238.8 → 238.8 | 232.8 → 232.8 | 172.7 → 171.4 | 75.1 / 30.1 |
| automatic / 60 / compact | 160.4 → 160.5 | 146.9 → 146.9 | 140.9 → 141.0 | 160.6 → 160.7 | 15.1 / 0.0 |

Explicit kernel mapping: 114.20 MiB virtual;
60-scan warm process mapped RSS 0.312,
PSS 0.312, mapping private resident
0.312 MiB (file-backed accounting, not
anonymous allocation). 5 process descriptors vs control 3,
one mapping vs zero; explicit close returns to 3 and zero
mappings. The working set depends on pages accessed across
epochs; do not infer the small observed RSS for arbitrary
epoch populations. Bounded by the one verified kernel; OS
file-backed pages can be reclaimed. Resident operation verified
on this Linux mmap implementation; jplephem's non-mmap fallback
may read file bytes into memory, and this unsupported capacity
configuration has not been measured. No claim that all platforms
or dependency versions have identical memory behavior.

### Independent stage measurements and decision table

The [isolated stage driver](build/s5c/scripts/stages_final.py)
uses the 60 real timestamp/pointing occurrences, one native thread,
paired alternating five repetitions, same exact resources.
Scalar location reuse is the independent direct BCPy experiment;
source batching compares one-element equation calls with vector
equation evaluation, not a claim about scalar BCPy source-only
timing. Resident scalar comparison holds the same ephemeris
algorithm and times, then batches the resident segment calls.
All numerical equivalence gates described above precede the
decision. Stage spans overlap; savings are not additive.
Peak/retained deltas from reset VmHWM and RSS boundary medians
are coarse process-memory measurements, not assertions of zero
scratch allocations. Positive latency/CPU saved = faster;
positive memory impact = increased memory. Resident mapping
cost is also separately reported above.

| Optimization | Absolute latency saved ms | CPU saved ms | Peak RSS impact MiB | Retained RSS impact MiB | Numerical status | Accepted or rejected |
|---|---:|---:|---:|---:|---|---|
| Reuse EarthLocation (scalar pilot) | 30.70 | 26.33 | +0.00 | -0.02 | exact tested science | accepted in combined path |
| Batch UTC→TT/TDB/UT1 | 30.12 | 29.98 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Batch PINT station | 39.15 | 38.94 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Explicit owner, scalar planetary states | 76.34 | 75.60 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Batch resident planetary states | 25.45 | 25.34 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Resident vs nonresident batched states | 1.69 | 1.68 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Vector source equations (one-row pilot) | 7.94 | 7.90 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Combined automatic pipeline | 201.67 | 199.98 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Combined explicit warm pipeline | 183.83 | 179.41 | +0.00 | +0.00 | exact tested science | accepted in combined path |
| Public barycorrpy vector wrapper (S.5A replay) | 16.99 | 12.45 | not isolated | not isolated | exact same-pointing only | rejected as complete batching |
| Global Astropy ScienceState resident prototype | 39.92 | 39.55 | not isolated | retained handle on context exit | exact pilot | rejected (global mutation / closure) |

Verified lazy open/hash/map plus first body evaluation: 107.18 ms median; explicit close 0.065 ms median (five paired lifecycle probes). Full first-use and close CPU/memory data in stages-final.json.

[Scoped final profiles](build/s5c/measurements/profile_final.log)
track actual Time, EarthLocation, body, lookup/open/file-close,
SPK evaluation and correction counts, separately from
uninstrumented timing. A warm 60-scan default example:
| Stage/count | S.5B explicit → C explicit | S.5B automatic → C automatic |
|---|---:|---:|
| Time constructions (incl RAW timestamps) | 62 → 63 | 62 → 63 |
| Time scale conversions | 180 → 3 | 180 → 6 |
| EarthLocation constructions | 60 → 1 | 60 → 2 |
| PINT GCRS calls | 60 → 1 | 60 → 2 |
| scalar public BCPy calls | 60 → 0 | 60 → 1 |
| Astropy kernel lookups | 240 → 0 | 240 → 8 |
| DAF opens | 240 → 0 | 240 → 8 |
| real file close calls | 240 → 0 | 240 → 8 |
| segment evaluations | 300 → 5 | 300 → 10 |

First explicit candidate performs one direct DAF open, repeated
calls none until close or fork. Scalar timestamps remain;
one new vector Time replaces repeated scale conversions rather
than removing public scan timestamps. Required FK5/SkyCoord
metadata unchanged from S.5B. Example final explicit warm
profile: historical public barycentric inclusive ~114.2 ms
vs observation batch ~4.22 ms (station ~2.51, planets ~0.35,
time conversions ~0.68 ms inclusive). First explicit batch
~70.9 ms, of which ~66.9 ms planetary open/hash/evaluation.
Automatic warm profile ~134.4 vs ~7.38 ms inclusive with one
historical scalar. These instrumented inclusive spans are
diagnostic, not the uninstrumented constructor speedup.
The checksum/open/explicit-close spans are in stages-final.json
and per-worker init/close data.

### Concurrent and natural-GC worker workloads

[Matched concurrent driver](build/s5c/scripts/concurrent_driver.py)
repeats S.5B workload shapes: sequential and four independent
request threads or spawned/forked/preloaded worker processes,
both memory modes, automatic prepared and explicitly initialized
workers, two waves of eight same-archive or 12 mixed RAW/FITS
requests. Same CPU affinity 0,2,4,6 and one native numerical
thread per worker for matched roles; no automatic pool policy
change. Complete queue/service/end-to-end distributions,
aggregate wall/CPU, sampled peak aggregate RSS, boundary
RSS/PSS/USS and per-process map/FD counts in JSON. CPU includes
the measured workload/sampling/orchestrator; small sample p95
not reliable tail SLO. All requests match each build's verified
baseline bitwise; baseline science separately preserved against
S.5B. Observed medians below (requests/s, aggregate burst CPU
seconds, sampled aggregate RSS MiB). Include unfavorable results;
shared-host variability and two waves limit strong throughput
claims. Lock is included in actual candidate results.

| Readiness / mode / model | Same throughput S.5B → C | Mixed throughput | Same aggregate CPU s | Mixed CPU s | Same peak RSS | Mixed peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| explicit / default / sequential | 3.99 → 3.68 | 6.45 → 5.18 | 1.94 → 2.16 | 1.85 → 2.30 | 142 → 140 | 214 → 214 |
| explicit / default / threads | 4.65 → 5.68 | 6.49 → 8.05 | 3.09 → 2.80 | 3.47 → 3.04 | 291 → 254 | 376 → 360 |
| explicit / default / spawn | 7.17 → 9.81 | 6.38 → 10.75 | 4.39 → 3.23 | 6.00 → 3.81 | 568 → 572 | 694 → 691 |
| explicit / default / fork | 7.86 → 9.18 | 10.40 → 10.83 | 3.79 → 3.42 | 3.84 → 3.56 | 551 → 570 | 680 → 675 |
| explicit / default / preload | 5.74 → 8.38 | 8.99 → 10.35 | 5.40 → 3.34 | 4.78 → 3.75 | 605 → 613 | 771 → 743 |
| explicit / compact / sequential | 3.06 → 3.96 | 5.25 → 5.48 | 2.53 → 2.02 | 2.30 → 2.20 | 117 → 116 | 153 → 157 |
| explicit / compact / threads | 4.12 → 5.82 | 6.87 → 8.29 | 3.51 → 2.79 | 3.29 → 2.91 | 169 → 171 | 202 → 202 |
| explicit / compact / spawn | 6.82 → 8.50 | 8.36 → 9.24 | 4.42 → 3.80 | 4.62 → 4.41 | 491 → 492 | 601 → 600 |
| explicit / compact / fork | 8.20 → 6.52 | 9.75 → 8.38 | 3.71 → 4.79 | 3.91 → 4.92 | 483 → 485 | 591 → 610 |
| explicit / compact / preload | 8.27 → 7.93 | 10.83 → 10.96 | 3.69 → 3.89 | 3.78 → 3.85 | 543 → 543 | 649 → 663 |
| automatic / default / sequential | 2.97 → 3.19 | 4.57 → 4.89 | 2.69 → 2.51 | 2.64 → 2.47 | 184 → 184 | 223 → 209 |
| automatic / default / threads | 4.07 → 4.84 | 6.19 → 7.75 | 3.58 → 3.42 | 3.56 → 3.21 | 324 → 326 | 384 → 345 |
| automatic / default / spawn | 5.31 → 7.20 | 8.30 → 8.52 | 5.37 → 3.88 | 4.36 → 4.89 | 720 → 720 | 726 → 721 |
| automatic / default / fork | 4.96 → 5.95 | 8.20 → 8.95 | 6.18 → 4.79 | 5.09 → 4.48 | 723 → 710 | 716 → 699 |
| automatic / default / preload | 5.94 → 9.31 | 9.45 → 11.00 | 5.08 → 3.35 | 4.54 → 3.72 | 847 → 840 | 854 → 832 |
| automatic / compact / sequential | 2.97 → 2.67 | 3.92 → 4.37 | 2.67 → 2.95 | 3.05 → 2.67 | 156 → 155 | 167 → 167 |
| automatic / compact / threads | 4.13 → 4.95 | 6.88 → 5.46 | 3.53 → 3.33 | 3.22 → 3.95 | 202 → 203 | 213 → 209 |
| automatic / compact / spawn | 7.29 → 9.09 | 7.76 → 11.49 | 4.24 → 3.50 | 4.87 → 3.77 | 644 → 644 | 662 → 653 |
| automatic / compact / fork | 7.43 → 8.79 | 8.34 → 10.87 | 4.21 → 3.54 | 5.01 → 3.91 | 640 → 639 | 649 → 651 |
| automatic / compact / preload | 7.00 → 8.54 | 7.90 → 11.24 | 4.48 → 3.42 | 5.06 → 3.75 | 739 → 771 | 756 → 774 |

The separate [explicit fork, closure and concurrent resource test](tests/test_astronomy_initialization.py)
checks four request threads, an already-active single-threaded
pre-fork master, child startup without inherited mapping/FD,
independent lazy opens, exact results, explicit closure and
repeat closure/reopen in parent and child. Spawn and cold/preloaded
fork worker cohorts also complete the matched matrix.
PSS/USS and kernel-specific Size/RSS/PSS/private fields at
boundaries are retained in raw benchmark data; do not treat
aggregate RSS as aggregate private memory. Sequential results
can vary with host scheduling; report actual measured evidence
rather than guaranteeing uniformly increased throughput.

Repeat 60- and 300-request natural-GC mixed sequences (5 and
25 malformed archive requests respectively), both readiness
and memory modes. Every valid result bitwise matches baseline,
all malformed requests recover as expected, all extraction
paths removed after every request. No explicit GC or allocator
trim during requests; separate after-sequence diagnostic controls
are labelled in machine data. Tail medians over last 30 requests.

| Readiness / mode / requests | Total request wall s S.5B → C | Total request CPU s | Peak RSS MiB | Tail RSS MiB | Tail PSS MiB | Tail USS MiB | Max/final live weakrefs |
|---|---:|---:|---:|---:|---:|---:|---:|
| explicit / default / 60 | 15.8 → 13.7 | 16.2 → 14.1 | 200.7 → 200.8 | 156.7 → 153.7 | 143.0 → 140.1 | 137.0 → 134.2 | 0/0 → 0/0 |
| explicit / default / 300 | 82.8 → 78.9 | 84.6 → 81.4 | 202.6 → 202.0 | 202.5 → 202.0 | 188.9 → 188.3 | 183.0 → 182.4 | 0/0 → 0/0 |
| explicit / compact / 60 | 15.4 → 14.3 | 15.7 → 14.4 | 152.7 → 153.4 | 143.2 → 143.8 | 129.6 → 130.2 | 123.7 → 124.2 | 0/0 → 0/0 |
| explicit / compact / 300 | 80.3 → 70.6 | 81.4 → 73.1 | 154.7 → 154.2 | 144.9 → 144.8 | 131.4 → 131.2 | 125.4 → 125.3 | 0/0 → 0/0 |
| automatic / default / 60 | 18.3 → 16.8 | 18.9 → 17.3 | 205.3 → 205.7 | 161.5 → 157.5 | 148.0 → 143.9 | 142.0 → 137.9 | 0/0 → 0/0 |
| automatic / default / 300 | 122.9 → 93.5 | 125.3 → 95.4 | 205.1 → 205.6 | 202.4 → 201.6 | 188.8 → 188.0 | 182.8 → 182.0 | 0/0 → 0/0 |
| automatic / compact / 60 | 27.9 → 23.9 | 28.7 → 24.4 | 181.8 → 181.4 | 154.7 → 154.2 | 141.1 → 140.6 | 135.1 → 134.7 | 0/0 → 0/0 |
| automatic / compact / 300 | 86.3 → 79.8 | 88.2 → 82.1 | 181.7 → 177.5 | 156.1 → 155.0 | 142.4 → 141.3 | 136.5 → 135.4 | 0/0 → 0/0 |

The initial matched concurrent series preceded the retained-SPK-
exception cleanup. Its successful path and malformed-archive
failures never exercise the added exception handler; the exact
timing artifacts are retained as measured, not relabelled. The
[successful evaluation AST comparison](build/s5c/measurements/failure-only-success-path.json)
confirms the original successful owner operations are unchanged;
only the error handler was added.
The final retained-exception/thread/fork regression and explicit
constructor rerun verify the final implementation. Explicit
long-lived owner has one stable mapping and two
additional FDs while active; automatic retains no resident
kernel. Allocation arena retention in default mode is distinct
from live scientific graphs. No persistent accumulation of
tracked scientific objects. Distinct-request and shared-page
measurements are workload-specific, not evidence that every
arbitrary ephemeris epoch set has the same RSS.

**First-use qualification:** [cold diagnostics](build/s5c/measurements/retention-cold.json)
reproduce S.5B's pre-existing Astropy UTC/LeapSeconds traceback
cycle. In the unsuspended isolated sample the control discards
all 46 tracked objects immediately, candidate temporarily retains
46 until natural collection/diagnostic collection; with GC
suspended only for diagnosis, both hold 46 and both release
all after collection. Traceback goes through Time format probing,
LeapSeconds.from_erfa, auto_open, JDUTC_to_JDTDB, scalar BCPy;
candidate caller stack is now the observation-level first scalar.
No new persistent cycle/cache. All matched prepared constructor
discards and matched 60/300 lifecycle requests show stable
tracked graphs; explicit initializer does the one-time UTC
check outside requests and has zero tracked objects at discard.
No force collection, allocator trimming or artificial object
allocation in production to conceal the qualification.

### Complete preservation and integrity gates

[Verification driver](build/s5c/scripts/verify.sh),
[final integrity](build/s5c/after/integrity.json), [manifest](build/s5c/manifest.json).
Existing tolerance policy and historical reference files unchanged.
All 868 historical arrays and 16 native occurrences exact against
S.5B; S.4 has 852 exact and 16 already-accepted LSR/Vdop array
differences, all original tolerance checks pass. The independent
S.4 full stage comparisons preserve every downstream product.
S.3 36,578 identical-input numerical results and S.4 all 18
cases byte-identical report; fresh tagged capture all 126 table
hashes match. Existing expected failures (RAW pairing metadata
and shared JSON destination) and ACF warnings remain. New
synthetic astronomy boundary tests intentionally exercise ERFA's
dubious-year warnings without changing coverage policy.

| Verification | Outcome |
|---|---|
| Current SALSA | [261 passed, 2 xfailed, 48 warnings, 156.44 s](build/s5c/after/final/current.log) |
| Frozen historical, S.5B solar and S.5C barycentric | [88 passed, 106 warnings, 90.79 s](build/s5c/after/regression-final.log) |
| S.5C focused barycentric incl conjunction and boundary checks | [28 passed, 33 warnings, 11.79 s](build/s5c/after/s5c-regression.log) |
| 868 arrays / 16 native occurrences | [exact S.5B replay](build/s5c/after/final/legacy.json) |
| S.3 Desktop identical-input | [unchanged report](build/s5c/after/final/s3.json) |
| S.4 Astropy/direct tagged Desktop | [unchanged report](build/s5c/after/final/s4.json), fresh 126 exact tables |
| SSDDR selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings](build/s5c/after/final/ssddr.log) |
| RT4SV++ Online analysis/binary/viewer | [42 passed](build/s5c/after/final/online.log) |

All recorded historical hashes rechecked; current scientific
stack installed RECORD hashes additionally verified.
No historical artifacts regenerated, no changes to sibling
source/worktrees or dependency declaration/lockfile; previous
AGENTS.md byte prefix preserved. SSDDR selected test exclusions
and unavailable Windows PowerShell workflow as documented in
S.5B. No new scientific accuracy or independent instrument
reference asserted. Full historical scientific preservation
continues to be mandatory for future S.5 gates.

**Verdict: S.5C implemented and verified on the recorded host,
with the first-use/worker and cross-platform qualifications
above.** All measured scientific products remain bitwise exact
against accepted S.5B; no additional science change. Bounded
time/station/ephemeris/vector batching and explicit owner
accepted; global ScienceState resident and public scalar-loop
vector wrapper not adopted. Warm constructor savings measured
in absolute milliseconds; 60-scan latency remains above 500 ms
target, under 1.5 s budget. Stop for maintainer review;
S.5D, version change, commit, push, release, dependency removal
and downstream science migration not authorized here.

## Phase S.5D — FITS ingestion, metadata processing and native data ownership (11 December 2026)

### Scope, control and scientific boundaries

Maintainer accepted S.5C and authorized S.5D only. Immediate control
is accepted S.5C revision `3ead90c` (full revision and environment
in [preflight](build/s5d/before/preflight.json)); initial clean tree.
[Archived control](build/s5d/control/) contains the exact production
source, dependency declaration/lockfile and previous AGENTS.md.
Before code edits verified S.5C's 26 source/declaration hashes and
709 audit artifacts; S.5B's 543, S.5A's 431 plus three fixture
manifests, S.2/S.3/S.4's 159/35/270 artifacts, 55 tagged Desktop
sources, 10,781 FITS fixture hashes, all 21 frozen historical inputs,
15 RAW observations, 12 frozen NPZs and five astronomy resources.
The original earlier unavailable S.0/S.0.1/S.1 ignored artifacts
remain as previously documented. Installed dependency versions and
recorded dependency RECORD hashes match the accepted scientific
stack. No version, runtime dependency, RAW/astronomy, spectral
analysis or time-series implementation change. The permanent
scientific preservation constraint remains controlling; no unit
inference, conversion, rejection, resampling or numerical exclusion.

Keep the same CFITSIO reader, HDU 1 selection, exact header
validation and decoded card order, column selection, edge masking,
Stokes and RMS rounding/overflow, radio velocity formula and
dtype/endian handling. The [independent comparison](build/s5d/measurements/exact-control.json)
captures S.5C before candidate comparison, with 296 path occurrences,
296 bounded-parallel path occurrences, 20 BytesIO and 20 FileStorage
occurrences (632 total), including duplicate observations, real
Cep A and synthetic heterogeneous Float32/Float64, integer/scale,
overflow, signed zero and rounding-edge samples. Compares all five
array rows (dtype/shape/full byte hash and nonfinite counts), all
typed metadata fields/card values/types/comments/order, RMS bits,
occurrence name/path/index, unit declarations, and errors/warnings.
Independent IDs are necessarily newly allocated; uniqueness and
input ordinal are checked, not normalized into shared identities.
[Candidate capture](build/s5d/measurements/exact-candidate.json)
byte-identical. One generated complex header card was rejected by
the existing CFITSIO decoder in the control; keep that error as
a regression rather than changing header science. Duplicate ordinary
keywords follow existing FITSHDR replace-at-original-position/last
value semantics; repeated HISTORY/COMMENT/CONTINUE entries and
existing decoded ordering are preserved. Do not introduce a second
raw-header parser or silently restore physical cards the original
FITSHDR decoder did not expose.
[New audit fixture hashes](build/s5d/fits-exact/sha256.json).

### Accepted implementation and memory ownership

[Dataset-local exact pooling](ncu_salsa_rt4/_fits_metadata.py),
[one authoritative FITS reader](ncu_salsa_rt4/fits_spectrum.py),
[native transaction and publication](ncu_salsa_rt4/dataset.py),
[immutable storage/axes](ncu_salsa_rt4/observation.py).

Before (S.5C):

```text
caller path / stream -> staged file if needed -> CFITSIO HDU 1
  -> FITSHDR -> mutable decoder (four rows + velocity)
               -> per-occurrence HeaderCard objects + strings
  -> to_record: typed metadata + duplicated axis validation/capture
               -> 4 immutable row bytes + native axis
  -> exact axis intern -> replacement record if needed
  -> dataset publication: intern axes again, validate IDs, stable sort
published dataset owns unique occurrence records, shared exact axes,
four immutable rows per occurrence and its reachable metadata graph.
```

After (S.5D):

```text
same input admission/flag/stream/CFITSIO/validation/science
  -> private native decode context (one transaction)
       exact typed card/scalar keys -> canonical HeaderCard and tuple
       guarded exact timestamp -> prior Astropy MJD when eligible
       capture already validated native velocity once
  -> same immutable snapshot of 4 rows
       typed metadata + unit subrecord sharing
       exact byte/dtype axis pool before record creation
  -> validate IDs / exact axis publication (identity fast path) / sort
  -> release temporary context, timestamp keys, axis pool and partial list
published dataset owns independent occurrence identities and numerical
rows, canonical immutable metadata subobjects and exact shared axes;
no interning dictionaries, open CFITSIO resources or temporary files.
```

HeaderCard keys use original keyword, comment and typed scalar key.
Integers, floats and booleans are disjoint keys; binary64 and complex
components use exact packed bits, NumPy supported scalar keys also
include their dtype and bytes. Signed zero and NaN payloads are not
collapsed. Missing/blank/space/original string distinctions remain;
no trimming/normalization for storage. Unsupported scalar subclasses
are retained but do not share by approximate equality. Duplicate
entries remain separate tuple positions even when the identical
immutable card object is shared. String canonicalization is local
to this ingestion; card sequences use canonical card identities,
complete typed metadata includes exact scalar values, unit and
sequence identities and ordered grid-diagnostic tuple. An interning
key that uses object identity refers to an object held live by the
stored immutable value. Complete exact metadata may be shared across
distinct occurrences; identity/UUID/input ordinal remain unique,
numerical rows are not deduplicated. Per-pol unit declarations
retain presence flags and exact original scalar values. RMS is
still independently stored per occurrence, never recalculated.
Metadata on arbitrary direct native records or writable legacy
adapters is not silently repooled by this decoder-specific context.

A conservative 4 MiB key/object-entry admission budget and 16,384
entry ceiling control the temporary metadata tables (counted
allocation estimates, not a hard process RSS limit; records'
scientific data and headers are still retained). Budget exhaustion
merely stops new entries, never drops a card or observation.
Hits can still reuse stored exact values. Timestamp cache separately
bounded at 2,048 entries. Metadata and time pools use short mutexes
when opt-in reentrant decoding runs concurrently; CFITSIO safety
check, serial fallback for streams and nonreentrant backend,
bounded pending futures and original input-order failures are
unchanged. Parallel completion can affect which exact keys are
admitted before the budget fills, not their values, order, UUID
uniqueness or record contents. Independent load contexts do not
share user metadata, observation or correction caches.

Header required-value lookup and units/grid diagnostics read
authoritative scalar values once rather than repeating FITSHDR
containment/get conversions; same validation and missing/blank
types. Native construction passes the just-validated axis capture
into the single record construction and interns that exact dtype/
byte sequence before constructing the record. Publication recognizes
already canonical axis objects without hashing bytes again.
Legacy to_record still revalidates current live mutable values;
no unchecked axis or derived-row reconstruction of a caller-edited
spectrum. Exact axes are never tolerance-shared. Native array
storage, immutable bytes, fresh ndarray view headers, eager I/V
storage, stored RMS and existing writable/borrowed adapters remain.

On normal return or any failure, the transaction explicitly clears
temporary pools and partial record-list references after the
ordered decoder closes. This avoids a held failure traceback
retaining the previously accumulated record graph or interning
tables; the original error still propagates. The caller-owned
streams are neither closed nor advanced beyond the prior input
ordering contract; staged FITS writes unlink in the original
reader's finally. A retained external array view still holds its
immutable byte base, not a dataset or observation. Selection creates
a new immutable record tuple sharing existing record objects and
axis/metadata bytes. Independent dataset loads keep independent
record identities and numerical row storage. No global catalog.

### Timestamp reuse and rejected vector parser

[Independent pre-edit timestamp pilot](build/s5d/before/time-experiments.json):
10,000 canonical strings from the actual shared32 templates
(13 distinct values), exact historical scalar Astropy MJD
478.06 ms, unguarded exact-repeat cache 1.17 ms, bounded vector
Time blocks of 64 9.28 ms in that warm pilot. All values bitwise
exact for the normal and synthetic leap/calendar inputs. However,
the unguarded cache and vector parser collapsed three dubious-year
warnings to one, and invalid batch ['valid', bad calendar day,
invalid syntax] changed the first reported failure from bad day
to invalid syntax. A batch parse would also move errors before
earlier table validation or later stream effects. Neither the
unguarded cache nor batch parsing is adopted.

Production only caches successful finite values from the existing
`Time(text, format="isot", scale="utc").mjd` call, with the exact
unchanged input string and exact current ERFA leap-table bytes.
Cache admission restricted to canonical ISO calendar strings
with ordinary seconds (0–59, optional up-to-six fractional digits).
A raw PyERFA dtf2d **status-only admission probe** must return zero;
the probe's JD output is never used to compute MJD. Leap-second,
noncanonical, dubious-year or end-of-day-warning cases use the
original scalar path on every occurrence. Leap-table byte changes
invalidate the cache, including a change during first parse.
No warning filter mutation, alternate calendar formula, POSIX
conversion, table modification or new astronomy resource. Cache
hits reuse the original Astropy numeric scalar only. Exact repeated
timestamp strings can be shared regardless of whether their
pointings/spectral rows differ. Concurrency contract remains no
request-local mutation of process-global astronomy configuration.
Focused tests reproduce leap-second and fractional dates, year
warnings, cache bound, parse failures, exact leap-table change in
isolated process, and stream error ordering. Valid ordinary input
syntax remains entirely governed by Astropy, not the cache regex.

### Lazy Stokes and file-backed storage: separate feasibility only

[Lazy prototype](build/s5d/scripts/lazy_stokes.py) uses the actual
decoder and checks exact reconstructibility against the existing
eager byte row, including dtype, before omitting that row. Only
losslessly reconstructible I/V is omitted; independently supplied
or edited I/V is retained authoritatively. Keep original stored
RMS (including overflow/nonfinite) and metadata; no downcast.
Reconstruction uses the identical NumPy sum/subtract followed by
division by 2.0 on the authoritative LHC/RHC dtype/order.
Probe ordinary whole-row reconstruction, 256-channel full-row
block scratch, selected-channel block evaluation, observation-local
reuse, explicit eager materialization, scientific operations and
legacy adapters. This is isolated under build/s5d, not a production
NativeSpectrum representation. The ordinary 10k×2,048 Float32
four-row payload is 312.5 MiB, two circular rows 156.25 MiB;
these are theoretical payload counts, not an automatic RSS saving.
Actual measured peak/retained and timing data follow below.
The no-cache prototype does not preserve the established borrowed
read-only same-backing contract: a borrowed I/V adapter holds
materialized bytes while a subsequent native I/V access reconstructs
new bytes. Repeated nonfinite/overflow reconstruction can also
reintroduce warnings after ingestion. A permanent derived-row cache
would erase retained savings when all observations are accessed
and would change the existing immutable storage/lifetime contract.
Partial/block reconstruction merits a separately reviewed future
operation/representation design; retain eager production I/V
unless exact public-contract and memory/latency gates are met.

[File-backed numerical feasibility](build/s5d/scripts/file_backed.py)
is an ephemeral raw numerical probe, not a new archive format,
persistent cache, metadata schema, authorization or global sharing
service. Uses read-only mapped big-endian Float32 rows, selective
materialization and exact checksum comparisons with ordinary bytes,
measures VMS mapped vs RSS/PSS/private working set, concurrent
shared pages and explicit view lifetime. Map closure with an
outstanding view is a real ownership constraint, not solved
by a writable flag. Existing immutable dataset selections already
share records and exact axes without a numerical copy. Application
owns admission, revision and cross-user policy; production remains
immutable bytes/eager FITS, no file-backed archive adoption here.


### Matched ingestion, memory and throughput protocol

Reuse the checksum-verified S.5A generators and original fixture
paths (13 real SALSA Cep A AVR files, 512 distinct Desktop Cep A
AVR paths, 13 homogeneous Float32 templates, 128 mixed32/mixed64
templates and 10,000 distinct physical copies of the 13 homogeneous
templates). Repeated occurrences do not represent distinct-file
storage. All loads retain distinct occurrences and four sample rows.
The distinct physical copies still have repeated metadata/timestamps;
the real Desktop set contains distinct actual observation headers.
No historical FITS bytes changed.

[Matched driver](build/s5d/scripts/matched.py),
[environment](build/s5d/benchmark-environment.json),
[full min/median/max summary](build/s5d/summary.json).
Same reference host, interpreter, dependency versions, one native
numerical thread and logical CPU 0 affinity for all serial ingestion
roles, independent fresh worker per role/case/repetition. Alternating
role order, five pairs per representative case (including 10k
homogeneous and distinct warm), three pairs for costly mixed 10k,
replacement and distinct eviction, one bounded stress pair if safe.
Warm path pages pre-read, advisory POSIX_FADV_DONTNEED eviction
separate (not guaranteed physical cold storage). Stream content
preparation outside span except creation of per-input stream wrappers.
No forced GC/trim during timed requests. Actual import startup
separate from ingestion; the [cold-import pilot](build/s5d/measurements/cold-import-pilot/)
was stopped and retained when the initial harness incorrectly
included feature imports in constructor time. The final matrix
preloads the feature modules and records import wall/CPU separately.
Mixed channel-interval integration correctly rejected incompatible
grids during the first final pass; the harness resumes with a physical
interval for ragged data, not an algorithm change. Completed
checkpoints preserved. Machine shared workload/frequency conditions
vary, so no absolute cross-series causal comparison with S.5A.

Uninstrumented constructor timing separate from scoped profiling.
RSS VmHWM reset at each measured constructor; live RSS/PSS/USS
boundary snapshots, graph walk after measured peak/live snapshot.
Graph walks allocate temporary accounting containers: post-graph
RSS is separately recorded, not an ingestion peak. Reachable graph
estimates count Python object headers, accessible bytes/scalars/
tuples/dataclass fields and dtype objects once; not every native
allocator arena. Replacement keeps the old and new dataset live
simultaneously during the measured constructor; graph/numeric
payload in the tables describes ONE dataset, not both.

| Workload / occurrences / input / replacement | Physical paths | Matched pairs | Wall ms S.5C → D | CPU ms S.5C → D | Wall ms saved |
|---|---:|---:|---:|---:|---:|
| real/13/path/r0 | 13 | 5 | 19.4 → 22.1 | 19.3 → 22.0 | -2.7 |
| real/128/path/r0 | 13 | 5 | 169.5 → 140.0 | 168.2 → 139.0 | 29.5 |
| real/128/storage/r0 | 13 | 5 | 185.8 → 160.7 | 183.9 → 158.9 | 25.2 |
| real/128/stream/r0 | 13 | 5 | 186.4 → 160.4 | 184.0 → 159.0 | 26.0 |
| real/512/path/r0 | 13 | 5 | 695.7 → 544.8 | 690.4 → 535.9 | 150.9 |
| desktop/128/path/r0 | 128 | 5 | 167.0 → 192.2 | 165.9 → 190.8 | -25.2 |
| desktop/512/evict/r0 | 512 | 5 | 866.9 → 937.1 | 762.4 → 843.4 | -70.2 |
| desktop/512/path/r0 | 512 | 5 | 701.2 → 794.4 | 691.2 → 778.5 | -93.3 |
| shared32/128/path/r0 | 13 | 5 | 198.9 → 165.0 | 190.2 → 153.5 | 33.9 |
| shared32/1000/path/r0 | 13 | 5 | 1437.0 → 1156.6 | 1420.8 → 1143.0 | 280.4 |
| shared32/3600/path/r0 | 13 | 5 | 4965.2 → 4290.9 | 4895.9 → 4049.1 | 674.3 |
| shared32/10000/path/r0 | 13 | 5 | 14353.4 → 11068.6 | 13819.6 → 10934.4 | 3284.7 |
| shared32/10000/path/r1 | 13 | 3 | 13670.2 → 10934.5 | 13497.7 → 10803.2 | 2735.7 |
| mixed32/128/path/r0 | 128 | 5 | 216.4 → 263.6 | 210.8 → 234.2 | -47.1 |
| mixed32/1000/path/r0 | 128 | 5 | 1816.9 → 1487.9 | 1598.9 → 1460.9 | 329.0 |
| mixed32/3600/path/r0 | 128 | 5 | 5483.7 → 4585.5 | 5416.7 → 4532.2 | 898.2 |
| mixed32/3600/path/r1 | 128 | 3 | 5630.4 → 4590.7 | 5558.0 → 4538.8 | 1039.7 |
| mixed32/10000/path/r0 | 128 | 3 | 16746.7 → 12491.4 | 15738.2 → 12339.7 | 4255.3 |
| mixed64/128/path/r0 | 128 | 5 | 205.1 → 227.4 | 203.7 → 225.3 | -22.4 |
| mixed64/1000/path/r0 | 128 | 5 | 1630.4 → 1431.3 | 1608.3 → 1413.2 | 199.1 |
| distinct32/10000/evict/r0 | 10000 | 3 | 16857.6 → 14472.7 | 15035.7 → 12686.4 | 2384.9 |
| distinct32/10000/path/r0 | 10000 | 5 | 13531.1 → 10792.9 | 13360.3 → 10663.9 | 2738.2 |

| Workload | Median peak RSS MiB S.5C → D | Max peak RSS | Live PSS | Live USS | Numeric payload (both) | Reachable graph | Released RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| real/13/path/r0 | 87.8 → 87.9 | 87.9 → 88.2 | 75.3 → 75.4 | 70.1 → 70.2 | 0.42 | 0.54 → 0.46 | 88.3 → 88.1 |
| real/128/path/r0 | 93.7 → 92.2 | 93.7 → 92.7 | 81.1 → 79.7 | 75.9 → 74.5 | 4.02 | 5.19 → 4.21 | 97.9 → 92.6 |
| real/128/storage/r0 | 93.8 → 92.7 | 93.9 → 93.0 | 81.4 → 80.2 | 76.2 → 75.0 | 4.02 | 5.17 → 4.19 | 98.0 → 93.1 |
| real/128/stream/r0 | 93.8 → 92.9 | 94.0 → 93.0 | 81.3 → 80.4 | 76.1 → 75.2 | 4.02 | 5.17 → 4.19 | 98.0 → 93.4 |
| real/512/path/r0 | 112.5 → 108.1 | 112.7 → 108.2 | 100.0 → 95.6 | 94.8 → 90.4 | 16.02 | 20.69 → 16.72 | 123.5 → 109.5 |
| desktop/128/path/r0 | 93.6 → 93.2 | 93.8 → 93.7 | 81.1 → 80.7 | 75.9 → 75.5 | 4.02 | 5.19 → 4.33 | 98.0 → 93.6 |
| desktop/512/evict/r0 | 112.8 → 110.9 | 112.8 → 111.1 | 100.2 → 98.4 | 95.0 → 93.2 | 16.02 | 20.73 → 17.20 | 124.6 → 112.2 |
| desktop/512/path/r0 | 112.7 → 110.9 | 112.8 → 111.0 | 100.2 → 98.4 | 95.0 → 93.2 | 16.02 | 20.73 → 17.20 | 124.6 → 112.2 |
| shared32/128/path/r0 | 93.6 → 92.6 | 93.7 → 92.9 | 81.1 → 80.1 | 75.9 → 74.9 | 4.02 | 5.22 → 4.20 | 98.3 → 95.5 |
| shared32/1000/path/r0 | 136.8 → 128.0 | 136.9 → 129.9 | 124.3 → 115.6 | 119.1 → 110.4 | 31.27 | 40.62 → 32.60 | 160.4 → 134.7 |
| shared32/3600/path/r0 | 264.0 → 223.9 | 264.1 → 235.0 | 251.5 → 211.5 | 246.3 → 206.3 | 112.52 | 146.20 → 117.29 | 320.5 → 232.6 |
| shared32/10000/path/r0 | 544.7 → 475.0 | 553.2 → 476.8 | 532.2 → 462.5 | 527.1 → 457.3 | 312.52 | 406.09 → 325.74 | 712.6 → 493.8 |
| shared32/10000/path/r1 | 1008.9 → 858.7 | 1008.9 → 861.0 | 996.4 → 846.2 | 991.2 → 841.0 | 312.52 | 406.09 → 325.74 | 1105.4 → 873.7 |
| mixed32/128/path/r0 | 114.2 → 114.1 | 114.4 → 114.1 | 101.7 → 101.6 | 96.5 → 96.4 | 24.36 | 25.58 → 24.66 | 118.4 → 116.3 |
| mixed32/1000/path/r0 | 237.0 → 229.2 | 237.2 → 229.4 | 224.5 → 216.8 | 219.3 → 211.6 | 135.01 | 144.39 → 136.47 | 259.6 → 235.4 |
| mixed32/3600/path/r0 | 602.3 → 571.6 | 602.7 → 571.9 | 589.8 → 559.2 | 584.6 → 554.0 | 464.93 | 498.64 → 469.82 | 658.1 → 579.8 |
| mixed32/3600/path/r1 | 1115.3 → 1053.0 | 1115.5 → 1053.0 | 1102.8 → 1040.5 | 1097.6 → 1035.3 | 464.93 | 498.64 → 469.82 | 1149.6 → 1061.1 |
| mixed32/10000/path/r0 | 1499.8 → 1412.9 | 1499.9 → 1412.9 | 1487.4 → 1400.4 | 1482.2 → 1395.2 | 1277.04 | 1370.63 → 1290.37 | 1646.0 → 1430.5 |
| mixed64/128/path/r0 | 130.7 → 130.6 | 130.9 → 130.8 | 118.3 → 118.2 | 113.1 → 113.0 | 40.61 | 41.83 → 40.91 | 134.2 → 130.8 |
| mixed64/1000/path/r0 | 364.4 → 356.4 | 364.5 → 356.5 | 352.0 → 343.9 | 346.8 → 338.7 | 261.91 | 271.30 → 263.37 | 382.9 → 356.4 |
| distinct32/10000/evict/r0 | 557.9 → 481.2 | 558.7 → 488.2 | 545.4 → 468.7 | 540.1 → 463.5 | 312.52 | 406.68 → 326.33 | 741.7 → 505.9 |
| distinct32/10000/path/r0 | 557.9 → 480.5 | 558.9 → 481.4 | 545.4 → 468.0 | 540.1 → 462.8 | 312.52 | 406.68 → 326.33 | 726.2 → 504.9 |

10,000 homogeneous warm observations: 14.353 →
11.069 s wall, 13.820 →
10.934 s CPU, peak RSS median
544.7 → 475.0 MiB.
Reachable graph savings 80.35
MiB while all numerical payload bytes and axes remain identical.
Import-only medians 329.7 →
333.2 ms, excluded from constructor.
The 2 s target and 5 s acceptable budget remain **unmet** on this
measured shared host; absolute latency and memory improvements
are meaningful, not evidence of meeting the budget. Some small
or distinct-date real workloads are slower; table retains these
unfavorable measurements. Metadata capacity benefits are strongest
for repeated exact immutable declarations, not guaranteed identical
savings for all-distinct card values. Large mixed workloads still
dominated by numerical bytes.

Graph accounting for 10k homogeneous, same scientific payload:

| Object type | Objects S.5C → D | Reachable MiB S.5C → D |
|---|---:|---:|
| HeaderCard | 410,000 → 53 | 21.896 → 0.003 |
| ObservationMetadata | 10,000 → 13 | 2.136 → 0.003 |
| UnitDeclaration | 20,000 → 2 | 1.373 → 0.000 |
| str | 830,020 → 20,110 | 49.058 → 1.923 |
| tuple | 10,002 → 15 | 3.586 → 0.081 |
| ObservationIdentity | 10,000 → 10,000 | 0.610 → 0.610 |
| PolarizationRms | 10,000 → 10,000 | 0.610 → 0.610 |
| bytes | 40,001 → 40,001 | 313.775 → 313.775 |
| _ArrayStorage | 40,001 → 40,001 | 1.831 → 1.831 |

Do not reinterpret the logical sample payload as RSS; one shared axis
already saves separate per-occurrence axis copies. Exact metadata
sharing reduces object allocations, not numerical dtype/precision.
Per-occurrence identity/RMS remain; pooling additional small immutable
RMS objects or path/identity string subfields was not required to
achieve the material header savings and is not adopted here.

[Temporary pool accounting](build/s5d/measurements/pool-overhead.json)
captures unique reachable key object estimates and dict capacity just
before context clearance; some keys reference already-retained values,
so this is an upper bound on additional indexes, not additive to RSS.

| Workload | Total entries | Card / sequence / metadata entries | Dictionary KiB | Key graph KiB | Admission budget used KiB | Timestamp entries |
|---|---:|---:|---:|---:|---:|---:|
| real 128 | 307 | 109 / 13 / 13 | 10.6 | 101.6 | 169.6 | 13 |
| desktop 512 | 4638 | 1842 / 447 / 447 | 180.5 | 2706.8 | 4095.9 | 512 |
| shared32 10000 | 207 | 53 / 13 / 13 | 8.2 | 84.6 | 139.2 | 13 |
| mixed32 1000 | 1042 | 298 / 128 / 128 | 36.5 | 726.3 | 1083.7 | 128 |

65,000×2,048 homogeneous (13 physical templates) stress preflight
requires ≥12 GiB available host memory, no active swap and ≥8 GiB
remaining for any observed hard cgroup limit. Monitor reserve during
execution; abort instead of provoking pressure or swapping. No
graph traversal on this workload to avoid observer-induced memory
pressure. [Preflight and result](build/s5d/measurements/stress-preflight-control.json).

Only S.5C control admitted: 90.20 s, 2031.27 MiB payload, peak RSS 3043.3 MiB, no live weakrefs after disposal.
Candidate omitted by the fixed admission guard: available 17.13 GiB, observed system swap occupancy 1.84 MiB. Cannot attribute shared-host swap occupancy to one process; do not relax the guard, force swap clearing or extrapolate a matched saving.
No matched stress saving claimed.

### Stage attribution and independent candidates

[Scoped profiles](build/s5d/measurements/profile-driver.log) use
two paired repetitions separately from uninstrumented timings.
Inclusive and exclusive-of-tracked-children wall/CPU spans overlap
across parents; do not sum inclusive values. FITS read/open,
enumeration, header decoding and scalar validation, Time construction
and MJD access, polarization decoding/masking, Stokes/RMS, native
axis, typed metadata, immutable capture, axis interning, record
construction, publication, pool clearance and adapter construction
are separately attributed. The isolated edge-mask probe splits
column validation/reversal from historical 25-channel assignments;
not a second production decoder.

128 real repeated occurrences; stage counts (per instrumented run)
and median inclusive/exclusive ms, control → candidate:

| Stage | Count S.5C → D | Wall inclusive/exclusive S.5C → D | CPU inclusive/exclusive S.5C → D |
|---|---:|---:|---:|
| open | 128 → 128 | 7.30/7.30 → 6.63/6.63 | 7.26/7.26 → 6.62/6.62 |
| enumerate_hdus | 128 → 128 | 17.09/17.09 → 17.10/17.10 | 16.79/16.79 → 17.01/17.01 |
| select_hdu | 128 → 128 | 17.85/0.76 → 17.85/0.75 | 17.52/0.73 → 17.75/0.73 |
| close | 128 → 128 | 1.10/1.10 → 1.07/1.07 | 1.10/1.10 → 1.06/1.06 |
| cfitsio_header_list | 128 → 128 | 47.43/47.43 → 48.14/48.14 | 46.29/46.29 → 47.82/47.82 |
| header_representation | 128 → 128 | 3.95/3.95 → 4.44/4.44 | 3.91/3.91 → 4.43/4.43 |
| header_decode | 128 → 128 | 52.15/0.77 → 53.46/0.88 | 50.94/0.74 → 53.08/0.82 |
| validate_named_header | 1536 → 1536 | 5.52/5.52 → 4.45/4.45 | 5.56/5.56 → 4.52/4.52 |
| validate_temperature | 256 → 256 | 0.84/0.84 → 0.76/0.76 | 0.75/0.75 → 0.78/0.78 |
| units | 128 → 128 | 4.47/2.16 → 3.63/1.46 | 4.34/2.14 → 3.61/1.45 |
| grid_diagnostics | 128 → 128 | 1.75/1.75 → 2.52/2.52 | 1.75/1.75 → 2.51/2.51 |
| time_parse | 128 → 13 | 20.81/20.32 → 2.46/2.40 | 20.39/19.89 → 2.46/2.40 |
| mjd_conversion | 128 → 13 | 11.04/10.34 → 1.20/1.12 | 10.74/10.03 → 1.18/1.10 |
| timestamp_and_mjd | 0 → 13 | 0.00/0.00 → 3.97/0.31 | 0.00/0.00 → 3.94/0.30 |
| table_decode | 128 → 128 | 8.76/8.76 → 9.10/9.10 | 8.72/8.72 → 9.03/9.03 |
| polarization_decode_and_mask | 128 → 128 | 3.14/3.14 → 3.20/3.20 | 2.94/2.94 → 3.21/3.21 |
| stokes | 128 → 128 | 2.11/2.11 → 2.36/2.36 | 2.10/2.10 → 2.35/2.35 |
| rms | 512 → 512 | 7.77/7.77 → 30.59/30.59 | 7.65/7.65 → 30.41/30.41 |
| velocity_axis | 128 → 128 | 6.38/6.38 → 7.30/7.30 | 6.34/6.34 → 7.27/7.27 |
| axis_capture_validate | 128 → 0 | 4.44/3.32 → 0.00/0.00 | 4.10/3.09 → 0.00/0.00 |
| header_card_create | 4992 → 109 | 5.68/5.68 → 0.17/0.17 | 5.68/5.68 → 0.16/0.16 |
| card_intern | 0 → 128 | 0.00/0.00 → 8.45/8.28 | 0.00/0.00 → 8.42/8.25 |
| typed_metadata | 128 → 13 | 1.06/1.06 → 0.12/0.12 | 1.06/1.06 → 0.12/0.12 |
| metadata_intern | 0 → 128 | 0.00/0.00 → 5.54/5.41 | 0.00/0.00 → 5.53/5.40 |
| immutable_capture | 640 → 640 | 2.77/2.77 → 2.99/2.99 | 2.70/2.70 → 3.01/3.01 |
| array_storage_hash | 256 → 129 | 1.05/1.05 → 0.96/0.96 | 1.07/1.07 → 0.96/0.96 |
| axis_exact_intern | 256 → 256 | 1.98/0.93 → 1.82/0.86 | 1.97/0.91 → 1.81/0.85 |
| record_create | 255 → 128 | 2.19/2.19 → 1.42/1.42 | 2.20/2.20 → 1.43/1.43 |
| record_snapshot | 128 → 0 | 11.29/2.90 → 0.00/0.00 | 10.90/2.80 → 0.00/0.00 |
| record_snapshot_internal | 0 → 128 | 0.00/0.00 → 13.69/2.99 | 0.00/0.00 → 13.61/2.90 |
| dataset_publication | 1 → 1 | 0.56/0.23 → 0.33/0.24 | 0.55/0.23 → 0.32/0.23 |
| transaction_pool_release | 0 → 1 | 0.00/0.00 → 0.04/0.04 | 0.00/0.00 → 0.04/0.04 |
| adapter_False | 1 → 1 | 1.20/1.20 → 1.14/1.14 | 1.19/1.19 → 1.13/1.13 |
| adapter_True | 1 → 1 | 4.62/4.62 → 4.37/4.37 | 4.59/4.59 → 4.34/4.34 |
| read_validate_data | 128 → 128 | 178.78/48.37 → 147.88/17.10 | 175.47/47.57 → 146.85/16.75 |
| read_file | 128 → 128 | 208.17/3.14 → 176.59/3.15 | 204.43/3.08 → 175.35/3.07 |

No alternate HDU enumerator/raw-header parser or projected table
column read adopted: retaining CFITSIO's existing selection/decoding
of the full table preserves validation/failure semantics. The axis
pool avoids repeated dataclass hash/equality lookup on canonical
objects; CPython already caches a bytes object's hash, so do not
claim each prior lookup scanned every axis byte. Native capture
removes the second identical validation and intermediate replacement
record. Public mutable adapters continue to validate their live
axis. All science methods/immutable row storage unchanged (AST
checks in final integrity).

[Edge microprobe](build/s5d/measurements/edge-probe.json), 1000
repetitions per sample width; copy preparation outside spans; same
result bytes as actual private read_pol_data method:

| Kind / channels | Column validation/reversal ms per obs | Edge mask ms per obs |
|---|---:|---:|
| shared32 / 2048 | 0.0111 | 0.0029 |
| mixed32 / 22000 | 0.0322 | 0.0031 |
| mixed64 / 22000 | 0.0475 | 0.0034 |

[Separate candidate ablation](build/s5d/measurements/ablation.json):
same final decoder with one mechanism bypassed in isolated audit
worker, 3 alternating pairs on shared 1k and 512 distinct real
inputs; no additive savings claim. Enabled-minus-disabled ms/MiB
(negative time or memory is a saving). Other mechanisms remain
enabled, warm imports and native thread limits matched.

| Workload / mechanism | Wall impact ms | CPU impact ms | Peak RSS MiB | Reachable graph MiB |
|---|---:|---:|---:|---:|
| shared32/1000/metadata | +28.4 | +28.1 | -9.0 | -7.99 |
| shared32/1000/timestamp | -232.8 | -230.1 | -0.0 | +0.00 |
| shared32/1000/axis_identity | +0.5 | +0.7 | +0.0 | +0.00 |
| desktop/512/metadata | +76.2 | +70.8 | -2.2 | -3.52 |
| desktop/512/timestamp | +26.6 | +21.3 | -0.2 | +0.00 |
| desktop/512/axis_identity | +0.5 | +3.0 | +0.4 | +0.00 |

Ablation shows metadata pooling is a memory-first trade-off
(e.g. +28.4 ms/1k repeated and +76.2 ms/512 distinct while
saving 7.99/3.52 MiB graph). Guarded timestamp reuse offsets
the repeated-input overhead but costs latency on all-distinct
dates. Canonical axis identity lookup removes actual redundant
hash calls, but its isolated latency difference is negligible
(+0.5 ms in each sampled configuration); no independent
speedup claimed. Retain the small canonical set to avoid the
redundant lookup while preserving the existing public
publication/validation path; do not add a more complex
unchecked publication constructor. The real 512-card pool
exhausts nearly the full admission budget; data still complete.

Post-ingestion analysis on actual native records (nearest and
integrated selected interval; physical velocity interval for
heterogeneous grids) uses unchanged S.3 implementation; no
optimization work on these algorithms in S.5D.

| Workload | Nearest compute ms S.5C → D | Nearest export | Integration compute | Integration export |
|---|---:|---:|---:|---:|
| shared32/128/path/r0 | 1.7 → 1.6 | 40.7 → 14.0 | 5.6 → 5.4 | 16.0 → 14.4 |
| shared32/1000/path/r0 | 11.9 → 12.1 | 98.0 → 100.6 | 37.2 → 35.6 | 99.0 → 101.6 |
| mixed32/128/path/r0 | 3.6 → 3.6 | 14.4 → 16.5 | 11.6 → 37.9 | 13.6 → 14.7 |
| mixed32/1000/path/r0 | 14.0 → 13.9 | 106.5 → 105.9 | 59.1 → 59.4 | 101.6 → 101.0 |

### Concurrent loads, adapters and lifecycle

[Matched service driver](build/s5d/scripts/concurrent_matrix.py)
tests bounded existing decoder concurrency 1/2/4/8 workers, then
independent simultaneous request threads and spawned processes at
1/2/4/8 workers, same input bytes and one native thread/worker.
CPU affinity first eight available logical CPUs, both roles.
Reentrancy query on this fitsio returns True; forced nonreentrant
fallback remains covered by tests, no parallel default enabled.
Decoder three natural repeated loads per configuration; request
two warmed-feature bursts with a barrier start, every dataset
held concurrently at boundary, actual nearest analysis and
scientific digest check. Setup (spawn/import/thread readiness)
measured separately; aggregate CPU counts measured worker service
plus orchestration, sampled aggregate RSS can miss brief peaks,
boundary PSS/USS includes parent and workers. Not server SLA
or automatic worker-count recommendation.

| Decoder / observations / worker request | Wall ms S.5C → D | CPU ms | Obs/s | Peak RSS MiB | Live PSS |
|---|---:|---:|---:|---:|---:|
| shared32/1000/1 (actual 1/1) | 1316.8 → 1021.9 | 1307.9 → 1015.6 | 759.4 → 978.6 | 134.9 → 129.8 | 122.3 → 117.2 |
| shared32/1000/2 (actual 2/2) | 1823.0 → 1564.4 | 1926.0 → 1645.3 | 548.5 → 639.2 | 132.0 → 122.9 | 119.3 → 110.2 |
| shared32/1000/4 (actual 4/4) | 1927.5 → 1661.2 | 2087.5 → 1804.9 | 518.8 → 602.0 | 132.8 → 123.7 | 120.0 → 111.0 |
| shared32/1000/8 (actual 8/8) | 1969.8 → 1657.9 | 2150.5 → 1814.4 | 507.7 → 603.2 | 134.4 → 125.4 | 121.7 → 112.7 |
| mixed32/128/1 (actual 1/1) | 190.0 → 211.0 | 188.6 → 209.6 | 673.8 → 606.8 | 116.2 → 116.0 | 103.6 → 103.4 |
| mixed32/128/2 (actual 2/2) | 252.0 → 285.8 | 273.8 → 304.0 | 507.9 → 447.9 | 117.6 → 117.1 | 104.9 → 104.4 |
| mixed32/128/4 (actual 4/4) | 261.7 → 311.0 | 295.1 → 337.6 | 489.1 → 411.6 | 120.1 → 119.4 | 107.4 → 106.8 |
| mixed32/128/8 (actual 8/8) | 261.0 → 357.7 | 303.8 → 395.0 | 490.5 → 357.8 | 123.7 → 123.6 | 110.3 → 111.0 |

| Independent request model / workers (128 each) | Warm burst ms S.5C → D | Requests/s | Aggregate CPU ms | Peak aggregate RSS MiB | Boundary PSS | Boundary USS |
|---|---:|---:|---:|---:|---:|---:|
| threads/1 | 204.5 → 180.3 | 4.89 → 5.55 | 207.9 → 177.2 | 97.3 → 96.2 | 84.6 → 83.5 | 79.4 → 78.3 |
| threads/2 | 528.9 → 589.2 | 3.78 → 3.43 | 567.6 → 629.8 | 103.3 → 101.9 | 90.7 → 89.3 | 85.5 → 84.1 |
| threads/4 | 1455.9 → 1233.5 | 2.75 → 3.25 | 1597.0 → 1385.0 | 116.5 → 113.2 | 103.8 → 100.6 | 98.6 → 95.4 |
| threads/8 | 2977.7 → 2445.0 | 2.69 → 3.27 | 3376.6 → 2779.0 | 142.2 → 136.1 | 129.5 → 123.4 | 124.3 → 118.2 |
| spawn/1 | 202.1 → 156.5 | 4.99 → 6.39 | 212.5 → 166.8 | 183.1 → 182.2 | 145.0 → 144.2 | 129.5 → 128.9 |
| spawn/2 | 205.9 → 160.4 | 9.73 → 12.47 | 390.0 → 328.7 | 277.6 → 276.0 | 212.6 → 211.0 | 194.7 → 193.3 |
| spawn/4 | 207.4 → 181.7 | 19.29 → 22.03 | 780.5 → 677.2 | 466.0 → 463.3 | 346.6 → 343.4 | 327.3 → 324.2 |
| spawn/8 | 356.7 → 297.3 | 22.47 → 26.91 | 2396.1 → 2053.0 | 844.0 → 839.1 | 613.6 → 609.1 | 593.0 → 588.4 |

Writable and borrowed adapters (five repeated conversions of
a live native dataset) preserve exact existing ownership. Borrowed
arrays share all four native sample backing rows plus exact axes,
no owned numerical payload; writable copies independent.

| Workload / adapter | Wall ms S.5C → D | Incremental peak RSS MiB | Owned numerical MiB (both) |
|---|---:|---:|---:|
| shared32/3600/borrowed | 42.4 → 31.2 | 0.0 → 0.0 | 0.00 |
| shared32/3600/writable | 139.9 → 131.7 | 168.3 → 168.3 | 168.75 |
| mixed32/1000/borrowed | 9.9 → 8.5 | 0.0 → 0.0 | 0.00 |
| mixed32/1000/writable | 116.2 → 114.2 | 189.0 → 189.0 | 190.34 |

Independent selection and simultaneous nearest analysis over
disjoint selections of the same 1,000-record immutable dataset:

| Workers | Wall ms S.5C → D | Shared selected record occurrences |
|---|---:|---:|
| 4 | 15.0 → 49.2 | 1000 |
| 8 | 16.4 → 56.0 | 1000 |

Natural-GC 60/300 requests mix real 13 and homogeneous 128,
paths and caller-owned FileStorage, malformed path failure every
12th request, previous external immutable array view retained
across request boundary. No explicit GC or allocator trim inside
request timing; separate diagnostics after sequence clearly labelled.
Every valid numerical fingerprint identical to control, no retained
record/dataset weakrefs, temporary scratch cleaned. Last 30
request boundary medians; high-water retention is not necessarily
live objects.

| Requests | Valid / expected failures | Wall total s S.5C → D | CPU total s | Peak RSS MiB | Tail RSS | Tail PSS | Tail USS | FD range / max live refs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 60 | 55/5 | 5.15 → 4.85 | 5.09 → 4.71 | 97.2 → 95.6 | 96.4 → 92.6 | 83.7 → 79.8 | 78.5 → 74.6 | 3–3 / 0 |
| 300 | 275/25 | 25.86 → 21.80 | 25.49 → 21.63 | 98.6 → 98.3 | 98.5 → 98.2 | 85.8 → 85.5 | 80.6 → 80.3 | 3–3 / 0 |

Smaller repeated transactional replacement (three replacements,
old/new simultaneously live, one intervening malformed replacement
that leaves old intact, older analysis result and previous array
view retained after old record release):

| Workload | Constructor wall ms S.5C → D | Peak RSS MiB | Final release RSS MiB |
|---|---:|---:|---:|
| mixed32/1000 | 1422.7 → 1230.9 | 388.0 → 372.0 | 389.9 → 370.5 |
| shared32/3600 | 4896.1 → 3753.0 | 420.8 → 369.7 | 421.1 → 369.7 |

### Lazy Stokes measured feasibility (not accepted production)

[Full exact probe](build/s5d/measurements/lazy-exact.json) checks
Float32/Float64/integer/scaled inputs, overflow/nonfinite masks,
signed zero, exact dtype/bytes, edited/sliced records and adapter
round trips. Public S.3 operations compared at full precision and
CSV/TSV provenance exports, including matching incompatible-grid/
nonfinite rejections; downstream representative S.4 results and
export modes checked as well. The prototype reconstructs whole rows
using the historical arithmetic; independent edited values remain
stored. No change to production NativeSpectrum, RMS or public
read-only/eager backing. Three matched eager/lazy S.5D pairs in
fresh workers, low storage memory not inferred from theoretical bytes.

| Prototype workload | Ingestion wall ms eager → lazy | CPU ms | Peak RSS MiB | Live PSS | Numeric payload MiB | Reachable graph MiB |
|---|---:|---:|---:|---:|---:|---:|
| mixed32/1000 | 1447.9 → 1411.5 | 1396.0 → 1370.7 | 233.4 → 168.9 | 220.9 → 156.4 | 135.01 → 71.57 | 136.47 → 72.74 |
| mixed32/128 | 273.2 → 289.8 | 271.3 → 258.4 | 118.5 → 110.4 | 106.0 → 97.8 | 24.36 → 16.24 | 24.66 → 16.51 |
| shared32/1000 | 1131.5 → 1187.9 | 1114.6 → 1155.8 | 128.4 → 109.3 | 115.9 → 96.8 | 31.27 → 15.64 | 32.60 → 16.70 |
| shared32/10000 | 11401.0 → 12257.5 | 11065.4 → 11511.1 | 477.6 → 295.6 | 465.1 → 283.0 | 312.52 → 156.27 | 325.74 → 166.73 |
| shared32/128 | 154.5 → 151.6 | 147.2 → 148.0 | 96.6 → 94.5 | 84.1 → 82.0 | 4.02 → 2.02 | 4.20 → 2.17 |

Ordinary 1,000 observations, unchanged public analysis operations
on eager vs lazy storage (compute and serialization separated):

| Workload / operation | Compute wall ms eager → lazy | Export wall ms eager → lazy |
|---|---:|---:|
| shared32/nearest | 11.4 → 33.3 | 96.6 → 116.0 |
| shared32/aov_channels | 20.9 → 38.5 | 96.0 → 97.5 |
| shared32/aov_physical | 23.8 → 40.7 | 92.9 → 95.0 |
| shared32/aov_reference | 21.0 → 38.2 | 96.5 → 98.2 |
| shared32/integration_full | 91.1 → 106.7 | 94.9 → 98.4 |
| shared32/integration_channels | 40.7 → 52.4 | 93.4 → 93.6 |
| shared32/integration_physical | 39.1 → 61.1 | 92.3 → 92.0 |
| shared32/aot | 20.1 → 36.9 | 60.3 → 60.2 |
| shared32/peak | 64.5 → 105.5 | 100.8 → 100.8 |
| shared32/variability | 313.6 → 369.0 | 179.5 → 177.6 |
| shared32/adapter_False | 12.0 → 35.9 | — |
| shared32/adapter_True | 36.6 → 50.1 | — |
| shared32/explicit_materialization | 13.5 → 37.0 | — |
| mixed32/nearest | 12.9 → 47.1 | 98.8 → 97.8 |
| mixed32/aov_channels | 22.4 → 55.8 | 120.7 → 99.1 |
| mixed32/aov_physical | 35.1 → 67.4 | 102.8 → 101.5 |
| mixed32/aov_reference | 26.0 → 58.8 | 99.2 → 98.6 |
| mixed32/integration_full | 306.3 → 323.4 | 94.9 → 93.6 |
| mixed32/integration_channels | same incompatible-grid rejection | — |
| mixed32/integration_physical | 60.7 → 87.5 | 105.9 → 95.7 |
| mixed32/aot | same incompatible-grid rejection | — |
| mixed32/peak | same incompatible-grid rejection | — |
| mixed32/variability | same incompatible-grid rejection | — |
| mixed32/adapter_False | 12.2 → 74.5 | — |
| mixed32/adapter_True | 116.7 → 140.8 | — |
| mixed32/explicit_materialization | 14.3 → 75.1 | — |

Borrowed/writable adapter and explicit materialization incremental
peak RSS (eager → lazy, same source record count; high-water
reset just before conversion):

| Workload / conversion | Incremental peak RSS MiB eager → lazy | Newly reconstructible I/V bytes (logical MiB) |
|---|---:|---:|
| shared32/adapter_False | 1.04 → 17.08 | 15.62 |
| shared32/adapter_True | 46.15 → 47.04 | 15.62 |
| shared32/explicit_materialization | 0.00 → 15.03 | 15.62 |
| mixed32/adapter_False | 0.51 → 61.72 | 63.45 |
| mixed32/adapter_True | 187.94 → 188.73 | 63.45 |
| mixed32/explicit_materialization | 0.00 → 62.19 | 63.45 |

Selected-block, bounded full-row and one-observation reuse pilots
on lazy 1,000 records; exact selected/full reconstructed values
and mean checks, not a revised production analysis algorithm:

| Workload / pilot | Full/repeated wall ms → selected/bounded/reused wall ms |
|---|---:|
| shared32/nearest_block | 32.2 → 24.1 |
| shared32/aov_block | 43.9 → 31.0 |
| shared32/bounded_full_row | 40.7 → 107.5 |
| shared32/operation_local_reuse | 62.3 → 45.8 |
| mixed32/nearest_block | 48.3 → 22.3 |
| mixed32/aov_block | 54.0 → 33.1 |
| mixed32/bounded_full_row | 113.7 → 370.2 |
| mixed32/operation_local_reuse | 152.0 → 121.3 |

Although measurable retained sample-memory savings are possible,
lazy storage fails the existing borrowed same-backing contract and
repeated access can reintroduce arithmetic warnings/allocations.
No blanket assumption of reconstructible Stokes on user-edited
records. Rejected as production in S.5D; retained prototype for
review of a possible explicit materialization API and bounded
operation-local derived storage only with separate authorization.

### Prepared/file-backed feasibility (not an archive proposal)

[Actual read-only mmap/bytes measurements](build/s5d/measurements/file-backed.json)
for 10k × 4 × 2,048 big-endian Float32 numerical payload, file
created in bounded chunks and removed after experiment (no persistent
cache). Selective materialization copies only the chosen 128
observations; channel across epochs and full sequential access
checksums exact. Mapped pages physically faulted when used.

| Backing | Open/create wall ms | Mapped virtual MiB | Map RSS after open | Select 128 wall ms / PSS MiB | Across epochs wall ms / PSS | Full sequential wall ms / PSS |
|---|---:|---:|---:|---:|---:|---:|
| mmap | 0.0 | 312.5 | 0.0 | 2.6 / 42.0 | 8.1 / 343.5 | 71.1 / 343.5 |
| bytes | 168.6 | 0.0 | 0.0 | 3.2 / 346.7 | 0.3 / 343.5 | 79.8 / 343.5 |

Selected 128 materialization copies exactly 4 MiB of row payload;
ordinary bytes already own the whole 312.5 MiB. Single mapped
full-read worker faults the complete 312.5 MiB of file pages
(RSS/PSS of mapping, with file-backed private accounting when
there is only one mapping), not an anonymous allocation.
Two simultaneous full-read mapping workers: combined boundary RSS
706.4 MiB, PSS 365.4 MiB, USS 45.8 MiB (includes
feature runtime). Shared page-cache does not mean no cgroup or
resident memory charge. Outstanding read-only view blocked explicit
map close until released; mapping count zero after successful close.
Exact native selection shares 64
record objects and releases them after selection/view disposal.
A compact prepared metadata representation would require an explicit
lossless schema, read-only buffer lifetime and revision/admission
contract; none introduced. Feasibility only, future authorization
required.

### Decision table

Signed absolute impacts below: negative latency/peak/retained =
saving, positive = increased. Combined measured 10k homogeneous
result not attributed additively to overlapping stages. Concurrency
impact is measured for the combined production path, not inferred
from independent stage savings. Graph bytes differ from process RSS.

| Candidate | Absolute latency impact | Peak memory impact | Retained memory impact | Concurrent throughput impact | Scientific status | Decision |
|---|---:|---:|---:|---|---|---|
| Combined native FITS changes (10k) | -3284.7 ms | -69.7 MiB | -80.35 MiB graph | shared 1k serial 759.4 → 978.6 obs/s; full matrix above | exact | accepted, budget unmet |
| Exact metadata pooling (1k ablation) | +28.4 ms | -9.0 MiB | -7.99 MiB graph | not isolated; combined measured | exact | accepted |
| Guarded timestamp reuse (1k ablation) | -232.8 ms | -0.0 MiB | +0.00 MiB graph | not isolated; combined measured | exact | accepted |
| Canonical axis identity fast path (1k ablation) | +0.5 ms | +0.0 MiB | +0.00 MiB graph | not isolated; combined measured | exact | accepted |
| Named header lookup / verified axis capture and single record construction | scoped stage counts/times above | no separate allocation delta | unchanged numeric | not isolated | exact | accepted |
| Unguarded timestamp cache / batch Time parser (10k pilot) | -476.89 / -468.78 ms | not isolated | no retained result change | not tested | values exact, warnings/failure ordering differ | rejected |
| Lazy Stokes I/V (10k prototype) | +856.4 ms ingestion | -182.0 MiB | -156.25 MiB numeric | not production measured | exact reconstructible values, borrowed/warning contract fails | rejected |
| File-backed read-only numerical prototype | see actual open/selection/full-read table | working-set dependent, shared pages | mapped vs private, not zero RAM | two-worker PSS/USS measured | exact probe, lifetime contract unresolved | future proposal only |

### Scientific preservation and final integrity

[Full verification driver](build/s5d/scripts/verify.sh),
[final integrity](build/s5d/after/integrity.json),
[artifact manifest](build/s5d/manifest.json).
No historical fixture/golden regeneration and no relaxed
tolerance. All 868 historical arrays exact versus accepted S.5C,
all 16 native occurrences exact (UUID uniqueness/ordering
retained). Independent S.4 still has the previously accepted
16 LSR/Vdop differences, 852 exact historical array hashes;
no additional difference. All 36,578 S.3 identical-input values
and 18 S.4 Astropy/tagged Desktop cases unchanged; fresh 126
Desktop table hashes exact. Existing RAW astronomy/DE430 resource
tests pass with original expected findings. All recorded prior
input/fixture/reference/artifact hashes and installed scientific
dependency RECORD hashes reverified.

| Suite | Outcome |
|---|---|
| Current SALSA suite (final production) | [269 passed, 2 xfailed, 48 warnings](build/s5d/after/current.log) |
| Frozen historical & S.5B/S.5C astronomy | [88 passed, 106 warnings](build/s5d/after/regression.log) |
| Added focused ownership and metadata coverage (all cases) | [11 passed](build/s5d/after/focused-final.log) (includes 3 new focused cases after the full current run; 360 distinct SALSA passes total) |
| Exact historical/native | [unchanged capture](build/s5d/after/legacy.json) |
| S.3 | [byte-identical report](build/s5d/after/s3.json) |
| S.4 | [byte-identical report](build/s5d/after/s4.json) |
| SSDDR selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings](build/s5d/after/ssddr.log) |
| Online analysis/binary/viewer | [42 passed](build/s5d/after/online.log) |

Existing expected RAW pairing/shared JSON xfails and historical
optimized ACF warnings preserved. Source AST comparison confirms
legacy FITS arithmetic, immutable row/axis storage, RMS/metadata
record schema, adapter construction/slicing and header result
schema unchanged. RAW/astronomy, S.3/S.4 source and dependency
declaration/lockfile hashes unchanged. Previous AGENTS.md byte
prefix preserved. Sibling worktrees unchanged; SSDDR selected
exclusions and unavailable Windows PowerShell workflow as before.

### Remaining risks and S.5E recommendation

The 10k homogeneous latency budget remains unmet on the measured
shared host; header decoding/CFITSIO I/O and numerical payload
dominate remaining costs. Distinct high-cardinality metadata
can exhaust the lossless pool (no loss of data, reduced sharing);
no universal per-observation memory savings guarantee. Explicit
application byte admission and lifecycle remain necessary,
especially replacement and independent worker cohorts. File-backed
store requires ownership/format/provenance/authorization design and
new regression gates, not an implicit core cache. Lazy Stokes
requires separate public same-backing/materialization decision,
full operation-specific scratch/latency plan and exact arithmetic,
not a blanket inference from native circular rows. Other platforms,
dependency versions and broader storage concurrency remain
unmeasured; no scientific correction to prior open questions.

For separately authorized S.5E, prioritize bounded observation-local
analysis scratch and exact shared-axis selection/width/noise reuse,
profile existing AOV/integration/nearest/AOT/peak/variability and
scientific exports with representative distinct and ragged inputs.
Keep eager native I/V in the accepted representation; no new
resampling, RMS estimator, normalization, dtype promotion/downcast
or changed missing/coverage semantics. Do not turn exact storage
sharing into approximate axis compatibility or a process-global
scientific result cache. Preserve S.5C astronomy and S.5D
scientific/ownership gates. Further serialization/GLS work belongs
to its separately approved phase.

**Verdict: S.5D implemented and verified on the recorded host.
Stop for maintainer review.** Adopt bounded exact metadata/axis and
guarded timestamp reuse, retain eager immutable numerical storage
and scalar fallback. Lazy Stokes and file-backed representations
not adopted. No S.5E, dependency removal, scientific convention
change, sibling modification, version bump, commit, push or release.


## Phase S.5D.1 — True multicore FITS ingestion

**Authorization and scope (2026-12-11).** S.5D accepted; this is the
separately authorized insertion before S.5E. Immediate scientific and
performance control is S.5D commit
`5aff7465e6a7ed36b0bfbb960ea907548872ea77`.
No reconstruction, FITS decoding/arithmetic, coordinate, velocity,
polarization, mask, RMS, units, dtype, science reference or astronomy
resource convention has been changed. SALSA stays Python/NumPy/existing
dependencies, version 0.2.0. No S.5E, prepared archive format, persistent
mmap-backed dataset, lazy Stokes or automatic global worker/admission
policy.

[Exact archived control](build/s5d1/control),
[environment and verified prior hashes](build/s5d1/before/preflight.json),
[all numerical tables, ranges and accounting](build/s5d1/tables.md),
[machine-readable summaries](build/s5d1/summary.json),
[raw measurements](build/s5d1/measurements),
[reproducible audit drivers](build/s5d1/scripts),
[artifact manifest](build/s5d1/manifest.json).
The audit-only A/B/C transport and faults are separate from the
promoted code. All old artifact and reference files were read-only.

### Matched controls and scope of measurement

Fedora/Linux x86-64, Intel i7-13650HX (14 physical / 20 logical cores),
CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2,
pandas 3.0.5, PyERFA 2.0.1.5; full dependency RECORD identities in
preflight/integrity. Matched affinity uses eight distinct physical
cores `0,2,4,6,8,10,12,13` (not all logical CPUs), one native numerical
thread per process (OpenBLAS, OMP, MKL, BLIS, NumExpr, vecLib).
Actual worker CPU and wall measured across publication, not just
decoder timing. Parent process CPU + live-worker /proc user/system
tick deltas (10 ms tick granularity); host per-core busy counters
include unrelated processes. Peak cohort RSS (shared pages counted
repeatedly), PSS (proportional) and USS (private) are sampled
approximately 50 ms RSS / 200 ms PSS/USS, plus boundary samples;
they are observed sampled peaks, not exact simultaneous OS HWM.
Published graph is a reachable-object/immutable-byte size estimate,
not process RSS. The measurement span includes admission, actual
CFITSIO decode, snapshots, transfers, parent canonicalization,
sorting, publication and transactional shard cleanup; input page
preparation and post-load exact graph/digest traversal are outside it.
Startup-inclusive values add measured pool setup and shutdown for a
one-load lifetime; parent imports separately measured. Worker imports
are in setup. Fresh repeated controls and candidate order alternate
in five independent matched repetitions for the 10k shared, 10k
distinct and 3.6k mixed32 representative configurations; screening
1k/worker-count comparisons have 2–3 repeats, chunk sweeps and wider
matrix cases 1–2, documented in the tables. Warm reusable pool runs
also include three successive 10k datasets. Small case timings are
sensitive to startup, CPU ticks and host scheduling; no p95/p99
deployment claim. S.5D historical 11.07s/10.79s are not today's
controls (S.5D previously used a different affinity/timing run).

Real 128/512 = repeats of 13 historical Cep A AVR FITS observations;
Desktop 128/512 = distinct externally prepared FITS metadata and
spectra, not additional real Cep A epochs; shared32 = 13 physical
2,048-channel Float32 templates; mixed32/mixed64 = 128 varying
length/metadata templates; distinct32 = up to 10,000 distinct
physical files copied from the shared32 templates, not 10,000
independent astronomical observations. No deduplication. Old S.5A
fixtures are unchanged. Warm page inputs pre-read; advisory evict
uses POSIX_FADV_DONTNEED only, not a guaranteed cold cache. The
unchanged 65k stress admission guard was evaluated (available
16.91 GiB; system swap occupied 50.32 MiB; no finite cgroup
memory.max in the recorded hierarchy). **Omitted** because zero
active swap is required, despite available memory exceeding 12 GiB.
No swap clearing, relaxed guard or extrapolated 65k result.
[Stress preflight](build/s5d1/measurements/stress-preflight.json).

### Architecture candidates and selected implementation

All three audit candidates execute `FitsSpectrum._for_native` and
`_to_record` in explicitly spawned workers using the real S.5D
decoder. Input occurrence IDs/ordinals are assigned in the parent;
ordered bounded in-flight batches permit out-of-order worker
completion but parent admission is original order. S.5D stable MJD
sort and publication remain authoritative.

* **A (IPC)** pickles already immutable native records. Worker
  numerical bytes, serialized payload and outer executor queue
  representation overlap; parent result/unpickle temporarily copies
  data again. Explicit payload serialize/unserialize and observed
  result-ready-to-arrival intervals measured, not pure OS pipe
  latency. Simpler transport, but expensive for heterogeneous rows.
* **B (shared memory)** parent-owned per-slot segment, 8-byte
  alignment, compact typed metadata and exact dtype/endian offset
  descriptors, shared exact axis within chunk; final immutable
  bytes copied in parent. No rectangular heterogeneous matrix and
  no mutable shared data in a published dataset. Parent owns name
  before submit; workers close mappings, parent closes/unlinks
  incrementally, also after drain/cancel/broken pool. Tested
  resource_tracker cleanup, but no robust speed/memory advantage
  over file shards justifying additional shared-memory ownership.
* **C (temporary numerical shards, selected)** parent owns private
  transaction directory and one unique path per bounded slot;
  worker guarded authoritative decode, sequential aligned writes,
  independent compact serialized metadata/row descriptors; parent
  validates count, identity, capacity, alignment, exact sequential
  nonoverlap (repeated exact axis descriptors may alias), size/dtype,
  reads directly into immutable bytes, merges and unlinks each shard.
  No persistent file-backed or mmap-backed scientific data.
  OS tmp is tmpfs here; staged pages are charged, not treated as free.
  Scratch directory is configurable.

Production C hardens the prototype with a separate incremental
descriptor admission limit (one quarter of chunk_bytes); exact
metadata memoization only when both metadata and its card sequence
were actually admitted in the bounded parent pool. It retains
S.5D's 4 MiB estimated / 16,384-entry exact pool policy; no sharing
by numeric equality or approximate axis equality. Parent merges in
input order, including after admission exhaustion; worker-local
exact pools are discarded at each chunk. Normal ordinary FITS
transport admission checks regular uncompressed local .fits path,
stable file signature, HDU 1 metadata bounds and two fixed-length
real scalar columns before the existing table decoder reads data.
Oversized/unsupported table/header layouts use the old serial path,
not new scientific invalidity. For admitted work the conservative
per-row numerical upper check is 40 bytes/channel + alignment;
actual numerical count includes repeated axes conservatively.
One decoded row of bounded ordinary table/header scratch may
overlap the chunk before a prefix retry; metadata objects and
Python/CFITSIO allocator overhead are not exact byte-budget/RSS
equivalents. Local contexts reuse pools/timestamps within a chunk;
no reuse of mutable scientific row arrays or persisted worker
science caches.

Default chunk count 128, max 256; default numerical bound 16 MiB
per in-flight slot, independent descriptor bytes 4 MiB per slot
plus bounded executor envelope. At most the caller's worker count
in tasks pending; incremental admission and release; a large
heterogeneous chunk returns an ordered prefix and retries remaining
indices (not a truncated dataset). No hidden whole-dataset future
or shared-buffer allocation. Four workers: at most 64 MiB logical
shard bound + 16 MiB inner descriptor bound, plus worker
baseline, one-record scratch, final graph and old dataset if
replacement. This is a transport bound, not a universal input
resource limit or hard resident-memory ceiling.

### Decision table — 10,000 shared32 observations

Seconds, MiB; complete load after workers are ready. Prototype
control/5-repetition results followed by actual hardened public
mode against a new five-repetition S.5D control. Single extra
10k thread/IPC/SHM-8 measurements are explicitly not medians of
five. Graph column includes eager rows, axis and Python metadata;
inner IPC payload is not all wire bytes. Every scientific status
below means actual typed values, axes, rows/RMS/order validated on
these fixtures, not independent physical validation.

| Strategy | Workers | Wall s | Aggregate CPU s | Effective cores | Peak aggregate PSS MiB | Final graph MiB | Inner IPC MiB | Scientific status | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| S.5D serial (5 runs) | 1 | 5.72 | 5.62 | 0.98 | 467.3 | 325.7 | 0.00 | exact | control/default retained |
| S.5D thread (1 run) | 2 | 7.41 | 7.95 | 1.07 | 406.7 | 325.7 | 0.00 | exact | compatibility only |
| S.5D thread (1 run) | 4 | 17.32 | 19.04 | 1.10 | 406.8 | 325.7 | 0.00 | exact | compatibility only |
| S.5D thread (1 run) | 8 | 18.66 | 20.68 | 1.11 | 408.5 | 325.7 | 0.00 | exact | compatibility only |
| A ordinary IPC (1 run) | 4 | 1.93 | 6.90 | 3.58 | 676.7 | 325.8 | 318.28 | exact | audit only |
| B shared memory (5 runs) | 4 | 2.19 | 7.21 | 3.49 | 662.5 | 323.5 | 3.02 | exact | audit only |
| B shared memory (1 run) | 8 | 1.10 | 6.94 | 6.30 | 910.1 | 323.5 | 3.02 | exact | audit only |
| C shard prototype (5 runs) | 2 | 3.79 | 7.26 | 1.91 | 541.1 | 323.5 | 3.02 | exact | hardened below |
| C shard prototype (5 runs) | 4 | 1.98 | 7.15 | 3.61 | 662.8 | 323.5 | 3.02 | exact | hardened below |
| C shard prototype (5 runs) | 8 | 1.42 | 8.10 | 5.85 | 910.9 | 323.5 | 3.02 | exact | not memory-first default |
| Fresh S.5D serial (5 runs) | 1 | 5.35 | 5.34 | 1.00 | 481.5 | 325.7 | 0.00 | exact | default retained |
| C public pool (5 runs) | 2 | 3.47 | 6.82 | 1.97 | 544.3 | 323.5 | 5.02 | exact | accepted opt-in |
| C public pool (5 runs) | 4 | 1.90 | 7.16 | 3.76 | 675.3 | 323.5 | 5.02 | exact | accepted opt-in |

Actual public 2-worker shared32 median 3.47s (3.39–3.48), 3.82s
including pool lifetime, versus serial 5.35s (5.29–5.58):
**1.88s saved**, +62.8 MiB peak PSS, +1.48 CPU-s.
Four workers 1.90s (1.86–1.92), 2.30s pool-inclusive:
**3.45s saved / 2.82×**, +193.8 MiB PSS, +1.82 CPU-s.
Individual worker CPU utilization 83–88% of one core across the
five representative loads, plus parent merge. Host busy fractions
(0,2,4,6,8,10,12,13) were 46,72,78,81,33,68,17,14%; not all
host CPU time attributable to SALSA; the measured process-tree
CPU/wall ratio, not a count of workers, establishes multicore
execution. Median setup/shutdown 0.28/0.07s (2) and 0.30/0.09s
(4); process lifetime aggregate CPU medians (worker CPU reaped
plus measured parent setup/load/shutdown) 7.53 / 8.68s versus
5.34s serial, excluding caller import and post-load audit graph
walk. Worker baseline ~60–65 MiB PSS each. 4-worker median peak
RSS/PSS/USS 796/675/656 MiB versus serial 493/482/476; median
sampled peak allocated tmpfs pages ~15 MiB (2 workers ~7.7).
Budget conservatively PSS plus staging (690 MiB measured separate
peak sum, up to 64 MiB numerical staging reservation); PSS does
not include un-mapped tmpfs/page-cache/kernel charges. Cumulative
313.7 MiB staged is not a simultaneous memory reservation.
Peak published graph ~324 MiB, eager numeric bytes essentially
unchanged at ~312.5 MiB. Small graph differences reflect Python
dtype/metadata identity, not numerical changes.

### Broader matched matrix and absolute budgets

End-to-end warm seconds, compact view; all memory/CPU/IPC/worker
counts and exact ranges in [tables](build/s5d1/tables.md).
Most wider cases are one run (screening only); 1k controls and
three representative finals repeated as specified. Public
4-worker values from actual hardened implementation.

| Workload | N | S.5D serial | Thread 4 | A IPC 4 | B SHM 4 | C shard 4 pilot | C public 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| real | 128 | 0.07 | 0.13 | 0.10 | 0.08 | 0.09 | 0.06 |
| real | 512 | 0.27 | 0.44 | 0.14 | 0.11 | 0.11 | 0.16 |
| desktop | 128 | 0.10 | 0.14 | 0.17 | 0.15 | 0.15 | — |
| desktop | 512 | 0.45 | 0.58 | 0.28 | 0.21 | 0.21 | 0.21 |
| shared32 | 1000 | 0.54 | 0.87 | 0.24 | 0.21 | 0.21 | 0.23 |
| shared32 | 3600 | 2.26 | 3.60 | 1.10 | 1.00 | 1.06 | 0.69 |
| shared32 | 10000 | 5.72 | 17.32 | 1.93 | 2.19 | 1.98 | 1.90 |
| mixed32 | 1000 | 0.66 | 1.12 | 0.54 | 0.38 | 0.34 | — |
| mixed32 | 3600 | 2.26 | 5.13 | 1.98 | 1.27 | 1.16 | 1.31 |
| mixed32 | 10000 | 6.58 | 12.63 | 4.83 | 3.48 | 3.32 | 3.64 |
| mixed64 | 128 | 0.12 | 0.18 | 0.11 | 0.07 | 0.07 | 0.09 |
| mixed64 | 1000 | 0.70 | 1.25 | 0.72 | 0.43 | 0.37 | 0.46 |
| distinct32 | 1000 | 0.54 | 0.92 | 0.23 | 0.19 | 0.19 | 0.22 |
| distinct32 | 10000 | 6.30 | 18.04 | 2.08 | 1.83 | 1.80 | 1.90 |

Actual hardened distinct 10k: serial 5.37s, public 2/4 workers
3.48/1.90s (3.86/2.29s pool-inclusive), 551/682 MiB PSS versus
477, CPU 6.87/7.10 versus 5.37s. Thus both homogeneous workloads
reach the ~5s acceptable budget, four workers reach ~2s warm
(target; not a hard guarantee). Public mixed32 3.6k: serial
2.27s / 563 MiB PSS, 2 workers 2.36s / 691 MiB (reject for this
workload), 4 workers 1.31s / 823 MiB, CPU 4.65s vs 2.27s.
Public mixed32 10k 3.64s one-run / 1,653 MiB PSS; not a memory
saving. Advisory-evicted distinct 10k one-run 6.80s serial vs
2.41s public4 (2.81s pool-inclusive), actual aggregate CPU
5.91/7.86s; not guaranteed physical disk cold. Transactional
10k shared replacement old dataset held: 5.34 vs 1.91s,
849 vs 1,062 MiB sampled PSS; 3.6k mixed replacement 2.26 vs
1.30s, 1,044 vs 1,307 MiB. Old graphs remain immutable and
referenced during measurement, not evicted to manufacture savings.

Chunk sweep 1/8/32/64/128/256, all A/B/C at four workers and 1k
shared/mixed, capacity 16 MiB: tiny tasks amplify scheduling,
large heterogeneous chunks cause byte-prefix retries/head-of-line
delay. 128 homogeneous and 32 mixed tested for final representative
configuration, not automatic chunk policy. See per-task
`numeric_guard_bytes`, actual staging and retry counts in raw JSON.
2 MiB heterogeneous probe completed in 16 ordered prefixes for
128 observations (or serial fallback if an individual record alone
exceeded the bound); production durable test asserts both numeric
and descriptor ceilings and actual prefix count.

### CPU, serialization and storage diagnostics

Fresh scoped S.5D 1k shared32 (instrumented 0.649s): inclusive
read/validate 0.482s, header list 0.194s, header representation
0.030s, table decode 0.033s, card intern 0.027s, metadata intern
0.018s, timestamp parse/MJD 13 calls 0.0021s, immutable capture
5,000 rows/axes 0.011s, snapshot 0.048s, publication 0.0011s.
Mixed32 1k (instrumented 0.812s): header list 0.203s,
table 0.043s, card intern 0.033s, metadata 0.024s, 128
timestamp parses 0.0325s, capture 0.023s, snapshot 0.078s.
[Exclusive/inclusive scopes and call counts](build/s5d1/measurements/control-profile-shared32.json)
and [mixed](build/s5d1/measurements/control-profile-mixed32.json).
Nested scopes are not additive. Shared/mixed: 53/298 new
HeaderCards, 13/128 typed metadata objects, 1,000 native record
creations (exclusive 5.2/6.6 ms), 2,002 unit constructions,
1,000 open/close operations. Counts confirm the existing exact
sharing mechanism remains relevant.

1k shared control serial 0.54s, thread4/8 0.87/1.13s with
1.10/1.11 effective cores; mixed serial 0.66s, thread4/8
1.12/1.20s and 1.11/1.15 cores. Independent-per-thread
pure Python metadata pools, no shared application lock, 4,000
card-intern calls: 1 vs 4 threads 0.061/0.063s, ~0.94/0.96
cores. Pre-opened independent CFITSIO handles, header-list
4,000 calls: 0.646/1.019s, ~1.00/0.99 cores; full header
0.695/0.859s. Table-only calls 0.046/0.049s, ~1.00/1.10
cores. CPU time and switch-interval sensitivity support a
serialized Python/header-object path under CPython's GIL
(e.g. thread8 wall 0.80/1.02/1.09s at 1/5/20 ms switch
interval; tens of thousands of voluntary context switches),
not a direct measurement of GIL wait time or proof that the
GIL is the sole bottleneck. CFITSIO reports reentrant; these
experiments do not isolate allocator, internal CFITSIO locking
or storage contention. [Thread probes](build/s5d1/measurements/thread-probe.json)
and raw per-thread CPU traces. Do not label all thread slowdown
as GIL.

Ordinary IPC vs compact descriptors: actual isolated 128-slot
worker payload sent through a standard-library pipe (five
repetitions per workload/transport), separate outer pickle,
send/receive and unpickle timing. Shared32: A 4.074 MiB wire
payload, 1.31 ms outer pickle, 3.26 ms send / 4.58 ms receive,
0.36 ms outer unpickle; B/C ~0.039 MiB descriptor payload,
4.016 MiB staged, 0.02–0.03 ms send and 0.08–0.10 ms receive.
Mixed32 bounded prefix: A 16.05 MiB payload, 5.03 ms outer
pickle, 12.44/12.47 ms send/receive, 5.63 ms unpickle;
B/C ~0.049 MiB descriptor, 15.99 MiB staged. Send and receive
overlap, not additive; executor envelope/framing and input
messages distinct from inner result bytes. Full prototype raw
tasks include decoder, snapshot, write/flush, inner serialization,
parent deserialization, metadata/axis and immutable capture and
publication CPU/wall; arrival delay includes scheduling.
[Actual pipe probe](build/s5d1/measurements/ipc-probe.json).
Mixed 1k IPC4 ~0.54s/557 MiB PSS versus file4 ~0.34s/476;
homogeneous large IPC can be fast but copies ~318 MiB results
over IPC vs ~3 MiB prototype descriptor / 5 MiB hardened
bounded descriptors. Byte transport work is additional CPU, not a
scientific operation. Scoped public 10k four-worker parent merge
median ~0.45s across matched runs; task profiling at separate
host timing records all workers' task/outside-task wall fractions
and CPU, including scheduling/wait/IPC, not all idle attributable
to a bottleneck. [Public worker profiles](build/s5d1/measurements/public-profile-shared32.json)
and [mixed](build/s5d1/measurements/public-profile-mixed32.json).

Read vs read-only mmap isolated actual 40.61 MiB heterogeneous
shard: median 6.43 ms sequential immutable reads, 5.40 ms
mmap→bytes capture + 0.022 ms map / 0.71 ms unmap; mapped
pages added ~40.61 MiB PSS while touched, allocator retention
in repeated read case prevents interpreting incremental RSS as
allocation volume. No persistent mapping selected and no
scientific array backed by temporary file/shared memory.

Fresh isolated imports medians ~54 ms dataset / 360 ms decoder /
64 ms pool class, FITS-only, no barycorrpy/DE430 loaded. Isolated
4-worker spawn ~0.29–0.30s setup, forkserver ~0.307s
(initial sandbox local Unix socket failure retained in log,
approved isolated rerun), fork ~0.007s only from a single-threaded
process before sampler, no active RAW/DE430 and one numerical
thread; forkserver ~328 MiB setup PSS, fork ~87 MiB (CoW).
1k file4 warm ~0.19–0.22s all three methods. Fork/CoW pilot
not a deployment safety proof; forkserver/helper process and
resource_tracker live until interpreter exit, not scientific
workers. Production deliberately **spawn only**, no automatic
inheritance of parent native library/astronomy state.

### Application concurrency, resource ownership and lifecycle

Independent explicit request coordinators (not nested pools
automatically created by SALSA), identical 8-core affinity.
One large request = 3,600 shared32, two large = 2×3,600;
four independent smaller = 4×1,000. Setup, warm service
and shutdown/burst disposal separately measured; prior data
held while published result is analyzed. These are bounded
one-burst pilots, not production tail latency.

| Workload | Warm burst s | Obs/s | Effective cores | Peak aggregate PSS MiB | Full burst s |
|---|---:|---:|---:|---:|---:|
| analysis-file4 | 1.20 | 2993 | 4.20 | 690.4 | 2.50 |
| analysis-serial | 2.32 | 1554 | 1.95 | 458.6 | 3.22 |
| four-small-file2 | 0.71 | 5607 | 6.65 | 1017.2 | 2.16 |
| four-small-serial | 0.86 | 4633 | 3.78 | 543.1 | 1.57 |
| mixed | 2.37 | 1997 | 3.90 | 1183.1 | 3.98 |
| one-large-file2 | 1.78 | 2027 | 1.88 | 447.2 | 2.86 |
| one-large-file4 | 1.18 | 3052 | 3.51 | 572.8 | 2.45 |
| one-large-file8 | 0.82 | 4404 | 5.74 | 823.0 | 2.25 |
| one-large-serial | 2.22 | 1618 | 1.03 | 345.5 | 2.87 |
| two-large-file2 | 1.89 | 3800 | 3.90 | 750.8 | 3.22 |
| two-large-file4 | 1.43 | 5045 | 6.52 | 1001.5 | 2.91 |
| two-large-serial | 2.55 | 2828 | 1.99 | 562.9 | 3.23 |

Small independent serial processes are the memory-first choice:
four small serial vs four 2-worker internal pools 0.86/0.71s
warm but 1.57/2.16s full, 543/1,017 MiB PSS. Two large
serial vs two 4-worker pools 2.55/1.43s, 563/1,002 MiB.
One 3.6k file8 reaches 5.74 effective cores but 823 MiB PSS
vs file4 573 and serial 346. Mixed 3.6k process4 + 1k serial +
128 Float64 serial succeeded with accurate independent results.
Concurrent analysis of 3.6k older data (nearest curve + exact
result repr/hash; not just numerical kernel) remained consistent,
5/9 rounds for process4/serial, median 234/269 ms per round.
Full data, CPU and observation-level digests in
[application measurements](build/s5d1/measurements).
Do not give every request all available cores. Begin with
independent sequential requests; consider explicitly owned
2-worker pool for homogeneous large individual request when
memory and latency budget permit; 4 for latency-critical
10k homogeneous on this host, 8 not recommended default.
Ragged data, retained replacement and overlapping pools charge
actual payload and cohort memory. No automatic worker-count or
server-wide admission policy is introduced.

Natural 60/300-request repeated mixed small FITS constructions
(real 13, shared 128, mixed 32; every tenth malformed, older
dataset retained; external immutable view retained periodically)
for serial and A/B/C audit and public C. 300-request peak
RSS/PSS/USS MiB: serial 101/93/93; A 518/391/369;
B 488/364/343; C prototype 480/358/336; public C 483/358/337.
Public 60-request PSS 357, 300 last live PSS 357 (including live
cohort), post-close parent RSS 95/97. No forced GC/allocator
trim, no claim of zero allocator retention. Zero live tracked
datasets/records after release; external views exact and
unwriteable, old dataset exact after failed replacement.
Public 300-request cohort FDs 76–77 (76 at end), maps
3273→3278 (warm module/allocator mappings), parent after
shutdown 6 FDs; mp helper persists only with interpreter.
No retained transport mappings/shards or orphan worker PIDs
at tested boundaries. All B segment names absent after every
load/failure including injected worker death and cancellation;
no resource_tracker orphan segment warnings.
[Lifecycle measurements](build/s5d1/tables.md#native-lifecycle).

Audit A/B/C each 283 real/mixed/edge warning-free occurrences
actually process-decoded, all records typed metadata/RMS and
five rows including dtype, endian and exact bytes compared.
296 independent path occurrences with overflow/dubious-year
warnings (18 warnings) use original serial fallback, exact
content/multiplicity/order and warning-as-error first result.
Early/middle/late invalid FITS/date/complex-header/missing
(12 positions per strategy), out-of-order actual arrival
[64,0] retains first ordinal error. Spawn worker death during
decode and B/C transport, broken pool disposal/new pool;
parent publication fault, cancellation with in-flight slots,
descriptor corruption and oversized fallback; stable ordering,
flags, stream EOF/untouched later stream, duplicate timestamps
and filenames, exact cross-worker metadata/axis sharing,
external immutable views and independent writable adapters.
Public tests also check five warning filter actions and
NumPy callback serial behavior, copied/changing ERFA leap
table across reused pool, unsupported HDU and budget guard,
partial pool exhaustion, strict descriptor overlap/range,
broken worker and startup failure recovery. No RAW astronomy
initialization or DE430 handle in FITS workers.

At 512 distinct high-cardinality Desktop headers the original
audit protocol-5 fingerprint drifted with object memo identity
(serial vs threads vs process). It is *not* a value-canonical
hash at exhausted metadata pool. The failed pilot is retained;
rerun direct typed per-field/per-row byte comparison, canonical
value SHA-256, original indices, masks and axes proved exact.
All three transports and thread checked; hardened public actual
512 and 608 (repeat exhausted tail) occurrences exactly equal,
metadata and card-sequence counts exactly 512 and 608,
respectively, matching serial admission. No tolerance or
historical reference changed. [Direct checks](build/s5d1/measurements/public-high-cardinality-exact.json),
[transport verification](build/s5d1/measurements/transport-verification.json).

### Accepted explicit public API and limitations

Production changes limited to
[`_process_fits.py`](ncu_salsa_rt4/_process_fits.py),
lazy export, the optional `SpectralDataset.from_fits` parameter,
one guarded private native HDU admission hook before the
unaltered authoritative decoder, and private metadata admission
status. [Durable tests](tests/test_fits_process_ingestion.py).
Sequential default and existing threaded max_workers behavior
unchanged. Pool is explicitly entered, caller-owned, process-local,
reusable one active process transaction at a time and closed
deterministically; no hidden executor or observation store.
`max_workers` on the pool is separate from existing threaded
`max_workers` on from_fits; combining non-default threaded count
with a pool raises ValueError. Optional scratch_dir is a writable
local directory, default OS temporary directory. Pool defaults
2 workers, chunk_size=128, chunk_bytes=16*1024**2; validated
worker range 1–32, chunk 1–256, bytes 64 KiB–64 MiB. Set native
numerical thread limits before worker startup at application
level. Spawn requires safe main-module import, e.g.:

```python
from ncu_salsa_rt4 import FitsIngestionPool, SpectralDataset

def main():
    paths = [...]  # stable ordinary local FITS paths
    with FitsIngestionPool(max_workers=2, chunk_size=128) as pool:
        dataset = SpectralDataset.from_fits(paths, process_pool=pool)
        # Later request may reuse this explicitly owned pool.
        # dataset remains valid even after pool closure.
    return dataset

if __name__ == "__main__":
    main()
```

Existing input admission, explicit flag_file/flagged_names,
sorting and occurrence IDs belong to parent. No new data
rejection/exclusion/conversion by units. Stable file contents
and scientific configuration required for transaction (do not
modify files, ERFA table or scientific global config concurrently).
State snapshot includes ERFA leap table, Astropy time parser
and NumPy error policy; worker compares after a chunk, parent
before publication. No warning replay with a different registry:
any worker warning/data error/unsupported or oversized category
drains/cancels bounded work, drops partial result and rereads the
original transaction serially under caller filters. Stream and
custom numeric callback/log modes take serial path before worker
dispatch, preserving caller-owned stream state. This intentionally
costs extra I/O/latency for fallback categories; no claim of speedup
there. Stable paths required, no stronger guarantee for
concurrently rewritten files or arbitrary monkeypatch/global
config race. Actual data-error order preserved; infrastructure
failure (broken worker pool, parent publication failure) is a
transaction failure, not assigned a scientific input ordinal.
A broken pool must be closed and replaced explicitly. Cancellation
drains in-flight bounded tasks before removing directory (not
instant forced asynchronous native cancellation).
`loading_workers` reports distinct workers contributing to
successful process publication; serial fallback reports 1.
Returned datasets and views are independent of pool, shard,
worker and lifecycle. Existing legacy FitsCube entry points
unchanged; from_directory forwards explicit options.

Native libraries, kernel cache and allocator memory are not
bounded solely by descriptor/row cap; no application-wide
admission or unsupported arbitrary input resource guarantee.
Other OS/platform/dependency combinations and sustained
multi-user service budgets need deployment validation in their
authorized phase. No forced parent SIGKILL/power-loss recovery
promise; tested normal exceptions, cancellation, worker death,
explicit shutdown and successful disposal. Process helper/IPC
resources have standard multiprocessing interpreter lifetime.
No production numerical shared-memory segments or persistent
file mapping (standard multiprocessing synchronization still uses
its own allocator/IPC resources). No scientific correction authorized.

### Final filesystem, canonicalization and pool-cycle diagnostics

| Scratch filesystem | Workload | 3-run median warm s | CPU s | Sampled peak PSS MiB | Sampled peak staged allocated MiB |
|---|---|---:|---:|---:|---:|
| btrfs | mixed32 | 2.76 | 9.91 | 822.7 | 21.4 |
| tmpfs | mixed32 | 3.49 | 12.62 | 824.2 | 22.1 |
| btrfs | shared32 | 7.46 | 28.38 | 677.1 | 14.9 |
| tmpfs | shared32 | 5.39 | 19.62 | 677.1 | 15.4 |

Scratch Btrfs is local NVMe filesystem, tmpfs uses RAM; no fsync/persistence requirement, file cache may remain until reclaimed. Sampled allocated bytes are not all necessarily resident on Btrfs; charge page-cache/kernel/reserve in application budget. Three alternating matched runs per workload/filesystem, not a generic disk latency promise. These later runs had substantially slower CPU/wall timing than the early matched interval despite unchanged source, dependency versions and affinity; do not extrapolate early timing as a universal host guarantee.

| Later 10k shared32 sanity | 3-run median warm s | Range s | CPU s | Cores | PSS MiB | Pool-inclusive s |
|---|---:|---:|---:|---:|---:|---:|
| archived | 8.01 | 6.74–11.16 | 8.09 | 1.01 | 471.3 | 8.01 |
| promoted | 8.63 | 6.99–9.18 | 8.54 | 1.01 | 471.8 | 8.63 |
| public4 | 4.80 | 4.10–5.95 | 18.10 | 3.75 | 675.3 | 5.61 |

These three alternating contemporaneous triples use the actual promoted default and public4 versus archived S.5D. A standalone later promoted default sample (9.70s) is not compared to the early 5.35s control. The late run detects host timing drift; use matched controls, not cross-interval ratios. The provisional 2/5s budgets are achieved in the primary matched five repetitions, not guaranteed under changing host conditions. The opt-in decision is supported by the matched multicore relative improvement, explicit memory charge and complete preservation gates.

Later fixed single-core (CPU 0) 1k serial sanity, five alternating pairs: archived median 1.46s [0.87–1.87], promoted 1.59s [1.06–1.95]. Overlapping broad ranges even with identical fixed affinity; no precise attribution of this difference to tiny guard/admission-status code changes. Default behavior exactly preserved; do not claim performance identity or benchmark cross-interval ratios. Further controlled steady-host timing can refine the estimate.

| Public scoped parent canonicalization | Calls | Admitted | Wall s | CPU s | Total merge s |
|---|---:|---:|---:|---:|---:|
| shared32 (10000) | 1027 | 1027 | 0.114 | 0.109 | 0.891 |
| mixed32 (3600) | 3600 | 3600 | 0.330 | 0.321 | 1.439 |
| desktop (512) | 512 | 447 | 0.087 | 0.086 | 0.187 |

20 additional fresh public 2-worker pool startup/close cycles after real 13-file loads, natural cleanup: parent FDs 3 initially, 6–6 post-close, stable maps (630), standard multiprocessing deleted arena FDs and tracker pipe, no growing worker PID set, no shard mappings, all scientific weakrefs dead. [FD/map targets](build/s5d1/measurements/pool-cycles.json).

### Scientific regression and final integrity

| Gate | Outcome |
|---|---|
| Current SALSA suite (including new tests) | [289 passed, 2 xfailed, 48 warnings in 309.51s (0:05:09)](build/s5d1/after/current.log) |
| Frozen historical + S.5B/S.5C | [88 passed, 106 warnings in 173.27s (0:02:53)](build/s5d1/after/regression.log) |
| Focused S.5D.1 process tests | [17 passed in 33.26s](build/s5d1/after/focused.log) |
| SSDDR selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings in 45.36s](build/s5d1/after/ssddr.log) |
| Online analysis/binary/viewer | [42 passed in 20.14s](build/s5d1/after/online.log) |

Frozen historical gates used the checksum-verified archived SSDDR
revision under build/s2/historical-ssddr; selected consumer tests
used the current unchanged sibling. 377 distinct SALSA passes and
two existing expected failures (289 current + 88 frozen), including
17 new focused process tests.

All 868 historical array hashes **exact** against accepted S.5D,
all 16 native-record occurrences exact; previous accepted S.4
16 LSR/Vdop differences only (852 historical hashes against
that older control), not hidden by regenerated references.
S.5D independent 632-occurrence FITS comparison through
public process API (including serial fallback for warning and
stream categories) byte-identical to S.5D; fresh promoted
source capture also exact. Actual warning-free and high-cardinality
process transfer tests complement fallback coverage.
All 36,578 S.3 Desktop values and all 18 S.4 time-series cases
unchanged, fresh 126 Desktop output table hashes checked.
Prior input/fixture/frozen NPZ/astronomy/artifact hashes,
including 10,781 fixture hashes, 635 S.5D artifacts and all
S.2–S.5C manifests, dependency RECORD and installed record entries
reverified. All 14 measured payload workload groups accounted
for, with direct typed comparisons for the memo-sensitive
high-cardinality case.
No RAW/DE430 lifecycle change, no changed numerical conventions,
no relaxed tolerance, no changed project version/dependency,
no sibling repository change. Earlier AGENTS.md byte prefix
unchanged. [Verification driver](build/s5d1/scripts/verify.sh),
[final integrity](build/s5d1/after/integrity.json),
[exact capture](build/s5d1/measurements/exact-public-process.json).

**Verdict: S.5D.1 implemented and verified for explicit opt-in
temporary-shard spawned FITS ingestion on the recorded host.**
Retain S.5D sequential default/thread compatibility; A/B and
fork/forkserver remain audited alternatives, not production
execution strategies. Meaningful single-dataset multicore
acceleration and the ~5s acceptable homogeneous budget met in
the primary matched interval, ~2s warm with four workers;
latency is not guaranteed under later host timing drift. Pay the
measured additional cohort
memory/CPU, explicitly choose resource budget and lifecycle.
No automatic application concurrency/admission change.
Stop for maintainer review; do not begin S.5E, commit, push or
release.


## Phase S.5E — spectral analysis performance and memory optimization (11 December 2026)

**Scope.** S.5D.1 accepted at a1ff73102de083007cfab193c0504a89c263f43c.
S.5E only, native S.3 analysis, permanent scientific preservation
constraint controlling. No change to science, FITS/RAW ingestion,
astronomy, immutable storage, S.4 time-series algorithms, public
result contracts, dependencies, version 0.2.0 or sibling repositories.
No resampling/interpolation/approximate axis grouping, unit-based
conversion/inference/rejection, new estimator or covariance correction.
Python/NumPy existing stack only. No S.5F implementation.

[Archived S.5D.1 source](build/s5e/control),
[environment/preflight](build/s5e/before/preflight.json),
[full measured tables](build/s5e/tables.md),
[summary](build/s5e/summary.json),
[raw measurement and scope profiles](build/s5e/measurements),
[reproducible scripts](build/s5e/scripts),
[manifest](build/s5e/manifest.json).
Staged candidate, ablations and rejected prototypes separate from
the promoted source. Prior AGENTS and all old historical artifacts
preserved.

### Control and measurement protocol

Fedora/Linux x86-64, i7-13650HX, CPython 3.11.18, NumPy 2.4.2,
Astropy 7.2.0, fitsio 1.4.2, pandas 3.0.5, PyERFA 2.0.1.5;
same dependency RECORD identities as accepted S.5D.1. Single
physical CPU affinity 0 and one native numerical thread for
operation-only timings (OpenBLAS/OMP/MKL/BLIS/NumExpr/vecLib).
Concurrent experiments separately on eight distinct physical
cores 0,2,4,6,8,10,12,13, identical policy across roles.
First reproduce S.3/S.5A workload controls, then fresh
archived S.5D.1 vs final candidate on the **same input object in
the same process**, alternating role order per repetition.
Five pairs for shared/mixed 1k and 10k and distinct-compatible
1k; two pairs for wider matrix. Screening, pre-direct-scalar
and later final intervals retained separately; not matched across
host-load intervals. Host CPU/wall timing changed even with
fixed affinity, so report role medians/ranges and within-pair
median saved milliseconds (not always difference of medians).
No concurrent test suite during timings; no forced GC/trim.
Initial reproduced shared1k wall ms (separate control interval):
nearest 5.7, local/physical/reference AOV 9.9/12.9/9.8,
AOT 9.7, full/physical/channel integration 42.8/20.6/16.6,
peak 29.8, variability 151.1. Initial shared10k single-run
full integral 428.9ms, mixed10k 1319.2ms. These fresh baseline
files are not the later paired controls; no cross-interval
speedup claim. All 15 baseline workload JSONs retained.

Analysis span excludes FITS ingestion/dataset construction,
post-load fingerprint/graph traversal/export audit, and separate
instrumented profiling. Construction separately measured in
each JSON. Linux reset peak RSS and live RSS/PSS/USS before,
after publication and after disposal; sampled allocator/process
memory, not an exact C allocation trace. Retained result graph
is sys.getsizeof traversal excluding dataset-owned objects;
audit identities/snapshots outside computation timing, allocator
retention can mask incremental RSS. Tracemalloc and scoped
allocation counts are separate instrumented runs. Explicit
array constructor bytes/counts, view/ufunc-return counts and
tracked exclusive/inclusive spans in raw files; not all
internal NumPy allocations observable via Python hooks.

Fixtures: original deterministic S.3 synthetic distinct Float32
rows, shared 2,048 channels or ragged four axes 1,024/2,048/
8,192/22,000. Real Cep A 13/128/512 repeats 13 historical
observations; not additional observed epochs. Mixed64 128/1k
reads S.5A actual Float64 fixtures. Exact-distinct compatible
128/1k: each axis shifted by a distinct 1e-11 km/s increment
within original reference tolerance. Incompatible grids
intentionally reject common-grid operations, not cost-free
successful results. Nearest 1.2; channels 101–120 inclusive;
physical [-2,4], reference mapping from first record and full
native. Broad [-15,15], full AOV, entirely unavailable
1e5 km/s and broad peak up to 1,024 channels separately;
focused irregular/empty/singleton/ties/nonfinite fixtures.

65k stress omitted: unchanged guard, available 14.90 GiB, occupied swap 2703.34 MiB. Requires zero active swap and ≥12 GiB available plus ≥8 GiB remaining for finite cgroup bounds. No relaxation/forced swap clearing/extrapolation. [Guard](build/s5e/measurements/stress-preflight.json).

### Attribution and exact production choices

The existing S.3 selection and noise factors were already memoized
per exact axis. Profiling showed no reason for a global selection
cache. Control shared 1k nearest had 4,001 _mean calls, 4,000
native row accesses, 1,000 CurveRow and ObservationInfo
constructors, one axis selection search; repeated unit provenance
traversal. Integration cost dominated ordered sums and allocations;
interleaved mixed full integration computed widths 1,000 times
for four exact axes. AOT already streams epochs. Peak requires
whole-row complete validation, candidate/tie algorithm and
five small reductions. Variability dominated by per-epoch errors,
extrema/residuals/weighted moments. [Control](build/s5e/measurements/profile-control-shared-1000.json),
[mixed](build/s5e/measurements/profile-control-mixed-1000.json),
[distinct compatible](build/s5e/measurements/profile-control-compatible-1000.json)
and corresponding candidate scope/cProfile files. Exclusive tracked
selection, constructors and provenance, numerical helper spans,
allocations and trace peaks for every applicable major operation
in [full tables](build/s5e/tables.md); nested times not additive.

Promoted only [spectral_analysis.py](ncu_salsa_rt4/spectral_analysis.py)
and [focused tests](tests/test_spectral_analysis_optimization.py).
Original geometry, selection, midpoint/outer bins, inclusive
channels, stable ordering, public dataclasses, error models,
strict peak tie and ordered-sum functions preserved; original
scalar paths available for exceptional configurations.

* Nearest/singleton: directly read a stored typed scalar from
  immutable bytes using fixed dtype-to-Struct readers for
  explicit-endian Float32/64 and signed/unsigned integers,
  preserving Python binary64 conversion, no sliced intermediate
  ndarray. Other/extended native types original NumPy conversion.
  180,000 random stored-bit scalar comparisons exact, including
  nonfinite and signed-zero bit patterns; no new FITS decoder or
  data cache. Five late matched scalar-access triples (not the
  final benchmark interval), existing staged view→direct
  66.49→51.86 ms shared10k, 88.26→71.24 mixed10k.
* Bounded operation-local unit declaration identity-pair memo
  (128 pairs), count every original occurrence; exact unit
  diagnostic values, no exclusion/inference/conversion.
  Existing exact SelectedChannels memo reused. Reference-local
  tolerance cached lazily for normal distinct-compatible axes
  while every distinct candidate compared to first reference
  using original tolerance; reference Float64 cast/spacing/local/tolerance and candidate difference are native-row-scale, not an epoch matrix; exact sharing separate from
  approximate scientific compatibility. Extreme spacing/
  nondefault underflow policy retains original predicate.
* Bounded exact axis groups in windows of ≤128 observation
  references (no full dataset copy or padded ragged matrix).
  Restore original output ordinals. Narrow selected count ≤512
  and repeated exact axis: reusable flat Float64 scratch
  ≤256 KiB. AOV work = 4×B×(count+1)×8 with explicit +0,
  sequential add.accumulate, original Python division.
  Integration gather + terms = 2×4×B×count×8 simultaneous,
  byte ceiling determines B, exact adjacent sum, multiply
  actual width then divide by 2, ordered prefix +0 and
  RMS-only uncertainty. No hidden reduction reordering.
  Nonfinite totals fall back to original scalar computation
  to preserve even NaN payload/sign, extended dtype and
  wide/empty/singleton choices observation-local.
* Integration width cache keyed exact axis ≤512 KiB, admit
  repeated axis/shared block, seen-ID table ≤256. Last-axis
  width and temporary diff one native row; original scalar
  noise-factor memo. Broad/full fresh trapezoid terms
  accumulated in place with explicit initial +0; removes
  extra ordered-prefix row on finite path, nonfinite uses
  original terms/prefix (rare one-row overlap). Empty NaN,
  singleton zero/zero and partial coverage unchanged.
* AOT four Float64 accumulators, each observation update in
  original epoch order, _rms converted once per record,
  original scaled hypot overflow fallback and singleton,
  no epoch block or new extra numeric matrix.
* Peak repeated max selection in bounded Float64 work,
  use only unique top values and strict lower next value,
  historical strict-swap fallback for all ties/cutoff ties.
  Original complete-sample validation in order, including
  invalid values outside selected interval. Same selected
  indices for four pols and actual per-record axis velocity.
  Small sequential Python binary64 +0 sums, original ordered
  fallback for nonfinite/extended types. Intensity work
  bounded by 256 KiB with conservative 256 bytes/record
  index/value/boolean allowance; bounded row views reused.
* Variability reuses three native-row Float64 buffers
  (error, delta, residual/weight term), exact masked extrema
  copies and in-place arithmetic, original per-epoch order.
  Admit when 48×width ≤256 KiB including conversion and
  bool temporaries; wider/extended/nonfinite intermediate
  cases reset partial state and use original scalar-epoch
  loop. Mean, effective uncertainties, extrema/ties, significance
  cuts, weighted moments, chi-square mean convention and
  zero/invalid handling/final flags unchanged. Existing
  combined variability API, no new requirement to run other
  calculations. Caller non-default underflow policy for
  grouped curve/AOT/peak paths retains original loop.

Numerical block budget covers simultaneously live row matrices,
separate width memo ≤512 KiB, small output/finite/index vectors
and bounded Python refs separate. Additional reservation
≤768 KiB plus existing one-native-row widths/diff, fallback
scratch, original per-axis scalar selection/noise descriptors,
output/provenance and native allocator/NumPy workspace.
Not a universal arbitrary-width input/RSS ceiling. No data,
executor or result cache persists. Scalar results share metadata/
RMS only, not samples; AOT/variability new immutable output
rows and existing axis.

| Shared 1k instrumented variability phase | Control ms | Candidate ms |
|---|---:|---:|
| Mean/RMS | 12.18 | 12.40 |
| Effective error | 86.59 | 82.15 |
| VI extrema | 48.90 | 43.58 |
| Chi residual | 40.59 | 40.82 |
| FI weight/moment | 64.50 | 50.36 |
| VI final | 0.08 | 0.09 |
| Chi final | 0.05 | 0.05 |
| FI final | 0.13 | 0.12 |
| Flags | 0.13 | 0.15 |

Exact source-instrumented [phase scopes](build/s5e/measurements/variability-phases.json), common error and mean work shared by established combined API; not separate independent end-to-end public statistic calls.

### Scratch sweep, allocation and rejected large blocks

256 KiB, 1/4/16/32 MiB screened, same input/role order per
comparison; [shared timing](build/s5e/measurements/screen-shared-1000.json),
[mixed](build/s5e/measurements/screen-mixed-1000.json), [shared allocation](build/s5e/measurements/scratch-memory-shared.json),
[mixed](build/s5e/measurements/scratch-memory-mixed.json).
Traced peak below includes live result/Python/NumPy tracked
allocations. Larger ceilings can be clipped by window count.

| 1k experiment | Scalar control MiB | 0.25 MiB | 1 MiB | 4 MiB | 16 MiB | 32 MiB |
|---|---:|---:|---:|---:|---:|---:|
| Shared physical AOV | 0.35 | 0.60 | 1.35 | 1.56 | 1.56 | 1.56 |
| Shared full integration block | 0.57 | 0.94 | 1.69 | 4.69 | 16.68 | 16.68 |
| Mixed full integration block | 1.18 | 1.50 | 2.25 | 5.03 | 17.03 | 31.80 |
| Mixed full AOV block | 0.51 | 0.72 | 1.32 | 4.10 | 15.80 | 21.84 |
| Variability row blocks | 0.72 | 0.72 | 1.37 | 4.33 | 11.06 | 11.06 |
| Variability reuse | 0.72 | 0.65 | 0.65 | 0.65 | 0.65 | 0.65 |

Shared 1k narrow AOV 256 KiB ~5.9 vs ~10 ms; more scratch
no material gain. Narrow physical integration gather ~13 vs
~21 ms; homogeneous full block often slower and large scratch;
broad/full retain scalar path. Mixed full integration block
32 MiB traced 31.8 MiB vs scalar 1.18, not warranted.
Variability 4 MiB row-block ~124 vs ~153 ms screen but 4.33
vs 0.72 MiB trace; native-row reuse ~137 ms and 0.65 MiB
trace selected memory-first. Strided accumulate / channel-major
blocks slower. Argpartition peak alternative less favorable
scratch and latency than argmax unique top-three. No block
AOT, negligible benefit would not justify complexity.

| Actual final 1k scope | Traced peak KiB C→N | Explicit np.empty calls C→N | Width calls C→N |
|---|---:|---:|---:|
| shared nearest | 359→355 | 0→0 | 0→0 |
| shared channel_aov | 357→449 | 4002→3 | 0→0 |
| shared physical_aov | 357→611 | 4001→2 | 0→0 |
| shared integration_full | 585→563 | 4003→3 | 1→1 |
| shared integration_physical | 532→936 | 4003→4 | 1→1 |
| shared aot | 213→214 | 0→0 | 0→0 |
| shared peak | 488→703 | 6002→19 | 0→0 |
| shared variability | 732→664 | 0→12 | 0→0 |
| mixed nearest | 360→356 | 0→0 | 0→0 |
| mixed channel_aov | 357→385 | 4005→6 | 0→0 |
| mixed physical_aov | 377→622 | 4004→2006 | 0→0 |
| mixed integration_full | 1210→1276 | 4012→12 | 1000→4 |
| mixed integration_physical | 626→966 | 4012→14 | 1000→4 |

Additional bounded narrow/peak scratch is measured, not free; broad shared integration and variability traced peak reduce. Width memo mixed full 1,000→4 calls. Same retained result graph; all live/peak RSS/PSS/USS and allocation/selection/provenance/numerical scopes per operation in full tables.

### Matched final absolute latency / decision

Fresh final same-input five pairs at 10k homogeneous. Wall and CPU
milliseconds; peak RSS/result graph MiB. Evaluate provisional
budgets in actual final interval, not earlier faster host interval.

| Operation | Target/acceptable ms | Wall C→N | Paired ms saved | CPU C→N | Peak RSS C→N | Result graph C→N | Budget |
|---|---:|---:|---:|---:|---:|---:|---|
| nearest | 20/50 | 88.8→70.4 | 18.3 | 88.5→70.1 | 530.1→530.1 | 3.31→3.31 | above |
| channel_aov | 30/100 | 154.9→93.5 | 64.3 | 152.9→93.3 | 530.5→530.4 | 3.31→3.31 | acceptable |
| physical_aov | 50/100 | 195.7→131.6 | 66.1 | 193.5→131.3 | 530.4→530.1 | 3.31→3.31 | above |
| reference_aov | 50/100 | 173.1→92.0 | 89.5 | 172.6→91.2 | 530.1→530.5 | 3.31→3.31 | acceptable |
| aot | 80/150 | 139.3→114.2 | 25.0 | 138.9→113.9 | 531.1→531.1 | 0.93→0.93 | acceptable |
| integration_full | 100/300 | 651.0→567.3 | 83.7 | 644.4→560.9 | 530.1→531.0 | 4.91→4.91 | above |
| integration_physical | 80/300 | 338.8→192.8 | 153.9 | 338.0→187.3 | 550.9→531.2 | 4.92→4.92 | acceptable |
| integration_channel | — | 251.4→130.3 | 118.9 | 250.8→129.9 | 550.9→537.1 | 4.92→4.92 | — |
| peak | 100/150 | 454.9→247.7 | 205.7 | 451.3→243.4 | 538.3→541.6 | 4.15→4.15 | above |
| variability | 500/2000 | 2207.6→1994.4 | 213.2 | 2192.1→1974.7 | 536.9→536.9 | 1.07→1.07 | acceptable |

Not all targets met, notably full ordered integration, peak
and result-wrapper-limited nearest. Strong absolute savings in
narrow integration, AOV and peak; mixed wide/full AOV limited
gain. Variability 1k role medians affected by drift despite
alternating order; paired samples preserved. Do not claim
universal speedup or cross-interval ratios.

Broader wall ms control→candidate, representative 5 pairs and wider 2-pair cases, exact rejection where incompatible.

| Workload/N | Nearest | Channel AOV | Physical AOV | Ref | AOT | Full int | Phys int | Chan int | Peak | Var |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real/13 | 0.2→0.1 | 0.3→0.3 | 0.3→0.3 | 0.3→0.3 | 0.3→0.3 | 1.0→1.0 | 0.5→0.4 | 0.5→0.3 | 0.9→0.5 | 5.5→4.3 |
| real/128 | 1.1→0.6 | 9.9→1.3 | 2.3→1.5 | 2.0→1.7 | 2.0→1.8 | 8.7→8.3 | 3.9→2.0 | 3.5→1.5 | 6.5→3.2 | 32.8→29.2 |
| real/512 | 4.3→2.6 | 8.0→5.0 | 11.1→6.1 | 10.5→4.7 | 7.2→6.1 | 32.3→29.3 | 14.4→6.8 | 13.1→4.9 | 24.1→11.2 | 113.3→102.7 |
| shared/128 | 1.0→0.5 | 1.8→1.2 | 2.4→1.7 | 1.9→1.2 | 1.7→1.5 | 7.9→7.4 | 3.8→2.3 | 3.0→1.3 | 5.6→3.1 | 30.0→25.4 |
| shared/1000 | 8.6→4.0 | 15.0→9.1 | 19.3→13.5 | 14.6→9.2 | 13.9→11.2 | 70.2→60.5 | 32.3→23.4 | 25.5→10.4 | 45.7→40.9 | 332.8→372.1 |
| shared/3600 | 49.7→22.6 | 92.1→70.0 | 119.7→101.3 | 85.8→52.7 | 77.7→62.5 | 371.9→330.8 | 174.9→121.6 | 131.5→57.9 | 242.2→111.5 | 1110.3→940.7 |
| shared/10000 | 88.8→70.4 | 154.9→93.5 | 195.7→131.6 | 173.1→92.0 | 139.3→114.2 | 651.0→567.3 | 338.8→192.8 | 251.4→130.3 | 454.9→247.7 | 2207.6→1994.4 |
| mixed/128 | 1.1→0.5 | 1.9→1.2 | 4.0→3.6 | 2.2→1.5 | reject | 26.2→23.7 | 7.1→5.2 | reject | reject | reject |
| mixed/1000 | 8.0→3.9 | 14.9→9.1 | 31.6→27.6 | 17.4→11.2 | reject | 200.9→179.6 | 54.3→40.1 | reject | reject | reject |
| mixed/3600 | 29.5→13.1 | 56.2→33.3 | 112.9→109.7 | 64.9→49.4 | reject | 711.2→629.4 | 198.8→157.2 | reject | reject | reject |
| mixed/10000 | 89.5→68.7 | 153.8→90.9 | 307.4→270.6 | 192.9→142.6 | reject | 1957.9→1696.5 | 534.9→430.4 | reject | reject | reject |
| mixed64/128 | 1.7→1.3 | 2.1→2.1 | 3.4→3.3 | 2.6→2.6 | reject | 29.8→29.3 | 5.9→5.8 | reject | reject | reject |
| mixed64/1000 | 7.9→4.6 | 13.3→9.6 | 20.1→17.5 | 15.1→11.4 | reject | 166.1→153.5 | 39.9→25.7 | reject | reject | reject |
| compatible/128 | 1.6→1.1 | 2.0→2.0 | 2.9→2.9 | 2.2→2.2 | 3.3→2.3 | 10.0→9.5 | 5.1→7.5 | 5.8→4.9 | 7.1→3.9 | 27.6→22.4 |
| compatible/1000 | 13.1→9.2 | 16.1→15.4 | 23.1→22.6 | 18.5→17.7 | 26.2→17.5 | 79.3→75.4 | 41.1→37.5 | 45.7→36.0 | 55.4→29.2 | 206.3→180.2 |

| Wide/empty 10k | Shared C→N ms | Mixed C→N ms |
|---|---:|---:|
| aov_full | 414.9→391.3 | 1146.7→1147.2 |
| aov_broad | 337.3→325.8 | 883.2→829.6 |
| aov_unavailable | 35.3→23.6 | 29.1→21.8 |
| integration_unavailable | 35.8→24.5 | 34.6→24.3 |
| integration_broad | 561.7→500.7 | 1379.6→1163.7 |
| peak_broad | 525.6→240.7 | reject |

### Reordered alternatives and actual downstream effects

Ordered reduction probe across widths 20/300/2048/8192/22000,
1/4/16/64/128 lanes and adversarial cancellation: contiguous
pairwise add.reduce changed 930 results, max absolute 464,
max relative 8.44e-13; transposed reduce changed 3, max
absolute 160. Shape-dependent implementation order is not
a guaranteed scientific order. Ordered accumulate layouts
and explicit vector loop exact but no practical improvement
from transposed/loop. [Reduction probe](build/s5e/measurements/reduction-order.json).
No pairwise/dot/reordered path accepted. Actual S.3 operation
experiment substituting pairwise sum for _ordered_sum:

| Operation | Changed fields | Max abs | Max rel | Mask diffs | Signed-zero diffs | Discrete diffs | Changed export lines | Downstream prepared changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shared channel_aov | 1000 | 7.11e-15 | 3.98e-16 | 0 | 0 | 0 | 1000 | 1000 |
| shared physical_aov | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| shared reference_aov | 1000 | 7.11e-15 | 3.98e-16 | 0 | 0 | 0 | 1000 | 1000 |
| shared aov_full | 1000 | 1.78e-15 | 1 | 0 | 0 | 0 | 1000 | 1000 |
| shared integration_full | 8821 | 5.86e-14 | 1 | 0 | 0 | 0 | 0 | 3955 |
| shared integration_physical | 7489 | 1.95e-14 | 2.03e-15 | 0 | 0 | 0 | 0 | 2874 |
| shared integration_channel | 2579 | 7.11e-15 | 5.24e-13 | 0 | 0 | 0 | 0 | 1248 |
| shared peak | 1000 | 7.11e-15 | 3.98e-16 | 0 | 0 | 0 | 1000 | 1000 |
| mixed channel_aov | 250 | 7.11e-15 | 3.73e-16 | 0 | 0 | 0 | 250 | 250 |
| mixed physical_aov | 750 | 4.44e-16 | 4.44e-16 | 0 | 0 | 0 | 750 | 750 |
| mixed reference_aov | 750 | 5.33e-15 | 3.39e-16 | 0 | 0 | 0 | 750 | 750 |
| mixed aov_full | 1002 | 1.27e-14 | 2.05 | 0 | 0 | 0 | 1000 | 1000 |
| mixed integration_full | 8868 | 2.08e-13 | 2.05 | 0 | 0 | 0 | 0 | 4966 |
| mixed integration_physical | 8326 | 6.04e-14 | 5.25e-15 | 0 | 0 | 0 | 0 | 4635 |

Counts include repeated scalar provenance fields; near-zero denominators explain large relative differences. Discrete decisions and exact masks also recorded in [raw](build/s5e/measurements/reordered-results.json). Even rounded flux export can hide changed science; native provenance and downstream prepared time series differ. No changed rounding adopted or goldens regenerated.

Decision table: actual combined 10k matched route, not isolated attribution to every optimization; independent ablations above.

| Candidate | Operation | Paired wall saved ms | CPU ms saved | Peak RSS C→N MiB | Graph C→N MiB | Science | Decision |
|---|---|---:|---:|---:|---:|---|---|
| Direct scalar and unit memo | nearest | 18.3 | 18.4 | 530.1→530.1 | 3.31→3.31 | exact | accepted |
| Bounded axis gather | channel_aov | 64.3 | 59.7 | 530.5→530.4 | 3.31→3.31 | exact | accepted |
| Physical/ref selection reuse | physical_aov | 66.1 | 62.2 | 530.4→530.1 | 3.31→3.31 | exact | accepted |
| One-pass four accumulators | aot | 25.0 | 25.0 | 531.1→531.1 | 0.93→0.93 | exact | accepted |
| Exact width memo / owned terms | integration_full | 83.7 | 83.5 | 530.1→531.0 | 4.91→4.91 | exact | accepted |
| Narrow gather | integration_physical | 153.9 | 150.7 | 550.9→531.2 | 4.92→4.92 | exact | accepted |
| Unique top-three/tie fallback | peak | 205.7 | 208.0 | 538.3→541.6 | 4.15→4.15 | exact | accepted |
| Native-row scratch reuse | variability | 213.2 | 217.4 | 536.9→536.9 | 1.07→1.07 | exact | accepted |
| Wide/full matrix gather 16/32 MiB | AOV/integration | negligible/negative screens | extra copies | trace up to 31.8 MiB | same | exact tested | rejected |
| Variability strided/column blocks | VI/FI/chi | slower | more CPU | bigger blocks | same | exact tested | rejected |
| Variability 4 MiB row block | VI/FI/chi | ~29 ms/1k screen | lower CPU | trace 0.72→4.33 | same | exact tested | rejected for reuse |
| Partition peak | peak | no robust win | extra index work | bigger scratch | same | exact tested | rejected |
| Cached reference tolerance | distinct-compatible | measured AOT/peak 1k | less geometry | reference geometry native rows | same | exact | accepted |
| Reordered reduction | AOV/integration | faster isolated | lower CPU | variable | same | bit/downstream changes | experimental rejected |
| Internal parallel analysis | all | not justified by profiles | duplicated work/scratch | unproven | — | not promoted | sequential library |

### Concurrent throughput and lifecycle

Independent caller threads, fixed request bundle nearest, physical
AOV, full integration, peak and variability on 1k homogeneous
or overlapping slices. Independent datasets separately constructed
outside timed span, replacement holds old/new data. Five pairs
shared 1/4, two other concurrency configurations, eight-core
affinity. Exact digests across results; complete publication
boundary sampled. No production internal parallelism.

| Model | Requests | Wall s C→N | Requests/s C→N | Effective cores C→N | Peak aggregate PSS MiB C→N |
|---|---:|---:|---:|---:|---:|
| shared | 1 | 0.33→0.27 | 3.01→3.73 | 1.01→1.01 | 132.5→132.5 |
| shared | 2 | 1.67→1.13 | 1.22→1.77 | 1.43→1.48 | 141.3→141.4 |
| shared | 4 | 4.13→3.35 | 0.97→1.19 | 1.91→1.87 | 156.4→153.4 |
| shared | 8 | 10.08→7.69 | 0.79→1.04 | 1.89→1.84 | 174.2→184.3 |
| independent | 1 | 0.39→0.32 | 2.57→3.10 | 1.01→1.01 | 171.4→171.4 |
| independent | 2 | 1.57→1.02 | 1.31→1.96 | 1.44→1.49 | 198.7→203.8 |
| independent | 4 | 4.59→3.69 | 0.87→1.08 | 1.88→1.84 | 263.0→267.4 |
| independent | 8 | 11.84→8.37 | 0.68→0.96 | 1.91→1.84 | 418.5→430.3 |
| overlap | 1 | 0.72→0.58 | 1.38→1.73 | 0.97→0.98 | 295.8→295.8 |
| overlap | 2 | 1.52→1.35 | 1.35→1.55 | 1.42→1.44 | 272.2→272.2 |
| overlap | 4 | 4.76→4.25 | 0.84→0.95 | 1.89→1.81 | 272.8→272.3 |
| overlap | 8 | 12.80→9.13 | 0.63→0.88 | 1.86→1.84 | 271.5→281.0 |
| replacement | 2 | 1.35→1.13 | 1.48→1.79 | 1.47→1.46 | 247.4→216.4 |
| replacement | 4 | 5.25→3.87 | 0.77→1.04 | 1.86→1.84 | 206.4→209.4 |

Concurrent older 3.6k analysis plus existing explicit S.5D.1 pool2 ingestion of new 3.6k FITS, three alternating pairs: analysis 2.50→2.03s, ingestion 2.99→2.76s, whole burst 3.00→2.77s, effective cores 2.64→2.53, peak cohort PSS 530.3→530.3 MiB. Older exact results and expected new payload size/actual two workers verified. No ingestion optimization or automatic sharing of its pool for analysis. [Raw](build/s5e/measurements/concurrent-ingestion-analysis.json).

CPU/wall actual, not thread count as scaling evidence. Shared request throughput actually decreased from 3.01 to 0.79 requests/s (control 1→8) and 3.73 to 1.04 (candidate), with ~1.8–1.9 effective cores at eight threads; this is not useful internal scaling. Python allocations/loops, NumPy kernels, memory bandwidth and scheduling interact; no direct GIL-wait isolation, no sole-bottleneck assertion. Independent threads not universally better, memory charges independent payloads and retained results. Application admission/scheduling separate; no new executor or copying complete datasets into process workers.

Natural 60/300 mixed small shared/mixed128 request sequences, expected incompatible errors, periodic source replacement with external result held, exact comparison outside timed operation. No forced GC/trim. Source records/dataset weakrefs released, result graph contains no source sample bytes (axis/metadata sharing intentional).

| Role | Requests | Expected errors | Peak operation RSS MiB | Final RSS/PSS/USS MiB | FDs | Live weakrefs |
|---|---:|---:|---:|---:|---:|---:|
| control | 60 | 3 | 119.0 | 119.0/111.4/111.1 | 3 | 0 |
| candidate | 60 | 3 | 119.7 | 119.7/112.1/111.9 | 3 | 0 |
| control | 300 | 15 | 120.3 | 118.9/111.3/111.1 | 3 | 0 |
| candidate | 300 | 15 | 120.1 | 118.9/111.3/111.1 | 3 | 0 |

Allocator retention distinguished from live science objects; no retained operation cache, scalar results retain metadata not sample payload, AOT/variability borrow axis and own new rows. Held results exact after source release and deterministic read-only concurrency.

### Scientific regression and integrity

387 distinct SALSA passes (299 current + 88 frozen), two existing expected failures. All 17 S.5D.1 process tests included in current suite.

| Gate | Outcome |
|---|---|
| Current SALSA including S.5D.1 process tests | [299 passed, 2 xfailed, 48 warnings in 167.88s (0:02:47)](build/s5e/after/current.log) |
| Frozen historical/astronomy | [88 passed, 106 warnings in 88.99s (0:01:28)](build/s5e/after/regression.log) |
| New focused S.5E | [10 passed in 1.17s](build/s5e/after/focused.log) |
| SSDDR selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings in 33.65s](build/s5e/after/ssddr.log) |
| Online analysis/binary/viewer | [42 passed in 16.17s](build/s5e/after/online.log) |

All 570 final same-input operation pairs including identical rejections exactly matched typed-value fingerprints; 327 direct edge comparisons, 328 export comparisons exact. Signed zeros/nonfinite payloads, dtype/endian, discrete bounds/peak decisions/order, stored RMS, flags and complete provenance preserved. Original class/geometry/selection and scalar fallback AST and variability final formulas unchanged. No tolerances relaxed or historical references regenerated. 868 historical arrays and 16 native occurrences exact vs S.5D.1, previous 16 LSR/Vdop differences vs S.4 only. 632 independent S.5D FITS comparison both ordinary/public process route byte-identical. All 36,578 S.3 Desktop values, 18 S.4 cases and 126 fresh Desktop table hashes unchanged. Historical SSDDR pin from archived build/s2/historical-ssddr, selected consumer current sibling unmodified. All prior fixture/artifact/astronomy/dependency RECORD and installed entries reverified (10,781 fixture hashes, 635 S.5D.1 artifacts and all earlier manifests); earlier AGENTS prefix preserved. [Integrity](build/s5e/after/integrity.json), [edge](build/s5e/measurements/exact-experimental-default.json), [verification driver](build/s5e/scripts/verify.sh).

### Remaining bottlenecks and recommendation for separately authorized S.5F

Ordered full-native accumulation and ragged broad AOV remain
expensive; tied peak strict path can be quadratic in native
selection. Do not relax ties/complete sample checks or
arithmetic order. Variability hypot/sequential moments remain
significant; wide fallback native-row scratch. Scalar result
provenance wrapper cost limits nearest/unavailable latency.
No new persistent cache or global worker policy. Other hosts,
NumPy versions and sustained multi-user deployment need later
controlled measurement. AOT relatively efficient, no new
architectural complexity for speculative benefit.

For S.5F establish exact fresh GLS/window controls on identical
prepared inputs; preserve S.4 duplicate handling, grid,
arithmetic order, uncertainty, phase/model, window and FAP
semantics. Evaluate bounded trial/channel scratch and exact
operation-local invariant reuse; verify reduction rounding
with near-zero/adversarial cases and downstream S.3/S.4
exports before adoption. No native backend, dependencies or
global cache; do not commence S.5F here.

**Verdict: S.5E implemented and verified, exact bounded native
analysis optimizations accepted, larger/reordered alternatives
rejected.** Measured practical paired improvements, not all
provisional absolute targets reached. Scientific preservation
and memory-first policy maintained. Stop for maintainer review.
No S.5F, commit, push or release.

## Phase S.5F — time-series analysis performance and memory optimization (11 December 2026)

**Scope and control.** S.5E accepted at
`8379071b6220ddc6fbb61b86f2abd006ae857ad1`. S.5F only, existing
S.4 time-series numerical contracts. Preserve first-valid duplicate MJD,
source encounter order, inclusive epoch bounds, weighting and uncertainty,
all existing trial and work limits, reference epoch, standard floating-mean
single-harmonic GLS, IEEE nearest-even phase remainder, Float64
multiplication/accumulation order, determinant/model/power guards, both
window definitions, Baluev and exact 64-step significance bisection,
plateau/tie decisions, folding and scientific provenance. No FITS/RAW,
astronomy, S.3 analysis, storage, amplitude unit, serialization, runtime
dependency, project version (0.2.0), sibling repository or historical
reference changes. Python/NumPy only; C++ builds below are existing tagged
**reference-only** probes, not a new SALSA backend.

[Archived exact S.5E tree and commit](build/s5f/control/),
[package versions and installed RECORD hashes](build/s5f/control/environment.json),
[measurement environment](build/s5f/benchmark-environment.json),
[matched input identities](build/s5f/measurements/inputs-manifest.json),
[complete numerical tables](build/s5f/tables.md),
[measurement JSON and logs](build/s5f/measurements/),
[replay scripts](build/s5f/scripts/),
[verification evidence](build/s5f/verification/),
[artifact manifest](build/s5f/manifest.json).
Only [time_series_analysis.py](ncu_salsa_rt4/time_series_analysis.py)
and [new focused regression tests](tests/test_time_series_optimization.py)
are promoted outside these ignored audit outputs and this appended note.

### Measurement protocol and control

This checkout is on a different physical host from the prior i7:
Intel i5-11400F, six physical cores/twelve logical CPUs, Fedora/Linux
x86-64, CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2;
same installed dependency stack. Native NumPy dispatch includes X86_V4
and AVX512_ICL; OpenBLAS reports SkylakeX. Pin CPU 0 for numerical
measurements and one OpenBLAS/OMP/MKL/BLIS/NumExpr thread. Concurrent
experiments use CPUs 0–7 (including SMT), same affinity/native thread
settings within a comparison. Initial available memory ~25.3 GiB and
no occupied swap; evaluated bounded workloads only, no OOM, swap-clearing
or unrelated 65k-data stress experiment.

Reproduced original S.4 runner's six configurations/eight fresh runs,
[original deterministic fixture TSVs and replay](build/s5f/s4-replay/).
Fresh original-runner combined medians for 128×1k, 1k×10k,
3.6k×10k, 10k×1k, 128×100k and 1k×100k were 8.0, 595.2,
2317.1, 647.0, 623.9 and 5724.5 ms respectively, in a separate
control interval (no cross-interval performance ratio).
Fresh matched S.5A scope (same synthetic seed rule, seasonal/irregular
times, heteroscedastic errors and calibration settings, .0001.. .45
cycles/day) plus the additional two sizes and two limit screens below.
The S.5A smaller-block finding is investigated anew rather than treating
historical timings as matched. In-process control imports the archived
unchanged numerical functions; the public value type definitions are
identical and shared for same-object comparison. The exact immutable
prepared input/grid, not a second separately synthesized series, is
supplied to both roles. Alternating role order, five pairs per
representative numerical scan; two for standalone scans on the 100m case,
one for the 250m limit screen. CPU/elapsed measurements exclude input
creation, FITS, spectral analysis, serialization, fingerprinting,
allocation tracing and outside-operation memory inspection. Full public
analysis and preparation/grid/scan/model/fold workflows reported separately.
The matched scan kernels are unchanged by the subsequent rank-only
scratch lifetime refinement. Separate final rank/public timings are
provided for the promoted revision. Historical S.4/S.5A times are
contextual, not a cross-host speedup denominator.

Linux VmHWM reset at operation boundaries; RSS, PSS, USS, CPU/wall
and post-disposal samples in raw records. Warm allocator state can mask
new peak allocation (some equal RSS medians); separate fresh-process
RSS and tracemalloc probes identify transient scratch. No forced GC or
malloc trimming in production or natural request replay. The original
S.4 benchmark itself retains its original diagnostic collection calls.
No hidden workload admission or executor policy.

### Kernel attribution and accepted bounded workspaces

Existing S.4 already fuses GLS and both windows when requested
(`generalized_lomb_scargle(..., include_window=True)`). Its phase
product, reduction and trigonometric moments agree exactly with standalone
`spectral_window`. No duplicate combined scan or new public combined API
is needed. GLS-only does not compute ordinary window moments; window-only
does not compute centered signal/GLS moments. Existing standalone window
result deliberately contains **both** ordinary and weighted statistics.
Separate single-window projections were tested without GLS/the other
window; they are benchmarks only, not a new return schema. An additive
selective-window API could be considered if a consumer needs it.

[Instrumented stage profile, 3,600×10,000 weighted](build/s5f/measurements/stages.json)
and cProfile files, separate from uninstrumented timings. Control
frequency-time product ~55 ms, phase reduction ~145 ms, sine/cosine
~538 ms together (separate ufunc calls ~279/248 ms); ordered
`np.add.accumulate` ~718 ms, centering ~99 ms, three weighted
covariance product spans ~474 ms exclusive of their ordered sums,
weighted cos/sin product spans ~105 ms, window copies/division span
~30 ms exclusive of sums, signal products ~91 ms. Solve/status/trial
vectors are small; remainder includes Python dispatch, allocation,
broadcasts and loop overhead. The line trace explicitly separates nested
accumulation from caller spans; ufunc wrappers report individual calls
and observable returned bytes; neither is a claim of exact allocation
or GIL-wait attribution inside native NumPy. Instrumented control total
~2266 ms; three-buffer candidate ~1598 ms. Candidate ordered accumulation
still ~714 ms; trig ~511 ms; multiplication/phase buffer traffic reduced.
Ordered accumulation is at least as important as trig. No approximate
phase/trig or alternate reduction.

Production choices:
- Replace fixed 262,144-cell per-matrix target by a **768 KiB aggregate
  matrix scratch target**, exactly 32,768 Float64 cells per matrix across
  three owned contiguous frequency-major rows. Trials/block =
  max(1,min(64,floor(32768/N))), further capped at available trials.
  If N exceeds target, one O(N) trial as previously. Reuse scratch
  `work, cosine, sine` for every block and slice final partial block;
  no N×F matrix or persistent owner in prepared/results.
- Product into work, rint into cosine buffer, subtract/scale work
  in place, then cos/sin into their own arrays. Original phase arithmetic
  and IEEE nearest-even semantics retained. After consuming raw window
  and weighted means, center cs/sn in place. Reuse phase storage for each
  product then ordered sum. First and second multiplications remain
  separate ufuncs in original operand order; `np.add.accumulate(...,
  out=values)` unchanged, no dot/sum/BLAS/FMA. Per-trial scalar solve,
  status assignments, clipping, coefficient formula unchanged.
- Reuse `weights * centered scaled signal` from variance for trial
  moments, instead of computing it per block. The variance still uses
  the same left-associated product and ordered sum. Time offsets,
  amplitude scaling, weight sum, mean and weighting already computed
  once; no change to preparation or public immutable projections.
- Compute the significance factor once within a combined operation
  and use it for FAP and every requested threshold. Both standalone
  routines and the 64 bisection iterations, scalar evaluation and
  arbitrary probability order preserved. No vector root substitution
  or statistical changes.

Control combined block has ~20 full-size matrix allocations/copies per
block (product, rint/subtract/scale, trig, weighted means, ordinary copies,
centered rows, covariance products, signal products), plus one weighted
signal per block and small trial vectors. At peak seven simultaneous
matrices (angle, cos, sin, two centered rows and two chained product
buffers), up to ~14 MiB at 262k cells. Candidate allocates three total
matrices **once per scan**, no new full matrix per block; at 3,600
samples 9 trials/block = 777,600 bytes across three, at 10k samples
3 trials/block = 720,000 bytes. Additional O(N) time/weighted signal
vectors, borrowed weight view, temporary preparation/gather arrays,
O(B≤64) ordered sums/solve vectors and masks remain. Required output
vectors independent of scratch (GLS 9F bytes, combined 25F bytes before
freezing, standalone both windows 16F bytes). Public result shares
prepared/grid; combined retained numerical payload is 41F + prepared
arrays, as in S.4. Immutable copying at publication and Python provenance
are additional. Native allocation trace may include internal ufunc
buffers, not every possible allocator/native workspace.

[Block/layout sweep](build/s5f/measurements/screen.json), one screening
sample per budget/layout (all tested arrays/status/window bytes equal).
Weighted 3,600×10k representative wall ms and total three-buffer
matrix budget (up to 64 trials; one row minimum):

| Cell target | Scratch KiB target | Old allocating kernel | Reuse row-major | Reuse time-major |
|---:|---:|---:|---:|---:|
| 4,096 | 96 | 2216 | 2355 | 2441 |
| 8,192 | 192 | 2076 | 2024 | 2659 |
| 16,384 | 384 | 2088 | 1844 | 2358 |
| 32,768 | 768 | 1800 | 1637 | 1901 |
| 65,536 | 1536 | 1723 | 1644 | 1778 |
| 131,072 | 3072 | 2211 | 1679 | 1724 |
| 262,144 | 6144 | 2390 | 1772 | 2042 |

1k weighted 32k vs 64k row reuse 466/468 ms screen; 10k×1k
32k vs 64k 443/418 ms, possible latency gain at twice the matrix
budget. 128-sample blocks limited by 64 trials, little larger-budget
benefit. Select 32k for memory-first balance, not a universal optimum.
Column layout without reduction change exact in the screen but no
consistent advantage. Larger full blocks/reordered sums not adopted.

### Matched numerical latency

Milliseconds; W/U weighted/unweighted, first two columns standalone
numerical GLS and standalone both-window API. Combined is the
existing fused numerical scan with both windows, excluding FAP/ranking
and result wrapper. Positive paired difference = median control minus
candidate within pairs, not always difference of role medians.

| N × trials | Mode | GLS C→N | Windows C→N | Combined C→N | Combined ranges C / N | Paired saved | Combined CPU C→N |
|---|---|---:|---:|---:|---|---:|---:|
| 128×1,000 | W | 7.5→7.3 | 4.7→4.6 | 7.9→7.5 | 7.7–8.0 / 7.4–8.0 | 0.4 | 7.8→7.5 |
| 128×10,000 | U | 61.8→59.8 | 38.7→37.7 | 69.3→67.1 | 68.9–70.5 / 66.8–67.8 | 2.3 | 68.8→66.6 |
| 128×100,000 | U | 552.3→533.7 | 329.0→322.6 | 624.9→613.2 | 624.3–638.5 / 606.6–617.8 | 16.0 | 620.8→607.6 |
| 1,000×1,000 | U | 40.4→39.1 | 27.0→26.6 | 44.7→43.7 | 44.3–45.0 / 43.3–43.8 | 1.0 | 44.4→43.4 |
| 1,000×10,000 | W | 394.1→385.6 | 267.6→263.2 | 451.4→423.2 | 446.1–456.5 / 422.1–432.3 | 28.2 | 448.0→420.6 |
| 1,000×100,000 | W | 3934.3→3841.5 | 2637.0→2571.4 | 4411.5→4365.0 | 4387.8–4443.8 / 4346.9–4376.5 | 51.5 | 4375.9→4329.5 |
| 3,600×10,000 | U | 1511.6→1384.9 | 976.5→917.1 | 1696.7→1572.5 | 1686.5–1715.9 / 1571.1–1582.7 | 125.6 | 1682.0→1562.2 |
| 10,000×1,000 | W | 406.8→369.5 | 268.1→258.8 | 463.8→421.9 | 454.9–465.6 / 421.3–425.9 | 39.4 | 459.6→419.0 |
| 128×200,001 | W | 1089.0→1047.3 | 634.0→639.4 | 1244.1→1202.9 | 1237.7–1258.3 / 1196.5–1212.7 | 34.8 | 1233.1→1194.0 |
| 1,250×200,000 | W | 9596.1→9306.9 | 6512.8→6298.5 | 10902→10608 | single pair limit screen | 294.3 | 10815→10526 |

All 10 cases at or below existing trial/work limits; exact native
fingerprints. The six provisional combined targets are not met on
this host; 128×1k, 1k×10k and 10k×1k are under their acceptable
15/500/500 ms budgets. 3.6k×10k (1573 vs 1500), 128×100k (613
vs 500) and 1k×100k (4365 vs 4000) remain above acceptable.
Do not sacrifice memory or numerical results to reach a target.
Smaller numeric improvements at low N and long scans, much larger
fresh peak-memory savings at large N. Combined reuse remains
worthwhile (e.g. 3.6k candidate 1573 ms vs 1385+917 ms two separate
operations). This is retaining an existing S.4 advantage, not crediting
new fusion. Some projections/individual timings regress slightly.

Individual single-window numerical projections, experimental,
ordinary C→N / weighted C→N ms respectively (no GLS or other
window). Exact compared with corresponding existing result:
128×1k 2.9→2.8 / 3.1→3.0;
1k×10k 203.4→203.3 / 213.6→211.0;
3.6k×10k 772.4→723.1 / 912.4→744.0;
10k×1k 217.3→201.7 / 251.5→206.4;
128×100k 242.7→241.3 / 258.6→253.8;
1k×100k 2040.8→1996.1 / 2145.1→2075.4.
[Projection data](build/s5f/measurements/window-projections.json).

Candidate stage medians ms (both role ranges, CPU and full public
analysis in [tables](build/s5f/tables.md)):

| N × trials | Preparation | Grid | FAP vector | 3 levels | Fit | Evaluate | Fold | Fold/fit | Result capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128×1k | .339 | .048 | .055 | 2.623 | .166 | .029 | .061 | .236 | .023 |
| 1k×10k | 2.124 | .055 | .261 | 2.494 | .246 | .042 | .073 | .308 | .043 |
| 3.6k×10k | 7.554 | .058 | .252 | 2.465 | .378 | .084 | .086 | .499 | .044 |
| 10k×1k | 21.552 | .036 | .060 | 2.521 | .645 | .178 | .110 | .873 | .026 |
| 128×100k | .301 | .633 | 2.347 | 2.650 | .183 | .026 | .038 | .219 | .897 |
| 1k×100k | 2.250 | .256 | 2.261 | 2.569 | .244 | .046 | .072 | .332 | .289 |

Grid construction uses exactly the established inclusive bounds,
count/step and validation. Preparation, suggested periods, grid,
model evaluation, phase fold, standalone FAP/vector logic and
immutable capture are already sufficiently fast relative to scan.
No new grid/dtype/rounding path or faster approximate estimator.
Fit uses the same bounded row kernel. Significance factor reuse is
small; the 64-step root procedure dominates levels and is retained.
Representative full scalar workflows (prepare from identical source,
construct grid, combined public scan, fit/fold and evaluate, no
FITS/serialization) 128×1k 10.64→10.24 ms, 1k×10k
462.45→438.06 ms, five matched pairs each.
[Workflow timings](build/s5f/measurements/workflow.json).

Final public result after rank lifetime refinement, including numerical
scan, FAP, levels, ranking, best model and immutable result. Separate
matched interval, wall ms; do not subtract the earlier numeric-stage
medians to estimate wrapper overhead (host timing varied).

| N×F | Pairs | Full C→N | Ranges C / N | Paired saved | Typical rank C→N |
|---|---:|---:|---|---:|---:|
| 128×1k | 5 | 11.6→11.5 | 11.1–12.5 / 10.9–13.0 | .3 | 1.15→.17 |
| 128×100k | 2 | 739.9→660.4 | 735.2–744.5 / 652.3–668.4 | 79.5 | 62.15→.72 |
| 1k×10k | 5 | 584.3→458.3 | 579.7–600.0 / 454.0–465.7 | 127.9 | 8.32→2.44 |
| 1k×100k | 2 | 4797.3→4560.7 | 4788.2–4806.4 / 4548.9–4572.5 | 236.7 | 63.22→3.17 |
| 3.6k×10k | 2 | 2443.7→1652.8 | 2438.6–2448.7 / 1641.5–1664.0 | 790.9 | 10.48→4.32 |
| 10k×1k | 5 | 665.9→444.4 | 648.2–683.8 / 442.3–448.8 | 219.6 | 1.09→.55 |

[Final public and rank matched timings](build/s5f/measurements/final-public.json).

### Fresh memory and ranking

Fresh combined scan process measurements (one sample per role, identical
prepared shape; weighted seasonal inputs for this probe). MiB.
Required transient/result distinction also in separate allocation trace,
which can observe NumPy allocations without relying on RSS deltas.

| N × trials | Peak RSS C→N | Live PSS C→N | Live USS C→N | Post-disposal RSS C→N | Trace transient C→N |
|---|---:|---:|---:|---:|---:|
| 128×1k | 40.55→40.57 | 28.73→28.72 | 23.81→23.80 | 40.68→40.70 | — |
| 1k×10k | 44.52→41.34 | 29.87→28.98 | 24.95→24.06 | 41.89→40.95 | 3.442→.874 |
| 3.6k×10k | 54.25→42.20 | 33.15→29.81 | 28.23→24.90 | 45.23→41.77 | 12.369→.857 |
| 10k×1k | 58.80→44.84 | 33.10→32.75 | 28.18→27.83 | 45.18→44.72 | 14.044→.846 |
| 128×100k | 44.29→44.04 | 32.09→32.01 | 27.16→27.09 | 43.77→43.53 | .452→.320 |
| 1k×100k | 47.61→44.94 | 32.42→32.96 | 27.49→28.04 | 43.73→43.70 | — |

[Fresh process metrics](build/s5f/measurements/fresh-memory.json),
[separate trace](build/s5f/measurements/allocation-trace.json).
128×100k and ×200001 candidate trace transient both ~.320 MiB;
retained numerical scan outputs 2.385 and 4.769 MiB respectively.
Scratch scales with block budget not grid size. Live result retains
same immutable rows and metadata; varying allocator/RSS/PSS does not
imply retained scratch. The 3.6k and 10k fresh HWM improvements are
12.05 and 13.96 MiB respectively.

Peak ranking: exact equal-power runs detected by adjacent comparisons
and finite left/right boundary masks. Choose first finite bin of a
strict local maximum, endpoints included, nonfinite gaps break comparisons,
+/-0 ties equal. Stable descending-power sorting preserves earlier-bin
ties, period calculation and Python integer indices; no alias suppression.
`max_count=0` returns empty after the same input validation. O(F)
boolean/index scratch, release masks/run indices **before** constructing
peak records, retain only requested ranked indices. No partial selection
in production: stable sort simple and fast on typical actual scans;
experimental cutoff with explicit stable tie fallback saves ~6.9 ms on
100k random candidate powers/10 selected but slower for all-equal powers,
rarely material to actual scans, extra allocation/complexity.
[Cutoff screen](build/s5f/measurements/partial-rank-screen.json).
Rank adversarial fixtures include 200,001 trials, equal/alternating peaks,
long plateaus, constant, adjacent infinity/NaN, adjacent floating-point
values, random peaks and all/10/zero limits; five exact paired repeats.
[Final ranking](build/s5f/measurements/rank.json), medians wall ms:

| 200001-trial case | All peaks C→N | 10 peaks C→N | Zero peaks C→N |
|---|---:|---:|---:|
| Equal alternating | 281.59→149.24 | 136.36→3.17 | 134.74→1.10 |
| Long plateau | 30.79→1.36 | 30.46→1.42 | 30.72→1.09 |
| Nonfinite gaps | 145.10→93.80 | 57.57→3.34 | 58.20→1.06 |
| Constant | 29.36→1.44 | 29.04→1.40 | 29.41→1.06 |
| Adjacent Float64 powers | 209.32→98.43 | 122.05→2.78 | 122.77→1.05 |
| Random | 246.81→114.64 | 150.40→7.67 | 150.65→1.13 |

Equal alternating limited-10 aggregate CPU 126.88→2.81 ms; all
265.34→138.56 ms. Full ranking still allocates requested records;
limited ranking avoids their construction. Separate final 200,001 alternating plateau trace: full ranking peak
23.007→22.243 MiB, live 19.831→19.831 MiB;
limited 10 peak 8.390→4.770 MiB, zero 8.390→3.243 MiB.
[Trace](build/s5f/measurements/rank-allocation-final.json).
A previous vector rank implementation unnecessarily retained run buffers
during record creation (~25.3 MiB peak full); final lifetime refinement
releases these before publication.

### Rejected rounding alternatives

Evaluated normal contiguous pairwise `np.sum` and time-major
nonfast-axis reduction in isolated prototypes, not SALSA production.
Same phase/centering/normalization formulas, only accumulation altered.
[Complete discrepancy data](build/s5f/measurements/reordered.json),
including signed zero and nonfinite masks, ULP, peak order, FAP,
significance decisions, fitted and folded samples and export changes.
Representative changed GLS powers:

| Input | Layout | Changed powers | Max abs | Max rel | Max ULP | Mask/status | Peak positions changed | Coefficients changed | Periodogram lines changed |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 128×10k | row | 9109 | 1.89e-15 | 6.61e-14 | 377 | 0/0 | 0 | 3 | 9109 |
| 1k×10k | row | 9604 | 7.11e-15 | 3.93e-13 | 2965 | 0/0 | 0 | 3 | 9604 |
| 3.6k×10k | row | 9798 | 4.33e-15 | 2.69e-13 | 1872 | 0/0 | 0 | 2 | 9798 |
| cancellation | row | 997 | 5.38e-15 | 1.29e-14 | 97 | 1/1 | 1 | 2 | 997 |
| 128×10k | column | 0 | 0 | 0 | 0 | 0/0 | 0 | 3 | 0 |
| 1k×10k | column | 0 | 0 | 0 | 0 | 0/0 | 0 | 3 | 0 |
| 3.6k×10k | column | 1 | 1.03e-18 | 3.17e-15 | 19 | 0/0 | 0 | 2 | 1 |
| cancellation | column | 0 | 0 | 0 | 0 | 0/0 | 0 | 2 | 0 |

All these selected best indices/phases unchanged but coefficient and
evaluated model rounding differs (e.g. 1k/1k model values changed in
both layouts); no threshold decision changed at the tested .1/.01/.001.
Covariances, windows, FAP and export components fully recorded in
raw report, including cancellation validity change; no assertion that
small numerical differences are harmless. Time-major reduction is
shape-dependent, even a single-frequency fit can use a different
reduction order. Rejected regardless of speed. No approximation,
new statistics or golden regeneration.

### Parallel, request throughput and lifecycle

Explicit benchmark-only thread chunks partition disjoint frequency
ranges, each owning local scratch and result vectors, then concatenate
in original order. No process input copying, no production pool/hidden
executor. Three alternating pairs for one/two/four/eight inner workers,
fixed eight logical CPU affinity. Separate independent caller waves
1/2/4/8 requests, two pairs (screening vs representative five-pair
numeric medians). Aggregate CPU/elapsed measures actual effective cores.
[Inner parallel raw](build/s5f/measurements/inner-parallel.json),
[outer throughput](build/s5f/measurements/concurrent-requests.json),
[parallel server](build/s5f/measurements/parallel-server.json),
[mixed ingestion/analysis](build/s5f/measurements/mixed-ingestion.json).

| N×F | Inner workers | Sequential→parallel wall s | Effective cores | Sample peak PSS MiB |
|---|---:|---:|---:|---:|
| 1k×10k | 1 | .423→.423 | 1.01→1.01 | 34.7→34.7 |
| 1k×10k | 2 | .434→.321 | .99→1.40 | 35.3→36.1 |
| 1k×10k | 4 | .426→.272 | 1.01→1.80 | 36.5→38.1 |
| 1k×10k | 8 | .437→.283 | .99→1.86 | 37.9→41.8 |
| 3.6k×10k | 1 | 1.542→1.540 | .99→.99 | 39.2→39.1 |
| 3.6k×10k | 2 | 1.550→1.136 | .99→1.42 | 39.4→40.2 |
| 3.6k×10k | 4 | 1.539→.965 | 1.00→1.78 | 39.4→41.7 |
| 3.6k×10k | 8 | 1.550→1.006 | .99→1.84 | 39.4→43.1 |

Actual single-request scaling (~1.6× four workers) but not four
effective cores. Per worker up to .75 MiB matrix scratch plus
O(N) local sums, output chunk and concatenation copy. For four
simultaneous 1k×10k requests, sequential per request vs inner
2/4/8 gives aggregate throughput 3.78→3.54 / 3.74→3.39 /
3.68→3.11 requests/s; effective cores 1.76→1.87 /
1.78→2.04 / 1.79→2.22, sampled aggregate PSS
51.1→53.6 / 57.8→61.8 / 70.1→75.9 MiB respectively.
The explicit bounded opt-in prototype improves isolated latency
but worsens concurrent throughput, increases CPU and memory. No
production parallelism, retain sequential default. Actual scaling
includes NumPy execution, bandwidth and scheduling/dispatch; cannot
ascribe every limit to GIL.

| Request model | Simultaneous | Throughput C→N requests/s | Effective cores C→N | Sample peak PSS C→N MiB |
|---|---:|---:|---:|---:|
| Shared identical p/grid | 1 | 1.62→2.23 | .98→.99 | 42.2→39.9 |
| Shared | 2 | 2.87→3.25 | 1.49→1.49 | 46.3→43.8 |
| Shared | 4 | 3.40→3.68 | 2.04→1.73 | 53.3→47.4 |
| Shared | 8 | 3.08→3.50 | 2.34→1.85 | 66.1→47.2 |
| Independent | 1 | 2.42→3.23 | 1.01→1.01 | 50.5→47.8 |
| Independent | 2 | 3.04→3.76 | 1.45→1.42 | 48.1→43.6 |
| Independent | 4 | 3.84→4.51 | 2.02→1.77 | 55.1→45.3 |
| Independent | 8 | 3.90→4.41 | 2.35→1.93 | 67.3→50.2 |
| Mixed grids/weights/modes | 1 | 19.82→22.14 | .99→.99 | 48.8→48.8 |
| Mixed | 2 | 3.95→4.97 | 1.08→1.09 | 52.7→50.2 |
| Mixed | 4 | 5.93→7.58 | 1.60→1.70 | 53.5→50.5 |
| Mixed | 8 | 6.83→7.89 | 2.19→1.90 | 59.1→51.4 |

Mixed request counts are not identical work per request across
different wave sizes. Mixed analysis/ingestion wave with 4 concurrent
tasks (two GLS plus existing native integration of 260 Cep A
occurrences and ingestion of 130 actual path occurrences) 4.88→5.32
tasks/s, PSS 149.2→142.1 MiB; eight tasks 4.08→4.41 tasks/s,
PSS 159.7→145.4 MiB. No S.5D.1 pool reuse/change to ingestion.
Identical trial/result fingerprints throughout.

60/300 natural-disposal sequences, small mixed weighting/requests with
larger 1k×10k requests every 30 and expected singular error every 20;
held independent results, no forced GC/trim. Candidate scratch array
weakrefs all released after both success and error; source native-record
weakref released after curve conversion, retained scalar science result
remains valid, no unexpected dataset reference. [Lifecycle raw samples](build/s5f/measurements/lifecycle.json).

| Requests per role | Expected errors | Final RSS/PSS/USS C→N MiB | FDs | Live scratch refs |
|---:|---:|---|---:|---:|
| 60 | 3 | 140.67/132.84/132.65 → 140.67/132.84/132.65 | 3 | 0 |
| 300 | 15 | 140.75/132.92/132.73 → 139.88/132.04/131.85 | 3 | 0 |

Process already contains dependencies/allocator from previous mixed
request probes; not a cold RSS footprint. Stable physical samples,
held result fingerprints and errors exact, no operation cache.

### Verification and integrity

This checkout lacked the ignored S.2–S.5E artifact directories on
entry, although their tracked scripts, notes, pinned reference
inventories and original observations remain. Historical 632 input
occurrence/570 operation files themselves cannot be read or re-hashed
here; **fresh supplemental independent replays** with the documented
counts and representative categories compare archived S.5E and S.5F
exactly, not a claim to have recovered the unavailable ignored files.
Earlier notes and all existing artifacts untouched.

Reference hardware dispatch matters: first replay of the unchanged
Desktop-tag Astropy generator with native AVX512/SkylakeX had 36
numerical-table hash mismatches (source rows identical). In a new directory replayed the existing generator
with `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL` and
`OPENBLAS_CORETYPE=Haswell`, one native thread. All 88 S.2 numerical
table hashes then match tracked inventory; all 126 fresh S.4 tagged
Desktop table hashes match exactly. [First replay](build/s5f/verification/desktop-s2/),
[retries](build/s5f/verification/reference-retries/),
[verified S.2](build/s5f/verification/desktop-s2-verified/),
[verified S.4](build/s5f/verification/desktop-s4-verified/).
No reference overwrite, different CPU selection only in reference
reproduction/verification, not a production setting. All 18
independent Astropy and tagged Desktop cases pass original tolerances and
are also bitwise equal to archived S.5E public results/exports (162
export comparisons) [exact cases](build/s5f/verification/s4-exact.json).

Native-dispatch frozen regression: 86 passed and two S.5C exact
barycentric tests failed, **also fail on the untouched archived
S.5E control**. The 131-occurrence case differs from scalar reference
at one index by 3.33e-11 km/s, and the synthetic Shapiro conjunction
case has mask differences; both are existing CPU-dispatch sensitivity,
not new time-series differences. [Native regression](build/s5f/verification/regression.log),
[archived control reproductions](build/s5f/verification/native-regression-control.log).
On reference Haswell/AVX2 dispatch all 88 frozen tests pass. Do not
modify astronomy or relax exact masks to conceal this platform finding.
Current SALSA with verified references passes at native dispatch
(320 passed, two existing xfails); final rank-lifetime refinement
also rerun in reference dispatch (see final log). Focused time-series
tests and independent cases also pass under the reference dispatch.

| Gate | Outcome |
|---|---|
| Current SALSA with verified references | [320 passed, 2 xfailed, 48 warnings](build/s5f/verification/current-final.log) |
| Frozen historical/astronomy, reference dispatch | [88 passed, 106 warnings](build/s5f/verification/regression-reference-dispatch.log) |
| New S.5F durable bitwise/ownership tests | [21 passed](build/s5f/verification/focused.log) |
| 17 existing process ingestion tests | included in full current suite |
| Native frozen replay, independent control | [868 arrays and 16 native occurrences exact](build/s5f/verification/legacy-compare.exit) |
| S.5D supplemental, 296 path + 296 process + 20 BytesIO + 20 FileStorage | [632 occurrence fingerprints exact](build/s5f/verification/fits-compare.exit) |
| S.5E supplemental, 19 real/shared/mixed configurations × 10 ops × 3 | [570 matched operation fingerprints exact](build/s5f/verification/spectral-compare.exit) |
| S.3 identical input | [36,578 values, max absolute delta 0, unchanged report](build/s5f/verification/s3-compare.exit) |
| S.4 | [18 exact cases, 126 tagged tables](build/s5f/verification/s4-exact.json), [full parity report exact](build/s5f/verification/s4-verified-compare.exit) |
| SSDDR selected unit/integration | [298 passed, 1 skipped, 12 deselected, 70 warnings](build/s5f/verification/ssddr.log) |
| Online analysis/binary/viewer | [42 passed](build/s5f/verification/online.log) |

408 distinct SALSA passes including 21 new focused tests. Native
current and reference dispatch frozen qualifications as above. SSDDR
revision 421f70b8..., Online 7401a7dc..., Desktop exact tag 2.10
ef979aec...; downstream tests on disposable archived consumer copies
with candidate source first on PYTHONPATH, existing sibling Python
environments. Sibling trees remain clean. Same scoped exclusions as
earlier audits. Historical verified SSDDR source modules and on-off
archive from build/s0/historical-ssddr hash-match frozen manifest.

810 initial matched numerical/public operation pairs exact, plus
81 final public/rank pairs and 90 adversarial ranking pairs exact,
1,015 edge comparisons and 448 serialized outputs exact (no warning
differences); both independent dispatches tested by focused suite.
Include first valid duplicate, source/inverse indices, rejected rows,
unknown/mixed unit and error provenance, near-degenerate frequencies,
zero/near-zero/cancellation/constant/near-constant signal, invalid
uncertainties, extreme and reversed times, signed zeros/nonfinite
values and model/window/fold properties. 18 pinned independent cases have
complete typed-result and text fingerprint comparison. No golden
changes. Ordered reduction and solve preserved. [Full exact edges](build/s5f/measurements/edge-exact.json).
[Integrity](build/s5f/verification/integrity.json): 252 checksum
checks (21 historical inputs, 12 NPZ, five astronomy resources
including DE430, 88 S.2 and 126 S.4 tables), all match; production
other modules, pyproject/dependency RECORD hashes and historical
AGENTS prefix preserved. Absent originals of later earlier-phase
ignored manifests are explicitly listed, not silently treated as passes.

### Decision table and next gate

Measured impacts refer to the specified combined route, not additive
attribution of overlapping changes. Positive savings in latency/CPU.
All retained science/result payloads unchanged.

| Candidate | Operation | Latency impact | CPU impact | Peak memory impact | Retained | Science | Decision |
|---|---|---|---|---|---|---|---|
| 32k three-buffer reuse / invariant signal | 3.6k×10k | paired 126 ms saved | ~120 ms saved | fresh 54.25→42.20 MiB | same | bit-exact | accepted |
| same | 10k×1k | paired 39 ms saved | ~41 ms saved | fresh 58.80→44.84 MiB | same | bit-exact | accepted |
| frequency-major ordered rows | all scans | screen competitive | less matrix traffic | three matrices | same | exact | accepted |
| existing fused GLS/windows | combined | 3.6k candidate 1573 vs 2302 ms separate | avoids repeated trig | same bounded workspace | same | exact | retained |
| once-only significance factor | FAP/levels | small | factor not repeated | scalar only | same | exact | accepted |
| vector run detection, stable ranking | 200001 trials | limited-10 136.36→3.17 ms | 126.88→2.81 ms | full trace 23.007→22.243 MiB | same | exact | accepted |
| larger 64k+ scratch | scan | modest/inconsistent screens | mixed | larger matrices | same | exact sampled | rejected |
| transpose ordered layout | scan | mixed/slower | mixed | same three buffers | same | exact sampled | rejected |
| pairwise/strided nonfast reduce | scan/fit | faster experimental | lower accumulation traffic | varies | same | changed bits/masks/peaks/model | rejected |
| partial cutoff/tie selection | rank | screen few ms on rare huge candidate lists | extra branching/partition | extra scratch | same | exact screened | not adopted |
| single-window selector | window | projections faster than both | one requested window only | bounded | would need additive schema | exact screened | proposal only |
| thread blocks 2/4/8 | scan | 4 workers isolated .426→.272 s | CPU↑ under oversubscription | per-worker scratch/PSS↑ | same | exact | rejected for server throughput |
| grid/prep/model evaluation/fold/root loop | stages | already small | no material optimization | unchanged | same | unchanged | no further changes |

Main remaining numerical bottleneck is exact sequential accumulation
and sin/cos over observations×frequency; high product workloads remain
expensive even with bounded matrices. No changed summation, fast
math, native backend, reduced precision or new automatic execution
policy. Cross-host CPU dispatch effects established for prior astronomy,
not permission to change that science. Application must retain work
and memory admission controls. S.5G should separately profile existing
text/provenance encoding, especially large 100k/200001-trial results
and native spectral rows; investigate streaming/bounded formatting
without changing any numeric text, field ordering, provenance, exclusive
creation/overwrite behavior or result lifetimes. Do not commence it
under S.5F.

**Verdict:** S.5F scoped production optimization implemented, exact
time-series outputs preserved; substantial transient-memory and peak
ranking savings, modest scan CPU/latency savings with several absolute
targets still unmet. Reference-dispatch and downstream gates pass,
native-dispatch pre-existing astronomy failures and absent older local
artifact qualifications recorded. Stop for maintainer review. No S.5G,
native backend migration, commit, push or release.

## Phase S.5G — scientific serialization and bounded streaming (11 December 2026)

**Scope.** S.5F accepted at
`7e8ce2e045e7ff95894ee8fe49eeb7c54ee39e03`. This phase changes
scientific formatting/delivery only and the RAW JSON method only.
No scientific algorithms, RAW stages, FITS loading, S.3/S.4 numerical
code, immutable result representation, astronomy, dependency/version,
sibling, archive or transport changes. Preserve every existing column,
option, precision, escaping/newline, identity, status, unit declaration,
provenance and file-publication behavior. Do not infer units, truncate
provenance, alter estimates or repair the accepted CPU-dispatch finding.

[Archived S.5F source](build/s5g/control/),
[preflight and dependency inventory](build/s5g/control/environment.json),
[complete matched tables](build/s5g/tables.md),
[measurements](build/s5g/measurements/),
[replay scripts](build/s5g/scripts/),
[verification](build/s5g/verification/),
[manifest](build/s5g/manifest.json).

### Inventory and ownership

| Existing path | Surface and contract | S.5G |
|---|---|---|
| Nearest velocity, local/physical/reference AOV, full/physical/channel integration, peak | `serialize_result(CurveResult)` / `write_result`, comma/tab, optional ISO, MJD and export-only legacy decimal year, I,V,LHC,RHC paired value/error, rich per-row JSON provenance; 7 decimal samples, 17 significant digit coordinate fields | Same schema, bounded record producer, shallow typed scalar metadata projection; reuse row diagnostics, last ISO label, constant selection/reference fields and one encoder per export |
| AOT | Same entry points on `TimeAverageResult`, comment metadata/provenance, channel rows and original uncertainty specification | One scalar RMS format per polarization; existing CSV writer for rows and same JSON comments |
| VI/FI/chi2red | `VariabilityResult` with explicit statistic; observation comments, flags and existing native array views | Same rows/flags/variance semantics; no aggregation at export |
| Prepared/folded | `PreparedTimeSeries` and `FoldedTimeSeries`, both with original source occurrence comments, strict JSON nonfinite→null, prepared order, rejected rows, optional ISO and fitted model | Source arrays indexed through existing membership (no full prepared projected copies); linear walk over canonical rejection sequence, bounded 256-index fallback for manually reordered/duplicated records |
| GLS and both windows | `PeriodogramResult` default or explicit kind incl. ordinary/weighted; standalone `SpectralWindowResult`; status, FAP/grid and source comments retained | Numeric-only rows use identical .17g scalar formatting and same period operations/enum names without CSV quoting dispatch for fields that cannot need escaping; user strings/CSV headers still use stdlib CSV |
| Peaks, significance, coefficients | Existing kind options, standalone `PeriodicModel`, ordering and metadata | Same code for calculating/displaying derived model properties, no hidden fit, no automatic filter |
| RAW JSON | `ScanSet.save_to_file_json`, existing schema, overwrite and historical shared default pathname, mK samples and four BBCs in original scan order | Snapshot native Float64 data before open in packed arrays; box/format one scan at a time; original JSON conversion/encoder fallback for nonstandard arrays |
| FITS compatibility adapters | `FitsSpectrum.get_header_data/get_dataframe/get_integrated_flux_density`, `FitsCube.get2_ddata_array/get_vel_array/get_mjd_array/get_mean_spectrum/get_light_curve/get_integrated_flux_density`, native writable adapters | Unchanged; these return data/schema-compatible arrays/frames, not scientific CSV/TSV writers. Do not redirect them to export or migrate SSDDR FITS writing. |

Rich CSV with quoted cells continues to use the exact standard library
CSV dialect and LF terminators. Comment rows retain their historical
spectral-vs-time-series JSON spacing/NaN differences, percent/FAP tags,
optional fields, CR/LF label escapes and full identity. No user text is
placed in the numeric-only fast row formatter. Scientific result types
remain the only data owner; visible field schemas and defaults unchanged.

### Shared formatting and additive delivery API

[Record helpers](ncu_salsa_rt4/_export_records.py),
[spectral/export entry points](ncu_salsa_rt4/scientific_exports.py),
[time-series records](ncu_salsa_rt4/_time_series_exports.py).
A local CSV writer's write callback returns one logical record.
Curve/spectrum/time-series generators emit CSV/TSV rows or identical
comment records from the same formatter, consumed by StringIO, buffered
local file, or pull iterator. The S.5F file path **already** wrote
incrementally; this is not a full-text-to-file memory rewrite.
`serialize_result` necessarily returns a complete Unicode str. No
full list of formatted rows is retained by production iteration.
File writer still writes records to the original buffered UTF-8 stream
with newline="" and directly opens "x" by default / "w" on overwrite,
validating configuration before opening. File close flushes normally;
no fsync, atomic rename, change to partial-file behavior or rollback.

`iter_serialized_result(result, *, delimiter=",", include_iso=True,
statistic=None, time_series_kind=None, chunk_bytes=65536)` returns a
**closable iterator of immutable UTF-8 bytes**. Configuration and
positive integer budget validated at call; formatting/encoding failures
occur on consumption. Concatenation is byte-for-byte identical to
encoding the valid materialized string. Budget is in **UTF-8 bytes**
(not Unicode character count or Python object memory); whole logical
records only, a single oversized record is emitted uncut, alone.
Embedded quoted newlines or multi-byte characters are never split.
A fixed bytearray reused per iterator, one pending row, yielded bytes
and CSV working storage are additional. Consecutive generator frames
can overlap the prior and next records briefly; no accumulation across
rows. CSV may keep its native working buffer at the largest record
encountered. A caller retaining emitted chunks owns them and can consume
unbounded memory independently of SALSA's guarantees.

Use `with contextlib.closing(iter_serialized_result(result)) as chunks:`
when early exit is possible. It retains only the passed result and
operation-local state until close/exhaustion; no hidden thread/queue,
prefetch beyond synchronous filling (at most one pending record at a
boundary), file, cache, seek, truncate, flush or destination ownership.
Application is responsible for handling partial writes, consumer
failures, closing an abandoned iterator and deciding publication
semantics. No HTTP, browser, RT4B, archive policy, compression or
transaction responsibility in core.

### Control, benchmark and profile methodology

Fresh controls from archived S.5F against the **same prepared immutable
objects** in each timed pair (shared numerical classes unchanged).
i5-11400F x86-64, six physical/twelve logical CPUs, Fedora/Linux
7.3.8, CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2;
native X86_V4/AVX512_ICL and OpenBLAS SkylakeX. One native numerical
thread (OpenBLAS/OMP/MKL/BLIS/NumExpr); core 0 for single-operation
timings; CPUs 0–7 for request waves. Initial available ~21.7 GiB,
no occupied swap; no unrelated 65k stress or host-memory limit change.
Btrfs workspace output vs anonymous Linux tmpfs (memfd, opened through
its owned fd), no fsync and no claim of cold physical storage latency.
Take Linux VmHWM, live/post RSS/PSS/USS and process CPU; tracing is
separate. Warm allocator and shared dependency pages can conceal live
allocation changes. Separate stat/call/row probes include actual
encoding, buffered write and close; compare formatting-only text/UTF-8
non-retaining sinks separately vs file and returned output.

Matched alternation five samples/role for representative 10k rich
curve, wide AOT/VI, 128×1k, 1k×100k and 128×200001 periodogram,
10k prepared, and representative RAW; broader cases single/limited
pairs are screening. Both wall and CPU, paired absolute differences,
range, peak/result memory and exact hashes in the JSON/tables.
Preparation, FITS ingestion, RAW and spectral/GLS computations done
outside export timing; separate full analysis/export workflows.
Native dispatch unchanged for benchmarks. No historical performance
ratio from other intervals or machines.

Covered real Cep A 13/128/512 occurrences (larger counts repeat known
observations, not new epochs), homogeneous and heterogeneous
128/1k/3.6k/10k synthetic spectra, shared/mixed Float64 (deterministically promoted synthetic rows) as well as
Float32, plus 22,000-channel AOT/variability. Synthetic high-cardinality
identity/time and shared-unit/metadata cases; rich Unicode paths/JSON,
caller mixed/missing declarations, coverage/duplicates, differing
selection bounds. Ragged common-grid rejects are not successful exports.
Time-series 128×1k, 1k×10k, 3.6k×10k, 10k×1k, 128×100k, 1k×100k,
128×200001, with every export kind and no-window scan result. Both CSV
and TSV, ISO flags, exception cases included in exact matrix.

Initial profile: on rich 10k curve the retained CSV string is wider
than encoded bytes due to Unicode; returning it is not equivalent to
writing it. Standalone control row sink did **not** assemble all rows;
`asdict` and repeated diagnostics dominated control curve cProfile
(asdict recursion ~.788 s cumulative, 176,667 deep copies, 40,000
diagnostic calculations; instrumented, not matched wall). CSV writer
~.146 s internal and numeric format .051 s internal in same profile;
JSON encoder ~.090 s internal. Control 100k trial cProfile ~.792 s
instrumented: numeric formatting ~.145 s internal plus conversion,
CSV writer ~.105 s, enum calls ~.055 s cumulative, preamble dataclass
walk ~.067 s cumulative. Significant Python property/traversal, not
just storage. Prepared/folded control also created three full
gathered/projection arrays and per-export rejection dictionary; now
scalar source lookups, no per-result-sized output scratch. Actual
files already performed incremental writes through TextIOWrapper,
which coalesces Python calls into fewer OS writes. [Profiles](build/s5g/measurements/)
and [scoped probes](build/s5g/measurements/scoped-probes.json);
instrumentation overhead/nested spans not additive.

Representative five-pair returned-string medians; wall/CPU ms.
Formatting-to-encoded-sink CPU separately, no filesystem/collection.

| Export | UTF-8 bytes | str wall C→N | wall ranges C / N | paired ms saved | str CPU C→N | encoded row sink CPU C→N | input array bytes | result graph MiB |
|---|---|---|---|---|---|---|---|---|
| Rich nearest 10k | 12074511 | 656.21→369.78 | 651.4–671.7 / 367.5–373.4 | 283.91 | 654.44→368.86 | 670.89→383.28 | 0 | 11.757 |
| Wide AOT 22k channels | 2422135 | 110.48→89.94 | 109.4–110.8 / 89.5–90.4 | 20.36 | 110.30→89.81 | 117.67→96.73 | 880000 | 0.875 |
| Wide VI 22k channels | 1769671 | 89.98→90.14 | 89.0–91.7 / 89.6–91.7 | 0.01 | 89.86→90.01 | 95.06→96.52 | 2376000 | 2.303 |
| GLS 128×1k | 142839 | 8.04→3.86 | 8.0–8.2 / 3.8–3.9 | 4.19 | 8.02→3.84 | 8.00→4.07 | 48168 | 0.078 |
| GLS 1k×100k | 7496351 | 376.58→189.41 | 374.9–382.3 / 187.8–192.7 | 188.07 | 375.97→189.05 | 404.52→214.19 | 4156000 | 4.139 |
| GLS 128×200001 | 15028242 | 721.56→359.76 | 719.7–724.0 / 359.2–360.0 | 362.35 | 720.34→359.17 | 771.47→412.42 | 8207209 | 7.86 |
| Prepared 10k | 6684989 | 352.90→207.56 | 351.4–367.1 / 206.2–212.1 | 144.58 | 352.18→207.16 | 356.85→210.19 | 560000 | 3.321 |

Separate delivery medians (wall ms). S.5F byte sink consumes materialized
text + UTF-8 once; S.5G uses pull bytes and a non-retaining sink.
First chunk indexed from consumption; eager option checks are outside
that small span. File routes open/write/close, no durable flush.

| Export | workspace C→N | tmpfs C→N | complete byte sink C→N | 1st bytes C→N | chunks C→N | largest chunk B C→N |
|---|---|---|---|---|---|---|
| Rich nearest 10k | 706.63→402.22 | 684.40→394.17 | 677.99→397.57 | 677.59→2.27 | 1→186 | 12074511→65239 |
| Wide AOT 22k channels | 111.31→91.33 | 110.72→89.82 | 109.77→94.12 | 109.77→1.09 | 1→37 | 2422135→65524 |
| Wide VI 22k channels | 90.34→91.20 | 89.66→89.75 | 89.69→95.29 | 89.68→1.09 | 1→28 | 1769671→65527 |
| GLS 128×1k | 7.85→3.84 | 7.73→3.74 | 7.61→4.06 | 7.61→1.82 | 1→3 | 142839→65509 |
| GLS 1k×100k | 377.05→190.81 | 373.63→188.23 | 373.67→209.09 | 373.67→1.78 | 1→115 | 7496351→65535 |
| GLS 128×200001 | 720.61→358.65 | 714.06→356.24 | 726.91→402.89 | 725.19→1.78 | 1→230 | 15028242→65536 |
| Prepared 10k | 356.54→211.22 | 352.75→207.95 | 355.95→210.98 | 355.71→1.82 | 1→103 | 6684989→65536 |

Targets met for 10k rich curve and 100k trial: returned formatting
CPU falls ~44% and ~50%, encoded row sink similarly. Wide VI
essentially unchanged; retaining precision and escape rules preferred
to numerical replacement. Byte iterator's bounded copying/call cost
is visible on numeric cases; not a universal latency improvement
over candidate file/materialized routes.

Scoped 1k rich curve control→candidate instrumented metadata construction
wall 26.39→3.03 ms (CPU 26.32→3.04), unit label work 10.95→2.38
(CPU 11.01→2.38), numeric helper 13.65→12.42 (CPU 13.67→12.51)
and decimal label 5.46→4.35 (CPU 5.50→4.29) for distinct times.
Actual Btrfs open/write/close ~.056/77.92/.021 → .054/43.43/.015 ms
single scoped sample, 143 OS writes both despite 1,001 CSV writes;
1k×10k periodogram 148 OS writes unchanged. These include formatting,
UTF-8/TextIO buffering and cache-backed storage, not standalone
physical device performance. End-to-end medians separately:
real nearest analysis+export (128 occurrences, preloaded) 8.58→4.79 ms;
prepare, 128×1k GLS and export 18.08→14.38 ms.


### Allocation and buffer decisions

[Trace](build/s5g/measurements/memory-trace.json),
[buffer sweep](build/s5g/measurements/buffer-sweep.json).
Compare requested capacities with actual traced high-water; memoryview,
Unicode/UTF-8 allocation, encoded delivery and csv native scratch all
count. 64 KiB bytes path: 0.321 MiB traced peak for 153,758, 1,201,950
and 12,074,511-byte rich curves; 0.316 MiB for 1,213,184, 7,496,351
and 15,028,242-byte periodograms. Thus approximately fixed
incremental memory on ordinary records rather than scaling with
output length; individual oversized record policy above. On the other
hand 10k rich returned Unicode live 22.97 MiB and trace peak 46.73 MiB
both roles; 100k periodogram old/new trace peak 19.99/19.73 MiB;
200001 trials 28.70/28.67 MiB. Existing direct file still lower than
bytes iterator scratch (10k rich .154→.155 MiB); faster formatting,
not a new storage buffering guarantee. All retained science graphs
and input payloads unchanged; graphs are distinct-object size
estimates, not RSS. Largest returned object sizes, actual chunk
lengths, output bytes and post-release process samples in tables.

Five repetitions each, ms and actual peak traced allocation MiB.
Bytes→text prototypes, both consumed through a non-retaining UTF-8 sink.

| case | target KiB | first ms | complete ms | calls | trace MiB |
|---|---|---|---|---|---|
| curve-1000 | 4 | 0.21→0.21 | 39.53→39.83 | 334→334 | 0.146→0.157 |
| curve-1000 | 16 | 0.65→0.64 | 38.52→38.73 | 77→77 | 0.180→0.240 |
| curve-1000 | 64 | 2.26→2.21 | 38.69→39.01 | 19→19 | 0.321→0.570 |
| curve-1000 | 256 | 8.46→8.39 | 38.10→38.54 | 5→5 | 0.884→1.895 |
| curve-1000 | 1024 | 35.18→36.34 | 40.18→42.74 | 2→2 | 2.152→7.180 |
| periodogram-1000-10000 | 4 | 0.22→0.22 | 34.30→34.12 | 313→313 | 0.140→0.143 |
| periodogram-1000-10000 | 16 | 0.55→0.54 | 34.11→33.08 | 75→75 | 0.175→0.188 |
| periodogram-1000-10000 | 64 | 1.86→1.86 | 34.41→32.19 | 19→19 | 0.316→0.367 |
| periodogram-1000-10000 | 256 | 7.52→7.75 | 36.62→35.41 | 5→5 | 0.878→1.086 |
| periodogram-1000-10000 | 1024 | 28.93→28.89 | 33.76→33.59 | 2→2 | 2.159→3.604 |

Paced 1k rich bytes consumer (+.25 ms sleep/call), median 4 KiB 143.2 ms, 64 KiB 44.8 ms, 1024 KiB 40.2 ms.

Text-chunk prototype accumulates record strings, joins them, then a
byte sink encodes the joined output (non-ASCII records were also
measured for exact byte capacity). Often slightly faster for ASCII
periodograms, but more temporary Unicode/string ownership,
particularly when one non-ASCII row widens an entire chunk.
One explicit bytes abstraction gives predictable UTF-8 limits and
avoids a second caller encode. Default 64 KiB lowers call counts
relative to 4/16 KiB while preserving fast first chunk and much
smaller allocation than 256 KiB/1 MiB. No automatic oversized
buffer, complete-text staging or other hidden output queue.
Slow consumers pull one chunk at a time; smaller chunks produce
more consumer calls/sleeps. Measured memory not a limit on consumer
retention. See [table](build/s5g/tables.md).

RAW JSON: control for 60 scans 30,673,680 bytes, trace peak ~30.06 MiB
from whole lists of Python floats, even though `json.dump` emitted
tokens incrementally. Native sample snapshots take 8 bytes/cell,
then one scan dictionary/list, encoder string and indentation string
at a time. This is intentionally **O(input samples)** snapshot
memory, not claimed constant streaming scratch: mutating live RAW
samples after destination open could historically not change already
captured bytes, so borrowing live views during writes was rejected.
Both unmodified raw modes and packed-copy path mean the same
snapshot before opening. Default filename and non-transactional
partial write risk remain; use explicit unique destinations for
concurrent jobs. For non-native Float64/non-array structures old
pre-open tolist and legacy `json.dump(indent=4)` fallback preserve
exceptional values and partial formatting failures. No newline
added; native per-scan indent shifted one level, same JSON keys,
digits, NaN/Infinity and scan order. [RAW timings](build/s5g/measurements/raw-matched.json).

| Scans | Mode | Retained RAW | Pairs | Output bytes | Btrfs wall ms | CPU ms | Trace peak MiB |
|---|---|---|---|---|---|---|---|
| 20 | frequency-switch | default | 2 | 10298559 | 254.12→229.60 | 253.58→229.11 | 10.05→5.24 |
| 20 | frequency-switch | compact | 2 | 10298559 | 254.06→231.27 | 253.53→230.77 | 10.05→5.22 |
| 30 | frequency-switch | default | 2 | 15473830 | 381.46→354.57 | 380.65→353.86 | 15.06→6.48 |
| 30 | frequency-switch | compact | 2 | 15473830 | 380.02→346.99 | 379.23→346.02 | 15.06→6.49 |
| 40 | on-off | default | 2 | 20613669 | 507.27→461.08 | 506.12→460.11 | 20.06→7.75 |
| 40 | on-off | compact | 5 | 20613669 | 508.21→462.13 | 507.18→461.15 | 20.06→7.75 |
| 60 | frequency-switch | default | 5 | 30673680 | 756.87→691.10 | 755.49→689.68 | 30.06→10.23 |
| 60 | frequency-switch | compact | 2 | 30673680 | 764.58→705.82 | 762.91→704.29 | 30.06→10.23 |

All counts and memory modes exact, including representative tmpfs outputs.


### Concurrency and natural disposal

[Request waves](build/s5g/measurements/concurrent.json),
[lifecycle](build/s5g/measurements/lifecycle.json),
[end-to-end analysis+export](build/s5g/measurements/workflows.json).
Caller-only 1/2/4/8 threads, shared and independent immutable results,
mixed result/options/files, pacing, real concurrent 130-path FITS
ingestion and existing native integration. No worker/threads introduced
in serialization. Paired aggregate process CPU/wall realized cores,
per-request elapsed, sampled process RSS/PSS/USS and throughput.
Same SHA for all completed matched destinations. Observer metrics
sampling separate from work, PSS/USS peak is sampled, not an exact
kernel maximum. Do not infer scaling from nominal worker count.

| Wave | Requests | Requests/s C→N | CPU/wall C→N | Median request ms C→N | Peak PSS MiB C→N | Peak USS MiB C→N |
|---|---|---|---|---|---|---|
| shared | 1 | 14.26→24.97 | 0.99→0.98 | 70.01→40.05 | 129.6→128.4 | 129.4→128.3 |
| shared | 2 | 13.55→24.14 | 0.99→1.00 | 141.98→77.46 | 131.8→129.2 | 131.6→129.0 |
| shared | 4 | 13.90→24.21 | 1.01→1.01 | 231.96→133.52 | 132.8→130.0 | 132.6→129.8 |
| shared | 8 | 13.71→23.86 | 1.01→1.00 | 426.57→200.80 | 136.5→131.4 | 136.3→131.2 |
| independent | 1 | 26.71→46.75 | 1.00→1.00 | 37.44→21.39 | 130.6→130.6 | 130.4→130.4 |
| independent | 2 | 26.10→44.04 | 1.02→1.01 | 57.51→32.57 | 134.9→133.5 | 134.7→133.3 |
| independent | 4 | 26.99→45.08 | 1.03→1.04 | 113.62→66.40 | 140.6→139.3 | 140.4→139.1 |
| independent | 8 | 26.27→42.17 | 1.02→1.02 | 165.40→91.73 | 149.4→148.0 | 149.2→147.8 |
| mixed | 1 | 13.25→21.45 | 0.98→0.95 | 75.50→46.62 | 150.7→150.7 | 150.6→150.6 |
| mixed | 2 | 14.23→25.68 | 1.02→1.02 | 122.69→62.85 | 152.2→151.2 | 152.0→151.0 |
| mixed | 4 | 14.15→25.44 | 1.02→1.04 | 223.87→133.72 | 152.4→149.9 | 152.2→149.7 |
| mixed | 8 | 13.87→25.22 | 1.01→1.03 | 452.84→242.14 | 153.1→148.7 | 152.9→148.5 |
| mixed_ingestion | 1 | 14.73→25.05 | 1.01→1.00 | 67.68→39.91 | 148.6→148.1 | 148.4→147.9 |
| mixed_ingestion | 2 | 10.88→12.90 | 1.01→1.03 | 128.03→101.82 | 149.8→145.6 | 149.6→145.4 |
| mixed_ingestion | 4 | 10.69→14.00 | 1.04→1.06 | 185.04→128.59 | 150.3→149.2 | 150.1→149.0 |
| mixed_ingestion | 8 | 12.18→17.45 | 1.03→1.05 | 296.03→215.86 | 152.4→148.0 | 152.3→147.8 |

Caller-thread throughput improved vs control but effective cores
near 1 on this Python/formatting workload; not a reason to add
parallelism. Different wave sizes in mixed cases have different
composition, so do not equate tasks across those configurations.

| Requests | Complete | Early close | Consumer errors | Path failures | Final RSS/PSS/USS MiB | FDs |
|---|---|---|---|---|---|---|
| 60 | 51 | 3 | 3 | 3 | 156.36/148.62/148.44 | 3 |
| 300 | 255 | 15 | 15 | 15 | 156.36/148.62/148.44 | 3 |

Lifecycle exercises natural 60 and 300 request sequences, alternating
small and larger rich data, same results reused, slow consumers,
explicit abandonment, consumer exception, unavailable output path,
externally retained results. Held results match afterward; completed
or closed generator frames gone, weakref to unretained result and
native source record released. No GC/allocator trim, hidden staging
or file leaks. Stable physical samples are evidence of bounded
retention on these cases, not a guarantee of universal allocator RSS.

### Scientific/byte gates and integrity

[Dedicated pinned S.5F formatting fixture](tests/data/scientific_exports_s5f.json),
[durable tests](tests/test_scientific_streaming.py),
[exact archive comparison](build/s5g/verification/exact-exports.json).
132 configurations with CSV/TSV and both ISO settings, all supported
result classes and kinds; archived S.5F materialized/file, candidate
materialized/file and 1/113/1024/65536-byte streams exact. Unicode
and astral chars, embedded delimiters/quotes/newlines, long metadata,
empty/singleton results, −0/subnormal/nonfinite, valid/invalid status,
duplicates and rejections, mixed/missing units, unavailable coverage.
Also exercise invalid options before creation, exclusive/overwrite,
permission/unavailable path, partial consumer writes, consumer
exception, early close, Unicode encode failure, RAW snapshots and
fallback partial-file behavior. No historical golden regenerated.
Fixture SHA created directly from archived S.5F for this new test only.

Native numerical dispatcher retained. For frozen reference gate,
scope `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL` and
`OPENBLAS_CORETYPE=Haswell` to those subprocesses only (same
documented S.5F reference dispatch). Prior two exact barycentric
S.5C failures on native SIMD dispatch reproduced against archived
S.5F; no code/tolerance workaround. Reused checksum-pinned S.5F
verification copies of S.2 and S.4 reference data, not regenerated.
Original ignored S.2–S.5E artifact directories unavailable as noted
in S.5F. Reused fixture bytes/replayed available S.5F supplemental
632/570 comparisons, not a claim about missing original prior-phase
audit outputs.

| Gate | Final outcome |
|---|---|
| Current SALSA, reference-compatible | [329 passed, 2 xfailed, 48 warnings](build/s5g/verification/current-reference.log) |
| Current SALSA, native dispatch | [329 passed, 2 xfailed, 48 warnings](build/s5g/verification/current-native.log) |
| Frozen historical/astronomy, reference-compatible | [88 passed, 106 warnings](build/s5g/verification/regression-reference.log) |
| Frozen on native dispatch, separately reported | [86 passed; same 2 pre-existing exact failures](build/s5g/verification/regression-native.log), [archived S.5F reproductions](build/s5g/verification/native-astronomy-control.log) |
| S.5G dedicated tests | [9 passed](build/s5g/verification/focused.log), including 132 exact byte/option fixtures |
| S.5D.1 process ingestion | existing 17 cases included in full current suite |
| Frozen fingerprints | [868 historical arrays, 16 native occurrences exact](build/s5g/verification/legacy-compare.exit), also equal to recorded S.5F |
| S.5D/S.5E available supplemental | [632 FITS occurrences](build/s5g/verification/fits-compare-s5f.exit), [570 spectral fingerprints](build/s5g/verification/spectral-compare-s5f.exit) exact to archived control and S.5F replay artifacts |
| Tagged S.3 spectral | [36,578 values with zero delta, report byte-exact](build/s5g/verification/s3-compare-s5f.exit) |
| Independent S.4 | [18 complete typed cases and exports, 126 tagged tables](build/s5g/verification/s4-exact.json), [exact to recorded S.5F](build/s5g/verification/s5f-s4-compare.exit) |
| S.5F numerical replay | [170 distinct staged fingerprints from 810 pairs and 18 rank cases from 90 pairs](build/s5g/verification/s5f-fingerprints.json); [81 final public and 10 workflow pairs](build/s5g/verification/s5f-final-check.log) |
| S.5F adversarial/serialization | [1,015 edge comparisons, 448 archived-vs-candidate exports, same record](build/s5g/verification/s5f-edge-compare.exit) |
| SSDDR selected compatibility | [298 passed, 1 skipped, 12 deselected, 70 warnings](build/s5g/verification/ssddr.log) |
| Online analysis/binary/viewer | [42 passed](build/s5g/verification/online.log) |

417 distinct SALSA passes on reference-compatible configuration.
Expected native gate failures are exactly the S.5F multiple-block
barycentric bit check and Shapiro conjunction masks, including in the
archived S.5F source; do not fix through serialization or change
scientific tolerances. Current suite passes in both environments.
Dataset-only numerical source files byte-identical to S.5F. Consumer
tests ran on disposable copies using existing sibling environments;
original sibling trees unmodified. [Integrity](build/s5g/verification/integrity.json):
434 checked hashes exact (252 historical inputs/reference tables and
182 S.5F audit artifacts); installed dependency RECORD hashes,
pyproject and original AGENTS byte prefix retained.


### Decisions and next gates

| Candidate | Export type | Absolute wall impact | CPU impact | Peak memory impact | Retained | Exact status | Decision |
|---|---|---|---|---|---|---|---|
| Shallow scalar fields, local diagnostics/encoder, date | rich 10k | 656→370 ms returned | 654→369 ms | full string still 46.73 MiB trace peak | same result | exact | accepted |
| Direct safe numeric row formatting | 100k periodogram | 377→189 ms returned | 376→189 ms | 19.99→19.73 MiB full string peak; no row accumulator of all rows | same | exact | accepted |
| Source membership views and rejection merge | 10k prepared | 353→208 ms returned | 352→207 ms | drops whole gathered arrays/dict for prepared | same | exact | accepted |
| UTF-8 pull iterator 64 KiB | 10k rich delivered bytes | 678→398 ms; first ~2 ms | 676→397 ms | complete string/encode replaced by ~.321 MiB tracked scratch | caller choice | exact | accepted additive |
| Packed pre-open snapshot / per-scan encoding | 60 default RAW | 757→691 ms | 755→690 ms | 30.06→10.23 MiB trace | same | exact | accepted |
| ASCII/text chunk join | curve/window | some faster ASCII screens | mixed | higher Unicode/list/encode peaks | caller would keep text | exact tested | not adopted |
| 4/16 KiB, 256 KiB/1 MiB default | iterable | first/call tradeoffs | mixed | 1 MiB may exceed 2 MiB actual | same | exact | 64 KiB default |
| Join all records vs StringIO | materialized | 38.74→38.43 ms 1k rich | small | same 4.65 MiB on probe; explicit full record list | same | exact | not adopted |
| Binary coalescing for existing file API | CSV file | 43.61→41.44 ms rich; 32.38→33.80 ms periodogram | mixed | ~.154→.325 MiB rich | same | exact success, failure boundaries differ | not adopted |
| Generic str/alternate float writer | scientific rows | not a valid comparison | — | — | — | format differs e.g. .1/signed zero/subnormal | rejected |
| Live RAW views after open | RAW | would avoid packed copy | — | smaller but no snapshot | would observe edits | publication semantics differ | rejected |
| Change scientific calculation, FITS or transactional publication | all | not measured | — | — | same | not authorized | unchanged |

Known limitations: large complete strings remain O(output), wide
VI/FI formats still dominated by row format/escaping and may have
small latency regressions, true filesystem durability not measured,
provenance still must be produced in full, malformed external
noncanonical rejections use a bounded but slower compatibility scan.
Per-export buffering and caller-held output multiply with independent
requests; no application admission changed. Packed RAW snapshot remains
input-sized by design. Native-dispatch astronomy sensitivity stays on
the S.5H checklist (confirm under load/worker configurations; no
numerical correction without independent approval). S.5H should replay
sustained mixed admission and disposal with actual server payload sizes,
including stalled consumers and concurrent ingestion, on deployment
hardware; do not begin it here.

S.7 prospective Online integration: use the pull iterator for an
explicit scientific CSV/TSV route only after schema and provenance
parity review. Existing Online Desktop-style text/CSV and ZIP assembly
([export code](../rt4-simple-fits-viewer/src/rt4_simple_fits_viewer/api/exports.py))
and RT4B are different contracts; do not silently substitute.
Application should authorize/snapshot the requested immutable result,
account for slow clients and per-response buffers, close iterators on
disconnect, own MIME/download headers and compression, and keep archive
publication/cancellation outside SALSA. Direct expected UTF-8 bytes
can be consumed incrementally without full payload materialization;
transport atomicity is not supplied by iteration. No sibling integration
or SSDDR migration during S.5G.

**Verdict:** S.5G implementation and verification complete, stop for
maintainer review. No S.5H, SSDDR/native backend migration, commit,
push or release.


## Phase S.5H — final performance, concurrency and deployment readiness audit

Audit entry at `5ae847b57b24230fcd3b90af085155f286471cc9` (0.2.0),
with archived S.5F `7e8ce2e045e7ff95894ee8fe49eeb7c54ee39e03`
and pre-S.5 `d2c531e51d8bee89ca95342446f0f5034b2390ad` controls.
SSDDR `421f70b80b619b5427fa7eeb2994cce332c99934`, Online
`7401a7dcad54fb6aea198a1ad65d2e0eb8484c9b`, and Desktop tag
`2.10` (`ef979aec254ad3bb1f7ef3a2a93d9dc50507891f`) were inspected
read-only. Consumer tests used disposable archived copies. All S.5H
changes are documentation and ignored audit artifacts.

[Consolidated engineering guide](ENGINEERING.md) ·
[Ten detailed audit deliverables](build/s5h/README.md) ·
[Environment](build/s5h/environment.txt) ·
[Measured tables](build/s5h/measurements/tables.md) ·
[Integrity record](build/s5h/verification/integrity.json).

- **Scientific preservation.** 329 current passes and two known RAW
  xfails under each dispatch, plus 88 frozen reference-compatible
  passes. The two expected native frozen failures were reproduced on
  both S.5F and S.5G. All 868 historical arrays, 16 native occurrences,
  632 supplemental FITS occurrences, 570 spectral fingerprints, 36,578
  equal-input Desktop values, 18 S.4 cases, 126 tagged tables, S.5F
  fingerprints and 132 export configurations preserved. SSDDR selected
  298 passed, 1 skipped and 12 deselected. All 59 Online Python tests
  passed. The original ignored S.2–S.5E artifacts were unavailable.
  The replay distinguishes original golden bytes from available
  supplemental artifacts. [Regression details](build/s5h/regression-integrity.md)
- **Dispatch.** On the audited i5-11400F, OpenBLAS Haswell alone
  eliminated the two astronomy comparison failures even with native
  NumPy dispatch. Holding geometry fixed, BLAS dot rounding changes
  zero classification in the Shapiro denominator. Native fixed
  synthetic cases yielded 18 different finite masks and up to
  47.61 km/s finite delta. A finite example propagated through the
  original tuning to a different FFT half. The selected 150 historical
  scans' corrections, tuning and spectral arrays were bitwise exact
  across the tested dispatches. Native execution for unrestricted RAW
  science needs targeted maintainer review. The verified historical
  migration domain can use the existing scoped reference gate.
  [Scientific reproducibility and worker lifecycle](build/s5h/scientific-reproducibility.md)
- **Matched end-to-end performance.** On the 6-core/12-thread
  development host, pre-S.5 to current warm medians were .504→.374 s
  for 30-scan compact RAW, .937→.759 s for 1k FITS-to-nearest export,
  and .981→.774 s for 1k FITS-to-GLS export (13 distinct timestamps).
  Historical match sets are reported separately from this workstation
  replay. [Performance and memory](build/s5h/performance-memory.md)
- **Admission and lifecycle.** Explicit four- and eight-child pools
  reduced 3.6k FITS latency with larger PSS and FD costs, which multiply
  in nested cohorts. The 60/300/450 mixed lifecycle runs peaked at
  roughly 415/416/419 MiB PSS. Injected expected failures and cancellation
  recovered, and tracked views/records and resources were released
  naturally. The guarded 65k repeated-file ingest completed in 58 s
  with ~2.66 GiB peak PSS and ~2.50 GiB post-disposal PSS. Carry
  allocator retention and old/new overlap into admission and qualify
  on the actual server. Legacy RAW still trusts archive pairing and
  shared JSON destinations. [Concurrency](build/s5h/concurrency-lifecycle.md) ·
  [Deployment](build/s5h/deployment.md)
- **Next authorized stages.** S.6 can begin with deterministic SSDDR
  kernels and explicit provenance on the verified domain. S.7 needs
  route/estimator and transport compatibility adapters. AVR ASCII,
  Desktop diagnostics and product/export coverage remain on the
  pre-1.0 checklist. [S.6 sequence](build/s5h/ssddr-migration.md) ·
  [S.7 sequence](build/s5h/online-integration.md) ·
  [Desktop coverage](build/s5h/desktop-coverage.md) ·
  [Blocker register](build/s5h/blockers.md)

**Recommended status: S.5 COMPLETE WITH DOCUMENTED NON-BLOCKING LIMITATIONS — ready for S.6.**
This is a scientific migration entry recommendation. The actual archive
server and unrestricted native RAW inputs remain subject to the documented
deployment gates. Stop for maintainer review.


## Phase S.6A — SSDDR migration audit and scientific reference baseline

S.5H was accepted and the S.5 optimization programme is closed.
S.6A adds a tracked scientific migration reference, architecture
and contract inventory, proposed public interfaces and staged plan.
Production algorithms and existing historical references are preserved.
ASCII AVR ingestion is outside SALSA 1.0. This supersedes its S.5H
active checklist entry and preserves that historical audit.

- **Source and branch policy.** SALSA entry
  `ecd8d4f5dc216c79cec4a63a5635cf9251c3a324` on clean `main`.
  Audited SSDDR `421f70b80b619b5427fa7eeb2994cce332c99934` on clean
  `main`, two commits above `origin/main`, latest local tag `v1.30`.
  This exact audited SSDDR revision is the proposed origin of the later
  `salsa-backend-migration` branch, subject to explicit authorization.
  Execute scientific reference through the exact pinned SSDDR source
  and SALSA RAW `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, independently
  of later migrated code. [Branch and packaging plan](docs/ssddr-migration/migration-plan.md)
- **Frozen evidence.** Five products span two real frequency-switch
  archives, one real on-off archive, a factory-automatic decision replay
  and a short synthetic mismatched-grid case. Complete replay matched
  1,703 array fingerprints, six metadata records and five byte-identical
  FITS files from effective decisions without ONNX inference. Pin the
  actual CALTAB_M/X payloads, generation and provenance. The artifacts
  exercise strict in-range interpolation, explicit endpoint fallback,
  absent calibration, manual factors, validity masks and invalid
  transactions. The verified calibration corpus lacks a 22 GHz table.
  [Reference manifest](tests/reference/ssddr/manifest.json) ·
  [Baseline and replay](docs/ssddr-migration/baseline.md)
- **Scientific ownership.** Preserve SSDDR scan/final boundary conventions,
  ordinary polynomial fits, phase folding, order-sensitive equal means,
  diagnostic RMS, direct calibration state/provenance and final FITS
  sample orientation/types. SSDDR's working Stokes V is RHC minus LHC
  before Float32 FITS export. SALSA's existing FITS reader divides the
  difference by two after reading and masking. Deterministic kernels
  and science serialization belong in SALSA. SSDDR retains user and
  model decisions, Qt, CLI and automation orchestration, calibration
  acquisition, workspace history/drafts and publication.
  [Architecture](docs/ssddr-migration/architecture.md) ·
  [Scientific contracts](docs/ssddr-migration/scientific-contracts.md)
- **Regression.** SALSA had 329 existing reference-compatible passes,
  six new reference tests, and 88 frozen reference-compatible passes.
  Current native had 335 passes with two known RAW xfails. Native
  frozen replay reproduced both known exact barycentric failures.
  Each complete SSDDR run gave 382 passed and one PowerShell-dependent
  skip, once with its pinned reader and once with current SALSA.
  Current RAW handoff was pair-sample exact on all three real archives;
  the largest LSR difference was 1.42e-14 km/s within the existing
  tolerance. The unrestricted native Shapiro deployment limitation
  remains documented. [Regression details](docs/ssddr-migration/baseline.md)
- **Next gate.** S.6B should implement and verify the deterministic
  kernels one operation at a time against the frozen reference.
  Independent calibration/writer, complete reduction composition,
  SSDDR integration and duplicate removal are separate S.6C–S.6F
  stages. [API, risks and implementation sequence](docs/ssddr-migration/migration-plan.md)

**Recommended status: S.6A COMPLETE WITH DOCUMENTED NON-BLOCKING LIMITATIONS — ready for S.6B.**
Stop for maintainer review.


## Phase S.6B — deterministic scientific reduction kernels

S.6A was accepted. This phase implements the deterministic SSDDR
working-spectrum kernels in `ncu_salsa_rt4.reduction`, before
calibration, FITS writing and complete reduction orchestration.
The maintainer authorizes V = (R − L)/2 for intended working products,
with I = (R + L)/2 and unchanged historical I evaluation order.
Calibration is optional, and absence of 22 GHz tables is expected.
ASCII AVR ingestion is outside SALSA 1.0. Astronomy validation is
deferred under its own scientific research item. S.5 remains closed.

- **Source comparison.** SALSA entry
  `bb18d9c5ee54d8ce4a27ee0c3ba61575ed9a0ae7`. SSDDR's clean `main`,
  local `origin/main` and GitHub `main` were all
  `421f70b80b619b5427fa7eeb2994cce332c99934`. The previously local
  commits are now tracked remotely, with no source delta from the
  S.6A reference. Latest local release tag is `v1.30`. The same
  immutable SHA remains the proposed origin for the future
  `salsa-backend-migration` branch. [Revision evidence](docs/ssddr-migration/s6b-verification.md)
- **Kernels and ownership.** Preserve interval indices and Decimal
  edge exclusion, finite-anchor channel interpolation, ordinary
  polynomial fit and diagnostics, per-BBC grids, FS residual fold,
  on-off full residual, ordered equal mean and historical RMS/SNR.
  Arrays are borrowed without mutation and typed results own
  read-only outputs. Final operations return unscaled spectra.
  The caller supplies accepted membership, independent grids and
  decisions. [Public API and scientific contract](docs/ssddr-migration/kernels.md)
- **Authorized V correction.** SSDDR's historical combined plot takes
  RHC−LHC directly. Its RAW, model, diagnostic and export paths
  supply separate circular rows and have no compensating divide.
  FITS readers already reconstruct half the difference. New working
  V equals exactly half the archived working V for 10,304 samples.
  Separate Float32/64 analytical tests cover signs, zeros and
  nonfinite propagation. Historical products and reader behavior
  remain preserved. [Polarization trace](docs/ssddr-migration/polarization.md)
- **Independent verification.** The original SSDDR replay matched
  1,703 historical arrays and five byte-identical FITS products.
  New kernels match 1,541 applicable fingerprints and seven error
  cases. A separate native SSDDR replay shows dispatch-dependent
  least-squares rounding, including ~2.98e-9 K maximum difference
  in an unscaled final spectrum. New kernels match the independently
  executed SSDDR kernels exactly under that same native configuration.
  Verified numbers distinguish migrated outputs from app metadata,
  RAW, calibration, fitting policy inputs and historical V.
- **Regressions and measurements.** Current SALSA passed 358 tests
  with two existing RAW xfails in both configurations. Frozen
  reference dispatch passed 88. Native frozen ran 86 passes and the
  two established barycentric exact failures. Historical, FITS,
  spectral, Desktop, periodicity and serialization replays matched.
  Unmodified SSDDR passed 382 tests with one PowerShell-dependent
  skip. A 4,096-channel FS fit took 286→293 µs median from SSDDR to
  SALSA with the same traced peak. Public stack admission adds
  explicit row checks and measured 16→39 µs for the representative
  10 × 2,048 stack. [Complete regression and matched measurements](docs/ssddr-migration/s6b-verification.md)
- **Remaining scope.** S.6C owns calibration and scientific FITS
  products, S.6D complete reduction composition, and S.6E–F application
  integration and duplicate removal. Native near-conjunction
  classification remains an explicit RAW deployment limitation.
  [Remaining stages](docs/ssddr-migration/migration-plan.md) ·
  [Barycentric research item](docs/ssddr-migration/deferred-research.md)

**Recommended status: S.6B COMPLETE WITH DOCUMENTED NON-BLOCKING LIMITATIONS — ready for S.6C.**
Stop for maintainer review.

## Phase S.6C — Calibration and scientific FITS products

S.6B was accepted. SALSA now exposes deterministic CALTAB parsing and
factor application, immutable final working products, and the historical
SSDDR scientific FITS schema. S.6C began with clean SALSA
`19a66109028fed21f73471674c765d69b35cbaf9` and SSDDR
`421f70b80b619b5427fa7eeb2994cce332c99934` on their respective main
branches. The independent reference used the frozen SSDDR revision and
historical SALSA RAW `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`.

- **Scientific ownership.** Interpret supplied local CALTAB_M/X text or
  versioned snapshots with strict open frequency bands, per-pol time
  coverage, stable duplicate handling and the historical MJD offset.
  Optional endpoint fallback is an explicit time decision. Apply
  each approved factor after final baseline edits and retain its original
  unscaled row. Unsupported bands including 22 GHz support intentional
  uncalibrated products, with K retained when established. SSDDR owns
  acquisition, refresh, user decisions, state, naming and publication.
  [Calibration source inventory and API](docs/ssddr-migration/calibration.md)
- **Product and FITS boundary.** Immutable working products retain
  per-BBC grids, first-scan metadata, per-pol calibration, diagnostics
  and `ssddr_working_stokes_v2`. The FITS schema stores only reversed
  Float32 circular rows and the historical metadata. The explicit-path
  writer creates exclusively and cleans up interrupted writes it can
  catch. The existing FITS reader retains its edge masks, velocity
  reconstruction, Stokes evaluation and RMS.
  [Working product and FITS schema](docs/ssddr-migration/fits-products.md)
- **Independent verification.** The pinned replay matched 1,703 historical
  array fingerprints, six metadata records and five FITS files. S.6C
  directly verified 53 historical output array entries or scalars and
  checked 10,304 working V samples against the authorized normalization.
  All five S.6C files matched the corresponding SSDDR files byte-for-byte
  in reference-compatible and matched native dispatch. Readback matched
  through all tested reader and adapter paths.
- **Regression and limitations.** Both current SALSA dispatch suites
  passed 385 tests with two established RAW xfails. The frozen historical
  reference suite passed 88 tests. Native historical execution had 86
  passes and the same two known barycentric failures reproduced in the
  archived control. SSDDR passed 382 tests with the existing PowerShell
  skip. The 868 historical arrays, native observations, supplemental
  references, scientific streaming and Online scoped tests passed.
  Cross-architecture equivalence and near-conjunction astronomy remain
  deferred. The measured two-row product assembly cost about 92 µs and
  direct scientific FITS writing about 4.99 ms for the 2,048-channel case.
  [Complete verification](docs/ssddr-migration/s6c-verification.md)
- **Next gate.** S.6D owns prepared RAW admission and complete explicit
  observation composition. S.6E owns SSDDR application integration on
  a separately authorized branch. S.6F requires verified integration
  before retiring duplicate code.
  [Remaining requirements](docs/ssddr-migration/migration-plan.md)

**S.6C COMPLETE WITH DOCUMENTED NON-BLOCKING LIMITATIONS — ready for S.6D.**

## Phase S.6D — Complete programmatic reduction API

S.6C was accepted. S.6D adds a shared SALSA scientific path for complete
explicit-plan and incremental observation reduction. SALSA began at
`1fb2adc68bf75a776f349129cbafa3ffd378a126`. SSDDR remained at
`421f70b80b619b5427fa7eeb2994cce332c99934`, and the independent execution
used RAW `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`.

- **Prepared RAW and decisions.** `ncu_salsa_rt4.programmatic` borrows
  existing ordered pair buffers read-only and snapshots scalar metadata
  and per-BBC grids. Preserve one-based BBC slots and zero-based pair
  identities. Apply caller-supplied scan and final decision bounds
  with their existing indexing semantics. Calibration follows final
  baseline subtraction and remains optional, including at 22 GHz.
  [Public interface](docs/ssddr-migration/programmatic.md)
- **Recomputation and ownership.** Reuse the prepared input for one-pair
  edits, reuse valid contributions for ordered membership changes, reuse
  the stack for final edits and reuse unscaled rows for recalibration.
  Optional traces hold the actual fit masks and intermediates. Compact
  execution returns the scientific product and RAW provenance. Progress
  and cancellation are synchronous between operations. The application
  retains decisions, workspace, inference and publication. Thirteen
  focused cases verify incremental equivalence, lifecycle and failures.
- **Complete science.** Both reference-compatible and matched-native
  current workflows matched 1,631 applicable historical array entries
  and 10,304 samples of the separately authorized working V convention.
  All five circular FITS payloads and reader results matched. Historical
  synthetic FITS matched byte-for-byte. Each of the four historical
  real-observation products differed by one digit in `DOPP_VSU` from the
  established current-versus-pinned RAW LSR calculation. The native
  control had the one-byte difference in three files. The maximum RAW
  LSR difference of 1.42e-14 km/s is within the accepted tolerance.
  All five frozen-input S.6C writer checks remained byte-exact.
- **Regression and latency.** Each current SALSA dispatch run passed 398
  tests with two established RAW xfails. The frozen reference-compatible
  suite passed 88 tests. Native historical execution reproduced the
  two established barycentric failures and passed 86. SSDDR passed 382
  tests with its existing PowerShell-dependent skip. The 868 historical
  arrays, supplemental references, existing streaming and Online
  checks passed. Replacing a single scan and rebuilding its dependent
  stages took about 0.60 ms in the two measured workflows. The
  independent replay matched all 1,703 historical array fingerprints.
  [Complete verification](docs/ssddr-migration/s6d-verification.md)
- **Application integration.** S.6E remains the separately authorized
  adapter, session, UI/CLI, pin and packaging review gate.
  [SSDDR call-site integration plan](docs/ssddr-migration/s6e-integration.md)

**S.6D COMPLETE WITH DOCUMENTED NON-BLOCKING LIMITATIONS — ready for S.6E.**
