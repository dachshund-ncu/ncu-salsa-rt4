# Changelog

## Unreleased

- **Breaking FITS selection change.** All directory and list loads now
  require explicit flags. `FitsCube` no longer searches the working
  directory or archive. `SpectralDataset.from_fits` and `from_directory`
  reject combined sources. Use either `flag_file` or `flagged_names`.
  Anonymous streams never match display names or HTML field names.
  Review the [migration guide](docs/fits-selection.md) before reprocessing
  an archive or a historical subset.
- Inspect `load_diagnostics` even for an empty selection. The
  [S7 example](examples/fits_quickstart.py) checks membership and channel
  bounds without changing numerical methods.

## 1.0.0

NCU-SALSA-RT4 1.0.0 is the first stable release of the shared Python library for RT4 single-dish spectroscopy. It covers RAW autocorrelation data, spectral reduction, FITS export and analysis on native channel grids.

### Changes since 0.8.0

- [Observing mode](https://github.com/dachshund-ncu/ncu-salsa-rt4/blob/v1.0.0/docs/observing-mode.md). Applications can detect frequency switching (FS) or position switching (ON/OFF) before folding. Auto selects FS when the evidence is inconclusive and records the fallback. An explicit operator choice takes precedence.
- **RAW compatibility.** An odd archive with at least one complete pair now retains every complete pair in archive order. SALSA validates the entire stream and reports the last unpaired scan through `UnpairedScanWarning` and `archive_diagnostics`. It also carries exactly 60 integer seconds of right ascension into the next minute, including the wrap at 24 h, for both calculations and `SRC_RA`.
- **System temperature.** Both members of a pair must pass the Tsys check for the selected BBC slot. Automatic limits are 70 K for the 6668 MHz methanol transition and 300 K otherwise. An upper-limit override cannot admit nonpositive, nonfinite or substituted readings. FITS records the mean over the scans contributing to each polarization.
- **I/O and processing.** The default RAW reader uses indexed-bzip2 on supported systems with a standard-library fallback. The archive format is unchanged. The compact reader, ACF parser, Van Vleck correction and batch FITS loading reduce processing and allocation costs. Single and batched profile measurements share the same native-grid implementation.

### Validation and scope

The [RT4-015 qualification report](https://github.com/dachshund-ncu/rt4-docs/blob/035d8a08345d2466b20610f739ab3e7b155d942f/docs/rt4-015/qualification/README.md) covers both SSDDR applications and the FITS readers. SALSA read 306 of 307 distinct RAW inputs. One malformed ACF sample remained rejected. All 1,233 frozen arrays matched. All 280 USB and LSB tone checks placed the peak in the expected channel.

Of 47 labelled observations, 39 received a determinate suggestion and eight used the FS fallback. Both confirmed ON/OFF observations were of W49N. The validation does not establish a general ON/OFF error rate. Application controls for selecting the mode are tracked separately in [RT4-075](https://github.com/dachshund-ncu/rt4-docs/issues/74).

### Installation

Use Python 3.11 or later with Git installed.

```bash
python3 -m pip install "ncu-salsa-rt4 @ git+https://github.com/dachshund-ncu/ncu-salsa-rt4.git@v1.0.0"
```

See the [installation and offline data requirements](https://github.com/dachshund-ncu/ncu-salsa-rt4/blob/v1.0.0/README.md) before processing RAW observations.

[Previous release 0.8.0](https://github.com/dachshund-ncu/ncu-salsa-rt4/releases/tag/v0.8.0) · [Changes since 0.8.0](https://github.com/dachshund-ncu/ncu-salsa-rt4/compare/v0.8.0...v1.0.0)

## 0.8.0

NCU-SALSA-RT4 0.8.0 adds an opt-in [profile uncertainty API](https://github.com/dachshund-ncu/ncu-salsa-rt4/blob/v0.8.0/docs/profile-uncertainty.md) for velocity centroid, full width at half maximum (FWHM) and peak velocity on native spectral channels.

### Profile measurements

- Estimate centroid uncertainty with a local covariance calculation and Fieller confidence sets. The result can be unbounded or disconnected.
- Perturb an observed spectrum, simulate a supplied signal or resample blocks of line-free residuals. Each replica repeats detection, peak selection and half-height interpolation. Results include valid and detected counts, missing crossings and peak-channel probabilities.
- Retain the native grid, signed Stokes V and deterministic masks. The covariance model supports independent channels and a single full-rate Hanning pass.

### Interpretation and compatibility

These methods are experimental and run only on request. Perturbing an already noisy spectrum measures sensitivity. Conditional quantiles can exclude the measured FWHM, especially when competing maxima or half-height crossings change. The nominal mass does not guarantee confidence coverage. Existing measurements, the positive 5σ detection threshold, integrated flux uncertainties and baseline fitting are unchanged.

The [RT4-069 report](https://github.com/dachshund-ncu/rt4-docs/blob/0588a7e3150c1131be71d1a9e7a64797fc25b486/docs/rt4-069/README.md) includes synthetic coverage experiments and an [archive replay](https://github.com/dachshund-ncu/rt4-docs/blob/0588a7e3150c1131be71d1a9e7a64797fc25b486/docs/rt4-069/fwhm-display.md). Fieller projection for FWHM remains a research experiment outside this API.

[Previous release 0.7.1](https://github.com/dachshund-ncu/ncu-salsa-rt4/releases/tag/v0.7.1) · [Changes since 0.7.1](https://github.com/dachshund-ncu/ncu-salsa-rt4/compare/v0.7.1...v0.8.0)

## 0.7.1

### Baseline fitting and spectral geometry

SALSA now generates continuum ranges from the observing mode and the number of channels at each fitting stage. Frequency switching (FS) protects two line positions before folding. ON/OFF scans and final spectra use one central exclusion scaled to the current row. The [range conventions](https://github.com/dachshund-ncu/ncu-salsa-rt4/blob/v0.7.1/docs/ssddr-migration/kernels.md) cover other supported geometries.

Fits report how many finite samples remain after edge exclusion, the first and last fitted channels and the fraction of the axis subject to extrapolation. Rank-deficient fits are rejected with rank and sample diagnostics. Automatic reductions can check support before accepting a proposal.

### Scientific compatibility

- Earlier ON/OFF scans could inherit the FS mask. Applying the old 2048-channel final defaults to a 4096-channel ON/OFF spectrum could extrapolate the polynomial across more than half the band. With the new defaults and a 1% edge cut, the extrapolated span falls from 51.23% to 1.95%.
- Tested 4096 → 2048 FS reductions retain identical samples. Explicit operator ranges and historical plans are preserved. Defaults remain editable heuristics. Check for displaced and edge emission before accepting a fit.
- The polynomial solver, spectral coordinates, FITS layout and integrated flux uncertainty propagation from 0.7.0 are unchanged. The Hanning model still excludes baseline estimation uncertainty.

### Validation

The [RT4-073 report](https://github.com/dachshund-ncu/rt4-docs/blob/76c7f14c5748814dd0c11782eb39ef997453e0b0/docs/rt4-073/README.md) covers paired synthetic trials and RAW regression tests in both SSDDR applications. The PI confirmed FS acquisition for G111.25 on 18 March 2017. Its forced ON/OFF run is a computational stress test. Validation with independently confirmed ON/OFF RAW data remains desirable. The investigation found no confirmed affected historical archive product.

[Previous release 0.7.0](https://github.com/dachshund-ncu/ncu-salsa-rt4/releases/tag/v0.7.0) · [Changes since 0.7.0](https://github.com/dachshund-ncu/ncu-salsa-rt4/compare/v0.7.0...v0.7.1)

## 0.7.0

### Spectral covariance and integrated flux uncertainties

SALSA now propagates the covariance between spectral channels introduced by a single full-rate Hanning pass. Each observation keeps its own native velocity grid and trapezoidal weights. The calculation uses the measured channel RMS and correlations of 2/3 and 1/6 at lags one and two. It takes linear time and applies no additional smoothing.

- **Automatic selection.** The PI confirmed the historical RT4 reduction convention, including AVR observations. `IntegrationModel.AUTO` recognizes compatible native RT4 spectra and AVR-derived FITS on their original fully sampled grids. Existing FITS files need no edits or new keywords.
- **Explicit selection.** `IntegrationModel.INDEPENDENT` reproduces the historical independent-channel calculation. With unknown history, AUTO uses independent errors and `IntegrationModel.HANNING_SINGLE_PASS` records an explicit assumption. Conflicting declarations or incompatible processing such as decimation block the Hanning model.
- **Provenance.** New compatible RAW reductions record `RT4SMTH='HANN1FULL'` in the spectral FITS table. Exports distinguish a file declaration from PI-confirmed history (`rt4_native_pi_hanning_v1`). They include the requested and effective models, decision reason, channel RMS and both uncertainty estimates. For the original table layout, use independent errors with `legacy_integral=True`.

### Scientific compatibility

Integrated flux measurements remain unchanged. Statistical uncertainties and corresponding signal-to-noise ratios can change. SALSA computes the correction from the actual native geometry. For wide uniformly sampled intervals without deterministic masks, the uncertainty ratio approaches √(8/3). A regular 160-channel interval gives a factor of approximately 1.6307.

The 24 deterministic zeroed channels at each edge still contribute to the integration selection. Their noise weights are zero in the Hanning model. RMS clipping, integration boundaries, REST frequencies and signed Stokes V behavior are unchanged. Calibration and polynomial baseline-fitting uncertainties remain separate.

### Validation

The [RT4-068 validation report](https://github.com/dachshund-ncu/rt4-docs/blob/2b12da3ae2929cbe35280b2dec1064d9394b3633/docs/rt4-068/production/README.md) compares 6,838 observations on 12 native grids in four polarization products. In G107 M, the median uncertainty across 3,611 epochs increased from 0.09781 to 0.15951 in native amplitude units times km/s. In 12,000 simulated 160-channel integrations with known noise scale, the analytical one-sigma interval covered 67.92% of realizations, compared with 46.14% for independent errors.

[Previous release 0.6.0](https://github.com/dachshund-ncu/ncu-salsa-rt4/releases/tag/v0.6.0) · [Changes since 0.6.0](https://github.com/dachshund-ncu/ncu-salsa-rt4/compare/v0.6.0...v0.7.0)

## 0.6.0

### Historical RT4 AVR support

- Read a reduced observation offline with `ncu_salsa_rt4.avr.read_avr`. Inspect its metadata, warnings, native velocity axis and circular spectra without initializing RAW reduction or downloading ephemerides.
- Use `convert_avr_to_fits` for one observation, `convert_avr_batch` for sequential conversion with per-file results, or `avr_fits_bytes` for verified in-memory output. The writer reopens every FITS product through SALSA before publication. Single-file writes refuse occupied paths and batch writes choose distinct names.
- LHC and RHC are authoritative. Conversion ignores historical Stokes I and V amplitudes, including invalid numbers. SALSA derives I and V from the circular spectra. Missing or malformed circular samples fail conversion.
- The converter preserves the original REST frequency and native BW/2048 calibration. It divides the central 2,000 samples by 1,000, zeroes 24 channels at each edge and writes reversed binary64 FITS columns. No smoothing, recalibration, resampling or additional Doppler correction is applied.
- FITS provenance records the input basename, converter and SALSA versions, conversion time, scaling, masking and original circular edge fields. Observation UTC remains separate. Amplitude units remain undeclared.

### Supported observations

The [AVR API and format guide](https://github.com/dachshund-ncu/ncu-salsa-rt4/blob/v0.6.0/docs/avr.md) covers the four-block RT4 layout with repeated headers, 256 sample rows per block, PV 0.5 and 71- or 72-character tuning records. Both 2,000 and 2,048 channel declarations require the complete layout. The reader accepts extensionless files and LF or CRLF endings. It interprets years as 2000 + YY and uses equinox 2000 by Desktop convention. Shortened blocks and other historical layouts are unsupported.

### Scientific validation

The reviewed implementation converted all 993 genuine Cep A HW2 observations from 2009–2022. Comparisons covered 4,067,328 circular polarization samples and 2,033,664 native velocity coordinates. Measured amplitude, velocity and timestamp differences were zero across SALSA and RT4SV++ Desktop 2.24 and main. RT4SV++ Online opened every result. The genuine collection covered the 6.7 GHz setting with a 2,048-channel declaration.

For 984 matched historical archive FITS products, binary32 rounding fully explained the differences in the usable amplitudes. The [scientific validation report](https://github.com/dachshund-ncu/rt4-docs/blob/6df058bb55f2525d3875922447658557420b2f06/docs/rt4-070/README.md) also documents pointing discrepancies and additional masking in one Desktop sample copy.

## 0.5.0

### Unified native spectral measurements

- Reduced FITS ingestion now zeros exactly 24 channels at each edge in memory, preserving channels 25 through N−24. Existing FITS files are unchanged. Spectra shorter than 49 channels have no usable interior.
- **Public API change.** In earlier versions, `get_integrated_flux_density(a, b)` on a spectrum or cube excluded both one-based endpoints. Version 0.5.0 includes both. For the historical interior use `get_integrated_flux_density(a + 1, b - 1)` when that interval is nonempty. For instance, 1205–1252 now contributes 48 centers and 47 trapezoids.
- Physical intervals include native centers on both boundaries on each grid. No interpolation is added. With fewer than two valid centers the integral and its propagated uncertainty are undefined (NaN). A single sample can still define a velocity average.

### Reduced FITS noise and diagnostics

- The default estimator is `mad3x5_pooled_within_region_std_v1`. Each polarization and observation uses its own native FITS regions. Each region independently rejects nonfinite values and clips symmetrically at 3σ about its median using scaled MAD for at most five passes. The surviving samples determine a pooled within-region standard deviation.
- Inspect `FitsSpectrum.noise_diagnostics` or `NativeSpectrum.rms.diagnostics` for the estimator, regions, counts, rejections and iterations. Compatible batch reads process up to 64 observations at a time with independent masks and stopping times.
- For earlier FITS behavior, explicitly select `POOLED_NOISE` (unclipped) or `LEGACY_SALSA_FITS_RMS` (about zero) from `ncu_salsa_rt4.noise`. Record the reader version, estimator, bounds, original input bytes and flag selection. Use the original release for exact replay of earlier masking and interval behavior.

### Compatibility

- RAW processing, calibration and scan selection are unchanged. Downstream RT4 viewers apply their own positive native emission peak criterion of at least 5σ in I, LHC and RHC. Signed Stokes V retains its own semantics. This viewer policy is separate from the library's 3σ RMS clipping.

## 0.4.4

- RT4-016 preserves microseconds from the RAW UTST decimal field. DATE now requires a four-digit year and a day of year consistent with the calendar date. RAW still does not support a leap second.
- FITS timestamps and first-scan product metadata reject spurious leap seconds. The UTC parser retains valid leap seconds.
- RAW barycentric correction raises ArithmeticError outside UT1 coverage. Within UT1 coverage, a RuntimeWarning identifies scans outside IERS B polar motion coverage where PINT uses endpoint values. Verify such results with updated IERS B data before publication. Resource freshness settings are unchanged.

## 0.4.3

- RT4-015 corrects the extra FFT bin of ACF modulation for negative effective video frequency. USB retains its previous phase. At exact DC the first half is used with no physical sideband assignment. Full-band coordinates and REST policy are unchanged. Verify affected historical reductions against their RAW before reuse. Instrumental LSB validation is still pending.
- Strict products with recorded RAW selection include the optional [RT4TUNE table](docs/ssddr-migration/fits-products.md#rt4-015--tuning-provenance).

## 0.4.2

- [RT4-014](docs/fits-ingestion.md) unifies full-band RT4 spectra under `rt4-full-band-v2`. The step is nominal bandwidth divided by the final channel count. Tuning is at index `N // 2` in increasing radio velocity. Historical SSDDR endpoint cards and GRIDMATCH no longer select a different step.
- New full-band FITS retain nominal FRQ_RANG, actual row centres and the tuning frequency in FRQ_MID. RT4REF is the one-based tuning row in increasing frequency. Explicit linear and tabulated calibrations preserve independently supplied coordinates. Slices retain their native centres.
- FS and ON/OFF use the same final coordinates as the reader. Baseline fits retain their original numerical abscissa to preserve amplitudes for identical channel decisions. Transition identification, REST correction and Doppler handling are unchanged.
- Recompute velocity-dependent measurements from the original FITS when upgrading from a reader that used the endpoint span. Record the axis convention with exported results. For byte replay of historical independent grids, see the [writer notes](docs/fits-ingestion.md).

## 0.3.0 — Unreleased

- [RT4-042](docs/spectral-transitions-rt4-042.md) updates the packaged schema-2 registry to 2.1. Ten H I and OH settings now accept the approved identification intervals. Three new IDs distinguish two H₂¹³CO settings and one H₂CO setting. Modern FITS identification, decision and registry cards can change. REST correction permissions and historical replay are unchanged.
- Batched RAW barycentric corrections now use row-wise dot products for the scalar reference's Shapiro and velocity projections. This restores exact agreement on the tested CPU settings, including singular conjunctions. Historical tests use a fixed IERS table clock. Production freshness checks and astronomy resources are unchanged. See [S.T2.2 verification](docs/barycentric-reproducibility-st2-2.md).
- **RAW REST default** is now `legacy_bounded`. The only packaged correction maps 6668516000–6668520000 Hz inclusive to the historical 6668518000 Hz. The PI retains this setting for monitoring continuity. It is 1200 Hz below the published laboratory central value. Review absolute velocity comparisons.
- Select `native` for the S.T1/S.T2 declared frequencies or `legacy_exact` (alias `legacy`) for all 15 historical integer-MHz buckets. Reload RAW after changing policy or registry. The original astronomy, DSP, grid, calibration and statistical algorithms remain unchanged.
- Schema 2 separates identity, historical settings, laboratory data and the two independent intervals. Schema 1 stays identification-only. Each scan and BBC retains its original token, decision, correction and registry identity. Preparation, plans and FITS export check the bound snapshot.
- Both FITS writers identify lines from a packaged, validated YAML registry. This includes 12.2 GHz methanol. Unknown settings remain exportable. For historical bytes, also pass `label_policy="legacy"` to the writer with the same input, resources, decisions and producer version.
- PyYAML ≥6.0 is a direct dependency. No sibling repository or archive configuration is required.

See [the migration guide and verification results](docs/spectral-transitions-st2-3.md).
