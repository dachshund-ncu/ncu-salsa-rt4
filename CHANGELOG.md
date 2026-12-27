# Changelog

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
