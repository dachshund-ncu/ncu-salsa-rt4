# RT4 noise estimation

## Reduced spectra

The default `CLIPPED_NOISE` is `mad3x5_pooled_within_region_std_v1`.
For each polarization, resolve the FITS windows on the individual native
grid. Discard nonfinite samples in each window and make at most five passes.
On each pass take the median m of survivors and compute
`s = 1.482602218505602 × median(abs(x − m))`. Keep `abs(x − m) ≤ 3s`.
Stop at an unchanged mask. A zero MAD keeps values equal to m. Compute the
pooled standard deviation below on the surviving samples. An empty region,
invalid selection, nonpositive residual degrees of freedom or unrepresentable
answer gives NaN. A constant baseline can have zero noise.

`clipped_noise(row, regions, diagnostics=True)` reports zero-based half-open
bounds, counts including nonfinite rejections, iterations, estimator, threshold,
degrees of freedom and result. Ingestion retains these summaries in
`FitsSpectrum.noise_diagnostics` and `NativeSpectrum.rms.diagnostics` in
I, V, LHC, RHC order. Slices and writable adapters carry the original observation
noise. After editing samples, explicitly recompute noise for the modified row.
Masks are transient. RAW and calibration estimators are unchanged.

FITS transactions group compatible native widths inside blocks of at most
64 observations. Each region retains its own center, scale, mask and stop
iteration. All four noise values are ready when the reader publishes the
spectrum. Single loads, immediate scalar time checks and unusual numerical
ranges retain scalar handling. A caller budgeting staged loads can use
`FitsSpectrumBatch.noise_workspace_bytes(files)` for the additional peak
temporary allocation. It is independent of total dataset size above a block.

## Unclipped estimator

The original estimator is `pooled_within_region_std_v1`. For each of `K`
explicitly selected nonempty, disjoint regions, compute its count `n_j`,
arithmetic mean `mu_j`, and centered sum of squares `SS_j = sum((x - mu_j)^2)`.
The standard deviation is `sqrt(sum(SS_j) / (sum(n_j) − K))`. With one region
this is the sample standard deviation. The historical Desktop defaults select 301 samples
in each of two regions, leaving 600 residual degrees of freedom.

The variance model assumes a locally constant mean in each region and a common
underlying random variance. When regional variances differ, the result is their
residual-degrees-of-freedom-weighted pooled variance. Channel correlations,
within-region slopes, spectral structure and narrow outliers can affect the
estimate. No spectrum samples, baselines, axes or calibration values are modified.

## Python API and sample selection

`ncu_salsa_rt4.noise.pooled_noise(row, regions, diagnostics=False)` accepts a
one-dimensional real array or view and zero-based half-open integer
`(start, stop)` pairs. Caller order governs accumulation and diagnostic order.
Float32 samples are promoted to Float64 before arithmetic. Each region is
shifted by its first sample before calculating the mean and summing centered
squares. A power-of-two scaling fallback handles extreme magnitudes. Only
selected regions require temporary arrays. Diagnostic mode returns counts,
residual degrees of freedom, regional means, centered sums of squares and
regional sample variance where defined. An overflowing moment can be infinite
even when the standard deviation is representable.

NaN denotes an unavailable estimate for invalid bounds, overlapping or empty
regions, zero residual degrees of freedom, selected nonfinite values, or
an unrepresentable result. Unselected samples are irrelevant to the estimator.
Stored masked-edge zeros and genuine zeros both count when selected. A constant
region contributes zero centered sum of squares, and an overall zero estimate
is valid. Selected nonfinite values are never dropped. FITS circular rows
continue to require finite input before masking. FITS admissions survive unavailable
noise caused solely by short or overlapping windows.

| Region policy | Selection and mask | Canonical availability |
| --- | --- | --- |
| `salsa_fits_edges_25_300_v1` | Python `[25:300]` and `[-300:-25]` independently of the 24 channels zeroed at each edge. Each I, V, LHC and RHC row is estimated independently after historical decoding and Stokes arithmetic. | The FITS reader rejects widths of 48 or less. Widths 49–599 cannot support the full disjoint default windows. The windows are adjacent at 600. |
| `ssddr_reduction_edges_20_400_min_1024_v1` | Python `[20:400]` and `[-400:-20]` on the supplied reduction row, retaining upstream masks. The selected workflow stage determines whether these regions use historical RMS or pooled noise. | The reduction policy starts at 1,024 samples. Widths below it have unavailable canonical edge noise. |
| `rt4svpp_native_noise_windows_v1` | Desktop one-based inclusive `100–400` and `1648–1948` or existing mirrored scaled defaults. Desktop allows explicit disjoint windows and uses the shortest loaded width. Online uses native width for diagnostics and selected export routes use dataset common width. These settings apply to the historical estimator modes. | Two singleton windows have no residual variance. Desktop's missing-sample admission rule for selected windows continues to apply. |

## Reduction stage selects the default

| Stage | SALSA API | Default |
| --- | --- | --- |
| Individual scan | `reduction.scan_residual_rms`, `scan_edge_rms`, `scan_peak_snr` | Historical. The preview RMS covers the unfolded residual. Contribution RMS covers the full folded frequency-switch or unfolded on-off contribution. Contribution SNR uses that contribution's established edge RMS. |
| Running stack during scan review | `reduction.stack_peak_snr`, `StackedSpectrum.rms` and `.snr` | Historical edge RMS and peak SNR on the accepted stack mean. SSDDR's scan review has a fixed stage policy. |
| Final polarization | `reduction.final_spectrum_noise`, `final_spectrum_snr`, `FinalReduction.noise_std` and `ProductPolarization.noise_std` | Pooled. Final reduction reports its unscaled row. The product reports the row after applying its existing calibration. Both expose the pooled value as `.rms` for field-name compatibility and preserve explicit `.legacy_rms` and `.legacy_snr`. |
| Reduced FITS analysis | `NativeSpectrum.from_fits`, `SpectralDataset.from_fits`, RT4SV++ Desktop and Online | Clipped pooled noise on each native FITS grid. |

Callers choose the stage explicitly. Width is used only to apply the established
edge-region availability rule. The general-purpose pooled kernel and the
explicit pooled scan/stack comparison properties remain available.
With two complete 380-sample reduction windows, final noise uses 758 residual
degrees of freedom. Final noise is zero for constant regional samples. On a nonempty row, SNR
requires positive noise. The canonical final estimator reports NaN below the
established 1,024-channel minimum. FITS serialization carries the same samples
and metadata as before.

## Fixed RMS operations in reduction

RMS used during polynomial baseline processing or as a scale factor belongs
to the reduction algorithm. Preserve the caller's exact sample selection
and masks, including any central window. `fit_rms` squares the supplied
values and accumulates sequentially from `0.0` using the existing NumPy
precision, then evaluates `sqrt((1.0 / N) * sum)`. The scan preview supplies
the whole unfolded fit residual. Preserve the zero, empty and nonfinite
behavior, as well as the timing of the call relative to fitting, folding and
scaling. This operation is independent of the final-spectrum uncertainty
estimator.

## Historical contracts

- `salsa_fits_about_zero_nominal_n_minus_1_v1` preserves native-dtype sums of
  squares on the two original Python slices. It divides their ordered sum by
  the nominal 549, including when slices truncate or overlap. Select this explicitly with
  `noise_estimator=LEGACY_SALSA_FITS_RMS`. For unclipped pooled noise use
  `noise_estimator=POOLED_NOISE`. Neither option changes edge masking.
- `desktop_about_zero_n_minus_1_v1` uses about-zero Float64 squares, combined
  selected actual count minus one, and the historical norm fallback. Desktop
  selects it with `--noise-estimator legacy`. Online's historical upload mode
  uses it for Desktop-policy quantities and the distinct legacy FITS estimator
  for SALSA-policy quantities.
- `ssddr_edge_about_zero_n_v1` uses about-zero squares in the two reduction
  windows, denominator 760 and the historical `−1` sentinel below width
  1,024. The existing `reduction.edge_rms` and default `reduction.peak_snr`
  expose this contract. Scan and running-stack peak SNR divide the full-row
  maximum by positive historical edge RMS and return zero for empty input.
  A nonempty row with nonpositive or NaN noise has NaN SNR. Squaring, ordered
  accumulation and maximum keep the historical NumPy dtype and nonfinite
  behavior. The estimator does not exclude additional masked or zero samples.
- `ssddr_residual_about_zero_n_v1` is the ordered full-residual
  `sqrt(sum(x²)/N)`, generally evaluated before folding. `fit_rms` still
  measures fit residual amplitude about zero. The same historical quantity
  remains available for full contribution residuals.

Native records capture noise estimator and policy with their uncertainties.
Scientific exports record canonical observation provenance in the existing
metadata fields and comments. Curve-backed time-series exports carry original
noise provenance alongside the existing uncertainty and selection metadata.
Historical records and formats without noise metadata keep their existing
interpretation. These estimates do not affect FITS
sample serialization, automated reduction decisions or ONNX preprocessing.

Use the versioned [TSV references](../tests/reference/noise/pooled_within_region_std_v1.tsv)
on identical arrays for estimator parity. The [fixture generator](../tests/reference/noise/generate.py)
uses 100-digit decimal arithmetic on the exact represented inputs and the
pairwise squared-distance identity for the centered sum of squares. Reader-level
comparisons also need to account for native dtypes, FITS reconstruction and
sample masks.

The [pre-E.4.1 scan and stack SNR fixture](../tests/reference/ssddr/scan-snr-pre-e4.json)
captures hexadecimal Float64 outputs from SALSA revision
`f68ea4c5e3d05420b35ca39b388b2f452aa71cfb` on SHA-256-identified frozen SSDDR
contributions and stacks. Existing full-residual RMS and FITS reference files
are preserved.
