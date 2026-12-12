# RT4 noise estimation

The canonical estimator is `pooled_within_region_std_v1`. For each of `K`
explicitly selected nonempty, disjoint regions, compute its count `n_j`,
arithmetic mean `mu_j`, and centered sum of squares `SS_j = sum((x - mu_j)^2)`.
The standard deviation is `sqrt(sum(SS_j) / (sum(n_j) − K))`. With one region
this is the sample standard deviation. The Desktop defaults select 301 samples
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
| `salsa_fits_edges_25_300_v1` | Python `[25:300]` and `[-300:-25]` after SALSA's existing 25 zeroed samples per edge. Each I, V, LHC and RHC row is estimated independently after historical decoding and Stokes arithmetic. | The FITS reader rejects widths of 50 or less. Admitted widths 51–599 have overlapping canonical windows. The windows are adjacent at 600. |
| `ssddr_reduction_edges_20_400_min_1024_v1` | Python `[20:400]` and `[-400:-20]` on the supplied working residual, contribution, stack or finished row, retaining upstream masks. | The reduction policy starts at 1,024 samples. Widths below it have unavailable canonical edge noise. |
| `rt4svpp_native_noise_windows_v1` | Desktop one-based inclusive `100–400` and `1648–1948` or existing mirrored scaled defaults. Desktop allows explicit disjoint windows and uses the shortest loaded width. Online uses native width for diagnostics and selected export routes use dataset common width. Online decodes with SALSA, including its 25-edge mask. | Two singleton windows have no residual variance. Desktop's missing-sample admission rule for selected windows continues to apply. |

## Historical contracts

- `salsa_fits_about_zero_nominal_n_minus_1_v1` preserves native-dtype sums of
  squares on the two original Python slices. It divides their ordered sum by
  the nominal 549, including when slices truncate or overlap. The original
  `FitsSpectrum` and `FitsCube` compatibility constructors default to this
  estimator. Pass `noise_estimator=POOLED_NOISE` for current analysis through
  those interfaces. `NativeSpectrum.from_fits` and `SpectralDataset.from_fits`
  default to pooled noise and accept the explicit historical identifier.
- `desktop_about_zero_n_minus_1_v1` uses about-zero Float64 squares, combined
  selected actual count minus one, and the historical norm fallback. Desktop
  selects it with `--noise-estimator legacy`. Online's historical upload mode
  uses it for Desktop-policy quantities and the distinct legacy FITS estimator
  for SALSA-policy quantities.
- `ssddr_edge_about_zero_n_v1` uses about-zero squares in the two reduction
  windows, denominator 760 and the historical `−1` sentinel below width
  1,024. The existing `reduction.edge_rms` and default `reduction.peak_snr`
  expose this contract. The production preview selects `POOLED_NOISE`
  explicitly for new stack SNR diagnostics.
- `ssddr_residual_about_zero_n_v1` is the ordered full-residual
  `sqrt(sum(x²)/N)`, generally evaluated before folding. `fit_rms` still
  measures fit residual amplitude about zero. The same historical quantity
  remains available for full contribution residuals.

Native records capture noise estimator and policy with their uncertainties.
Scientific exports record canonical observation provenance in the existing
metadata fields and comments. Curve-backed time-series exports carry original
noise provenance alongside the existing uncertainty and selection metadata.
Historical records and formats without noise metadata keep their existing
interpretation. The preview selector and these estimates do not affect FITS
sample serialization, automated reduction decisions or ONNX preprocessing.

Use the versioned [TSV references](../tests/reference/noise/pooled_within_region_std_v1.tsv)
on identical arrays for estimator parity. The [fixture generator](../tests/reference/noise/generate.py)
uses 100-digit decimal arithmetic on the exact represented inputs and the
pairwise squared-distance identity for the centered sum of squares. Reader-level
comparisons also need to account for native dtypes, FITS reconstruction and
sample masks.
