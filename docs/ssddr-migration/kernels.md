# S.6B deterministic reduction kernels

SALSA exposes the new operations in `ncu_salsa_rt4.reduction`. They take prepared spectra, grids, masks, and explicit scientific parameters. S.6A remains the independent historical baseline. The [polarization audit](polarization.md) identifies the one authorized numerical change.

## Interface and scientific contract

| Public interface | Provenance and behavior |
|---|---|
| `channel_mask` and `velocity_intervals` | SSDDR `numerics.channel_mask` and `dataContainter.convertVelsToChannels`. Integer bounds are sorted and unioned in storage order, with explicit offset and endpoint policy. Velocity intervals include the covered centers on finite strictly ascending or descending axes. Intervals without a center produce no range. Repeated and invalid coordinates are rejected at the interval-selection boundary. Returned pairs are zero-based inclusive, which the caller can turn into half-open final baseline ranges. |
| `reduction_grid` and `grid_differences` | SSDDR `observation.frequency_grid_mhz` and `dataClass.__generateVelTab/_grid_differences`. Per-BBC relativistic center, inclusive increasing frequency endpoints, existing half/full bandwidth by mode and reversed working velocity. Shared-grid comparison checks exact rest and both maximum differences at the historical 1e-9 limits. Different channel counts produce a shape error. The caller retains independent grids and makes the explicit decision whether to accept index-wise pairing. |
| `interpolate_channels` | SSDDR finite-anchor `np.interp` on channel indices. Masked samples alone are edited. Duplicate or shaped physical axes play no part in this operation. Existing constant endpoint extension is retained, and absence of finite anchors raises the historical error. The returned array preserves the original sample dtype and orientation. |
| `effective_fit_mask`, `fit_baseline`, `BaselineFit` | SSDDR Decimal edge exclusion, finite continuum union, sufficient distinct support, `np.polyfit(full=True)`, full-rank check and full-axis `np.polyval`. Preserves coefficient ordering, warning/error paths, and exact subtraction. The result exposes fit mask, evaluated baseline, corrected residual, coefficients, rank, singular values, relative cutoff and least-squares residual diagnostics. The axis need not be sorted for fitting. Duplicate coordinates only reduce distinct fit support. |
| `fit_scan_residual` and `fold_frequency_switch` | SSDDR scan fit on one-based ascending channel centers using inclusive ranges. Apply polynomial subtraction before choosing the mode. On-off exposes the full residual. Frequency switch computes `(first − second)/2` in original order and retains NumPy's odd-length split error. This accepts the already paired spectrum from RAW; the FFT half selection and adjacent RAW subtraction stay upstream. |
| `stack_mean` | SSDDR ordered `np.mean(rows, axis=0)` after validating each supplied residual against the selected channel count and finiteness. The application supplies accepted membership and order. The empty diagnostic result is an empty array, and single-row reduction returns independent storage. Grid coordinates remain associated with the caller's selected BBC; rows are never aligned by inference. |
| `finalize_spectrum`, `FinalBaseline`, `FinalSpectrum` | SSDDR programmatic final numerical prefix. A finite, nonempty mean and matching working velocity axis are required. Apply zero-based inclusive final RFI first, then optional zero-based half-open baseline ranges on the caller's velocity axis. Expose the result and optional trace. The same operation serves uncalibrated spectra and the unscaled input to future calibration. |
| `fit_rms`, `edge_rms`, `peak_snr` | Preserve ordered whole-residual square accumulation and the `[20:400]`, `[-400:-20]` edge estimator (760 samples, sentinel `-1` under 1,024). The scan preview supplies the *unfolded* fit residual. The scan contribution and running-stack diagnostics use their working rows. Final spectra use the explicit `final_spectrum_noise` and `final_spectrum_snr` APIs with pooled noise. Explicit legacy results remain available. The original empty fit RMS division error and empty/zero-noise SNR behavior remain. SALSA FITS reader RMS, uncertainty propagation, and variability routines keep their independent estimators. |
| `stokes_from_circular`, `Stokes` | `ssddr_working_stokes_v2` for explicitly paired floating rows. Preserve SSDDR's `L/2 + R/2` evaluation order for I and apply `(R−L)/2` once for V. Inputs may be calibrated or uncalibrated paired samples chosen by the caller. IEEE nonfinite results follow NumPy arithmetic. Ready-to-publish validity checks and application calibration policy remain separate. |

The historical `MergedScan.fit_cheby` performs a plain polynomial fit with different sample selection, fit support and warning behavior. Its channel interpolation changes rows in place and has other endpoint rules. S.3 spectral selection and reductions operate on native analysis products, with different coverage and alignment semantics. These existing paths still serve their callers.

## Ownership and memory

- Inputs are borrowed for a synchronous call and never written through. NumPy conversion preserves input ndarray dtype/byte order and accepts typed arrays without a full input copy. One-dimensional real arrays are required. Wrong-shaped or non-Boolean masks and dimensionally incompatible products fail at the kernel boundary. Integer degrees use the original explicit decision type. Scientific Float32/Float64 rows preserve existing NumPy promotion and evaluation order.
- Primitive masks, repaired/folded rows and stack means are caller-owned writable arrays. Typed results own freshly computed arrays marked read-only, with frozen field bindings. A result stays usable after the input is released. On-off shares its result's own fit residual and contribution storage; a baseline-bearing final result shares its own corrected fit residual. These aliases never point at caller data.
- Fit work is one row at a time: selected coordinate/value vectors, NumPy's least-squares matrix/workspace, full baseline and residual, mask and small diagnostic arrays. Frequency-switch additionally allocates one half row. A final fit temporarily holds an edited copy-plus-fit. These operations need neither observation copies nor retained session state. The ordered stack keeps references to accepted rows and uses the existing NumPy array reduction, with a temporary numeric stack proportional to the supplied contributions.
- Interpolated outputs keep untouched samples, including nonfinites and their bit patterns, by copying the original row. Later stack/final validation preserves the finite-input boundary. No automatic decision, extra smoothing, weighting, regridding or calibration inference enters the new APIs.

[Scientific contracts and historical source mapping](scientific-contracts.md) · [Verification](s6b-verification.md)

### RT4-073 · SSDDR default ranges v1

The optional generators in `reduction` take the length **at the current stage**.
Use `default_scan_ranges(N, on_off=...)` on unfolded pairs (one-based inclusive)
and `default_final_ranges(n)` on stack rows (zero-based half-open). A supplied
plan remains authoritative. No fit is implicit in a missing final decision.

For FS, protect the two historical gaps [824,1223) within each 2048-bin half
in array indices. Scale the gap to the half length, rounding outwards. Preserve
the original outer limits 10 and N−10 in channel numbering. For a single
on-source feature (ON/OFF pair or any final spectrum), scale the central
[900,1100) exclusion by n/2048, rounding outwards. Retain the ten-bin guard
unless it would consume a side. These are editable heuristics, without a
guarantee of line-free support or an instrumental interpretation of ten bins.
The additional finite-sample and edge filter is unchanged. Empty half-open
intervals contribute nothing, overlaps count once, and insufficient distinct
support or rank is fatal.

`BaselineFit.coverage` describes actual samples. Fit and evaluation still use
ordinary powers and the existing abscissa. The coverage test evaluates a bound
using the Chebyshev polynomial only as a diagnostic. For fitted coordinates
mapped to [−1,1], any degree-d reproducing prediction weights w satisfy
|T_d(x)| ≤ ||w||₂ √m by Cauchy–Schwarz. Outside this interval T_d grows as
cosh(d acosh |x|). Flag a missing midpoint or guaranteed white-noise gain
above one input sample at the farthest endpoint. Applications can call
`require_automatic_support()` before accepting a model result. Only the unavoidable single-bin cut on both sides is exempt from automatic refusal, with the warning retained. Manual results
remain available for review. This is a sufficient warning, neither a bound on
line attenuation nor propagation of baseline errors into integrated flux.

The frozen S.6A `onoff-manual` case and RAW regression key `on_off` use a
forced computational mode. The PI confirms G111.25 (2017-03-18) was acquired
with FS. Preserve the reference files for reproducibility.
