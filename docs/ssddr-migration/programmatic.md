# S.6D programmatic observation reduction

`ncu_salsa_rt4.programmatic` composes the accepted reduction, calibration and product operations. It accepts a loaded `ScanSet` or a reusable `PreparedObservation`. The two modes of use share `reduce_scan`, `stack_scans`, `finish_stack` and `calibrate_final`. The product is ready for independent scientific FITS serialization. SSDDR and archive applications supply decisions, resources, progress presentation and publication.

## REST policy and tuning checks in 0.3.0

`ScanSet(path, registry=snapshot)` binds the numerical registry before tuning. Its default `legacy_bounded` policy retains the RT4 6668.518 MHz reference within the inclusive ±2 kHz correction interval. Use `rest_policy="native"` for the declared setting or `"legacy_exact"` (alias `"legacy"`) for integer-MHz replay. The optional `rest_policy` and `registry` arguments on `prepare_observation` and `ReductionPlan` assert the recorded choices. Reload RAW and rebuild contributions after changing either. Include both policy and registry digest in cache keys.

Inspect `prepared.scans[i].rest_frequencies[slot - 1]` for the original token, declaration, identification, decision and effective setting. `record.identification` describes the declaration and `record.identify()` describes the effective value. Use `prepared.tuning_diagnostics(slot, accepted)` before stacking. Each finished hand carries its `selection`, including differences from the first scan. The product retains scalar RAW provenance on `product.observation.raw_provenance`. [Examples and scientific implications](../spectral-transitions-st2-3.md)

## Prepared RAW boundary

`prepare_observation(raw)` captures metadata and uses the existing ordered `ScanSet.mergedScans` rows. It creates occurrence identity through `ObservationIdentity`, indexes raw members and adjacent pairs in archive order, and records the existing pair MJD. Member records retain UTC, MJD, original header `INT`, pointing, Tsys in mK, independent BBC tuning and hardware IDs, and available correction terms. The four first-scan tunings feed S.6B `reduction_grid` with the RAW mode and channel count. Product metadata uses the observation-average MJD and first raw scan values for the historical FITS fields. First-scan sexagesimal components pass through the historical formatter. The existing RAW reader continues to own decimal coordinates and its correction provenance.

`INT` is exposed as the exact per-member header value. Where a caller has an established aggregate integration duration, `prepare_observation(..., integration_seconds=...)` retains it in product metadata. The frozen writer schema has no integration-duration card. The ordinary `ScanSet` reduction provenance is exposed both on the prepared view and in the complete `ObservationReduction`.

Prepare the RAW input before working edits. The view borrows the pair buffers through read-only NumPy views. Keep the underlying `ScanSet` buffers stable while a prepared view or its original-row trace is in use. The metadata and grids are snapshots. The view keeps its pair arrays alive independently of the original `ScanSet` and needs no cached extraction files. This is the same adjacent-pair input supplied by the [SSDDR RAW adapter](../../../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/observation.py#L16).

`observation_diagnostics(prepared)` computes the historical optional zenith, elapsed raw/pair hours, per-BBC raw Tsys in K and merged-row amplitude sum `sum(sqrt(row * row))`. The results can serve display or application admission decisions. [RAW admission and diagnostics](../../ncu_salsa_rt4/_prepared_observation.py)

## Decisions and numerical contracts

| API | Contract |
|---|---|
| `ScanDecision(pair_index, baseline, rfi_ranges=...)` | An explicit zero-based ordinal in the prepared observation, with one-based inclusive RFI and scan continuum regions. `ScanBaseline` carries a polynomial degree and explicit edge fraction. `None` supplies an interpolation-only decision. Channel ranges are copied into immutable tuples. |
| `reduce_scan(prepared, bbc_slot, decision)` | Select a one-based BBC slot. Apply its RFI mask before S.6B scan baseline fitting and folding. On-off keeps the full residual. Return original row access, mask, interpolated row, baseline fit trace and optional contribution. Unfolded preview RMS and contributed residual RMS use the ordered estimator. Contribution SNR uses the historical edge estimator. `fit=False` supports inspecting rejected decisions without fitting them. |
| `stack_scans(prepared, bbc_slot, contributions)` | Explicit membership and order. The stack accepts fitted contributions belonging to the same observation occurrence and BBC, and rejects duplicate ordinals. It calls ordered equal-weight `np.mean` through S.6B. A zero-member stack serves as an empty diagnostic. A final spectrum requires at least one member. |
| `finish_stack(stack, FinalDecision(...))` | Always starts from the original stack. Apply final RFI using zero-based inclusive regions, then optional `FinalBaseline` using half-open regions on the working velocity axis. Expose the immutable unscaled result and its diagnostics. Interactive calls retain the final fit, mask and pre-fit row by default. |
| `calibrate_final(final, polarization, decision)` | Apply an explicit S.6C table, manual or uncalibrated decision to `final.unscaled`. `TableCalibration(bands, use_nearest=...)` evaluates the selected BBC's rest frequency and observation MJD. Repeat with another decision to apply calibration from the same unscaled row. Unsupported bands can be reduced with `no_calibration(...)`. |
| `PolarizationPlan` and `ReductionPlan` | Supply one decision for every occurrence and a separate ordered tuple of accepted ordinals, per BBC/polarization. Every accepted occurrence needs a baseline. Decisions identify occurrences independently of their list position. The caller must explicitly allow index-wise pairing of mismatched grids. |
| `reduce_observation(raw, plan, ...)` | Compose the interactive operations once per selected row and return the `ReducedProduct` through `ObservationReduction.product`. Request `retain_intermediates=True` for both polarization traces. The product uses `ssddr_working_stokes_v2` and has its original working precision and edges. |

The only extension to the accepted earlier kernels is optional interpolation and edit-mask retention in `finalize_spectrum`. This lets the final trace expose the actual pre-fit row and avoids replaying interpolation for trace capture. The default operations and their evaluation order are preserved. [Public implementation](../../ncu_salsa_rt4/programmatic.py) · [Kernel contracts](kernels.md) · [Calibration](calibration.md) · [FITS contract](fits-products.md)

## Reuse, lifetime and failure

| Application change | Reuse | Invoke |
|---|---|---|
| Edit one pair baseline or RFI decision | Prepared RAW and the other accepted contributions | `reduce_scan` for that pair, then rebuild its dependent stack and final row. |
| Change accepted membership or order | Prepared RAW and all valid contributions | `stack_scans` with the new ordered collection. |
| Edit final baseline or final RFI | Existing authoritative stack mean | `finish_stack` with the new final decision. |
| Change a factor, table or fallback policy | Existing final unscaled row | `calibrate_final` and construct the product from the resulting circular rows. |
| Write or retry output | Existing `ReducedProduct` | `write_reduced_fits` or `build_reduced_fits`. |

RAW preparation captures small scalar records and four grid pairs. It does not duplicate the pair matrix or retain per-scan ACF/FFT buffers. A `ScanReduction` holds one pair reference and its owned masks, repaired samples when needed, fit diagnostics and contribution. The fit and on-off contribution share immutable residual storage. Working scan traces follow the S.6B read-only array convention. Contributions, stack means, grid axes and final product rows use immutable byte storage and return fresh view headers. A kept contribution retains its own row and identifiers, so it can outlive its larger scan trace. A kept stack retains its mean, member IDs and grid, and a final row keeps its own unscaled row and optional fit trace. The final product alone releases its relationship to RAW rows and scan-level intermediates.

Compact complete execution releases each fit trace as it advances and retains only accepted contribution rows until stacking. For 4,096 Float64 channels, a merged pair of four rows is 128 KiB and each contributed spectrum is 16 KiB in frequency switch or 32 KiB in on-off. The stack kernel uses a temporary array proportional to the explicitly accepted collection. Full trace retention adds the working rows, baseline and fit diagnostics requested by the caller. The ordinary `SpectralDataset.from_fits` reader path does not acquire scientific reduction intermediates.

Both optional hooks are synchronous. `checkpoint()` runs before `progress(event)` at preparation, each pair operation, each stack/final/calibration operation, and product assembly. Progress identifies stage and, where applicable, the polarization and pair ordinal. The caller can raise to cancel at a boundary. This does not interrupt an indivisible NumPy, RAW, or FITS operation. Validation, fit and calibration errors propagate from their established APIs. A failed operation leaves previous results reusable. The complete scientific call produces no files. The explicit-path FITS writer retains exclusive creation and partial-file cleanup, while the app controls staging and publication. [Lifecycle and equivalence tests](../../tests/reference/ssddr/test_observation_reduction.py)

## Executable Python examples

The example module uses ordinary library imports and accepts caller-supplied plan parameters. This example uses the bundled frequency-switch test archive with explicit illustrative decisions. Configure the local astronomy resources as for any `ScanSet` use. [RAW resource guidance](../../ENGINEERING.md) · [Example source](examples/programmatic_reduction.py)

```python
from pathlib import Path
from runpy import run_path

from ncu_salsa_rt4 import ScanSet
from ncu_salsa_rt4.calibration import CalibrationBand, no_calibration
from ncu_salsa_rt4.programmatic import FinalDecision, ReductionPlan, ScanBaseline
from ncu_salsa_rt4.reduction import FinalBaseline

example = run_path("docs/ssddr-migration/examples/programmatic_reduction.py")
raw = ScanSet("tests/data/archives/g30p398_20160517.tar.bz2", on_off=False, compact_memory=True)
baseline = ScanBaseline(2, ((10, 824), (1224, 2872), (3272, 4086)), edge_fraction=0.01)
final = FinalDecision(FinalBaseline(1, ((10, 900), (1100, 2038)), edge_fraction=0.01))
plan = ReductionPlan(
    example["make_polarization"](raw, 3, (1, 2), baseline, final, no_calibration()),
    example["make_polarization"](raw, 2, (2, 1), baseline, final, no_calibration()),
)
dataset = example["reduce_and_read"](raw, plan, Path("observation.fits"), producer_release=None)

# Use local calibration resources whose frequency/epoch coverage has been selected explicitly.
directory = Path("local-calibration/CALTAB_M")
band = CalibrationBand.from_files(
    "CALTAB_M", (5.9, 7.0), lhc=directory / "CALTAB_L1", rhc=directory / "CALTAB_R1",
)
edited_baseline = ScanBaseline(3, baseline.ranges, baseline.edge_fraction)
edited_final = FinalBaseline(2, final.baseline.ranges, final.baseline.edge_fraction)
calibrated, uncalibrated = example["interactive_edit"](raw, plan, 1, edited_baseline, edited_final, (band,))
```

The example's interactive path prepares once, replaces one LHC contribution, reuses all other scan results and the RHC final row, and applies explicit table and manual factors. It then derives a new uncalibrated product from the same original unscaled final rows. [Independent observations, regressions and measurements](s6d-verification.md)

## RAW system temperature admission (RT4-101)

For each selected one-based BBC slot, `prepared.check_tsys(pair_index, slot)`
returns two checks in raw scan order. Each uses that member's effective REST
and bound registry. The inclusive maximum is 70 K for `ch3oh_6668` and
300 K for every other or unidentified transition. Each check records the
original reading, substitution flag, effective limit, origin and reason.
`prepared.raw_tsys_k` shows the original kelvin values by slot and scan.
The existing mK and historical diagnostic arrays retain their prior meaning.

Set `max_tsys_k` on each `PolarizationPlan` or pass it to `stack_scans` for
one stack. A finite positive value overrides the maximum. `None` and zero
restore automatic selection. The reader records `tsys_hard_reasons` on the
original values before mK conversion and fallback. A nonfinite, nonpositive
or substituted member gives `check.hard_reason` precedence over both upper
bounds. A 2000 K override can admit a genuine 1000 K measurement. It can
never admit a negative reading displayed internally as 1000 K. For a valid
measurement only, `check.reason` reports any upper-limit violation.
The check neither edits the signal nor removes
selected members silently. `reduce_scan` remains available for diagnosis.
Both explicit plans and staged stacks carry the accepted pair order and
BBC slot through final edits and calibration. The [FITS writer](fits-products.md)
uses this membership to compute `TSYS1` and `TSYS2` from the original RAW
temperatures retained in `RawReductionProvenance`.

Call `prepared.require_tsys` before inference to avoid scoring an ineligible
pair. Explicit plans and staged stacks validate membership independently.

SSDDR opts into `ScanSet(..., allow_nonfinite_tsys=True)` to retain other
slots when a numeric temperature is nonfinite. The default parser remains
strict. The compatibility adapter for supplied, already merged spectra
without RAW provenance can have an entirely absent temperature column
(all NaN). It warns when RAW admission is unavailable. A real `ScanSet`
always carries RAW provenance, including when every reading is invalid.
