# S.6F.1 implementation and verification

## Entry state

| Workspace | Entry |
|---|---|
| SALSA | `/home/michu/git/ncu-salsa-rt4`, `main`, clean at `9bcfc370b1d8a32a7430aea3436a55be73dcc3ea`, matching the local `origin/main`. Project version 0.2.0. |
| SSDDR | `/home/michu/git/simpleSingleDishDataReductor`, `salsa-backend-migration`, clean at `2431d9910510ec53164e79bad6e019ff37841fac`, matching the local tracking ref. Read-only integration reference for this phase. |
| Installed SSDDR pin | Both SSDDR dependency declarations and the installed SALSA distribution's Git provenance specified `9bcfc370b1d8a32a7430aea3436a55be73dcc3ea`. The SALSA entry tree and pin had an empty Git diff. |
| Independent reference | SSDDR `421f70b80b619b5427fa7eeb2994cce332c99934` with RAW reader `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, as recorded in the S.6A manifest. |

The entry API had strict `ProductObservation`, `ProductPolarization`, `ReducedProduct`, `Calibration`, `UnscaledSpectrum` and forward `apply_calibration`, with `build_reduced_fits` and `write_reduced_fits` for validated products. The revision was archived for baseline tests, a distribution build and performance comparison. [Frozen reference manifest](../../tests/reference/ssddr/manifest.json) · [Retained application gate](../../../simpleSingleDishDataReductor/docs/salsa-backend-migration.md#retained-production-blockers)

## Five retained production blockers

Paths below refer to SSDDR at its entry revision. The synthetic direct-session probe exercises `dataContainter.saveReducedDataToFits` with actual application publication and calls the retained product gates explicitly.

| Public entry and retained gate | Admitted domain and validation | Historical numerical and serialization behavior | Independent coverage and replacement |
|---|---|---|---|
| `clearStack(export=True)` and `saveReducedDataToFits` through `_write_fits`. | Both circular rows are finite, nonempty, 1D, equal length and match each selected BBC's frequency and velocity arrays. The app also checks both sides' calibration applicability. The minimum supported row size is one. The validated SALSA projection requires two samples per row, and its FITS writer requires at least 51. | The writer serializes the original channel count and reversed circular Float32 values, including signed zero. A one-channel product has equal endpoints and zero bandwidth. The reader rejects 50 or fewer channels. | SSDDR `test_failed_fits_export_retains_editable_rhc`, `test_float32_fits_overflow_preserves_product_and_working_spectrum`, direct-session capture at 1, 2, 7, 50 and 51. Use `SuppliedPolarization` and the explicit supplied profile. |
| Direct `freqTab`/`velTab` assignment and the same export methods. `_product_row` requires strictly increasing frequency and velocity. `_science_product` checks both grids for an exact match to the confirmed rows. | The direct-session shape and sample checks apply. The retained writer accepts finite supplied axes with descending, repeated and nonmonotone values. | Working samples retain their order. Files store the reversed samples, LHC frequency endpoints and signed range, reversed LHC velocity endpoints, each side's extrema, and the original grid-mismatch report. | SSDDR `test_combine_on_distinct_grids_without_resampling` and `test_offset_grids_can_give_nonzero_stokes_v_for_one_physical_line`; independent fixtures with descending frequency, repeated velocities, interior extrema, different BBC rest settings and Float32 axes. Use supplied axes in historical order. |
| Direct `finalLHC`/`finalRHC` assignment, replaced `freqTab`/`velTab` and `saveReducedDataToFits`. `_science_product` checks confirmed row presence, BBC, shared sample storage and grid. | Applied factors come from saved or pending session state. Direct rows can lack a prepared observation, matching confirmed row or original checkpoint. The app projects metadata from the observation container and selected BBCs. | Supplied samples are authoritative, including previously scaled values and a factor of one. No calibration arithmetic takes place during export. FITS uses the current supplied grids and app-owned unit policy. | SSDDR `test_independent_calibration_and_mixed_units` and `test_missing_factor_then_unity_and_undo_preserve_saved_other_polarization`; exact previously scaled and unity cases and retained gate assertions for replaced storage and grids. Use `SuppliedSpectralProduct` with explicit `ProductObservation`. |
| `saveReducedDataToFits` with `CalibrationProvenance` from saved state. `retains_fits_provenance` and `_matches_calibration` require equivalent snapshot data and current binding for typed admission. | The saved flattened form can carry only the fields used for display and export. The retained app can also carry a verified decision from a different rest setting or date. | FITS preserves the saved factor, method, table/checksum/generation, observation epoch and source bracket. Unknown table strings use `UNKNOWN`, unavailable numeric fields are undefined, and an absent epoch pair omits table cards. Coverage and binding fields can remain in app state. | SSDDR `test_calibration_selects_bbc_band_and_polarization` and `test_fits_observation_metadata`; frozen direct-session flattened fields, unknown table text, and retained gate probe with a verified decision bound to the older frequency and MJD. Use `ImportedCalibration`. |
| Assignment to `finalFitRes` while a saved factor is applied. | Factor from public `calibrate` is finite and positive. The setter casts the assigned row to a Float64 copy. A one-dimensional assignment can be empty or nonfinite. Subsequent computation and export have their own admission checks. | Divide once with NumPy in place. The resulting working row may differ from the original pre-scale row. The retained app skips replacing its checkpoint when the assignment equals the current calibrated row. | SSDDR unity, invalid-factor and calibrated revision tests; independent frozen and retained setter runs check exact results for changed rows, including a reciprocal-sensitive pair, and show the retained equality guard. Use `unscale_supplied_calibrated_row` for a new assignment. |

[SSDDR session and gates](../../../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/dataClass.py) · [Retained writer](../../../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py) · [Calibration record](../../../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/caltabClass.py) · [Existing reduction tests](../../../simpleSingleDishDataReductor/tests/unit/test_reduction.py)

## Implemented boundary

`ReducedProduct` and `ProductPolarization` retain the validated circular rows, increasing axes, table-binding checks and computed Stokes and diagnostics. The strict profile is the default. `SuppliedSpectralProduct` admits explicitly supplied equal-length rows and well-formed metadata without a RAW input, a reduction plan or a checkpoint. Only `FitsSerializationProfile.SSDDR_SUPPLIED` admits that type to the shared FITS builder. Its mixed amplitude labels are informational. SSDDR owns its same-calibration-applicability check and its historical K/Jy label selection.

`ImportedCalibration` holds a declared factor, optional flat table fields and original binding, with no table evaluation. A verified `Calibration` remains necessary for forward application. Inverse scaling is a separate Float64 division on newly assigned samples. Recalibration continues to use the retained original unscaled row. The FITS builder shares producer and spectral headers, output dtype, reversal and payload construction. Per-pol extrema and imported CAL fields are the compatibility-specific projections. Direct path creation is exclusive. [Public API, invariants, examples and reader limits](supplied-products.md)

## Independent compatibility evidence

- The capture script executes the real frozen SSDDR `saveReducedDataToFits`, `calibrate` and `finalFitRes` setter from the archived source. The tracked reference records source hashes, ten whole-file SHA-256 values and seven exact Float64 division results, with the FITS producer release set to 1.31 on both sides. The separate retained run used the entry SALSA dependency and the actual SSDDR worktree source. Both source revisions produced identical bytes for all ten FITS cases and identical results for the changed-row inverse assignments.
- The frozen setter redivides a same-valued reassignment. The retained setter keeps the checkpoint when the new row equals the current calibrated row. The independent probe recorded distinct Float64 bytes for `[0.1, 0.2, 0.7]` scaled with factor 3 and reassigned unchanged. S.6F.2 must retain the current session guard. The public inverse operation covers the common changed-row division behavior. The accepted working Stokes convention remains `ssddr_working_stokes_v2` with V = (R − L)/2. The previously frozen SSDDR working V fixture retains the historical full difference.
- The supplied-path tests matched all ten independent files exactly. Whole-file hashes cover HDU/card order and types, producer values, column layout, circular Float32 payloads, endpoints and extrema, BBC metadata, calibration fields, undefined values, omissions, mismatch HISTORY and padding. No compatibility-file byte exceptions were needed. Separate readback tests exercised the one- and fifty-channel rejection, rejection of a longer row with negative bandwidth, and admission of a longer nonmonotonic grid with positive endpoint span through the reader's existing reconstructed axis.
- The live integration probe translated actual retained session arguments to public SALSA types, blocked calls to the retained writer on the replacement route, and reproduced all ten historical files. A separate verified source bound to 6035.092 MHz and MJD 51500 was preserved on a supplied row at 6668.518 MHz and observation MJD 58908.6. Its FITS also matched byte-for-byte. The existing SSDDR publication helper kept the previous file when a prepublication callback raised. Assignment of a new calibrated row matched the retained setter exactly.
- The supported-domain probes also cover invalid factors through public SSDDR calibration, empty and nonfinite assignment, NumPy overflow, array ownership, structural validation, a factor of one, unknown calibration fields and explicit profile admission. The immutable-byte borrow check confirmed shared storage for a complete immutable coordinate input and independent values for caller-owned mutable inputs.

[Independent capture](../../tests/reference/ssddr/supplied_compatibility.py) · [Tracked fingerprints](../../tests/reference/ssddr/supplied_compatibility.json) · [SALSA regression](../../tests/reference/ssddr/test_supplied_compatibility.py) · [Read-only integration probe](../../tests/reference/ssddr/verify_supplied_integration.py)

### Edited-row composition

Manual `remove_channels` starts with `scan_samples(bbc, pair)`, which returns the latest edit for that identity. It applies the public `channel_mask` and `interpolate_channels` in sequence, saves the new samples and invalidates the dependent contribution. The stack reuses typed contributions when BBC and actual row identities match. Other manual stacks call public `stack_mean` in the session's accepted row order. Final sequential interpolation likewise uses the current preceding row. The live probe distinguished sequential edits from a combined mask, confirmed BBC and row identity, and observed the two expected exact stack means under a rounding-sensitive order change. S.6F.2 can preserve the existing keys, sequential updates and ordering without introducing a contribution constructor. [Manual edits and stack path](../../../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/dataClass.py)

## Scientific and packaging verification

| Fresh run | Result |
|---|---|
| Current SALSA, reference-compatible and native dispatch separately | 436 passed and 2 established xfails in each run, 48 RAW warnings each. Covers RAW, grid and observation contracts, reduction, calibration, programmatic products, ordinary and supplied FITS, analysis, exports and time series. The xfails remain RAW pair-semantic admission and same-destination concurrent legacy JSON writes. |
| S.6F.1 focused tests | 38 passed. Default writing rejects a 50-channel validated product, the validated native axes and product dimensions retain their constraints, and imported declarations are rejected as verified calibration decisions. |
| Frozen astronomy and historical SALSA, reference-compatible | 88 passed, 106 warnings against both entry and candidate. |
| Frozen astronomy and historical SALSA, native | 86 passed and the same two known native exact failures on entry and candidate, 106 warnings. The failures are the multi-block exact correction comparison and the near-conjunction singular-mask comparison. |
| Independent whole-case SSDDR replay | In reference-compatible dispatch, 1,703 historical arrays, six metadata records and five files matched the frozen manifest. In matched native dispatch, 1,703 arrays, six metadata records and five files matched the S.6D native replay. Both fresh captures differ from the prior reference files only at the primary producer `VERSION` card, from the installed app release 1.30 to 1.31. |
| S.6C strict writer gate | All five controlled frozen-input products matched complete FITS bytes and reader output. All five independently replayed native-input products also matched. |
| S.6D complete RAW-to-FITS gate | Both dispatches matched 1,631 applicable historical array entries and 10,304 working V samples. Exact circular payloads and reader outputs in all five cases, with only the established one-byte `DOPP_VSU` delta on four reference-compatible and three native files. All five used the ordinary validated writer. |
| Packaging and installed execution | Baseline and candidate source archives and pure-Python wheels built with `uv build` and the cached setuptools backend. The candidate wheel was installed offline in a fresh CPython 3.11.18 environment under `/tmp` with copies of the existing runtime dependencies. `uv pip check` passed. The documented long and short product examples ran under isolated Python, verified installation paths for the public imports, exact circular samples, imported provenance cards, reader admission, and inverse output. |

The initial combined entry run used the real clock and the current SSDDR checkout. Reference dispatch gave 483 passes, two expected failures, two skips and one Astropy stale-prediction error in `test_batched_time_station_planets_and_occurrences`. Native gave 481 passes with the same skips and age error plus the two known native exact failures. The corrected frozen runs supplied the pinned sibling fixture tree and set the Astropy `IERS_Auto` test clock to 2025-11-28, before the pinned table's predictive boundary. This controls the age gate while preserving the original values and exact checks. The native limitations reproduced on both source trees with the same clock. [Reference environment and files](baseline.md) · [Deferred native astronomy investigation](deferred-research.md)

### Ownership and latency

Fedora 44 x86-64, Intel Core i5-11400F, CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0. Each result is the median of three process medians, with 101 warmed operations per process and one numerical thread. The peak is the median of three separately traced Python/NumPy allocation peaks in KiB. Prepared inputs are excluded. Writes include exclusive creation and unlink in a local temporary directory. Latency is in microseconds.

| Operation | 1 channel µs / KiB | 50 channels µs / KiB | 2,048 channels µs / KiB | 4,096 channels µs / KiB |
|---|---:|---:|---:|---:|
| Strict assembly from calibrated rows, entry → candidate | — | — | 80.98 → 81.46 / 130.80 → 130.80 | 100.56 → 99.95 / 258.80 → 258.80 |
| Strict FITS write, entry → candidate | — | — | 4,072 → 4,176 / 148.28 → 148.28 | 4,502 → 4,254 / 164.23 → 164.28 |
| Supplied assembly from mutable arrays | 39.30 / 3.88 | 39.66 / 6.22 | 53.39 / 130.54 | 62.87 / 258.54 |
| Supplied FITS write with imported table cards | 4,262 / 137.68 | 4,289 / 138.01 | 4,474 / 153.70 | 4,498 / 169.70 |
| Import calibration declaration | 8.30 / 1.59 | 8.27 / 1.59 | 8.45 / 1.59 | 8.37 / 1.59 |
| Float64 inverse | 2.08 / 1.41 | 1.56 / 0.76 | 2.90 / 16.37 | 4.42 / 32.37 |

Strict assembly medians differed by less than 1 µs, with the same traced allocation peaks. Strict writer median differences were under 0.25 ms, with a peak allocation change under 0.1 KiB. The supplied writer's longer header includes imported provenance. Inverse allocation at representative channel counts is one Float64 row plus bookkeeping.

## S.6F.2 integration guide

Pin the reviewed SALSA commit in SSDDR's package metadata and uv source declaration with Git LFS enabled. Resolve the lock against that commit and verify the installed distribution's Git provenance. Use the new APIs only after the installed pin exposes them. The work described below belongs to S.6F.2.

| Existing SSDDR path | Replacement and argument mapping | Expected removal and application state to retain | Integration regression |
|---|---|---|---|
| `exports.write_fits` reached from `_write_fits` | Select `write_reduced_fits` with `SSDDR_SUPPLIED` for the existing compatibility inputs. Map circular arrays in LHC/RHC order. Pass the original frequency and velocity arrays by selected one-based BBC slot. Use the producer release from installed SSDDR metadata. | Remove legacy column and HDU construction. Retain `publish`, naming, reservation, overwrite policy, staging, cancellation callback, revisions and output ownership. Preserve the app's paired-calibration rule before projection. | Cases from 1 through 51 channels, reversed/nonmonotonic independent axes, Float32 overflow, existing destination and callback failure; exact circular payloads, cards and cleanup. |
| `primary_hdu`, `add_spectral_header`, `format_coordinates` | Supply `ProductObservation` from `obs.mjd` and first-scan source, time, RA/DEC components, pointing and optional Doppler terms. Supply each row's rest MHz, systemic km/s, one-based slot, hardware ID and first-scan Tsys in mK. The writer projects these fields. | Remove app FITS header construction and scientific formatting. Retain the application's metadata extraction, optional field handling and producer version lookup. The standalone `append0` compatibility helper has no production call site inside SSDDR. Preserve its callable behavior if direct clients are in scope. | Signed-zero declination, shared LHC endpoint cards, per-pol extrema, site and transition metadata, optional undefined Doppler and hardware cards, omitted Tsys, reader parity. |
| `_product_row`, `_science_product` | Keep real prepared/confirmed rows on ordinary `ReducedProduct` writing. Route short or directly supplied arrays, replaced grids and incompatible calibration binding to `SuppliedSpectralProduct` before serialization. `SuppliedPolarization` carries current row order and axes regardless of an older confirmed row. | Remove gates whose only role is choosing an independent serializer. Retain evidence for validated-product reuse, confirmed row state, slot ownership, dimension checks and app-level decisions about grid mismatch. For compatibility Stokes, retain the existing `stokes_from_circular` call. | Five frozen validated products use the default profile. Exercise direct-session setters, stale grid and storage identity, prepared versus direct routes, and propagation of strict write failures through the existing transaction. |
| Flattened `CalibrationProvenance` and `retains_fits_provenance` | Project factor from saved/pending coefficient state and map method, table, checksum, generation, observation MJD, epochs and coverage to `ImportedCalibration`. Use the original rest, polarization and BBC identity when independently retained. Map absent record plus known factor to `MANUAL`, and unapplied state to `NONE`. | Remove serialization-specific flattened-field handling. Retain source acquisition, cache generation, display and saved-state ownership. Keep actual verified `Calibration` decisions for ordinary calibration and documented original binding fields for direct export. | Flattened fields without snapshot, original binding differing from replacement grid, unknown fields, factor one, independent LHC/RHC settings, optional calibration at 22 GHz and snapshot-backed CALTAB cases. |
| `finalFitRes` setter, active factor | After the existing Float64 comparison for equal reassignment, pass a newly assigned calibrated row and the saved factor to `unscale_supplied_calibrated_row`. Assign the returned writable row to the session checkpoint. | Remove the local division. Retain equal-value short-circuiting, revision invalidation, fit-trace clearing and normal checkpoint reuse for recalibration and undo. | Exact Float64 division for unity, changed and rounding-sensitive rows, matching reassignment, invalid factors, repeated calibration, undo and calibrated draft revisions. |

After integration, repeat controlled native and reference-dispatch replays with the five frozen decisions. Run direct-session exports and publication retry/cancellation regressions, explicit/headless/GUI workflows, calibration reload and undo, and SSDDR's installed-wheel scientific smoke from outside the checkout. Search the production call sites for the retired FITS projection and division and retain the independent historical replay helpers. SSDDR selection, application publication and session transactions remain application-owned.

[Application migration record](../../../simpleSingleDishDataReductor/docs/salsa-backend-migration.md) · [S.6D verification commands](s6d-verification.md#reproduce-the-complete-gate)

## Reproduction and limits

Capture into new directories. Use the S.6A instructions for the detached frozen source, pinned RAW dependency, calibration snapshots, checksum-verified DE430 and numerical dispatch. The small compatibility fixture also runs independently of astronomy.

```sh
PYTHONPATH="$frozen_ssddr/src:$pinned_raw_reader:$pinned_deps" \
  "$ssddr_python" -B tests/reference/ssddr/supplied_compatibility.py \
  --output build/s6f1/supplied-frozen
PYTHONPATH="$PWD:$retained_ssddr/src" "$ssddr_python" -B \
  -m tests.reference.ssddr.verify_supplied_integration \
  --historical build/s6f1/supplied-frozen --output build/s6f1/supplied-integration
.venv/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider tests/reference/ssddr
```

For the scoped frozen astronomy gate set `SALSA_SSDDR_ROOT` to the Phase 2 fixture tree and supply the verified `SALSA_DE430_FILE`. Run the following in both dispatch configurations from the same SALSA checkout.

```sh
.venv/bin/python -B -c '
from astropy.time import Time
from astropy.utils.iers import IERS_Auto
import pytest
IERS_Auto._time_now = Time("2025-11-28")
raise SystemExit(pytest.main())
' -q -o addopts= -p no:cacheprovider tests/regression
```

Files from supplied rows can be writable and outside the current reader's domain. A readable file reconstructs the legacy velocity axis from scalar cards. Original calibration checkpoint recovery requires an independently retained row. The native multi-block and near-conjunction failures and the established RAW xfails remain visible. Independent physical validation and cross-platform equivalence were outside this phase. Full SSDDR production migration awaits S.6F.2.
