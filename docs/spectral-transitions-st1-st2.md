# Spectral transitions and native REST in SALSA 0.3.0

**RT4-073 clarification.** The PI confirmed frequency switching for G111.25 on 2017-03-18. The historical ON/OFF runs for this archive are computational stress tests. Processing choices for the other K-band fixtures also carry no independent evidence of acquisition mode. Use FS for scientific comparisons of the confirmed observation.


> **Historical stage report.** [S.T2.3](spectral-transitions-st2-3.md) supersedes the default, registry binding and reproduction commands below. Select `rest_policy="native"` explicitly to replay this stage.

S.T1 and S.T2 · 20 December 2026 · Release review

## What changes scientifically

**The sole intentional scientific change is the default choice of REST.** Native processing takes the parsed binary64 MHz declaration from each RAW member and BBC into the existing tuning calculations. For example, 6668.519 MHz remains 6668.519 MHz even when the line is identified as `CH3OH 6668`. The historical replacement still runs under `rest_policy="legacy"`. Reproducing an old file also requires the historical metadata choice, identical source data, reduction decisions, producer release and scientific resources.

The maintainer traces the historical integer-MHz rule to A2S and RT4S. The [original audit](spectral-transition-audit.md) recorded its presence in early SSDDR Desktop and characterized SALSA `f4bac30279d120b29acb9d840cd32f215eccd5a5`. The 0.3.0 decision supersedes the audit’s recommendation to defer the default change. The disputed 2178.595 entry remains active in legacy mode. Its intent remains unresolved. It has no production molecular identity.

The three responsibilities are independent.

| Responsibility | Owner | Effect |
|---|---|---|
| Numerical REST | SALSA [Scan](../ncu_salsa_rt4/scan.py) and [ScanSet](../ncu_salsa_rt4/scan_set.py) | Choose native or legacy before tuning. The choice propagates through products. |
| Identification | SALSA [registry](../ncu_salsa_rt4/transitions.py) and [FITS writer](../ncu_salsa_rt4/reduced_fits.py) | Describe the actual effective settings. No frequency replacement, resampling, band selection or change to sample validity. |
| Admission, historical restrictions and destination | Downstream archive | Validate actual exported declarations and decide independently which datasets and paths are eligible. SALSA neither reads nor imports archive settings. |

Astronomical velocities depend on observing time and geometry. REST enters `fsky`, signed video frequency, channel estimates, rotation and the diagnostic velocities. Rotation can change an FFT branch and the calibrated samples entering each pair. The first processed scan still supplies the working grids, per-slot REST and systemic velocity. A different effective REST can therefore change folded or on-off rows, stacks, final fits, table eligibility, noise and derived products. All formulas, evaluation order, masks, precision, application decisions, model logic, calibration algorithms, conventions and FITS readback remain as before. No attempt is made to compensate for an authorized input difference.

## Python API and replay

```python
from pathlib import Path
from ncu_salsa_rt4 import (
    RestFrequencyPolicy, ScanSet, TransitionLabelPolicy, load_transition_registry,
)
from ncu_salsa_rt4.calibration import no_calibration
from ncu_salsa_rt4.programmatic import (
    FinalDecision, PolarizationPlan, ReductionPlan, ScanBaseline, ScanDecision,
    prepare_observation, reduce_observation,
)
from ncu_salsa_rt4.reduced_fits import write_reduced_fits

source = Path("tests/data/archives/g32p74_20260226.tar.bz2")
registry = load_transition_registry()
raw = ScanSet(source, compact_memory=True)  # default RestFrequencyPolicy.NATIVE
prepared = prepare_observation(raw, registry=registry)
record = prepared.scans[0].rest_frequencies[2]
print(record.token, record.declared_mhz, record.effective_mhz, record.replaced)
print(record.identify(registry).offset_hz)  # +1000 Hz

# Explicit audit decisions for this observation, including the accepted pair order.
accepted = tuple(range(len(prepared.pairs)))
baseline = ScanBaseline(1, ((1, 4096),), edge_fraction=0.01)
decisions = tuple(ScanDecision(i, baseline) for i in accepted)

def hand(slot):
    return PolarizationPlan(slot, decisions, accepted, FinalDecision(None), no_calibration())

for slot in (3, 2):
    print(prepared.tuning_diagnostics(slot, accepted))

plan = ReductionPlan(hand(3), hand(2), rest_policy=RestFrequencyPolicy.NATIVE)
result = reduce_observation(prepared, plan)
write_reduced_fits(result.product, "native.fits", producer_release="audit")

# Complete f4bac30 replay. Reuse decisions only, never cached scientific arrays.
historical = ScanSet(source, rest_policy=RestFrequencyPolicy.LEGACY)
old_plan = ReductionPlan(hand(3), hand(2), rest_policy=RestFrequencyPolicy.LEGACY)
old = reduce_observation(historical, old_plan)
write_reduced_fits(old.product, "historical.fits", producer_release="audit",
                   label_policy=TransitionLabelPolicy.LEGACY)
```

Run from the checkout with prepared astronomy resources and new destination names. The baseline windows illustrate the comparison protocol. They carry no recommendation for selecting scientific channels.

- `Scan(filename, onOFF=False, *, rest_policy=..., scan_index=0)` and `ScanSet(..., *, rest_policy=...)` accept the enum or the strings `"native"` and `"legacy"`. Invalid choices fail before opening the input. Parsing captures the REST tokens, declared values and original LO. The standalone scan resolves effective settings when tuned. Both Doppler entry points share one REST decision. Compact, threaded, sequential, scalar and optimized paths use the same policy.
- Native never constructs the legacy integer masks. Legacy retains all 15 templates in the [audited order](spectral-transition-audit.md#literal-settings-and-exact-matching-intervals), including 2178.595. The mask compares the original vector cast to integer with each template’s integer part. Each positive bucket is left-closed and right-open. The last matching assignment would win. No new 12178 MHz bucket exists.
- `Scan.rest_frequencies` after tuning and `RawScanMetadata.rest_frequencies` are tuples of frozen `RestFrequencyRecord` values. `scan_index` is zero-based in archive order. `bbc_slot` is one-based. `token` preserves the original number spelling. `replaced` means a historical substitution changed the numeric value. An exact nominal hit leaves it false. `identify(snapshot)` returns the identification for the effective value. Pass the same custom snapshot used in preparation when querying it directly.
- `raw.reduction_provenance`, `prepared.raw_provenance`, `result.raw_provenance` and `result.product.observation.raw_provenance` carry the policy and nested scan/slot records. The versioned coordinate profiles are `SALSA_RAW_NATIVE` and the unchanged historical `SALSA_RAW`. External observations without a RAW record have unknown provenance. Retain the source archive for replay.
- The optional `rest_policy` on preparation and the plan checks the input. A conflict or missing evidence for a requested policy raises an error. Re-load for a different policy. A new prepared observation receives a unique identity, even for the same path. Contributions are checked against identity and slot. Product rows produced by the reduction also carry the selection, identity and policy through calibration. Applications must include the policy in any cache key outside SALSA.
- `prepare_observation(raw, registry=snapshot)` binds an optional immutable identification snapshot to metadata. A conflicting export snapshot fails. For an unbound product pass `registry=snapshot` directly to the writer. Preparation and export never consult archive layout. `ScanSet` needs no YAML lookup to tune a scan.

## Registry and identification

[Packaged YAML](../ncu_salsa_rt4/configs/transitions.yaml) schema 1, registry `1.0`. The normalized SHA-256 is `b1452789aa5369b92bb57365ca3c086a54d4acb984035b7274cd4ff0b1f2767f`.

| ID | Species | FITS label | Nominal Hz | Inclusive identification in Hz |
|---|---|---|---:|---|
| `ch3oh_6668` | CH3OH | CH3OH 6668 | 6668518000 | 6652518000–6684518000 |
| `ch3oh_12178` | CH3OH | CH3OH 12178 | 12178595000 | 12162595000–12194595000 |
| `h2o_22235` | H2O | H2O 22235 | 22235080000 | 22219080000–22251080000 |
| `exoh_6031` | OH | exOH 6031 | 6030747000 | Exact only |
| `exoh_6035` | OH | exOH 6035 | 6035092000 | Exact only |

The three ±16 MHz ranges are operational identification rules. They say nothing about physical uncertainty or admissible tuning error. Neither exOH line has a range. No aliases are enabled in the shipped file. No other historical RAW template implies an identification.

```python
from ncu_salsa_rt4 import MatchKind, load_transition_registry

snapshot = load_transition_registry()
for line in snapshot.transitions:
    print(line.id, line.fits_label, line.molecule, line.bounds_hz)
assert snapshot["ch3oh_12178"].rest_frequency_hz == 12178595000
match = snapshot.identify(12178594730)
assert match.kind is MatchKind.RANGE and match.offset_hz == -270
assert snapshot.by_label("CH3OH 12178") is match.transition
assert snapshot.identify(2178595000).kind is MatchKind.UNKNOWN
print(snapshot.schema_version, snapshot.registry_version, snapshot.digest)
```

A complete alternative file can define a single line. This illustrative test alias is local to the example.

```yaml
schema_version: 1
registry_version: "lab-1"
transitions:
  laboratory_line:
    molecule: TEST
    fits_label: TEST LINE
    rest_frequency_hz: 12345000000
    frequency_range_hz: [12344999998, 12345000002]
    aliases: ["OLD TEST"]
    description: "Synthetic identifier for an isolated test"
    references: ["Laboratory test record"]
```

Use `load_transition_registry(Path("lab.yaml"))` once and pass the result explicitly. A custom file replaces the whole catalog for that caller. Re-loading an explicit path parses it anew. The default uses `importlib.resources` and a memoized frozen snapshot. There is no global setter, environment search, per-scan file read or filesystem dependency on a sibling checkout. The wheel and source distribution include the same YAML. PyYAML ≥6 is now declared directly.

The safe loader rejects duplicate or non-text keys, unknown fields, unsupported schema versions, empty definitions and explicit nulls. IDs use lowercase ASCII letters, digits and underscores with a leading letter. Canonical and alias labels must be unique printable FITS strings. `UNKNOWN` is reserved. Nominals and endpoints are positive integer Hz up to 2⁵³. An interval must contain its nominal. Even a single shared endpoint, including an exact-only definition inside another interval, invalidates the snapshot. No nearest candidate is selected. `by_label` uses exact text. Aliases never create a frequency rule.

`identify(hz)` accepts finite numeric Hz. Results retain the input, `kind` (`exact`, `range` or `unknown`), optional transition, nominal Hz and signed input-minus-nominal offset. Unknowns have no nominal or offset. The stored coordinate always comes from the actual row. The digest covers schema version, registry version and normalized definitions ordered by interval, with sorted JSON object keys and compact ASCII encoding. YAML formatting and mapping order do not affect it. Keep the actual snapshot alongside reduction records for reproducibility.

## FITS contract

Both `build_reduced_fits` and `write_reduced_fits` support `FitsSerializationProfile.STRICT` and `SSDDR_SUPPLIED`. Serialization admission is separate from `label_policy`. Both accept the same optional validated `registry`. The two circular Float32 columns, their ordering, all original numerical cards and the FITS reader are unchanged for identical numeric inputs.

| HDU 1 cards | Meaning |
|---|---|
| `FREQ`, `RESTFRQ`, `FREQ1`, `FREQ2` | Effective Hz using the historical MHz × 1e6 operation. LHC supplies shared values and FREQ1, RHC supplies FREQ2. No rounding to a nominal. |
| `FRQ_BEG/MID/END/RANG`, `VEL_BEG/END`, `VSYS`, `DOPP_VSU/VOB/VTO` | Existing first-hand MHz endpoints, midpoint and span, velocity endpoints and systemic km/s, first-scan corrections and zero residual. The reader still uses FREQ, span and VSYS + residual. |
| `RESTPOL` | `native` or `legacy` from RAW provenance. `unknown` for unbound external products. |
| `RDECL1/2`, `RCHANG1/2` | First scan’s originally declared Hz per selected slot and Boolean replacement flag. Absent without the original records. The full token history stays in memory. |
| `TRNVER`, `TRNSHA` | Registry version and normalized SHA-256. |
| `TRNID1/2`, `TRNMAT1/2` | Per-hand ID or `UNKNOWN` and match kind. |
| `TRNCONF`, `MOLECULE` | Identification disagreement flag and reference label. Rules below. |
| `TUNDIFF1/2`, `TUNGRID1/2` | Count of selected scan occurrences with differences and whether all selected working grids are compatible. Present when selection history exists. `GRIDMATCH` continues to describe the two final polarization grids. |

The default `registry` profile identifies both hands independently. Two recognized, distinct IDs yield `UNKNOWN` with `TRNCONF=T` and HISTORY. A known LHC with an unknown RHC retains the Desktop-compatible LHC label, explicitly marked “LHC only” in the card comment with the same conflict flag and HISTORY. An unidentified LHC never takes the RHC label. Two unknowns give `UNKNOWN`. A shared ID can cover different numeric grids. Existing admission rules for explicitly allowed mismatches still apply. The label alone cannot establish compatibility.

The explicit `legacy` label policy freezes the exact four historical binary64 MHz keys and LHC-only lookup, including the `UNKNOWN` fallback. No user registry is accepted for that lookup. A legacy RAW product or historical externally supplied product with this label choice uses the original card layout and comments. Byte replay deliberately omits new provenance. Preserve its external provenance separately. Combining native RAW with historical labels still records the actual RAW policy. Conversely, legacy tuning with default labels produces modern metadata, including original REST and replacement flags. Absence of `RESTPOL` on an old file does not establish how it was reduced.

## Cross-scan consistency

Before fitting or stacking, call `prepared.tuning_diagnostics(bbc_slot, accepted_pair_indices)`. Omit the indices to inspect every pair. The stack repeats this check for the accepted order before computing the mean. Inspect `stack.selection.differences` or `product.lhc.selection.differences` and the RHC equivalent after reduction. `TuningDifference` records the zero-based occurrence, BBC slot, changed field names, reference and observed transition IDs, working-grid compatibility and a possible switching-phase flag. The values are available in `prepared.scans`.

- The reference is scan zero even when its pair is excluded, because it defines the actual output grid. Compare original and effective REST separately. A difference hidden by historical replacement remains observable. Hardware BBC ID and POL are checked within the selected slot. Different user-selected slots between hands are recorded independently.
- FREQ, FREQA, BBCFR, original LO and the shared first-slot LO/width dependency are separate tuning fields. In FS mode an odd member differing only in these settings is marked as a *possible* switch phase. Its differences remain visible. Parity does not prove acquisition phase. ON–OFF has no such flag.
- A changed effective REST, bandwidth or VLSR prompts a working-grid comparison using the existing `reduction_grid` and `grid_differences` contract, including exact REST equality and the established 1e−9 limits in MHz and km/s. An unusable later grid gives `None` and no positive compatibility claim. Observing-frequency changes alone need not change that grid. The diagnostic does not test the actual astronomical alignment of the samples.
- Native stacking emits `TuningWarning` for differences beyond possible phase-only changes. Legacy retains the same numerical behavior without a new warning. No member is discarded, corrected or realigned. A change of identified transition within the selected scans also adds HISTORY in the production export. No changes were observed across the 560 genuine scans within their respective archives. The mixed-tuning and phase cases are synthetic.
- Missing or duplicate contributions, a different observation or slot, incompatible hand grids without explicit permission and invalid first-scan grids retain their existing admission checks. Neither pair order nor phase correctness is newly certified. A blanket cross-scan veto, resampling, interpretation of switch metadata or rejection threshold requires a separate scientific decision.

## Genuine observations and benchmarks

### Method and independent controls

The [replay driver](../benchmarks/spectral_transitions.py) runs in two separate source contexts. A disposable `git archive` of `f4bac30` produced the baselines before implementation. One run used that revision unchanged. In a separate run the sole intervention was clearing each parsed scan’s template list before tuning. The new installed wheel ran explicit legacy and default native against the corresponding captures. The [frozen astronomy harness](../tests/regression/environment.py) verified the local DE430 kernel, IERS and leap resources and disabled downloads. No historical golden was written. S.T1 changes labels and provenance only. S.T2 changes the effective REST input in four archives.

All 14 SALSA and four additional Desktop RAW fixtures were used once per configuration after byte deduplication. The 12 shared copies reported in the audit have identical hashes. The 18 archives cover 560 scans and 280 pairs. FS used 4 MHz and 2048 output channels. The four water archives used ON–OFF, 8 MHz and 4096 channels. Every comparison used LHC slot 3, RHC slot 2, all adjacent pairs in order, first-order baseline over channels 1 through 4096 inclusive with 1% edge exclusion, no RFI edits and no final baseline. This reproduces the audit plan. These are engineering comparisons of algorithms, without an independent physical truth spectrum.

- Both modes matched the corresponding control fingerprints **exactly on all 18 observations**. The fingerprint includes all four BBCs of every scan, effective REST, barycentric and solar terms, tuning, integer channels, diagnostic velocities, phase, calibrated samples, every merged row, both final grids and spectra, final noise and SNR, including calibrated products when available. Grid endpoints and radio velocities were also checked independently at the existing 1e−10 MHz and 1e−9 km/s limits.
- All **32 legacy files** were byte-identical to `f4bac30`, comprising 18 unscaled and 14 table-calibrated products. All 32 native FITS payloads and shared pre-existing numerical cards matched the no-replacement control. Fourteen observations had the same effective setting under either algorithm and identical scientific fingerprints across policies. The separately frozen strict and supplied writer tests remain byte-exact under historical labels.
- Values below are rounded for display only. All four slots had the same declared REST throughout each archive. The first number under REST is **both declared and native**. The second is legacy. M is `CH3OH 6668` and K is `H2O 22235`. The match type is for the native product. All corresponding legacy products had the same labels by exact historical lookup. The endpoints apply to both hands. Any distinct legacy endpoints follow on the next line. Rotation is the first scan’s slot 3 `fc`, in channels.

### Coordinates

| Archive stem | Scans | Declared/native and legacy MHz | Line | Increasing FITS frequency MHz | Working velocity km/s | Rotation native / legacy |
|---|---:|---|---|---|---|---:|
| `212p06_20140810` | 30 | 6668.518 / 6668.518 | M exact | 6666.554913797 to 6668.554913797 | -1.65951084 to 88.25325778 | 0.0894269 / 0.0894269 |
| `75p76_20180701` | 30 | 6668.518 / 6668.518 | M exact | 6667.582507279 to 6669.582507279 | -47.85639834 to 42.05637029 | 2.4364183 / 2.4364183 |
| `cepa_20220208` | 20 | 6668.519 / 6668.518 | M range | 6667.585731689 to 6669.585731689 | -47.95639258 to 41.95636256 | 1.8650666 / 2.8890663 |
| ↳ legacy endpoints | | | | 6667.584731679 to 6669.584731679 | -47.95639932 to 41.95636930 | |
| `g111p25_20160913` | 40 | 22235.080 / 22235.080 | K exact | 22233.935660748 to 22241.935660748 | -92.43391015 to 15.42896527 | -1.0941173 / -1.0941173 |
| `g111p25_20161026` | 40 | 22235.080 / 22235.080 | K exact | 22233.935660748 to 22241.935660748 | -92.43391015 to 15.42896527 | -2.7757081 / -2.7757081 |
| `g111p25_20170205` | 40 | 22235.080 / 22235.080 | K exact | 22233.935660748 to 22241.935660748 | -92.43391015 to 15.42896527 | 1.3632108 / 1.3632108 |
| `g111p25_20170318` | 40 | 22235.080 / 22235.080 | K exact | 22233.935660748 to 22241.935660748 | -92.43391015 to 15.42896527 | -1.7015413 / -1.7015413 |
| `g111p25_20220225` | 20 | 6668.519 / 6668.518 | M range | 6668.375440722 to 6670.375440722 | -83.45885001 to 6.45390513 | 3.2606328 / 4.2847552 |
| ↳ legacy endpoints | | | | 6668.374440593 to 6670.374440593 | -83.45885676 to 6.45391187 | |
| `g12p89_20160517` | 30 | 6668.518 / 6668.518 | M exact | 6666.739513080 to 6668.739513080 | -9.95842715 to 79.95434147 | -2.9856180 / -2.9856180 |
| `g21p023_20200313` | 20 | 6668.518 / 6668.518 | M exact | 6666.826254267 to 6668.826254267 | -13.85799728 to 76.05477135 | 0.3347213 / 0.3347213 |
| `g22p356_20131204` | 60 | 6668.518 / 6668.518 | M exact | 6665.738734830 to 6667.738734830 | 35.03294448 to 124.94571311 | 0.2961094 / 0.2961094 |
| `g23p207_20180120` | 30 | 6668.518 / 6668.518 | M exact | 6665.698706823 to 6667.698706823 | 36.83245895 to 126.74522757 | -3.5055083 / -3.5055083 |
| `g24p148_20170102` | 30 | 6668.518 / 6668.518 | M exact | 6667.119848193 to 6669.119848193 | -27.05691867 to 62.85584996 | -3.9350752 / -3.9350752 |
| `g25p411_20140920` | 30 | 6668.518 / 6668.518 | M exact | 6665.356477170 to 6667.356477170 | 52.21786674 to 142.13063536 | -3.1956223 / -3.1956223 |
| `g28p817_20180803` | 30 | 6668.518 / 6668.518 | M exact | 6665.494122983 to 6667.494122983 | 46.02980866 to 135.94257728 | -1.2360587 / -1.2360587 |
| `g30p398_20160517` | 30 | 6668.518 / 6668.518 | M exact | 6665.334018268 to 6667.334018268 | 53.22753776 to 143.14030639 | 0.8244273 / 0.8244273 |
| `g32p74_20260225` | 20 | 6668.519 / 6668.518 | M range | 6666.740512963 to 6668.740512963 | -9.95842041 to 79.95433473 | -2.2503928 / -1.2263802 |
| ↳ legacy endpoints | | | | 6666.739513080 to 6668.739513080 | -9.95842715 to 79.95434147 | |
| `g32p74_20260226` | 20 | 6668.519 / 6668.518 | M range | 6666.740512963 to 6668.740512963 | -9.95842041 to 79.95433473 | -0.7855010 / 0.2385129 |
| ↳ legacy endpoints | | | | 6666.739513080 to 6668.739513080 | -9.95842715 to 79.95434147 | |

### Spectral and noise differences

Each hand pair is LHC / RHC. Spectral and same-channel velocity differences are maxima of absolute differences. RMS here denotes the existing pooled final-spectrum noise for the working unscaled K row. ΔRMS is signed native minus legacy. No scan-stage or final-stage estimator changed. The extreme G23 value also occurs in the control and is retained for scientific review.

| Archive stem | Max spectral Δ K | Native RMS K | ΔRMS K | Max axis Δ km/s |
|---|---:|---:|---:|---:|
| `212p06_20140810` | 0 / 0 | 0.03783959 / 0.04124737 | 0 / 0 | 0 |
| `75p76_20180701` | 0 / 0 | 0.5756873 / 0.01632532 | 0 / 0 | 0 |
| `cepa_20220208` | 16.9973 / 0.6653525 | 0.01823916 / 0.05367455 | -3.948734e-05 / -2.301168e-05 | 6.74167e-06 |
| `g111p25_20160913` | 0 / 0 | 0.100119 / 0.09608781 | 0 / 0 | 0 |
| `g111p25_20161026` | 0 / 0 | 0.03089655 / 0.03877408 | 0 / 0 | 0 |
| `g111p25_20170205` | 0 / 0 | 0.06421096 / 0.05829965 | 0 / 0 | 0 |
| `g111p25_20170318` | 0 / 0 | 0.07565655 / 0.09608132 | 0 / 0 | 0 |
| `g111p25_20220225` | 0.1824627 / 0.5226959 | 0.020988 / 0.04427121 | -3.474457e-05 / -8.08105e-05 | 6.741603e-06 |
| `g12p89_20160517` | 0 / 0 | 0.08596779 / 0.0295524 | 0 / 0 | 0 |
| `g21p023_20200313` | 0 / 0 | 0.02480234 / 0.02215834 | 0 / 0 | 0 |
| `g22p356_20131204` | 0 / 0 | 0.1278081 / 0.04682624 | 0 / 0 | 0 |
| `g23p207_20180120` | 0 / 0 | 920879.2 / 0.01770167 | 0 / 0 | 0 |
| `g24p148_20170102` | 0 / 0 | 0.01312082 / 0.01389691 | 0 / 0 | 0 |
| `g25p411_20140920` | 0 / 0 | 0.0403959 / 0.03496464 | 0 / 0 | 0 |
| `g28p817_20180803` | 0 / 0 | 0.01846524 / 0.01615793 | 0 / 0 | 0 |
| `g30p398_20160517` | 0 / 0 | 0.3295337 / 0.02445179 | 0 / 0 | 0 |
| `g32p74_20260225` | 0.7623574 / 0.7571591 | 0.01673343 / 0.01826159 | 1.508174e-05 / -1.257167e-05 | 6.741603e-06 |
| `g32p74_20260226` | 0.7457309 / 0.7295365 | 0.01765781 / 0.02060769 | 3.258617e-06 / 7.842029e-06 | 6.741603e-06 |

### Calibration, timing and memory

M rows also ran with the [frozen CALTAB_M/X snapshot](../tests/reference/ssddr/calibration/manifest.json) and explicit time endpoint fallback. All selected CALTAB_M. Factors, table details and epoch selection were identical in both modes. The K rows have no covering table in the snapshot and used explicit uncalibrated reduction. ΔJy uses the stored Float32 circular columns, promoted before subtraction. Seconds and MiB are native / legacy. Timing includes loading, unscaled reduction and writing, plus a second reduction and calibrated write when eligible. Each observation was loaded sequentially with optimized ACF and full buffers. Memory is the `tracemalloc` peak for that interval, excluding untracked native allocations. These are single runs with tracing, shared-host load and cache effects. The medians were 1.883 / 1.854 seconds and 53.93 / 53.93 MiB. No speedup claim follows.

| Archive stem | Method and LHC / RHC Jy/K | Max ΔJy LHC / RHC | Seconds | MiB |
|---|---|---:|---:|---:|
| `212p06_20140810` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.906 / 1.932 | 53.94 / 54.36 |
| `75p76_20180701` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 2.027 / 1.954 | 53.93 / 53.93 |
| `cepa_20220208` | INTERP 14.894674390 / 12.660855125 | 253.1693 / 8.423931 | 1.313 / 1.325 | 36.19 / 36.20 |
| `g111p25_20160913` | None | — | 2.385 / 2.349 | 72.33 / 72.34 |
| `g111p25_20161026` | None | — | 2.392 / 2.466 | 72.33 / 72.34 |
| `g111p25_20170205` | None | — | 2.394 / 2.418 | 72.33 / 72.34 |
| `g111p25_20170318` | None | — | 2.391 / 2.419 | 72.33 / 72.34 |
| `g111p25_20220225` | INTERP 15.018122194 / 12.689040008 | 2.740246 / 6.632509 | 1.360 / 1.383 | 36.19 / 36.20 |
| `g12p89_20160517` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 2.063 / 2.021 | 53.93 / 53.93 |
| `g21p023_20200313` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.333 / 1.500 | 36.20 / 36.20 |
| `g22p356_20131204` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 3.610 / 3.940 | 107.35 / 107.36 |
| `g23p207_20180120` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.849 / 1.846 | 53.93 / 53.93 |
| `g24p148_20170102` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.859 / 1.862 | 53.93 / 53.94 |
| `g25p411_20140920` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.784 / 1.794 | 53.93 / 53.93 |
| `g28p817_20180803` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.805 / 1.797 | 53.93 / 53.93 |
| `g30p398_20160517` | ENDPOINT 14.902710956 / 16.449729466 | 0 / 0 | 1.956 / 1.809 | 53.93 / 53.94 |
| `g32p74_20260225` | INTERP 14.548437330 / 13.738810881 | 11.09111 / 10.40247 | 1.302 / 1.294 | 36.19 / 36.20 |
| `g32p74_20260226` | INTERP 14.527939108 / 13.715934177 | 10.83393 / 10.00627 | 1.264 / 1.290 | 36.20 / 36.20 |

### FITS differences and G32 interpretation

For each of the 14 equal-input archives, the only production differences from complete legacy replay were the additional provenance and identification cards described above and the `MOLECULE` comment. For each of the four 6668.519 MHz observations, existing card values changed only for `FREQ`, `RESTFRQ`, `FREQ1/2`, `FRQ_BEG/MID/END`, `VEL_BEG/END` and both hands’ `FRQ_MIN/MAX` and `VEL_MIN/MAX`. Range, VSYS, all Doppler correction cards, table metadata, temperatures and polarization order stayed fixed. The native no-replacement controls on the old writer had `UNKNOWN` at 6668.519 MHz. The new registry identifies that setting while keeping 6668519000 Hz.

For `g32p74_20260226` native REST exceeds legacy by 1000 Hz. At the same first-scan correction the modeled sky frequency increases by about 1000.013615 Hz. Dividing by 976.5625 Hz per RAW channel gives approximately 1.024014 channels. The positive-video branch subtracts that fraction in the rotation. Native minus legacy `fc` is −1.024013942, the opposite sign of the [audit’s production-minus-control comparison](spectral-transition-audit.md#genuine-raw-reductions-and-measurement-definitions). `kanalf` changes from 3071 to 3072. The maximum final working differences are 0.745730943 K LHC and 0.729536478 K RHC. The same-index velocity change is only 6.74160e−6 km/s because both the reconstructed center and the radio denominator follow the new REST. An estimate at a *fixed* sky frequency answers a different question. None of these differences establishes an absolute velocity bias.

## Regression and downstream verification

All source checkouts were on `main`. The scientific baseline was SALSA `f4bac30279d120b29acb9d840cd32f215eccd5a5`. The candidate retains the audit and version 0.3.0 from `d8535b3bfdb18f528eec69c8aaa0ea050d3d5255`, the only two changes between that baseline and the checkout’s HEAD. References were Desktop 1.41 `9cd1f5f2037f4f858e8288a6a4867500bdbea048` and Online `9bee5e398cae88379bb2d615da8077e294b6f6ec`. The [audit revision table](spectral-transition-audit.md#revision-and-evidence-boundary) records the source verification and installed versions. The main regression environment used CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2, PyYAML 6.0.3 and the existing pinned barycorrpy fork. Tests used single-threaded BLAS on Fedora x86-64.

| Check | Audited revision | 0.3.0 candidate |
|---|---|---|
| SALSA full suite, historical Desktop input snapshot, default CPU dispatch | 517 passed, 3 failed, 41 skipped, 2 expected failures in 182.91 s | 582 passed, 3 failed, 41 skipped, 2 expected failures in 178.09 s |
| Previously skipped Desktop analysis and time-series checks with local checksum-pinned S.2/S.4 captures | 39 passed | 39 passed |
| Previously skipped current Desktop writer round trips with actual 1.41 source | 2 passed | 2 passed |
| Three failing astronomy tests under reference-compatible CPU dispatch | 2 passed, 1 failed | 2 passed, 1 failed |
| Desktop `tests/unit/test_reduction.py` in scratch | 99 passed | 99 passed |
| Online SSDDR automation, manual review, Online reduction, viewer, transitions and archive pilot in scratch | 126 passed, 3 failed | 126 passed, 3 failed |

**With all these fixtures supplied together, the candidate ran 623 passed, 3 failed, 2 expected failures and zero skips in 174.68 s.** The 65 additional tests cover REST handling and transition identification. The documented native and legacy G32 examples also reproduced the two measured unscaled FITS files byte for byte.

The full-suite comparison includes the existing unequal-pair and shared JSON destination expected failures. Detecting tuning differences does not change archive pairing. The new coverage includes all 15 legacy buckets and adjacent binary64 values, direct and optimized tuning, genuine and independent G32 controls, mixed scan and hand settings, both export profiles, both numerical and metadata choices, aliases, range boundaries, malformed/overlapping registries and concurrent snapshots. The [historical capture](../tests/regression/capture.py), astronomy comparisons and concurrency checks explicitly select historical REST when comparing against historical arrays. Frozen products use historical labels. No reference, threshold or tolerance was rewritten.

The same three [barycentric tests](../tests/regression/test_barycentric.py) failed before and after the change. `test_batched_time_station_planets_and_occurrences` exceeds the 15-day predictive IERS age limit. `test_multiple_blocks_preserve_occurrences` differed at 1 of 131 positions by 3.32836e−11 km/s against exact equality. `test_shapiro_conjunctions_preserve_singular_masks` differed at 6 of 176 mask positions. The latter two pass with the reference CPU settings. The IERS failure persists. These issues limit astronomy validation. No resource freshness check was disabled. The known optimized ACF divide/cast and ERFA warnings remain.

Online’s unchanged `test_bad_fields[legacy_frequencies-value27]`, `test_canonical_immutable_snapshot` and `test_reclassify_range_legacy_and_directory_without_decoding` still assume older discrete restrictions. The shipped YAML now accepts the configured ranges. These failures preceded the SALSA change and belong to the archive project.

Ruff found the same nine issues in both revisions of the affected Python files. Six concern names in benchmark closures in `benchmarks/workloads.py` and three concern unused locals in `scan.py`. The new files passed.

### Downstream trials

Disposable environments used the wheel ahead of the consumers’ installed SALSA pins. The Desktop supplied writer exposed an important compatibility case. Its test fixture has a known LHC transition and a 100 MHz unknown RHC. The first implementation returned `UNKNOWN` for both partial and contradictory cases, failing four Desktop assertions. Retaining the explicitly qualified LHC-only label for a partially identified pair restored those checks. Two different known IDs still produce `UNKNOWN`. No Desktop test or archive rule changed.

A second trial loaded the genuine G32 archive and a disposable four-scan synthetic X archive with the same lags through both applications. Desktop used its RAW loader, validation, preparation and supplied export. Online used its RAW validator, preparation and strict writer. Both used the explicit audit plan. No genuine 12.2 GHz RAW observation was available, so this tests behavior only.

| Trial | Actual FREQ, RESTFRQ, FREQ1 and FREQ2 | Both writers | Single Online series and matrix | Disposable Online archive review |
|---|---:|---|---|---|
| G32 native | 6668519000 Hz | CH3OH 6668 | Passed | Ready in m_band |
| Synthetic native X | 12178595000 Hz | CH3OH 12178 | Passed | Ready in x_band |

Each review used an enabled private dataset with a time-shifted copy for the earlier epoch. `refresh` found the candidate, `validate` staged the untouched Online output and `Inventory.classify` returned **Ready** with the expected nonblocking identical-spectrum warning. Nothing was imported. Grouping native and legacy G32 together still produced `transition_mismatch` in physical series and `incompatible_grid` in the matrix operation. No real archive files were written, including the 481 contradictory historical X headers. No deployment was contacted.

The Online path preserved `RESTPOL=native`. Desktop 1.41’s supplied projection independently reconstructs metadata and omits the RAW provenance, so its files correctly say `RESTPOL=unknown`. The in-memory prepared observation remained native. Consumers should pass the original metadata or its `raw_provenance` and bound registry in a future separately reviewed migration. SALSA cannot infer missing history from the final values.

### Distribution checks

Dependency resolution in a disposable copy succeeded for 50 packages including development groups. A fresh runtime installation required fetching missing wheels. Offline use was tested **after** installation with socket access blocked and the astronomy fixtures supplied. The source distribution and the wheel built from it contain the YAML. Editable and isolated wheel installations on CPython 3.11.18 passed `uv pip check`, resource lookup, G32 reduction and a synthetic X FITS round trip from outside the checkout. The wheel also passed those offline functional checks on CPython 3.12.16 and 3.13.18 using disposable environments with the application dependency sets, and on 3.14.11 in a fresh environment with the matched fork and dependencies. The four interpreters returned the same registry digest and first G32 rotation. Full cross-platform numerical parity was not measured.

## Reproduction

Run these Bash blocks from the SALSA checkout on a host with Git, uv, the three existing test environments and [prepared astronomy inputs](../AGENTS.md#astronomy-and-external-fixtures). The copied trees and all generated files live under a fresh temporary directory. The old capture uses that revision’s own source and test modules. The new comparison places the wheel contents first. The replay driver records input hashes, scientific fingerprints, `metrics.json`, `summary.json`, rows and FITS products. Never point either output argument at a reference directory.

### Baseline and candidate

```bash
P=$PWD
D=$(realpath ../simpleSingleDishDataReductor)
V=$(realpath ../rt4-simple-fits-viewer)
T=$(mktemp -d)
PY="$P/.venv/bin/python"
export T TMPDIR="$T" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$T/base" "$T/package" "$T/check"
git archive f4bac30279d120b29acb9d840cd32f215eccd5a5 | tar -xf - -C "$T/base"
cp -R pyproject.toml README.md LICENSE ncu_salsa_rt4 "$T/package/"
if test -f uv.lock; then cp uv.lock "$T/package/"; fi
(cd "$T/package" && uv lock --python "$PY" && uv sync --locked --no-dev --python "$PY" &&
  uv build --python .venv/bin/python --out-dir "$T/dist")
uv venv --python "$PY" "$T/wheel"
uv pip freeze --python "$T/package/.venv/bin/python" |
  grep -vE '(^-e |^ncu-salsa-rt4)' > "$T/runtime.txt"
uv pip install --python "$T/wheel/bin/python" --constraint "$T/runtime.txt" "$T"/dist/*.whl
uv pip check --python "$T/wheel/bin/python"
uv pip check --python "$T/package/.venv/bin/python"
uv pip install --no-deps --offline --target "$T/installed" "$T"/dist/*.whl

(cd "$T/base" && PYTHONPATH="$T/base" "$PY" "$P/benchmarks/spectral_transitions.py" "$D" "$T/control")
(cd "$T/check" && PYTHONPATH="$T/installed:$P" "$PY" "$P/benchmarks/spectral_transitions.py" "$D" "$T/candidate" --baseline "$T/control")
cat "$T/candidate/g32p74_20260226/summary.json"
```

The local lock is ignored by Git. The project version and PyYAML declaration are in `pyproject.toml`. No change to either application pin is needed for these isolated checks. Verify the paths printed by the driver. To repeat the installation check, run this outside the source directory after resolving dependencies.

```bash
for python in "$T/package/.venv/bin/python" "$T/wheel/bin/python"; do
  (cd "$T/check" && "$python" -B - "$P" <<'PY'
import sys
import socket
from importlib.metadata import version
def deny(*args, **kwargs):
    raise AssertionError("Unexpected network access")
socket.getaddrinfo = socket.socket.connect = socket.socket.connect_ex = deny
import ncu_salsa_rt4 as salsa
print(salsa.__file__, version("ncu-salsa-rt4"))
assert version("ncu-salsa-rt4") == "0.3.0"
reg = salsa.load_transition_registry()
assert reg.identify(12178595000).fits_label == "CH3OH 12178"
assert reg.identify(6668519000).offset_hz == 1000
sys.path.append(sys.argv[1])  # Test resources only, after importing the installed distribution.
from tests.regression.environment import reference_astronomy, load_manifest, FIXTURES
with reference_astronomy(load_manifest()):
    raw = salsa.ScanSet(FIXTURES / "archives/g32p74_20260226.tar.bz2", compact_memory=True)
    assert raw.scans[0].rest[2] == 6668.519
PY
  )
done
```

### Existing suites

The two historical modules and K archive are used exclusively for the frozen adapter boundary. The current writer check uses Desktop 1.41. The two optional local capture directories below were present on the review machine. They are checksum-verified by the tests. Omit their environment overrides on hosts that lack them. Expected failures are listed above.

```bash
export SALSA_SSDDR_ROOT="$T/pin"
mkdir -p "$SALSA_SSDDR_ROOT"/{src/simpleSingleDishDataReductor/data,tests/sample_data_k}
for file in src/simpleSingleDishDataReductor/data/{numerics,observation}.py; do
  git -C "$D" show c44cf546474b50a7046ab2fc8a2011c7e494dffd:"$file" > "$SALSA_SSDDR_ROOT/$file"
done
cp "$D/tests/sample_data_k/g111p25_20170318.tar.bz2" "$SALSA_SSDDR_ROOT/tests/sample_data_k/"
(cd "$T/base" && PYTHONPATH="$T/base" "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider)
"$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL \
  "$PY" -m pytest -q -o addopts= -p no:cacheprovider tests/regression/test_barycentric.py \
  -k 'batched_time or multiple_blocks or shapiro'
cp "$D/src/simpleSingleDishDataReductor/data/exports.py" "$SALSA_SSDDR_ROOT/src/simpleSingleDishDataReductor/data/"
export SALSA_DESKTOP_REFERENCE="$P/build/s5f/verification/desktop-s2-verified"
export SALSA_TIME_SERIES_REFERENCE="$P/build/s5f/verification/desktop-s4-verified/captures"
PYTHONPATH="$P:$D/src" "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider
```

### Consumer checks

These checks use copies of source, tests and registry files. The temporary Python environments borrow the already installed dependency directories read-only. Substitute `"$T/base"` for `"$T/installed"` in the two pytest commands for the baseline. Use a fresh temporary copy for any test that writes a registry file.

```bash
mkdir -p "$T/desktop/tests/unit" "$T/view/configs"
cp -R "$D/src" "$T/desktop/"
cp "$D/tests/"{conftest,legacy_numerics}.py "$T/desktop/tests/"
cp "$D/tests/unit/test_reduction.py" "$T/desktop/tests/unit/"
cp -R "$V/src" "$V/tests" "$V/sample_data" "$V/pyproject.toml" "$T/view/"
cp "$V/configs/transitions.yaml" "$T/view/configs/"
for app in desktop view; do
  repo=$D
  if test "$app" = view; then repo=$V; fi
  "$repo/.venv/bin/python" -B -m venv --without-pip "$T/$app/.venv"
  site=$("$T/$app/.venv/bin/python" -c "import sysconfig;print(sysconfig.get_path('purelib'))")
  "$repo/.venv/bin/python" -c "import sysconfig;print(sysconfig.get_path('purelib'))" > "$site/dependencies.pth"
done
export RT4_ARCHIVE_TRANSITIONS_FILE="$T/view/configs/transitions.yaml"
(cd "$T/desktop" && PYTHONPATH="$T/installed:$T/desktop/src:$T/desktop/tests" \
  .venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/test_reduction.py)
(cd "$T/view" && PYTHONPATH="$T/installed:$T/view/src" .venv/bin/python -m pytest -q \
  -p no:cacheprovider tests/test_{ssddr_automation,ssddr_review,ssddr_online,viewer,transitions,archive_pilot}.py)
```

<details>
<summary>Reproduce the two native application exports and isolated archive review</summary>

This uses the controls and consumer copies created above. It creates a new scratch directory per run. It never calls an archive import or publication method.

```bash
cat > "$T/check/review.py" <<'PY'
"""Private archive review. Run only on a fresh scratch copy."""
from pathlib import Path
import sys
import tarfile
import tempfile
from zipfile import ZipFile

from astropy.io import fits
from ncu_salsa_rt4 import programmatic as api
from tests.regression.environment import reference_astronomy, load_manifest
from tests.test_rest_policy import G32, plan, synthetic_archive

app, directory = sys.argv[1:]
work = Path(tempfile.mkdtemp(dir=directory))
if app == "desktop":
    from simpleSingleDishDataReductor.data.observation import load_observation, validate_observation
    from simpleSingleDishDataReductor.data.salsa_backend import prepare_raw_observation
    from simpleSingleDishDataReductor.data.exports import write_fits
else:
    from rt4_simple_fits_viewer.ssddr.archive import prepare_archive, write_product, validate_archive
    from rt4_simple_fits_viewer.archive_live import LiveArchive, refresh
    from rt4_simple_fits_viewer.archive_matching import Inventory
    from rt4_simple_fits_viewer.archive_staging import validate
    from rt4_simple_fits_viewer.archive_pilot import dataset_id
    from rt4_simple_fits_viewer.datasets import load_dataset, ViewerError
    from rt4_simple_fits_viewer.api.services import physical_series, matrix_data

def review(path, header, folder):
    data = load_dataset([path])
    physical_series(data)
    matrix_data(data, "I")
    incoming = work / folder
    root, index = incoming / "input", incoming / "index.zip"
    band = root / "32.744-0.076" / folder
    band.mkdir(parents=True)
    with fits.open(path, memmap=False) as copy:
        copy[1].header["TIME"] = copy[1].header["DATE-OBS"] = "2026-02-25T05:42:39"
        copy.writeto(band / "prior.fits")
    assert refresh(root, index)["candidate_files"] == 1
    key = dataset_id(header["OBJECT"], header["MOLECULE"])
    archive = LiveArchive(root, index, [key])
    (choices, _), version = archive.snapshot(versioned=True)
    with ZipFile(index) as zipped:
        inventory = Inventory(archive, choices, version, zipped)
    with path.open("rb") as stream:
        row, _ = validate(incoming / "staged", "probe.fits", stream, path.stat().st_size)
    rec = inventory.classify({"case": row}, {})[0][0]
    print(rec["status"], rec["reasons"])
    assert rec["status"] == "Ready"
    if folder == "m_band":
        legacy = Path(directory) / "control/g32p74_20260226/legacy/unscaled.fits"
        pair = load_dataset([legacy, path])
        for operation in (physical_series, lambda value: matrix_data(value, "I")):
            try:
                operation(pair)
            except ViewerError as exc:
                print(exc.code)
            else:
                raise AssertionError("Expected incompatible grids")

g = work / "g32.tar.bz2"
g.write_bytes(G32.read_bytes())
with tarfile.open(g) as src:
    records = [src.extractfile(m).read().decode().splitlines(True) for m in src.getmembers()[:4]]
changes = {i: {8: "REST " + " ".join(["12178.595"] * 4),
               14: "LO 11410.152 -1 11410.152 -1"} for i in range(4)}
x = synthetic_archive(work / "x.tar.bz2", records, changes)
with reference_astronomy(load_manifest()):
    for source, label, hz, folder in [(g, "CH3OH 6668", 6668519000, "m_band"),
                                      (x, "CH3OH 12178", 12178595000, "x_band")]:
        if app == "desktop":
            raw = load_observation(str(source), False)
            validate_observation(raw, 4, False)
            prepared = prepare_raw_observation(raw)
        else:
            validate_archive(source)
            raw, prepared = prepare_archive(source, on_off=False)
        product = api.reduce_observation(prepared, plan(len(prepared.pairs))).product
        output = work / (source.stem + ".fits")
        if app == "desktop":
            write_fits(raw, [product.lhc.spectrum.samples, product.rhc.spectrum.samples], (3, 2),
                       [b.grid.frequency_mhz for b in prepared.bbcs],
                       [b.grid.velocity_kms for b in prepared.bbcs],
                       {"LHC": None, "RHC": None}, True, destination=output)
        else:
            write_product(product, output, "audit")
        h = fits.getheader(output, 1)
        assert h["FREQ"] == h["FREQ1"] == h["FREQ2"] == h["RESTFRQ"] == hz
        assert h["MOLECULE"] == label
        print(app, label, hz, h["RESTPOL"], prepared.rest_policy)
        if app == "view":
            assert h["RESTPOL"] == "native"
            review(output, h, folder)
PY
for app in desktop view; do
  (cd "$T/check" && PYTHONPATH="$T/installed:$T/$app/src:$P" "$T/$app/.venv/bin/python" -B review.py "$app" "$T")
done
```

</details>

## Downstream migration and release decision

1. **Review policy before changing a pin.** A consumer that invokes `ScanSet` without keywords will start using native REST. Rebuild derived workspaces and caches under the chosen policy. Do not mix contributions across loads. Preserve the plan, observation and resource identities and registry digest.
2. **Replay historical work explicitly.** Select legacy for both tuning and labels when byte compatibility matters. Unknown supplied provenance stays unknown unless the actual RAW records are available. Keep original files immutable.
3. **Carry diagnostics to operators.** Surface per-hand IDs, offsets, partial identifications, conflicts and selected tuning differences independently of `GRIDMATCH`. The Desktop supplied projection needs a separate provenance handoff. Inspect representative affected results, recommendations and model inputs before upgrading applications. No model or decision rule was changed or revalidated for scientific accuracy here.
4. **Keep archive policy local.** Validate actual fields against the archive’s own version. The current archive registry omits exOH. A future pinned comparison of SALSA definitions with archive settings can flag drift without changing admission automatically. Keep joint-grid checks and prior dataset keys. No automated correction of old headers is justified.

The implementation is ready for **0.3.0 maintainer review**. Outstanding questions include the historical 2178.595 entry, independent validation with genuine X and OH RAW data, authoritative switch-phase metadata, whether any cross-scan condition warrants refusal, and the 481 contradictory X headers. Astronomy and archive-policy failures remain open outside S.T1/S.T2. Broader platform reproducibility and downstream automatic-selection impacts still require review. No release, downstream update or archive migration is part of this change.
