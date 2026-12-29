# NCU-SALSA spectral transition and rest-frequency audit

**RT4-073 clarification.** The PI confirmed frequency switching for G111.25 on 2017-03-18. The historical ON/OFF runs for this archive are computational stress tests. Processing choices for the other K-band fixtures also carry no independent evidence of acquisition mode. Use FS for scientific comparisons of the confirmed observation.


20 December 2026 · Scientific and architectural review · No change to scientific behavior

## 1. Executive summary

**SALSA has two independent hardcoded lists.** Fifteen RAW templates can change the rest frequencies used in reduction. Four exact MHz keys assign FITS labels. Only three keys are shared. Neither list includes 12178.595 MHz. The Online archive has a third, operational list with three exact labels and inclusive ±16 MHz ranges.

- **12.2 GHz methanol reduces but loses its identity on export.** At 12178.595 MHz the writer preserves 12,178,595,000 Hz and emits `UNKNOWN`. A disposable archive review changed from **Requires review** to **Ready** after changing only `MOLECULE` to `CH3OH 12178`. The velocity, both stored hands and units had the same digest. This establishes a metadata-only blocker for that case.
- **2178.595 is probably a dropped leading digit, with intent unproved.** It appears in the original Desktop code. It actively affects [2178, 2179) MHz, even though no such observation was found. Removing it and adding 12178.595 are two different scientific decisions. Neither fixes the label lookup.
- **RAW replacement has measurable scientific consequences.** Of 560 scans in 18 distinct RAW archives, 80 declared 6668.519 MHz in all four slots. SALSA changes those settings to 6668.518. In a G32 comparison, this moved the first rotation by +1.024014 channels and changed the final LHC spectrum in K by up to 0.745731 K. The underlying barycentric and solar velocities stayed fixed. Neither path establishes the true line frequency.
- **Historic labels cannot serve as truth.** Of 59,654 archive headers, 481 say `CH3OH 6668` at 12,178,594,730 Hz in `x_band`. This conflicts with the configured transition. The producer and correct physical identity of each observation remain unverified. Keep the originals intact.
- **Start with S.T1 only after review.** Preserve the historical writer as a selectable contract. Add explicit metadata definitions, a reviewed exact X setting, diagnostics and provenance. Keep the RAW list, arithmetic, calibration and compatibility thresholds frozen. Archive ranges must never drive SALSA tuning or automatic line identification.

[Inventory](#2-complete-production-inventory) · [Data flow](#3-scientific-data-flow) · [Findings](#4-findings-and-history) · [Measurements](#5-experimental-evidence) · [Compatibility](#6-cross-project-compatibility) · [Design](#7-recommended-architecture) · [Gates](#8-migration-and-acceptance-gates) · [Reproduction](#9-verification-and-reproduction) · [Decisions](#10-questions-for-the-scientific-maintainer)

### Revision and evidence boundary

All three repositories were on `main`, tracking `origin/main`, with clean status at entry. Paths and line numbers below refer to these revisions. Only SALSA documentation was written by this audit. A concurrent, unstaged SALSA `pyproject.toml` version edit from 0.2.2 to 0.3.0 appeared after the initial check and was left untouched. All source conclusions use the entry revision.

| Repository | HEAD | Reference status |
|---|---|---|
| SALSA | `f4bac30279d120b29acb9d840cd32f215eccd5a5` | [Project](../pyproject.toml) 0.2.2 at HEAD. The local editable distribution metadata still reports 0.2.0. Tests used the checkout. |
| SSDDR Desktop | `9cd1f5f2037f4f858e8288a6a4867500bdbea048` | [Reference commit](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/commit/9cd1f5f2037f4f858e8288a6a4867500bdbea048). `pyproject.toml:7,36,61`, `uv.lock:650,1295` and installed metadata confirm 1.41 and the SALSA HEAD pin. Version introduced in `86f2cdd`. |
| RT4 Online, including SSDDR Online, viewer and archive | `9bee5e398cae88379bb2d615da8077e294b6f6ec` | `pyproject.toml:2–16` declares `rt4-online` 0.4.1. `uv.lock:676` pins the same SALSA. Local distribution metadata still names `rt4-simple-fits-viewer` 0.2.0. Probes explicitly selected checkout source. |

Desktop `git describe` gave `v1.40-4-g9cd1f5f`. No local 1.41 tag. GitHub commit lookups for `v1.41` and `1.41` returned no commit, and `main` resolved to the same SHA. Online `docs/ssddr-online-automation.md:17` independently identifies that SHA as Desktop 1.41. This verifies a **source** reference, without certifying a particular installer. Pre-migration commits and frozen references below serve only as historical evidence.

| Runtime | CPython | NumPy / SciPy | Astropy / IERS data | Other relevant installed versions |
|---|---|---|---|---|
| SALSA | 3.11.18 | 2.4.2 / 1.17.1 | 7.2.0 / 0.2026.2.23.0.48.33 | pandas 3.0.5, mpmath 1.4.0, Werkzeug 3.1.8, pytest 9.0.2 |
| Desktop | 3.12.16 | 2.4.2 / 1.17.0 | 7.2.0 / 0.2026.2.9.0.50.33 | pandas 3.1.2, mpmath 1.3.0, Werkzeug 3.1.9, pytest 9.0.2 |
| Online | 3.13.18 | 2.5.1 / 1.18.0 | 8.0.1 / 0.2026.7.27.0.56.29 | pandas 3.0.5, mpmath 1.4.1, Flask 3.1.3, Werkzeug 3.1.8, pytest 9.1.1 |

All three had fitsio 1.4.2, PyERFA 2.0.1.5, jplephem 2.24, PyYAML 6.0.3 and barycorrpy 0.5.0 at `3251953265fe65344a8fa3e4e8ee374ce883a955`. PyYAML is not a declared SALSA dependency. Both application environments have SALSA 0.2.2 installed from the audited commit. The observational runs used SALSA's [frozen astronomy harness](../tests/regression/environment.py#L66), verified local DE430 and the [manifest](../tests/data/regression/manifest.json) IERS/leap snapshots, with downloads disabled. No deployment, operator configuration or unrelated repository was used.

## 2. Complete production inventory

Searched all 29 tracked files under [ncu_salsa_rt4](../ncu_salsa_rt4), including constants, comments, header strings and consumers of derived quantities. The first table contains every line-specific RAW literal and every writer key. The second follows the operations, including paths without line literals. In both, **D** means inherited Desktop behavior, **S** means SALSA implementation or reader policy, **D/S** means an inherited contract now implemented or extended by SALSA. Keeping a value in code below means preserving the versioned scientific contract. A catalog entry does not authorize applying a value to samples.

### Literal settings and exact matching intervals

Each scan has its own RAW template list in [`Scan.__init__`](../ncu_salsa_rt4/scan.py#L46), used by [`__match_rest_frequencies`](../ncu_salsa_rt4/scan.py#L564). For each row with a scan line, any parsed positive MHz value in the indicated interval becomes the single value in column two, in place. The third column is also the measured shared and per-hand FITS declaration in equal-hand nominal probes. The label column comes from [`reduced_fits._TRANSITIONS`](../ncu_salsa_rt4/reduced_fits.py#L14) and [`_spectral_header`](../ncu_salsa_rt4/reduced_fits.py#L104). `UNKNOWN` is literal text. Missing identity means the code gives no species there. No species has been inferred from proximity.

| `scan.py` line | Effective nominal MHz | FITS Hz at nominal | RAW input MHz | FITS label at nominal | Default archive transition check |
|---:|---:|---:|---|---|---|
| 47 | 1420.405751 (comment `HI`) | 1420405751 | [1420,1421) | UNKNOWN | review |
| 48 | 1612.23101 | 1612231010 | [1612,1613) | UNKNOWN | review |
| 49 | 1665.40184 | 1665401840 | [1665,1666) | UNKNOWN | review |
| 50 | 1667.35903 | 1667359030 | [1667,1668) | UNKNOWN | review |
| 51 | 1720.52998 | 1720529980 | [1720,1721) | UNKNOWN | review |
| 52 | 6668.518 (comment `CH3OH`) | 6668518000 | [6668,6669) | CH3OH 6668 | passes M |
| 53 | 6030.747 | 6030747000 | [6030,6031) | exOH 6031 | review |
| 54 | 6035.092 | 6035092000 | [6035,6036) | exOH 6035 | review |
| 55 | 6049.084 | 6049084000 | [6049,6050) | UNKNOWN | review |
| 56 | 6016.746 | 6016746000 | [6016,6017) | UNKNOWN | review |
| 57 | 4765.562 | 4765562000 | [4765,4766) | UNKNOWN | review |
| 58 | 4592.976 | 4592976000 | [4592,4593) | UNKNOWN | review |
| 59 | 4593.098 | 4593098000 | [4593,4594) | UNKNOWN | review |
| 60 | 4829.664 | 4829664000 | [4829,4830) | UNKNOWN | review |
| 61 | 2178.595 | 2178595000 | [2178,2179) | UNKNOWN | review |
| absent | 12178.595 (archive nominal) | 12178595000 | unchanged | UNKNOWN | review |
| absent | 22235.080 (writer key) | 22235080000 | unchanged | H2O 22235 | passes K |

All 15 replacements originate in D. Keep their exact binary64 values and order in the legacy scientific path until S.T2. All four labels originate in D and are candidates for versioned metadata configuration in S.T1. There is no production alias table, line-ID field, encoded species lookup for the other entries, or branch on the text `MOLECULE` in SALSA science. `exOH 6031` names 6030.747, while `CH3OH 6668` names 6668.518. Neither rounding nor truncation of the suffix is a general identification rule.

### Operations, consumers and ownership

| File, symbol and lines | Input → output, units and consequence | Origin and recommended owner |
|---|---|---|
| [`scan_set.py` 32–114](../ncu_salsa_rt4/scan_set.py#L32) `ScanSet`, [`scan.py` 40–81, 147–175, 219–220, 270–289](../ncu_salsa_rt4/scan.py#L270) `Scan`, `_header_fields`, `_number`, `_fill_frequency_tables` | Ordered temporary members → four values per positional row. `FREQ FREQA REST BBCFR BW LO` in MHz, `VLSR` km/s, `BBC` integer ID, `POL` string, `TSYS` K. Finite float64, REST and BW nonzero. RAW sign alone is not rejected here. No alias, band, frequency rounding or unit detection. The scan object feeds tuning. | D/S. Keep file schema, validation and units in code. |
| [`scan.py` 82–120, 352–480](../ncu_salsa_rt4/scan.py#L82) `read_data`, `correct_auto[_optimized]`, `hanning_smooth` | Four 4097-value ACF blocks → corrected, cosine-squared windowed lags. BBC 4 indices 1312–1314 copy 1311. These slot and sampling assumptions apply across settings. No frequency-specific gain or line branch. | D/S. Preserve both numerical paths. |
| [`scan_set.py` 114–154, 223–262](../ncu_salsa_rt4/scan_set.py#L114), [`_solar_lsr.py` 17–34](../ncu_salsa_rt4/_solar_lsr.py#L17), [`_barycentric.py` 28–35, 75–147](../ncu_salsa_rt4/_barycentric.py#L75), `Scan.__calculate_velocities` and `__lsr_motion` 525–562, 710–747 | First FK5 J2000 pointing and 20 km/s B1900 apex, each scan's UTC/RA×15/DEC, Piwnice 18.56406° E, 53.09546° N, 133.61 m, epoch argument 2000 and DE430 → solar and barycentric terms in km/s, m/s divided by 1000. Their sum feeds tuning independently of REST. | D/S. SALSA batch and scalar astronomy stay in code. No line-dependent astronomy. |
| [`scan.py` 44–61, 482–523, 564–570](../ncu_salsa_rt4/scan.py#L482) `doppset`, `_doppset_with_lsr`, `__match_rest_frequencies` | Parsed REST → effective per-slot REST by truncated integer equality after velocity calculation. All scans, both modes, both entry points. Destroys the parsed value on the object. | D. Freeze historical rule. Record both declarations separately. |
| [`scan.py` 573–636](../ncu_salsa_rt4/scan.py#L573) `__correct_doppler_shift` | `c=299792.458` km/s, effective REST, shared adjusted LO, per-slot VLSR/BW/BBCFR → sky, IF, signed video MHz, channels, velocities, fractional rotation and complex128 FFT input. No use of `freq` or `freqa`. | D. Keep sign, target 1024, +1 compensation, order and precision in code. |
| [`scan.py` 639–708](../ncu_salsa_rt4/scan.py#L639), [`scan_set.py` 154–221](../ncu_salsa_rt4/scan_set.py#L154) `_process_single_scan`, `perform_fourier_transform`, `calibrate_in_tsys`, `extended_print` | Real 8192-bin FFT → 4096 channels per BBC according to video sign. Tsys ×1000 to mK, negative fallback 1,000,000 mK, multiply. Debug shows first-slot values to three decimals, including negated `Vdop` in the extended printout. Compact mode drops intermediates. | D/S. Display rounding only. Keep processing fixed. |
| [`scan_set.py` 264–310](../ncu_salsa_rt4/scan_set.py#L264) `merge_scans`, `save_to_file_json` and [`scan_merged.py` 13–18, 59–76](../ncu_salsa_rt4/scan_merged.py#L59) `MergedScan` | Adjacent mK rows → slotwise K differences, second MJD. No tuning comparison. Observation MJD is the mean. Per-scan JSON exports samples by BBC without frequency declarations. | D/S. Keep pairing and order. Add diagnostic provenance separately. |
| [`_prepared_observation.py` 26–76, 111–165](../ncu_salsa_rt4/_prepared_observation.py#L118) `RawScanMetadata`, `PreparedBBC`, `prepare_observation` | All processed scans → per-occurrence scalar tuples. Only scan 0 supplies the four BBC grids, hardware IDs, Tsys and product pointing/correction metadata. Pair rows checked for shape/type. Slots 1–4 are independent of hardware IDs. | D/S. Keep first-scan convention. Record cross-scan differences. |
| [`reduction.py` 19–21, 73–89, 155–183](../ncu_salsa_rt4/reduction.py#L155) `ReductionGrid`, `reduction_grid`, `grid_differences` | Positive finite MHz REST/BW, subluminal systemic velocity → inclusive Float64 frequency MHz and reversed radio velocity km/s. Exact rest equality, equal counts and max absolute differences ≤1e−9 separately in MHz and km/s. | D. Keep grid arithmetic and mismatch rules in code. |
| [`programmatic.py` 55–131, 257–319, 344–407](../ncu_salsa_rt4/programmatic.py#L257) plans, `reduce_scan`, `stack_scans`, `finish_stack`, `reduce_observation` and [`reduction.py` 186–307](../ncu_salsa_rt4/reduction.py#L251) | Per-pol decisions and BBC rows → interpolation, polynomial channel fit, fold or full residual, supplied-order equal mean, optional final velocity fit. Requires observation, slot and unique pair membership. No line-based weights, alignment or regridding. | D/S. Keep decisions explicit and kernels fixed. |
| [`calibration.py` 50–151, 155–165, 187–225, 262–324, 368 onward](../ncu_salsa_rt4/calibration.py#L282) `CalibrationBand`, `parse_calibration_snapshot`, `ImportedCalibration`, `table_calibration`, `apply_calibration` and [`programmatic.py` 322–341](../ncu_salsa_rt4/programmatic.py#L322) | Final BBC REST MHz /1000 → unique open GHz interval. Supplied bands, no built-in line list. Per-hand table epoch +50000 MJD and observation mean → interpolation or explicitly permitted time endpoint. Exact table rest, hand and MJD provenance checks. Manual/none bypass frequency selection. | D/S. Keep supplied calibration configuration separate from line identity. |
| [`reduced_product.py` 39–75, 79–191, 195–274](../ncu_salsa_rt4/reduced_product.py#L79) `ProductPolarization`, `ReducedProduct`, `SuppliedPolarization`, `SuppliedSpectralProduct` and [`reduction.py` 371–382](../ncu_salsa_rt4/reduction.py#L371) `stokes_from_circular` | Strict rows require positive Hz-representable rest, increasing finite axes, equal lengths and consistent calibration status. Explicit override permits mismatched grids. Supplied rows accept finite external axes without monotonicity or physical cross-check, compute mismatch directly. Indexwise working I and V. | D/S. Preserve distinct admission contracts and approved working V. |
| [`reduced_fits.py` 14–31, 65–108](../ncu_salsa_rt4/reduced_fits.py#L65) `_TRANSITIONS`, `_spectral_header` | Both profiles use LHC rest MHz → shared Hz cards and exact `dict.get` label or `UNKNOWN`. LHC axes, systemic velocity and first-scan corrections → shared coordinate cards. Primary contains producer metadata. | D. Move **labels only** to S.T1. Keep schema, coordinate calculations and release compatibility in code. |
| [`reduced_fits.py` 34–62, 110–184](../ncu_salsa_rt4/reduced_fits.py#L110) `_calibration_header`, `build_reduced_fits`, `write_reduced_fits` | Slot, hardware ID, Tsys, per-hand rest, extrema, calibration provenance → suffixed cards. Strict endpoints vs supplied min/max for extrema. Reverse circular rows to Float32. Strict writer requires >50 channels. Neither profile normalizes rest. | D/S. Preserve serialization, sampling, masks and units. |
| [`fits_spectrum.py` 27–30, 97–120, 169–245, 349–394](../ncu_salsa_rt4/fits_spectrum.py#L169) `read_data_from_header`, `__generate_velocity_tab`, `__read_pol_data` | HDU 1 `FREQ` Hz /1e6, `FRQ_RANG` MHz, `VSYS+DOPP_VTO` km/s and row count → one increasing radio velocity axis. Requires nonblank text `MOLECULE`, accepts any such label. Reverse and mask 25 at both ends, derive I/V. No RAW lookup. | S. Keep reconstruction and sample processing versioned in code. |
| [`fits_spectrum.py` 143–167](../ncu_salsa_rt4/fits_spectrum.py#L143) `_read_polarization_grid` | False `GRIDMATCH` or paired deviations → diagnostics. Absolute 1e−5 Hz on FREQ1/2 and FREQ/FREQ1, 1e−11 MHz on FRQ_MIN/MAX pairs, 1e−6 km/s on VEL_MIN/MAX pairs. Only complete, non-null pairs checked. No RESTFRQ comparison. | S. Preserve compatibility tolerances, separate diagnostics from identity. |
| [`fits_spectrum.py` 256–347, 396–424](../ncu_salsa_rt4/fits_spectrum.py#L256), [`observation.py` 156–212, 240–295, 311 onward](../ncu_salsa_rt4/observation.py#L156) `ObservationMetadata`, `NativeVelocityAxis`, `NativeSpectrum` | Typed rest Hz, range MHz, molecule, Doppler metadata, mismatch flags, original decoded extension cards and axis survive adapters. `get_header_data` displays strings in MHz. Slices retain original metadata. DataFrames, one-based exclusive trapezoidal integration and native selections use the live axis. | S. Keep exact axis and declaration provenance. |
| [`dataset.py` 59–149, 177 onward](../ncu_salsa_rt4/dataset.py#L59), `_fits_loading.py:37` `ordered_decode`, `_process_fits.py:110–160,234` `_WorkerDecode`, `_decode_chunk`, `_Merge`, `_fits_metadata.py:78–142` `_MetadataPool` | Serial, threaded and process loaders reuse FITS interpretation. Metadata and axis sharing compare exact content. No catalog lookup or approximate coordinate merge. | S. Storage optimizations stay separate. |
| [`fits_cube.py` 35–47, 156–245, 249–289, 314–343, 381–383](../ncu_salsa_rt4/fits_cube.py#L156) `_check_channel_compatibility` | Reference epoch rest and axis → grid warnings by default, errors under `strict=True`. Matrix operations require compatible shapes even in permissive mode. Single-channel light curves require that every spectrum supply the requested index. Legacy comparison 100 Hz, modern–modern 1e−5 Hz including against the first modern epoch. Same-length axes compared at 1e−6 km/s. Indexwise matrices, means and nearest reference channel light curves. No label check. | S. Keep historical 70 Hz accommodation separate from line matching. |
| [`spectral_analysis.py` 326–470, 488–506, 865–875, 1005–1012](../ncu_salsa_rt4/spectral_analysis.py#L414) `compatible_velocity_grids`, `_common_grid`, [`scientific_exports.py` 77–89, 111–222](../ncu_salsa_rt4/scientific_exports.py#L77) | Per-epoch selection or common native axes. Common check requires equal counts ≥2 and local tolerance min(1e−6 km/s, 0.001 × reference step), first step repeated. No molecule/rest identity test. Analysis exports carry coordinates/diagnostics where applicable, no transition reconstruction. | S, with RT4SV++ Desktop analysis parity. Keep code. |
| [`scientific_contracts.py` 23–28, 96–196, 204–256](../ncu_salsa_rt4/scientific_contracts.py#L96) profiles, `RawReductionProvenance` and `__init__.py:34,54` | Named descriptive RAW, FITS, RT4SV++ Desktop and SSDDR coordinate/spacing contracts. RAW provenance records mode, resources and shape, no input REST or template decision. Historical SSDDR profile describes its earlier V. | S. Keep versioned descriptions. The `rt4svpp_desktop_2.10` N-step description does not control Online FITS reconstruction. |

**Search exclusions.** The speed of light is a universal physical constant, unlike the empirical LSR convention, station coordinates, FFT geometry, diagnostic thresholds and calibration bands. `_de430.py` and `astronomy.py` manage astronomy resources. `_raw_archive.py` handles files. `noise.py` and the Van Vleck thresholds, including `1e−5`, do not match lines. `time_series_analysis.py:1–36` and `_time_series_exports.py:231–233,313–351` use temporal frequencies in cycles/day. `_export_records.py` formats records. No extra production RF table was found. Example `6035.092` in [supplied-products.md](ssddr-migration/supplied-products.md#L64), test-only `6030.747` in [calibration products](../tests/reference/ssddr/test_calibration_products.py#L415), capture scripts, fixture headers, old [maintainer measurements](../AGENTS.md#L1764) and calibration snapshots document historical cases. None sets a runtime default.

## 3. Scientific data flow

### Which frequency controls each step

1. **Declaration and tuning.** A standalone `Scan` parses `REST` as four file-order MHz settings. `FREQ` is a separate observing/tracking declaration. `FREQA` is a separate tuning-center declaration. In the G30 first scan, slot 3 reads 6668.518, 6667.148 and 6667.150 MHz respectively. The last equals 5900 + 765.150 + 4/2. Neither observed field drives SALSA's Doppler math. The physical meanings of the switched hardware phases cannot be recovered from that equality.
2. **Effective rest.** `ScanSet` processes **every** slot before a human or plan selects BBCs. The correction velocities are computed from time and geometry. Both tuning methods then overwrite `scan.rest` with any same-integer template. After this point, `rest` means effective rest. There is no separate retained nominal ID. The archive's nominal frequency never enters the calculation.
3. **Sampling.** Let `R` be effective MHz rest, `B` the slot width, `V` the slot VLSR, `D` the solar plus barycentric velocity, `c` in km/s and `N=4096`. The following preserves the distinction between modeled sky frequency and channel coordinates.

```text
LO'       = LO[0] − BW[0]/4                    (mutates slot 0, shared by all)
sky       = R − R × (−D + V)/c
IF        = sky − LO'
video     = IF − copysign(BBCFR, IF)
k         = int(N × abs(video)/B + 1)
kanalf    = N − k + 1 if video < 0 else k
kanalv    = N − kanalf + 1
q         = −video/B if video < 0 else 1 − video/B − 1/N
fc        = q × N − 1024
fr        = −(fc + 1) × 2π / 8192
v1024f    = V + (1024 − kanalf) × (−c × B)/(R × N)
v1024v    = V + (1024 − kanalv) × ( c × B)/(R × N)
```

   The phase ramp rotates the windowed ACF before conjugate reflection, zero at index 4096 and FFT. Positive video selects the upper half, negative **and zero** the lower half. Zero uses the nonnegative `q` branch. A change to R can affect the continuous shift even with unchanged integer channels, and can cross sign or bin boundaries. The ± signs in the two diagnostics differ. The target and nominal spacing `B/N` do not by themselves define an absolute physical RF axis. The quarter-band adjustment also runs in on-off mode. Re-running these mutating stages on a processed scan would repeat the LO and temperature changes.
4. **Pairs and selection.** Adjacent slotwise rows use `(first_mK/1000 − second_mK/1000)/2`. Preparation snapshots each processed REST but builds all four grids from scan 0. The calling plan selects a one-based slot per polarization and accepted zero-based pairs. Neither `BBC` hardware ID nor `POL` text infers the hand. Pairing has already happened before grid construction. A later tuning change can enter the stack under the first grid.
5. **Working grid.** For divisor `d=2` in frequency switch or `1` on-off, `W=B/d`, `M=N/d`, `β=V/c` and `C=R × ((1/sqrt(1−β²)) × (1−β))`. Frequency in FITS order is `linspace(C−W/2,C+W/2,M)` MHz. Velocity in working order is `−c × (frequency[::-1]/R−1)` km/s. This uses a relativistic center, then radio velocities. The center lies between the two middle channels for even M. It is distinct from `sky`, `FREQA` and R. A 4 MHz FS observation has nominal RAW spacing 976.5625 Hz but a generated 2 MHz / 2047 ≈ 977.03957 Hz step. No grid correction is authorized.
6. **Spectra.** Fit edited pairs on one-based channels. FS folds `(first half − second half)/2`. On-off keeps the full residual. Stack by index with an ordered equal mean. Final optional baseline fits use the selected velocity axis. Each hand uses its own effective REST for table selection, after final edits. Working I is `L/2 + RHC/2` and V is `(RHC−L)/2`. Mismatched coordinates, if explicitly admitted, still pair by index. No interpolation between grids occurs.
7. **Export and readback.** Only the two circular working rows are reversed and cast to Float32. The reader reverses them back, zeros the first and last 25 channels and recomputes I as `(L+RHC)/2` and V as `(RHC−L)/2`. Both hands use one reconstructed LHC-based axis even on a mismatch. A direct supplied product bypasses RAW and can have arbitrary external coordinates. The writer never invokes RAW matching.
8. **Archive.** Validation decodes the product independently through SALSA. Admission then combines header consistency, exact label and configured Hz rules with separate source, duplicate, folder, flag and authorization checks. See [the compatibility matrix](#6-cross-project-compatibility). No feedback flows back into reduction.

### FITS authority and information loss

| Field | Origin, numerical authority and retention |
|---|---|
| RAW `REST` vs FITS `FREQ` | The RAW string loses textual precision on conversion to float. The parsed number can be overwritten before tuning. HDU 1 `FREQ` is selected **LHC effective rest × 1e6** Hz. It is unrelated to the RAW field of the same name. `FitsSpectrum` requires it and divides by 1e6. |
| `RESTFRQ`, `RESTFREQ`, `REST` | Writer repeats LHC rest in `RESTFRQ` Hz. There is no `RESTFREQ` or `REST` output. Neither spelling overrides `FREQ` in SALSA. Archive cross-checks both rest spellings if supplied. No fallback for missing `FREQ`. |
| `FREQ1`, `FREQ2` | Selected LHC, RHC effective rest Hz. `BBC1/2` are slots, `BBCID1/2` hardware IDs. `FRQ_MINn/MAXn` are MHz, `VEL_MINn/MAXn` km/s. They document settings, without preserving arbitrary axes or a second full velocity reconstruction. `GRIDMATCH=False` and HISTORY describe indexwise behavior. |
| `FRQ_BEG`, `FRQ_MID`, `FRQ_END`, `FRQ_RANG` | First LHC FITS frequency, arithmetic mean of endpoints, last frequency, last minus first in MHz. Only range is used on read. `VEL_BEG/END` are reversed working endpoints. Supplied grids need not obey the reconstruction formula. |
| `VSYS`, `DOPP_VTO` | LHC systemic km/s and residual zero for newly reduced LSR products. Readback uses their sum for β, starts at `C−range/2` and ends at `start+range` with M inclusive samples. Reader uses the rest again in the radio denominator. `DOPP_VSU/VOB` preserve first-scan solar/barycentric km/s if available. They are never added again. |
| `MOLECULE` | Only the LHC rest in MHz before Hz conversion is looked up for labeling. No check against RHC, observing frequency, window or source. The token is required on read but makes no contribution to the numerical axis. |

Original files or independent logs are needed for overwritten values, input decimal text, unadjusted hardware settings and unselected or later-scan declarations. RAW `freq`/`freqa` remain on live scans but are omitted from prepared frequency metadata and FITS. The temporary member pathname expires. The final product alone cannot recover each scan's rotation, phase, original LO, actual acquisition mode, independent RHC systemic setting in general, arbitrary interior axis coordinates, lost Float64 precision, or edge amplitudes from masked arrays. Stored FITS rows still contain the exported edge samples. Decoded header cards are available through `ObservationMetadata.header_value`, without guaranteeing original byte formatting. Neither the primary `SOFTWARE` card nor a legacy molecule string proves the reduction's ancestry.

The supplied profile can lose the original calibration binding. In the [flattened-and-replaced case](../tests/reference/ssddr/test_supplied_compatibility.py#L104), imported calibration refers to slot 3 at 6035.092 MHz. The output row refers to slot 2 at 6668.518 MHz. [`_calibration_header`](../ncu_salsa_rt4/reduced_fits.py#L34) serializes the coefficient and available table details but omits the earlier slot and rest. The row supplies `FREQ` and `MOLECULE`. The [axis-input-dtype case](../tests/reference/ssddr/test_supplied_compatibility.py#L88) also preserves short decimal forms of Float32 endpoints in shared cards, while per-hand extrema are promoted to Python float. Readback need not reproduce the supplied velocity array.

## 4. Findings and history

### Risk register

Each ID has one primary classification. Severity reflects possible consequences, independently of confidence in the physics.

| ID | Classification | Risk and evidence |
|---|---|---|
| F1 | Confirmed defect | **High, metadata interoperability.** Exact 12.2 GHz methanol has no label. It is the only one of the three shipped archive nominals that SALSA cannot produce with the required label. Isolated review reproduced the blocker. |
| F2 | Suspected defect | **High if changed.** `2178.595` plausibly lost a leading 1. No provenance establishes intent. Its active bucket has no genuine input in this corpus. |
| F3 | Historical compatibility behavior | **High, numerical.** Whole-MHz matching silently replaces values, including genuine 6668.519. Frequency differences can disappear between hands. The overwriting is established. Whether any specific historical replacement was physically wrong remains open. |
| F4 | Confirmed defect | **High, traceability.** A processed RAW object cannot distinguish an exact declaration from a replaced one. Product and RAW provenance cannot explain this decision without the source. |
| F5 | Historical compatibility behavior | **Medium, metadata.** Exact lookup is discontinuous at one binary64 step. `6668.518070` has a historical label but no direct writer key. `UNKNOWN` is also the intentional fallback for truly unknown settings. A universal tolerance is unsupported. |
| F6 | Confirmed defect | **High, validation gap.** Unlike scan tunings can merge and stack by slot. `GRIDMATCH` can still be true. Reproduced synthetically and covered by an existing expected failure. A real wrong pair was not established. |
| F7 | Intentional scientific behavior | **High if reinterpreted.** LHC reference, allowed indexwise mismatch, first-scan grids, radio/relativistic conventions, FFT branch, FS/on-off and strict calibration bands are existing contracts. A label must not change them. |
| F8 | Confirmed defect | **High, archived metadata inconsistency.** 481 X-directory headers have an M label at an X-range frequency. Confirmed against the active policy only. The cause and correct line for any individual file are unproved. |
| F9 | Architectural duplication | **Medium.** Three independent sets of values, repeated application band intervals, and differing equality rules. Synchronizing them blindly would conflate identification, numerical changes and permission to ingest. |
| F10 | Confirmed defect | **Medium, policy documentation/tests.** Shipped YAML permits ranges. Operator documentation and three tests still assume old restrictions. This is separate from SALSA writer behavior. |
| F11 | Insufficient evidence | No genuine X, 2178 or OH RAW here, no 2178 or OH archive product, no independent absolute-channel or line-center calibration. No scientific basis found for a new replacement radius, inferred species, correction of originals or removal of legacy support. |
| F12 | Historical compatibility behavior | **Medium.** Single FITS readback accepts partial polarization metadata and ignores redundant rest and endpoint disagreements. The archive performs additional checks. External grids and imported calibration bindings can lose information at this boundary. |
| F13 | Intentional scientific behavior | **Medium.** Compatible multi-epoch analysis is a separate decision from archive membership. A range-approved dataset can fail joint analysis. exOH admission is an archive policy choice. |
| F14 | Insufficient evidence | **Verification limitation.** Native barycentric exactness and frozen-table freshness failures limit claims outside the sampled reductions. No causal connection to transition logic was found. |

### Why 2178.595 looks suspicious

- On 8 March 2022 Desktop [`064d47c:a3s.py:58,394–401`](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/blob/064d47c84ab42e6c9ac9419c5c7830e58eda0054/a3s.py#L394) already had the same 15 entries and explicit integer replacement. The Polish comment describes intentionally using a template instead of the file rest when their integer parts agree. It gives no reason for the last number. `cc0bfb0:data/scanClass.py:42` and `f4a9270^:data/scanClass.py:43,386–391` retain it before extraction of the reader.
- Desktop [`3dd1dc0:data/dataClass.py:433–453`](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/blob/3dd1dc083b3fcc59113f89d9c2dbb222c08c0bfc/data/dataClass.py#L433) on 25 March 2022 labeled `rest < 6034` as `exOH 6031`, open intervals (6034,6100), (6100,7000), (7000,13000) as `exOH 6035`, `CH3OH 6668`, `CH3OH 12178` respectively, else `H20 22235` with a zero. Thus 2178.595 would have been attributed to exOH by a catch-all. This is weak evidence of intent. That writer also used slot 0 and rest-centered bounds. `1cc8baa:src/simpleSingleDishDataReductor/data/exports.py:87–99` still had broad branches.
- SALSA `dd70091:src/ncu-salsa-rt4/scan.py:40–41` copied the list in January 2026. `1341ee9` on 7 March vectorized matching. Desktop `f4a9270` moved scan processing out. Desktop [`d1bcca4`](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/commit/d1bcca40a2e39bfaf4a76f7b56f1bf1dc022d4b1) replaced broad labels with four exact keys on 3 December, dropping the X label and using `H2O`. `38faf06` on 5 December added `UNKNOWN` to the lookup. `421f70b:src/simpleSingleDishDataReductor/data/exports.py:16–21,146` is the frozen pre-migration writer. SALSA `1fb2adc` introduced `reduced_fits.py` on 11 December. Desktop 1.41 delegates to it.
- A leading 1 would give exactly the archived X nominal, and [Müller et al., A&A, Table 2](https://www.aanda.org/articles/aa/pdf/2004/48/aa1384.pdf#page=8) lists the methanol 2₀ → 3₋₁ E line at 12178.595(3) MHz. This corroborates the candidate identity. Neither a catalog uncertainty nor the lack of local 2.178 GHz evidence proves a transcription error. History and documentation supplied no explicit correction, species at 2178.595, retirement notice or support statement.

**Counterfactuals.** Replacing the list item drops replacement for [2178,2179) and introduces it for [12178,12179). Adding a second item retains both. Neither maps 2178 inputs directly to 12178. Exact 12178.595 already survives unchanged. Both proposals would start rewriting 12178.594730 by +270 Hz and 12178.596 by −1000 Hz, with different tuning and samples. Either still emits `UNKNOWN` unless the writer changes separately. Adding only an exact **metadata** definition leaves RAW behavior alone.

### Why integer equality is asymmetric

For positive representable settings and template `T=k+f` in MHz, the accepted input offset is `[−f,1−f)` MHz. The new minus declared rest is `T−input`. Truncation is toward zero, without rounding to nearest. Negative values cannot match any present positive template. Zero REST is rejected at parse, and prepared grids require positive values. At 6668.518 the offset interval is [−518000,+482000) Hz. At 6035.092 it is [−92000,+908000) Hz. At 4592.976 the lower side extends 976000 Hz and the upper side only 24000 Hz.

Any unrelated transition in a bucket would collide, irrespective of label or LO. There is no demonstrated unrelated physical pair in these fixtures. No two shipped templates share an integer. In particular 4592.976 and 4593.098 are only 122 kHz apart but separated by the 4593 boundary. The original loop stopped at the first match. SALSA computes one immutable integer vector and writes every matching mask. Duplicates would be **last wins**. A disposable scan with input 6668.75 and appended templates [6668.777,6668.123] ended at 6668.123. Reversing the additions gave 6668.777. The two synthetic reductions emitted `UNKNOWN` at 6668123000 and 6668777000 Hz respectively, both subject to archive review. Their readback velocities differed by up to 0.00440909 km/s and LHC samples by up to 5.929043 K. The actual list is order-independent today.

## 5. Experimental evidence

### Genuine inputs and coverage

Counted tracked `*.tar.bz2` by SHA-256 across the three repositories. SALSA has 14, Desktop has 12 byte-identical copies plus four K archives. Online has none. Read the first 16 lines of every regular member in the 18 distinct archives. All four slots had the same REST per scan, with `POL A C A C`. Each archive had one setting throughout.

| Genuine RAW setting MHz | Archives / scans / BBC declarations | BW MHz | Production outcome |
|---|---:|---:|---|
| 6668.518 | 10 / 320 / 1280 | 4 | Same rest, CH3OH 6668 |
| 6668.519 | 4 / 80 / 320 | 4 | Changed to 6668.518, CH3OH 6668. `cepa_20220208`, `g111p25_20220225` and `g32p74_20260225/26` |
| 22235.080 | 4 / 160 / 640 | 8 | Same rest, H2O 22235. Desktop `tests/sample_data_k/g111p25_*` |

The table's outcomes follow the code, with full reductions of the three examples below. SALSA's 18 [observational FITS fixtures](../tests/data/fits_files) contain 13 `CH3OH 6668` at 6668518070 Hz and five at 6668518000 Hz. Online's five samples split 3/2 the same way. All have matching RESTFRQ, no FREQ1/2, 2 MHz range and zero VTO. The five [frozen SSDDR products](../tests/reference/ssddr/products) are separate, four M including one synthetic mismatch, one K. They serve as regression evidence and are excluded from the observational counts.

**Local archive, read-only.** Streamed HDU 1 headers only, one regular `.fits` file at a time under `/home/michu/Data/metvar_archive/fits_sources`, without following links. All 59,654 opened. Counts include files irrespective of flags, repeated data, eligibility or active index. Checked each with `Registry.issues(header, parent_folder)`. Zero means no transition-policy issues, without implying complete admission. The inventory reflects the live filesystem at audit time. No transactional snapshot was available.

| Parent / label | FREQ = RESTFRQ, Hz | Count | FRQ_RANG MHz × count | Transition issues |
|---|---:|---:|---|---|
| m_band / CH3OH 6668 | 6668518070 | 42,406 | 2 × 41,584 and 1 × 822 | 0 |
| m_band / CH3OH 6668 | 6668518000 | 16,458 | 2 × 16,458 | 0 |
| x_band / CH3OH 12178 | 12178595000 | 305 | 4 × 298 and 2 × 7 | 0 |
| x_band / CH3OH 6668 | 12178594730 | 481 | 4 × 233 and 2 × 248 | Both out of M range and wrong M directory on each file |
| k_band / H2O 22235 | 22235080000 | 4 | 4 × 4 | 0 |

All 59,654 had `DOPP_VTO=0`. Only the four K entries had FREQ1/2, both equal to FREQ, and `GRIDMATCH=True`. No `RESTFREQ` variant was found. 59,173 headers passed this limited check. The 481 conflict cases cannot be fixed by widening an M tolerance. No `UNKNOWN`, exOH or 2178 product was observed here.

Targeted SALSA and upload-validator reads of one file per group all decoded 2048 channels and passed independent staging. Below are actual increasing velocity endpoints, rounded for display. Different dates, sources or names preclude treating sample differences as a controlled effect. Original RAW declarations and any prior replacement are unknown for these FITS-only examples.

| Relative sample | VSYS km/s | Reconstructed velocity limits km/s |
|---|---:|---|
| `58.775+0.644/m_band/g58p75_55021151_AVR.fits` | 34 | −10.95831162 to 78.95445606 |
| `58.775+0.644/m_band/g58p775_60074361.fits` | 34 | −10.95831209 to 78.95445653 |
| `49.416+0.326/x_band/xc49p416_59456964_AVR.fits` | −12.09 | −61.32292862 to 37.14244104 |
| `49.416+0.326/x_band/xc49p416_59649449.fits` | −12.09 | −61.32292753 to 37.14243995 |
| `111.255-0.769/k_band/g111p25_576441198.fits` | −38.5 | −65.46819130 to −11.53675359 |

The M and X samples list `MYLOVE` in the primary software card with version `-----` for the AVR files and `1.0` for the others. The K sample lists `simpleSingleDishDataReductor` and `Online 0.2.0`. The cards alone cannot establish which writer produced the X inconsistency. Within each M and X pair, VSYS and range agree. The maximum absolute same-index velocity differences were 4.720e−7 km/s for the M settings 70 Hz apart and 1.092e−6 km/s for the X settings 270 Hz apart.

On a disposable copy of the X AVR sample, changing its label to `CH3OH 12178` removed the frequency-policy issue and preserved its spectral digest. That experiment establishes neither the correct line nor permission to relabel. The genuine K sample's 4 MHz span also illustrates why a K label cannot select on-off vs FS automatically.

### Genuine RAW reductions and measurement definitions

Used default optimized sequential `ScanSet`, LHC slot 3, RHC slot 2, all pairs in order, first-order scan baseline on 1–4096 inclusive with 1% edge exclusion, no RFI edits, no final fit and no flux calibration. These are fixed audit decisions to isolate the effect, without claiming a preferred astronomical reduction. Compared fresh production loads to fresh **experimental controls** with only the in-memory per-scan template lists emptied before tuning. No input bytes, implementation or historical output changed.

In the following tables parsed MHz equals the given input unless stated. All slots equal unless specified. The effective value is used in `fsky`, `v1024`, rotation, prepared grids and any table selection. All equal-hand outputs satisfied `FREQ=RESTFRQ=FREQ1=FREQ2` in Hz. `FRQ_RANG` is 2 MHz for FS or 8 MHz here for on-off. `FRQ_BEG/END` equal the listed midpoint ± half that span to displayed precision. Readback velocities matched the corresponding LHC working arrays exactly in these probes. Interior circular samples matched the reversed Float32 export after reversing back.

| RAW file / mode | Parsed → used MHz | First D / sky MHz¹ | FITS Hz / label | VSYS km/s / FRQ_MID MHz | Policy |
|---|---|---|---|---|---|
| `g30p398_20160517` FS, 30 scans | 6668.518 → same | 36.619568941 / 6667.148218333 | 6668518000 / CH3OH 6668 | 98.2 / 6666.334018268 | M passes |
| `g32p74_20260226` FS, 20 scans | 6668.519 → 6668.518 | 39.081613272 / 6668.608790515 | 6668518000 / CH3OH 6668 | 35 / 6667.739513080 | M passes |
| Same G32, control | 6668.519 → same | 39.081613272 / 6668.609790528 | 6668519000 / UNKNOWN | 35 / 6667.740512963 | Review |
| `g111p25_20170318` forced on-off, 40 scans | 22235.080 → same | 2.101881063 / 22238.091370198 | 22235080000 / H2O 22235 | −38.5 / 22237.935660748 | K passes |

¹ D is in km/s. G30 and G111 controls gave zero differences in all measured quantities. In G32, production minus control gave −1000.013615 Hz modeled sky difference, first `kanalf` 3071 vs 3072, `fc` 0.238512911 vs −0.785501031 and `v1024v` difference −0.043902726 km/s. Maximum absolute differences were 32.767914 K for the first calibrated RAW slot 3 after mK→K, 0.899779 K for the first pair, 0.745730943 K for the final working LHC spectrum and 0.745730996 K after Float32 readback and masking.

**Three velocity questions give different answers.** At a fixed frequency equal to the control rest `R₀`, changing the radio denominator to `R₁` gives `c × (1−R₀/R₁)`. This signed comparison is −0.044956384 km/s for G32. In the actual reconstructed arrays both center and denominator change. Maximum absolute same-index velocity difference is only 6.74160e−6 km/s. The phase shift acts on the samples independently. None of these numbers is a measurement of a source's physical velocity error.

### Synthetic RAW, boundary and float probes

**Synthetic evidence only.** Reused the first four G30 ACF records and their measured astronomy terms, changed REST text on private copies, and set LO[0] relative to a fixed nominal anchor for each group. Kept BBCFR, 4 MHz width and VLSR 98.2. The other observing-frequency declarations deliberately stayed fixed. These inputs are arithmetic sensitivity tests, including nonphysical tunings. No 12.2 GHz, OH or 2178 MHz sky signal is implied. Used real `Scan` parsing, `_process_single_scan`, pairing, both accepted pairs, production reduction, strict FITS write and read.

- Ran all 15 exact nominals in the inventory and each nominal plus 100 Hz with the same LO. All 15 pairs of runs used the exact listed nominal, yielded the listed Hz and label, and had zero differences in rotation, slot 3 scan, pair, final LHC samples and reconstructed velocity. Tested the predecessor of each lower bound, lower bound, predecessor of upper bound and upper bound in binary64 against the actual matcher, 60 checks. All followed the bucket table, including entry into the adjoining 4593 bucket.
- In the next table, **M** is `CH3OH 6668` and passes the M transition check. **O5** is `exOH 6035` and goes to review. **U** is `UNKNOWN` and goes to review. Each row compares production to the *same* parsed input with templates disabled. Control Hz equals parsed MHz × 1e6. Control label is U except for the exact M representation. `Δfc` is signed for scan 1 slot 3. `max Δv` and `max ΔL` are absolute maxima after FITS readback in km/s and K. The common output Hz column covers all four rest declarations. Δrest uses decimal Hz except where binary spacing is shown.

| Input = parsed MHz | Used MHz → FITS Hz / label | Δrest Hz | Δfc channels | max Δv | max ΔL |
|---:|---|---:|---:|---:|---:|
| 6667.999999 | unchanged → 6667999999 U | 0 | 0 | 0 | 0 |
| 6668.000000 | 6668.518 → 6668518000 M | +518000 | −530.323044 | 0.00349241 | 6.009674 |
| 6668.518001 | 6668.518 → 6668518000 M | −1 | +0.00102379 | 6.75659e−9 | 0.00278974 |
| 6668.518070 | 6668.518 → 6668518000 M | −70 | +0.0716653 | 4.71929e−7 | 0.196964 |
| 6668.518000000001 (next binary64) | 6668.518 → 6668518000 M | −9.09495e−7 | +9.31323e−10 | 0 | 7.45058e−9 |
| 6668.51806640625 (Float32 promoted) | 6668.518 → 6668518000 M | −66.40625 | +0.0679860 | 4.47698e−7 | 0.186777 |
| 6668.750000 | 6668.518 → 6668518000 M | −232000 | +237.519201 | 0.00156399 | 6.171050 |
| 6668.999999 | 6668.518 → 6668518000 M | −481999 | +493.465592 | 0.00324920 | 5.993839 |
| 6669.000000 | unchanged → 6669000000 U | 0 | 0 | 0 | 0 |
| 6035.092001 | 6035.092 → 6035092000 O5 | −1 | +0.00102379 | 8.22106e−9 | 0.00279117 |
| 2178.596 | 2178.595 → 2178595000 U | −1000 | +1.023790 | 6.31637e−5 | 2.603713 |
| 8888.125 | unchanged → 8888125000 U | 0 | 0 | 0 | 0 |

At fixed RF the −70 Hz case is −0.003146947 km/s and the lower-bound case +23.287407 km/s. Across the actual one-Hz steps 6667.999999 → 6668 and 6668.999999 → 6669, the two production outputs differed by up to 6.009714 and 5.994367 K in LHC respectively. Decimal `6668.5180000000001` converts to the same binary64 as `6668.518` before matching. In contrast, the next larger representable value misses the direct key and produces 6668518000.000001 Hz in the control. There is no deliberate rounding to whole Hz. An earlier Float32 conversion cannot be undone by writing a wider float.

**Unmatched buckets.** The next comparisons hold LO fixed and change declared REST **relative to an exact nominal run**, with the production list enabled in both. Each input survived parsing and tuning unchanged. The X anchor was 12178.595 → 12178595000 U. The K anchor was 22235.080 → 22235080000 `H2O 22235`, which passes K. All four variants below emitted U. Same metrics as above, plus the signed fixed-RF comparison.

| Input and used MHz | FITS Hz | Δrest Hz | Δfc | Fixed RF km/s | max Δv | max ΔL |
|---:|---:|---:|---:|---:|---:|---:|
| 12178.594730 | 12178594730 | −270 | +0.276423 | −0.00664641 | 5.45752e−7 | 0.700198 |
| 12178.596 | 12178596000 | +1000 | −1.023790 | +0.02461634 | 2.02132e−6 | 2.743606 |
| 22235.081 | 22235081000 | +1000 | −1.023790 | +0.01348286 | 6.06395e−7 | 2.861586 |
| 22235.080000000005 | 22235080000.000004 | +3.63798e−6 | −3.72529e−9 | +3.33e−11 | 0 | 1.49012e−8 |

The historical X setting here is synthetic RAW informed by genuine FITS. With the proposed extra integer bucket those nonzero X differences from nominal would collapse to zero at fixed tuning. This is a scientific change. Conversely, the exact K row and its next binary64 neighbor demonstrate the writer discontinuity without a RAW template masking it.

### Polarization, timing and card controls

| Disposable experiment | Observed result |
|---|---|
| Slot 3 LHC 6668.518, slot 2 RHC 6668.518070 | Both become 6668.518, `GRIDMATCH=True`, four 6668518000 Hz cards, M label passes. Control 6668518000 / 6668518070 Hz gave false, same LHC label and axis, zero LHC difference but max RHC difference 0.0130007 K and I difference 0.00650036 K. Archive flagged the control independently of label. |
| LHC 6668.518, RHC 6669.000, then hand settings exchanged | Values survive. Default reduction rejected the mismatch. Explicit permission wrote false and HISTORY. Shared FREQ, RESTFRQ and FREQ1 were 6668518000 Hz with M label, then 6669000000 Hz with U, FREQ2 the other value. Relative to both hands at 6668.518, first orientation left the shared axis unchanged and changed RHC by up to 0.395457 K. Archive found grid and FREQ2 conflicts. |
| Scan 1 at 6668.518, scans 2–4 at 6669.000, all slots | Paired and stacked. The first scan still supplied 6668518000 Hz, M label, true and a passing transition check. Same output velocity as all nominal but up to 15.415675 K LHC change. A synthetic illustration of later tuning being invisible in the shared cards. |
| Only `RESTFRQ` +70 Hz or delete only `FREQ2` | Starting with the nominal M output, no change to samples, velocity or SALSA flags. Archive detected disagreement or incomplete pair. Raising both FREQ1/2 by 70 Hz instead gave `FREQ/FREQ1` and archive conflicts. |
| Only `FREQ` +70 Hz | Other rest declarations unchanged. SALSA reconstructed a different axis, max 4.71929e−7 km/s, same I. SALSA flagged FREQ/FREQ1, archive also caught redundant rest disagreements. Removing FREQ failed despite RESTFRQ. Removing MOLECULE failed despite FREQ. |
| Set `FRQ_BEG/MID/END` to 1/2/3 MHz | No velocity or I change. Even these wrong numeric endpoints passed the tested independent upload checks and transition policy. Admission cannot certify physical coordinates. |
| Change only `DOPP_VTO` to 0.5 km/s or `FRQ_RANG` from 2 to 4 MHz | Max velocity differences 0.499835884 and 44.956384312 km/s respectively. I unchanged. Both passed these archive checks. |

### Label-only and application experiments

For the synthetic X product, `FREQ=RESTFRQ=FREQ1=FREQ2=12178595000` Hz. The MHz window was 12173.606433275 to 12175.606433275, midpoint 12174.606433275, VSYS 98.2 km/s. Its unknown label was the **only** issue in an isolated Online `archive_live.refresh`. With just that card set to `CH3OH 12178` in a copy, the number of candidate files rose from 0 to 1. Of 25,920 bytes, only offsets 5851–5862 inclusive changed. The archive spectral digest, including both hands before edge masking, velocity and units, was identical, `368160753e94b7f54f7f764f156416fd297bcfad9770b07ceb72fe96d41557b4`.

A second experiment used `archive_staging.validate` and `Inventory.classify` with an enabled disposable X dataset for the same object, a prior synthetic epoch, no name conflict and one incoming file per review. The original received **Requires review**, the labeled copy **Ready**. Both had the same nonblocking coincident-spectrum warning. The split-hand case was **Invalid**, the exOH 6031 and 8888.125 cases **Requires review**. No import was confirmed. This is evidence of an otherwise acceptable reduced product being blocked solely by labeling, with no independent claim of astrophysical validity.

At 12178.596, direct 6668.518070 and 22235.081, changing only U to the corresponding configured label cleared the transition issue and preserved the spectral digest. This tests policy only. Automatic identification would require separate evidence. `H20 22235` and lowercase `ch3oh 6668` failed exact archive matching. For every configured label, both range endpoints passed and one Hz beyond either failed. A deliberately out-of-window synthetic X setting at 12194.595 MHz gave 12194595000 Hz, `kanalf=19451` and U. With an explicit X label the boundary passed, while 12194.595001 MHz failed by 1 Hz. The channel estimate outside the 4096-channel window illustrates why an archive range cannot establish a plausible tuning.

A separate direct writer comparison passed identical synthetic 2048-channel ramps and grids to SALSA strict, Desktop 1.41 supplied export and the SSDDR Online strict wrapper. No RAW parsing or matching occurs on this path. All three agreed on the inventory labels for 6030.747, 6035.092, 6668.518, 22235.080, 2178.595 and 12178.595. All wrote U for 6668.518070, 12178.594730, 8888.125 and `nextafter(6668.518,+∞)`. Every shared rest read back as the supplied MHz × 1e6. Working vs readback velocity differences were zero and interior samples exactly matched the Float32 ramps. The four exact matches and U fallback exercise one shared implementation. Agreement cannot independently verify scientific identity.

### Calibration experiments

The calibration probe used the [frozen M/X snapshot](../tests/reference/ssddr/calibration/manifest.json) at G30 observation MJD 57525.98765084876 with explicit time endpoint fallback. The full RAW sensitivity runs above used no table factors.

| Inputs in MHz | Result for LHC / RHC in Jy/K |
|---|---|
| 6030.747, 6035.092, 6668.518, 6668.518070, 6668.519 | CALTAB_M, ENDPOINT, 14.9027109561 / 16.4497294664 |
| 8888.125, 12178.594730, 12178.595 | CALTAB_X, ENDPOINT, 13.98418 / 14.797277 |
| 5900, 7000, 8000, 14000, 2178.595, 22235.080 | No covering band, `CalibrationUnavailableError` for a requested table. Explicit uncalibrated reduction remains available. |

An artificial band (6.66851803, 7) GHz with LHC coefficient 3 at MJD 50100 covered the original 6668.518070 MHz but excluded 6668.518. The standard tables did not exhibit such a boundary crossing. This shows how an otherwise innocuous REST edit can change availability for a user-supplied table. A band match alone is no evidence of a molecule.

## 6. Cross-project compatibility

`D/` below is `simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/`. `W/` is `rt4-simple-fits-viewer/src/rt4_simple_fits_viewer/`. Within a row, abbreviated file names use the preceding directory. The archive configuration is relative to the Online repository root.

| Setting | SALSA, Desktop 1.41 and SSDDR Online after RAW | Direct export at supplied MHz | RT4SV++ Online single FITS | Shipped archive |
|---|---|---|---|---|
| CH3OH 6668, 6668.518 | M label | M label | Reads | M |
| 6668.518070 or 6668.519 | Becomes 6668.518, M label | UNKNOWN | Reads both U and historical M labels | U withheld. M label in range passes even with consistent modern cards. |
| CH3OH 12178, 12178.595 | Unchanged, UNKNOWN | UNKNOWN | Reads | U withheld. Exact X label passes X. |
| Historical 12178.594730 | Unchanged, UNKNOWN | UNKNOWN | Reads, even with archived M label | U withheld. M label out of range. X label within range. |
| H2O 22235, 22235.080 | Unchanged, H2O 22235 | H2O 22235 | Reads | K. `H20 22235` spelling fails. |
| exOH 6031, 6030.747 | exOH 6031 | exOH 6031 | Reads | Unconfigured |
| exOH 6035, 6035.092 | exOH 6035 | exOH 6035 | Reads | Unconfigured |
| 2178.595 and other unlabeled RAW templates | Bucket replacement, UNKNOWN | UNKNOWN | Reads | Unconfigured |
| Other positive, usable setting outside all buckets and keys | Unchanged, UNKNOWN | UNKNOWN | Reads | U withheld |

The last column describes transition checks for otherwise consistent headers. The generic behavior is inferred from shared code, with direct experiments in [section 5](#5-experimental-evidence). No full GUI, model or remote workflow was executed.

| Consumer and locations | Responsibility and compatibility impact |
|---|---|
| Desktop `D/data/observation.py:6–9,26–43`, `dataClass.py:72–85,967–992,1009–1025,1175–1198`, `salsa_backend.py:27–33,111–134`, `exports.py:59–94`, `programmatic.py:29–41` | Compact SALSA load, first-scan validation and prepared grids. Individual hands keep their own coordinates. Manual combination can allow indexwise mismatch, programmatic publication requires permission. Exports choose strict or supplied and call the same SALSA writer. `D/UI/extended_inormation_widget.py:81–82` displays effective MHz. `tests/unit/test_reduction.py:832–863` covers four labels plus four unknowns, no X nominal. |
| Online `W/ssddr/archive.py:24–47`, `review.py:38,182–195,227`, `automation.py:191,239,260`, `static/review.js:317,1512` | Validation parses RAW, full preparation runs compact `ScanSet`. Selected slots, workspace warnings and automation settings reach SALSA. Both paths use the strict writer. No independent label map. |
| Desktop `D/caltabPaths.ini:1–10`, `data/dataClass.py:1038–1058`, `data/caltabClass.py:96–103,121–122` vs Online `W/ssddr/calibration_tables.py:23,41–42,88–90`, `workspace.py:231–244`, `batch.py:159`, `static/review.js:1424–1426` | Same open (5.9,7.0) and (8.0,14.0) GHz bands, repeated even in browser table preselection. Desktop's standalone table helper can use the band midpoint when omitted. Real session evaluation passes the selected rest. No default K band. These inputs describe table coverage. |
| Viewer `W/datasets.py:83–90,136–153,155–243`, `api/services.py:38–113`, `handoff.py:84–104` | Uses SALSA readback. Individual display has no line whitelist. Series compare stripped case-folded labels and apply application unit/frame rules. `physical_series` compares against reference at 100 Hz and first modern at 1e−5 Hz for modern epochs, and rejects within-file mismatch. Bulk handoff calls it. Matrix uses strict `FitsCube`. |
| Archive `W/transitions.py:22–30,39–73,76–162`, `archive_pilot.py:32–37,124–164,183–255,273,351–366`, `archive_live.py:145–175,283–325` | Exact decoded HDU 1 text, numeric Hz, inclusive bounds, optional discrete and legacy restrictions and directory checks. Separate HDU 0/1 consistency for FREQ, RESTFRQ, RESTFREQ, FREQ1 and FREQ2 within 1e−5 Hz of RT4 FREQ. Missing hand partner, duplicates, contradictions or polarization diagnostics can block even a recognized line. Cached validation is separate from the generation's policy. |
| Archive `W/archive_staging.py:38–97`, `archive_matching.py:22–26,71–108,129–189,191–262` | Independent private staging then review against an immutable snapshot. Unknown label normally goes to review. A recognized but out-of-range label can be invalid. Exact OBJECT and transition identify the dataset, with separate conflicts for duplicates, time, permissions, flags and destination. Nothing is published by a label match alone. |

In viewer service calls, the single X and generic 8888.125 outputs, two equivalent U-labeled X spectra and case-only M variants passed both physical-series and matrix checks. X vs X+1 kHz with the same U label failed both. The modern M vs M+70 Hz pair with identical labels failed both. The explicitly mismatched product failed even as a one-item series. In particular, same `UNKNOWN` text is no proof of identity. An application can reject a series that a standalone SALSA analysis might compare by native axes.

### Archive policy at the audited revision

| `configs/transitions.yaml` lines | Exact name | Inclusive allowed FREQ Hz | Destination |
|---|---|---|---|
| 4–6 | CH3OH 6668 | 6652518000–6684518000 | m_band |
| 8–10 | CH3OH 12178 | 12162595000–12194595000 | x_band |
| 12–14 | H2O 22235 | 22219080000–22251080000 | k_band |

The verified default policy digest was `cae7c3ac6780587c247f0f89888f565ba5908da325d31f7065241c7365d89c1d`. No `accepted_frequencies` or `legacy_frequencies` are set. If present, the former limits settings to listed values and the latter disallows listed settings with polarization rest cards. Online `5c6777c:src/rt4_simple_fits_viewer/archive_pilot.py:31–36,159` had only M and X with a historical M restriction. The current `docs/archive-configuration.md:47–58` and `docs/rt4-archive-pilot.md:457` still describe narrower defaults. Verify the YAML and the published snapshot when auditing a deployment. No deployment configuration was consulted.

A ±16 MHz tolerance would overlap all four 6016.746/6030.747/6035.092/6049.084 settings in adjacent pairs and the two 4592/4593 settings. Even the 6030.747 and 6035.092 nominals differ by only 4.345 MHz. The archive avoids this identification problem by requiring a label first. Its ranges give no basis for choosing that label.

## 7. Recommended architecture

**Design only.** Keep three independent decisions with explicit inputs and outputs.

| Responsibility | Owner | Proposed contract |
|---|---|---|
| A. Scientific rest handling | SALSA RAW/reduction | Preserve the legacy matcher and the existing arithmetic. Retain the original token, parsed MHz, effective MHz, applied rule/version, scan occurrence and BBC slot. Expose read-only provenance. Do not have a metadata loader change the RAW list. |
| B. Line identification and FITS labeling | SALSA public metadata API | Resolve each hand independently from explicit declarations and a named immutable registry. Return stable ID, nominal Hz, original/effective input, signed offset, evidence, candidates and status. Never return an instruction to rewrite a science array or pick a calibration table. |
| C. Admission and layout | RT4 archive | Operate on the actual stored labels and numeric declarations. Own permitted IDs/labels, Hz ranges, legacy restrictions, directory layout, flags, recognition of historical files and immutable publication generations. No SALSA dependency on the archive. |

### Proposed package resource

A version-controlled `ncu_salsa_rt4/configs/transitions.yaml` is viable. This illustrative subset is a **proposal** for identification only. Its values carry no scientific approval or archive admission rules. The X nominal is a candidate metadata addition. The 70 Hz setting and misspelled water name are evidence for review only. The shipped legacy profile would still expose precisely the four current matches.

```yaml
schema_version: 1
registry_version: "proposed-1"
transitions:
  - id: "methanol-6p7"
    fits_label: "CH3OH 6668"
    nominal_hz: 6668518000
    references: ["SSDDR 421f70b data/exports.py lines 16-21"]
    historical_settings_for_review_hz: [6668518070]
  - id: "methanol-12p2"
    fits_label: "CH3OH 12178"
    nominal_hz: 12178595000
    references: ["Müller et al. 2004 A&A 428 Table 2", "RT4 X headers"]
    historical_settings_for_review_hz: [12178594730]
  - id: "water-22"
    fits_label: "H2O 22235"
    nominal_hz: 22235080000
    references: ["SSDDR 421f70b data/exports.py lines 16-21"]
    historical_labels_for_review: ["H20 22235"]
  - id: "excited-oh-6031"
    fits_label: "exOH 6031"
    nominal_hz: 6030747000
    references: ["SSDDR 421f70b data/exports.py lines 16-21"]
  - id: "excited-oh-6035"
    fits_label: "exOH 6035"
    nominal_hz: 6035092000
    references: ["SSDDR 421f70b data/exports.py lines 16-21"]
```

- **Identity and matching.** Keep IDs stable across revised measurements and label changes. Document transition quantum numbers, reference edition, uncertainty, rationale, approval and applicability when verified. Omit unverified species from automatic resolution, including 2178.595. Missing tolerance means exact-only. Permit explicit aliases or discrete historical settings only after review, scoped by producer/profile where necessary. A conflicting declaration stays conflicting. A claimed ID outside its approved settings needs a diagnostic. Report ambiguous candidates without picking a nearest line. Any future nonzero Hz tolerance needs a named scope, provenance, edge semantics, uncertainty rationale and tests. A display suffix, floating error budget, cube tolerance and archive permission are different quantities.
- **Preserve binary behavior.** The old profile must compare the original float MHz to the same four keys, without conversion to rounded integer Hz. Validate the four keys derived from explicit Hz against their historical binary64 representations if sharing the resource. Do not rebuild science floats from catalog numbers. New inputs may carry exact decimal Hz from the source separately. Never silently round uncertain values or reinterpret Hz as MHz.
- **Unknowns and contradictions.** Unknown settings remain reducible and exportable under the existing validity rules. Keep numeric declarations and a nonblank `UNKNOWN`. Expose a structured unresolved result even if the historical profile emits a known LHC label. In a future opt-in profile, emit a shared canonical label only for consistent identification. Distinguish hand disagreement, an unresolved hand and conflicting source cards. Preserve separate numeric hand settings and existing `GRIDMATCH` semantics. Keep nominal values, observed values and archive eligibility separate in displays.
- **Packaging and validation.** Include the file explicitly as setuptools package data in wheels and sdists. Use `importlib.resources.files("ncu_salsa_rt4").joinpath(...)` and text streams. No working-directory search, environment override, network, sibling checkout or installation-time generation. YAML needs a declared safe parser and duplicate-key rejection before conversion. TOML with `tomllib` on Python ≥3.11 or JSON with duplicate detection avoids a new runtime dependency. A single authoritative resource is preferable to multiple synchronized formats. Validate schema version, allowed keys, unique IDs, printable ASCII FITS labels, alias collisions, positive finite frequencies, exact integer Hz excluding booleans, references and unambiguous enabled rules. Reject invalid snapshots atomically with field locations. Specify decimal encoding before supporting sub-Hz nominals.
- **Reproducibility.** Accept an explicitly passed validated snapshot or user file, without mutating global defaults. Define full replacement or deterministic conflict-rejecting composition. Pin schema, semantic version, content digest and selected identification profile to the reduction/export context. Sort mappings deterministically and specify normalization before hashing. Retain the snapshot externally when exact replay matters. Keep legacy FITS bytes untouched by default. A sidecar or explicit new profile can carry additional provenance. Verify editable, sdist and wheel installs away from the source tree, including resource errors, concurrent calls with independent snapshots and FITS-only offline import.
- **Sharing downstream.** Prefer SALSA's public immutable definitions for stable IDs, canonical labels and reference Hz, pinned at archive configuration review or build time. The archive can validate its own allowlist or vendor a generated, digest-pinned snapshot and overlay local restrictions. Require review of differences, explicit enablement and a new archive generation. Never allow a SALSA upgrade to silently expand admission, change a path or merge datasets. Keep existing literal-label imports possible for historical products. Resolve the legacy `OBJECT + MOLECULE` dataset key migration explicitly before changing any canonical spelling. No circular imports or runtime checkout dependency.

## 8. Migration and acceptance gates

| Phase | Files and APIs that would be affected | Behavior, compatibility and required decisions |
|---|---|---|
| **S.T1 — metadata only** | Proposed `ncu_salsa_rt4/transitions.py`, packaged resource, `pyproject.toml`, optional lazy exports in `__init__.py`, `reduced_fits.py`. Proposed `load_transition_registry`, `identify_transition` and optional keyword-only label profile/snapshot on `build_reduced_fits` and `write_reduced_fits`. | First reproduce the old lookup exactly under both export profiles. Offer opt-in approved exact X labeling. Keep unknowns exportable, expose diagnostics independently. Maintainer chooses canonical names, X reference, explicit aliases, mixed-hand behavior, versioning and when any new writer default is acceptable. No scan or grid changes. |
| **S.T2 — scientific review only if justified** | `scan.py`, `scan_set.py`, `_prepared_observation.py`, `scientific_contracts.py`, `programmatic.py`, product provenance and regression cases. Proposed separately named rest policy on RAW entry points, visible through prepared observations and results. | First capture declared and effective settings without changing arithmetic. Any removal, insertion, boundary change, preservation of previously replaced inputs, cross-scan rejection or redefinition of tuning requires explicit scientific approval and independently validated evidence. Preserve a callable legacy mode with the old list/order. If evidence is insufficient, keep its behavior. |
| **S.T3 — consumer integration** | Desktop `data/{observation,salsa_backend,exports,dataClass}.py`, Online `ssddr/{archive,review,automation}.py`, viewer `api/services.py`, archive `transitions.py`, `configs/transitions.yaml`, staging, review, documentation and tests in separately authorized changes. | Pin SALSA and registry versions. Expose declared vs effective values and warnings, keep independent bands. Reconcile stale tests/docs with the chosen archive policy. Maintainers decide exOH admission, alias policy, old dataset keys and any separately reviewed legacy-file process. Retain previous snapshots and immutable originals. No automatic backfill. |

**S.T1 acceptance.** Replay all 15 buckets, matched and unmatched boundaries, next-representable values, the seven requested settings, the historical X variant, unknowns, mixed hands and FS/on-off cases. Require identical masks, order, dtypes, per-scan astronomy, tuned REST, `fsky`, FFT choices, phase, pairs, selected BBCs, contributions, stacks, final rows, noise, Stokes, axes, table identity, factors, calibration outcomes and automatic decisions within the same environment. Require byte-identical legacy FITS, including supplied export, and a card-level allowlist for the new profile. Compare the raw table bytes, numerical cards, reader velocities and masked samples exactly. Test label-only changes through viewer and archive, including label case and unknowns. Run the existing [RAW checks](../tests/regression/checks.py), [frozen products](../tests/reference/ssddr/test_calibration_products.py), [supplied compatibility](../tests/reference/ssddr/test_supplied_compatibility.py) and [programmatic tests](../tests/reference/ssddr/test_observation_reduction.py). Neither new precision tolerances nor regenerated historical references are acceptable.

**S.T2 acceptance.** Before changing numbers, obtain RT4 logs, tuning definitions, known tones or an independent trusted reduction, with epoch, sideband, uncertainty and provenance. Require representative genuine X and disputed-band observations or a documented maintainer decision about unavailable evidence. Quantify branch boundaries, signs including zero video, occupied channels, line locations, per-hand mismatch, calibration at open-band edges, velocities, residuals, stacks, fluxes, uncertainties, fitting/selection and model inputs. Compare each policy on identical inputs and frozen resource bytes. Preserve legacy discrete outcomes exactly and quantity-specific [existing tolerances](../tests/regression/checks.py#L17), including 1e−10 MHz and 1e−9 km/s. Define new approved expectations independently under a different version. The G32 discrepancy is a required test, never a reason to overwrite a golden.

**S.T3 acceptance.** Test Desktop strict/supplied and Online manual/automatic export, viewer single, bulk, matrix and physical-axis series, archive enabled and unknown lines, exact inclusive bounds ±1 Hz, optional historical restrictions, stale-policy review, flags, duplicates and separately verified mismatches. Require deterministic replay and rollback with the previous snapshot, no changes to open datasets, archived bytes or calibration selection. Any relaxation of joint scientific analysis or change to a scientific default returns to explicit scientific review.

## 9. Verification and reproduction

### Regression results

The targeted suites ran unchanged. The audit used installed dependencies and existing reference files. All executions were local. The observation golden tests, historical SSDDR boundary tests, frozen writer products, reduction kernels, calibration, metadata and grid checks passed except where explicitly listed.

| Execution | Result | Interpretation |
|---|---|---|
| SALSA selected suite, native dispatch, single BLAS thread | **329 passed, 3 failed, 2 skipped, 2 xfailed**, 112 warnings, 294.75 s | [Barycentric tests](../tests/regression/test_barycentric.py) only failures. Existing ACF divide/cast and ERFA dubious-year warnings. Expected failures are unequal pair semantics and concurrent shared-path JSON writes. Historical sibling snapshot did not include current writer in this run. |
| Two skipped `test_current_ssddr_writer_round_trip` cases, rerun with actual 1.41 source | **2 passed**, 6.26 s | Both temperature paths verified. No missing writer dependency remained. |
| Three failing astronomy tests under reference-compatible CPU dispatch | **2 passed, 1 failed**, 25 deselected, 8.53 s | The IERS age error persisted. No tolerance, astronomy setting or reference file was changed to suppress it. |
| Desktop 1.41 `tests/unit/test_reduction.py` in disposable test copy | **99 passed**, 3.32 s | Includes four known labels and unknown fallback on supplied products. |
| Online `tests/test_transitions.py` and `tests/test_archive_pilot.py` in disposable checkout-source copy with shipped YAML | **53 passed, 3 failed**, 7.93 s | The three failures are all in `test_transitions.py` and depend on old policy assumptions. |

- `test_batched_time_station_planets_and_occurrences` stopped in scalar UT1 conversion at line 66. Frozen IERS_Auto predictive values exceeded the 15-day age limit. The test includes a near-end-of-table epoch. The required local kernel and snapshots were present. This failure prevented full verification of that boundary.
- `test_multiple_blocks_preserve_occurrences` at line 113 differed at index 124 of 131, max 3.32836e−11 km/s against exact equality. `test_shapiro_conjunctions_preserve_singular_masks` at line 159 had 6/176 mask differences. Both passed under the reference CPU settings. See [prior native limitations](ssddr-migration/s6d-verification.md#L51). Passing other tests does not clear these failures.
- Online `test_bad_fields[legacy_frequencies-value27]` at line 71 expected rejection of 6668518035 Hz as a legacy value. It is now inside the configured range. `test_canonical_immutable_snapshot` at line 78 expects an absent `accepted_frequencies` key. `test_reclassify_range_legacy_and_directory_without_decoding` at line 99 expected 2 candidates and got 4. Future tests should define narrow fixtures explicitly and separately verify shipped ±16 MHz bounds.

### Commands

Run from the SALSA root in Bash using the existing environments and prepared local astronomy cache. Use one fresh `T` for each pass. The historical boundary uses only two pinned Desktop source files and the verified K fixture copied to scratch. The current Desktop writer test runs separately. The application tests run in scratch because some archive tests edit temporary policy files. The preceding failure counts are expected for the recorded environment.

<details>
<summary>Revision checks, source inventory and regression commands</summary>

```bash
D=../simpleSingleDishDataReductor
V=../rt4-simple-fits-viewer
T=$(mktemp -d)
export T TMPDIR="$T" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for repo in . "$D" "$V"; do
  git -C "$repo" status --short --branch
  git -C "$repo" rev-parse HEAD
  "$repo/.venv/bin/python" -B -c 'import sys, importlib.metadata as m
print(sys.version)
print(sorted((d.name,d.version) for d in m.distributions()))'
done
git -C "$D" describe --tags --always
git -C "$D" tag -l '*1.41*'
git -C "$D" log --oneline -G '^version =' -- pyproject.toml
git -C "$D" show 064d47c:a3s.py | sed -n '58p;394,401p'
git -C "$D" show 3dd1dc0:data/dataClass.py | sed -n '433,453p'
git -C "$D" show d1bcca4 -- '*/exports.py'
git log --all --oneline -G '2178\.595|rest_ints|_TRANSITIONS' -- '*.py'
git grep -niE 'rest|freq|frq_|molecul|[0-9]{4}\.|vlsr|vsys|bbcfr|doppl|video|grid|band|[MG]Hz|299792' -- ncu_salsa_rt4
```

```bash
export SALSA_SSDDR_ROOT="$T/pin"
mkdir -p "$SALSA_SSDDR_ROOT"/{src/simpleSingleDishDataReductor/data,tests/sample_data_k}
for file in src/simpleSingleDishDataReductor/data/{numerics,observation}.py; do
  git -C "$D" show c44cf546474b50a7046ab2fc8a2011c7e494dffd:"$file" > "$SALSA_SSDDR_ROOT/$file"
done
cp "$D/tests/sample_data_k/g111p25_20170318.tar.bz2" "$SALSA_SSDDR_ROOT/tests/sample_data_k/"
.venv/bin/python -B -m pytest -q -ra -o addopts= -p no:cacheprovider \
  tests/regression tests/reference/ssddr tests/test_raw_parser.py \
  tests/test_fits_grid_diagnostics.py tests/test_fits_file_loading.py \
  tests/test_fits_files_processing.py tests/test_scientific_contracts.py \
  tests/test_native_dataset.py tests/test_input_validation.py
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL \
  .venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short -o addopts= \
  tests/regression/test_barycentric.py -k 'batched_time or multiple_blocks or shapiro'
unset SALSA_SSDDR_ROOT
PYTHONPATH="$PWD/$D/src" .venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short \
  -o addopts= tests/test_input_validation.py::test_current_ssddr_writer_round_trip
DP="$PWD/$D/.venv/bin/python"
mkdir -p "$T/desktop/tests/unit"
cp "$D/tests/unit/test_reduction.py" "$T/desktop/tests/unit/"
cp "$D/tests/conftest.py" "$D/tests/legacy_numerics.py" "$T/desktop/tests/"
(cd "$T/desktop" && TMPDIR="$T" PYTHONPATH="$T/desktop/tests" "$DP" -B -m pytest -q -p no:cacheprovider --tb=short tests/unit/test_reduction.py > "$T/desk.log" 2>&1)
VP="$PWD/$V/.venv/bin/python"
mkdir -p "$T/view/configs"
cp -R "$V/src" "$V/tests" "$V/sample_data" "$V/pyproject.toml" "$T/view/"
cp "$V/configs/transitions.yaml" "$T/view/configs/"
(cd "$T/view" && TMPDIR="$T" PYTHONPATH="$T/view/src" RT4_ARCHIVE_TRANSITIONS_FILE="$T/view/configs/transitions.yaml" "$VP" -B -m pytest -q -p no:cacheprovider --tb=short tests/test_transitions.py tests/test_archive_pilot.py > "$T/rt4.log" 2>&1)
cat "$T/desk.log" "$T/rt4.log"
```

</details>

<details>
<summary>Distinct RAW declarations and streaming archive header census</summary>

```bash
PYTHONPATH="$V/src" "$V/.venv/bin/python" -B - "$V/configs/transitions.yaml" <<'PY'
from collections import Counter
import os, sys, tarfile, hashlib, subprocess
from pathlib import Path
from fitsio import FITS
from rt4_simple_fits_viewer.transitions import load_registry
reg = load_registry(sys.argv[1])
print(reg.digest)
seen, raw, counts, issues = set(), Counter(), Counter(), Counter()
for repo in ('.','../simpleSingleDishDataReductor','../rt4-simple-fits-viewer'):
    for path in subprocess.check_output(['git','-C',repo,'ls-files','*.tar.bz2'],text=True).splitlines():
        p = Path(repo)/path
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        with tarfile.open(p) as tf:
            for m in tf:
                if m.isfile():
                    with tf.extractfile(m) as f:
                        rows = [f.readline().decode().split() for _ in range(16)]
                    assert rows[8][0] == 'REST'
                    raw.update(rows[8][1:])
print(len(seen),raw)
for parent, dirs, names in os.walk('/home/michu/Data/metvar_archive/fits_sources',followlinks=False):
    for name in names:
        p = Path(parent)/name
        if p.is_symlink() or p.suffix.lower() != '.fits' or not p.is_file():
            continue
        with FITS(str(p),mode='r') as hdus:
            h = dict(hdus[1].read_header())
        keys = 'MOLECULE FREQ RESTFRQ RESTFREQ FREQ1 FREQ2 GRIDMATCH FRQ_RANG DOPP_VTO'
        counts[p.parent.name,*(h.get(k) for k in keys.split())] += 1
        issues.update(reg.issues(h,p.parent.name))
print(sum(counts.values()),counts,issues)
PY
```

</details>

<details>
<summary>Reproduce the genuine RAW comparison and synthetic sensitivity tests</summary>

This compact replay uses explicit mismatch permission to serialize the diagnostic cases. Remove the third `ReductionPlan` argument to exercise the default rejection on unequal settings. The private calls are for this pinned audit only.

```bash
PYTHONPATH="$PWD" .venv/bin/python -B - "$T" <<'PY'
from pathlib import Path
import copy, math, sys, tarfile
import numpy as np
from astropy.io import fits
from tests.regression.environment import reference_astronomy, load_manifest
from ncu_salsa_rt4 import ScanSet, FitsSpectrum
from ncu_salsa_rt4.scan import Scan
from ncu_salsa_rt4.programmatic import (ScanBaseline, ScanDecision, FinalDecision,
    PolarizationPlan, ReductionPlan, reduce_observation)
from ncu_salsa_rt4.calibration import no_calibration
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
out = Path(sys.argv[1])/'products'
out.mkdir()
class Control(ScanSet):
    def read_scans_from_filenames(self, paths):
        scans = super().read_scans_from_filenames(paths)
        for scan in scans:
            scan.template_restfreqs = []
        return scans
def product(raw, name):
    ids = tuple(range(len(raw.mergedScans)))
    b = ScanBaseline(1, ((1,4096),), .01)
    def hand(slot):
        return PolarizationPlan(slot, tuple(ScanDecision(i,b) for i in ids),
                                ids, FinalDecision(None), no_calibration())
    p = reduce_observation(raw, ReductionPlan(hand(3), hand(2), True)).product
    path = out/(name+'.fits')
    write_reduced_fits(p,path,producer_release='audit')
    rec = FitsSpectrum(str(path)).to_record()
    h = fits.getheader(path,1)
    assert h['FREQ'] == h['FREQ1'] == h['RESTFRQ']
    s = raw.scans[0]
    print(name, s.rest[2], s.Vdop, s.fsky[2], s.kanalf[2], s.fc[2],
          h['FREQ'], h['FREQ2'], h['MOLECULE'], h['GRIDMATCH'], h['FRQ_MID'])
    return (s.fc[2],s.spectr_bbc_final[2]/1000,raw.mergedScans[0].pols[2],
            p.lhc.spectrum.samples,rec.samples('LHC'),rec.velocity,rec.samples('RHC'))
def compare(a,b):
    print('delta fc, max scan/pair/working/read L/axis/read R',
          a[0]-b[0],*[np.max(np.abs(x-y)) for x,y in zip(a[1:],b[1:])])
base = Path('tests/data/archives')
g30 = base/'g30p398_20160517.tar.bz2'
k = Path('../simpleSingleDishDataReductor/tests/sample_data_k/g111p25_20170318.tar.bz2')
with reference_astronomy(load_manifest()):
    for name,path in [('g30',g30),('g32',base/'g32p74_20260226.tar.bz2'),('g111',k)]:
        raw = ScanSet(str(path),on_off=path==k)
        if path == g30:
            ref = raw
        compare(product(raw,name),product(Control(str(path),on_off=path==k),name+'ctrl'))
with tarfile.open(g30) as tf:
    blocks = [tf.extractfile(m).read().decode().splitlines(True) for m in tf.getmembers()[:4]]
def probe(name, r, anchor, control=False):
    raw = copy.copy(ref)
    raw.scans = []
    for i,block in enumerate(blocks):
        lines = block.copy()
        values = r(i) if callable(r) else [r]*4
        lines[8] = 'REST '+' '.join(map(str,values))+'\n'
        lo = 5900+(anchor-6668.518)*(1-(98.2-ref.scans[0].Vdop)/299792.458)
        lines[14] = f'LO {lo} -1 5900 -1\n'
        f = out/'probe.dat'
        f.write_text(''.join(lines))
        s = Scan(str(f))
        np.testing.assert_array_equal(s.rest, np.asarray(values,float))
        if control:
            s.template_restfreqs = []
        old = ref.scans[i]
        raw.scans.append(raw._process_single_scan(s,(old.lsrvel,old.baryvel),
                         raw.latitude_deg,raw.longitude_deg,raw.height_m_asl,False,i))
    raw.noOfScans = 4
    raw.mjd = np.mean([s.mjd for s in raw.scans])
    raw.mergedScans = raw.merge_scans(raw.scans)
    return product(raw,name)
for i,r in enumerate(ref.scans[0].template_restfreqs):
    compare(probe(f'near{i}',r+.0001,r),probe(f'nom{i}',r,r))
    s = Scan(str(out/'probe.dat'))
    j = int(r)
    for v in [math.nextafter(j,-math.inf),float(j),math.nextafter(j+1,-math.inf),float(j+1)]:
        s.rest[:] = v
        s._Scan__match_rest_frequencies()
        assert np.all(s.rest == next((t for t in s.template_restfreqs if int(t)==int(v)),v))
m = 6668.518
for i,r in enumerate([6667.999999,6668.,6668.518001,6668.518070,math.nextafter(m,math.inf),
                      float(np.float32(m)),6668.75,6668.999999,6669.,'6668.5180000000001']):
    compare(probe(f'm{i}',r,m),probe(f'mc{i}',r,m,True))
for r,t in [(6035.092001,6035.092),(2178.596,2178.595),(8888.125,8888.125)]:
    compare(probe(str(r),r,t),probe(str(r)+'ctrl',r,t,True))
for name,t,values in [('x',12178.595,[12178.59473,12178.596]),
                      ('k',22235.08,[22235.081,math.nextafter(22235.08,math.inf)])]:
    nominal = probe(name,t,t)
    for i,r in enumerate(values):
        compare(probe(name+str(i),r,t),nominal)
mixed = lambda i: [m,6668.51807,m,m]
compare(probe('mixed',mixed,m),probe('mixedctrl',mixed,m,True))
probe('split',lambda i: [m,6669.,m,m],m)
probe('reverse',lambda i: [m,m,6669.,m],m)
probe('drift',lambda i: [6669. if i else m]*4,m)
PY
```

</details>

<details>
<summary>Reproduce review of the X product with and without a single label change</summary>

Run after the RAW replay. Both the synthetic archive and the staged products are created under `T`. The earlier epoch is deliberately synthetic. This stops at classification.

```bash
export RT4_ARCHIVE_TRANSITIONS_FILE="$PWD/$V/configs/transitions.yaml"
PYTHONPATH="$V/src" "$V/.venv/bin/python" -B - "$T" <<'PY'
from pathlib import Path
import tempfile,sys
from zipfile import ZipFile
from astropy.io import fits
from rt4_simple_fits_viewer.archive_live import LiveArchive,refresh
from rt4_simple_fits_viewer.archive_matching import Inventory
from rt4_simple_fits_viewer.archive_staging import validate
from rt4_simple_fits_viewer.archive_pilot import dataset_id
t=Path(sys.argv[1])
p=t/'products'
tmp=Path(tempfile.mkdtemp(dir=t))
root,index=tmp/'input',tmp/'index.zip'
band=root/'30.398-0.296'/'x_band'
band.mkdir(parents=True)
canonical='CH3OH 12178'
def copy(path,**values):
    with fits.open(p/'x.fits',memmap=False) as data:
        data[1].header.update(values)
        data.writeto(path)
copy(band/'prior.fits',MOLECULE=canonical,TIME='2015-05-17T23:32:57',**{'DATE-OBS':'2015-05-17T23:32:57'})
copy(tmp/'label.fits',MOLECULE=canonical)
print(refresh(root,index)['candidate_files'])
key=dataset_id(fits.getheader(p/'x.fits',1)['OBJECT'],canonical)
archive=LiveArchive(root,index,[key])
(choices,_),version=archive.snapshot(versioned=True)
with ZipFile(index) as z:inv=Inventory(archive,choices,version,z)
for f in [p/'x.fits',tmp/'label.fits',p/'split.fits',p/'nom6.fits',p/'8888.125.fits']:
    with f.open('rb') as h: row,_=validate(tmp/('staged'+f.name),'probe.fits',h,f.stat().st_size)
    rec=inv.classify({'case':row},{})[0][0]
    print(f.name,rec['status'],rec['reasons'],row.get('spectral_sha256'))
PY
```

</details>

<details>
<summary>Compare direct writer paths independently of RAW normalization</summary>

```bash
cat > "$T/direct.py" <<'PY'
from types import SimpleNamespace
import sys,tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from ncu_salsa_rt4 import FitsSpectrum
from ncu_salsa_rt4.reduction import reduction_grid
from ncu_salsa_rt4.reduced_product import ProductObservation,ProductPolarization,ReducedProduct
from ncu_salsa_rt4.calibration import apply_calibration,no_calibration,UnscaledSpectrum
from ncu_salsa_rt4.reduced_fits import write_reduced_fits
mode=sys.argv[1]
if mode=='D':
    from simpleSingleDishDataReductor.data.exports import write_fits
if mode=='W':
    from rt4_simple_fits_viewer.ssddr.archive import write_product
tmp=Path(tempfile.mkdtemp(dir=sys.argv[2]))
rows=[np.linspace(-1,1,2048),np.linspace(1,-1,2048)]
for i,r in enumerate([6030.747,6035.092,6668.518,6668.51807,12178.595,12178.59473,22235.08,2178.595,8888.125,np.nextafter(6668.518,np.inf)]):
    path=tmp/f'test{i}.fits'
    g=reduction_grid(r,4.,98.2,4096,on_off=False)
    if mode=='D':
        scan=SimpleNamespace(rest=[r]*2,vlsr=[98.2]*2,bbcnr=[1,2],sourcename='probe',
           isotime='2020-01-01T00:00:00',rah=1,ram=2,ras=3,decd=4,decm=5,decs=6,AZ=1.,EL=2.,tsys=[10000.]*2)
        write_fits(SimpleNamespace(scans=[scan],mjd=58849.),rows,(1,2),[g.frequency_mhz]*2,[g.velocity_kms]*2,
                   {'LHC':None,'RHC':None},True,destination=path)
    else:
        def make(j):
            spectrum=apply_calibration(UnscaledSpectrum(rows[j],amplitude_unit='K'),no_calibration())
            return ProductPolarization(spectrum,g,bbc_slot=j+1,systemic_kms=98.2)
        p=ReducedProduct(ProductObservation('probe',58849.,'2020-01-01T00:00:00',(1,2,3),(4,5,6),1.,2.),make(0),make(1))
        if mode=='W':write_product(p,path,'audit')
        else:write_reduced_fits(p,path,producer_release='audit')
    h=fits.getheader(path,1)
    s=FitsSpectrum(str(path))
    err=np.max(np.abs(s.velocity_table-g.velocity_kms))
    assert np.array_equal(s.lhc_tab[25:-25],rows[0][25:-25].astype('f4'))
    print(mode,str(float(r)),h['MOLECULE'],h['FREQ'],s._rest_frequency_hz,err)
PY
PYTHONPATH="$PWD" .venv/bin/python -B "$T/direct.py" S "$T"
PYTHONPATH="$D/src" "$D/.venv/bin/python" -B "$T/direct.py" D "$T"
PYTHONPATH="$V/src" "$V/.venv/bin/python" -B "$T/direct.py" W "$T"
```

</details>

For the single-card controls, use `fits.open(path, mode="readonly", memmap=False)` on the nominal M replay output `nom5.fits`. Change only the specified in-memory HDU 1 card(s), write each to a new scratch filename with `hdus.writeto`, and compare `FitsSpectrum.velocity_table` and `i_tab` before and after. Run `archive_staging.validate` as above and `load_registry().issues(row["header"])` separately. For viewer cases call `datasets.load_dataset` with scratch paths and compare `api.services.physical_series(dataset)` with `matrix_data(dataset, "I")`. For the factor probe, use `parse_calibration_snapshot(supplied_snapshot())` from [the calibration test setup](../tests/reference/ssddr/test_calibration_products.py#L37), `table_calibration` with each listed MHz setting, each hand, G30 mean MJD and `use_nearest=True`. These steps require no production modifications.

## 10. Questions for the scientific maintainer

1. Is there a hardware log, line list, earlier program or genuine 2.178 GHz observation explaining `2178.595`? Was `12178.595` intended, and should the original bucket remain available for replay?
2. Which rest settings and references are authoritative for each observing era? Specifically, what do 6668.518, 6668.518070, 6668.519, 12178.594730 and 12178.595 mean in the instrument and reduction records?
3. Should an approved exact X metadata label be opt-in first? Which aliases, if any, can be identified without a producer, epoch or hand-specific declaration? Is there evidence for any nonzero identification tolerance?
4. What independent standard should decide whether the integer-MHz replacement is retained, changed or bypassed? Which sidebands, scan phases and calibration products must that validation cover?
5. When hands or successive scans disagree, what warning, shared label or admission behavior is appropriate? Should both original REST tokens and per-hand decisions be preserved in a sidecar, a new FITS profile or both?
6. Should the archive separately enable the two exOH lines, and who can review the 481 contradictory X headers against original logs? What should downstream joint analysis do with otherwise admitted but incompatible settings?

**Stopping point.** This report authorizes no scientific correction, archive mutation or metadata migration.
