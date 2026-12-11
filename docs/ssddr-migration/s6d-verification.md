# S.6D complete reduction verification

SALSA entered at `1fb2adc68bf75a776f349129cbafa3ffd378a126`. SSDDR was clean at the unchanged frozen reference `421f70b80b619b5427fa7eeb2994cce332c99934`. Both matched their local `origin/main` refs. The independent execution ran the frozen SSDDR scientific code with RAW pin `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, the pinned barycorrpy fork and checksum-verified archives and astronomy resources. It replayed frozen decisions without model inference. The candidate prepared the same three archives with current SALSA, and admitted the original deterministic synthetic input at the paired-observation boundary. Its executable verifier loaded no SSDDR, Qt or ONNX modules. [Source and fixture manifest](../../tests/reference/ssddr/manifest.json) · [Independent replay protocol](baseline.md) · [Complete verifier](../../tests/reference/ssddr/verify_observation_reduction.py)

## Complete workflows

| Case | Exact historical array entries | Separate V v2 samples | Reference-compatible FITS |
|---|---:|---:|---|
| FS endpoint, 30 raw scans | 347 | 2,048 | One byte in `DOPP_VSU` |
| FS interpolated, 20 raw scans | 237 | 2,048 | One byte in `DOPP_VSU` |
| On-off manual, 40 raw scans | 415 | 4,096 | One byte in `DOPP_VSU` |
| FS saved automatic decisions | 473 | 2,048 | One byte in `DOPP_VSU` |
| Short mismatched synthetic input | 159 | 64 | Byte-identical |
| **Total** | **1,631** | **10,304** | **All five circular payloads exact** |

Exact entries cover RAW handoff, archive order, pair identity and epochs, Tsys and observation diagnostics, grids, masks, fit support and coefficients, evaluated baselines, edited and folded/unfolded rows, accepted membership, ordered means, final unscaled and calibrated rows, diagnostics and historical I. The total includes ten equal-weight arrays derived by the verifier from accepted membership and the documented equal-mean contract. Calibration factors, modes, per-pol bracket and resource provenance also matched. Working V matched one half of the frozen historical V bit-for-bit across all 10,304 channels.

The independent historical replay matched all **1,703** array fingerprints, six metadata records and five reference FITS files. The complete observation comparison accounts for the remaining entries as 32 saved application model-label arrays, 31 boundary-fixture arrays covered by the dedicated kernel and calibration tests, five historical V arrays checked against the authorized normalization, and four historical RAW LSR arrays compared with the established 1e−9 km/s tolerance. The largest observed RAW difference was 1.42e−14 km/s. The four observational RAW warning sequences matched those of the independent reference.

## FITS and reader handoff

The four reference-compatible real-observation files differed by one byte each, confined to a digit in the scientific `DOPP_VSU` metadata card. The phase S.5B J2000 dot projection in current RAW produces these last-bit differences against the pinned reader's per-epoch trigonometric projection. They were already present at the S.6A RAW handoff. No additional science, serialization, or volatile metadata difference was observed. The verifier checks the card against the actual first raw scan values on both sides, the existing scientific tolerance and exact equality of every byte outside the card. The other typed cards and comments, table layout, both reversed Float32 columns and padding matched exactly. The synthetic product, with unavailable LSR metadata, matched completely.

| File | Current `DOPP_VSU`, km/s | Frozen `DOPP_VSU`, km/s |
|---|---:|---:|
| FS endpoint and FS saved decisions | 16.569609441183502 | 16.569609441183506 |
| FS interpolated | 11.192448359715973 | 11.192448359715975 |
| On-off manual | 10.447265452865247 | 10.447265452865244 |

Native dispatch separately matched all 1,631 applicable arrays and authorized V against the independently replayed native SSDDR source, plus the same bounded RAW LSR checks. The native FS interpolated file and synthetic file matched completely. Each of the other three native files had the same one-byte LSR difference. The known dispatch-dependent polynomial rounding remains visible when comparing native SSDDR results to the historical reference-compatible run. It does not affect the matched-dispatch result.

Readback through `SpectralDataset.from_fits` and `NativeSpectrum.from_fits` preserved exact circular and I/V samples, velocity, reader RMS, masked edges, temperatures, units and header cards apart from the same LSR value. The reported LSR term is informational to the reader's reconstruction, which uses `VSYS+DOPP_VTO`. The S.6C controlled writer gates using the frozen scientific inputs still reproduced all five complete files byte-for-byte, with a second matched-native run against the native source. [S.6C equivalence](s6c-verification.md)

## Incremental and lifecycle evidence

Thirteen focused cases exercise loaded RAW and prepared inputs, sequential composition, one-pair replacement, membership/order changes, final fit edits, independent table and manual factors, recalibration and explicit uncalibrated output. They compare with fresh complete execution for the same decisions. Spies verify that scan edits fit one pair, stack and final edits skip unrelated fitting, calibration reuses immutable unscaled rows, and writing does not rerun numerical reduction. The example module runs from the test suite. Edge cases cover empty and single stacks, invalid and cross-observation/BBC IDs, duplicated membership, grid mismatch admission, bad fit/support, absent and invalid calibration, uncalibrated 22 GHz, partial-write recovery, cancellation before each supported stage and independent simultaneous contexts. Releasing the RAW view and intermediate traces leaves the product usable. [Focused tests](../../tests/reference/ssddr/test_observation_reduction.py)

## Regression matrix

| Run | Outcome |
|---|---|
| Current SALSA, reference-compatible and native dispatch separately | 398 passed, two established RAW xfails, 48 warnings per run. Includes 13 S.6D cases and the S.6A–S.6C suite. |
| Frozen SALSA historical suite, reference-compatible | 88 passed, 106 warnings. |
| Frozen SALSA historical suite, native | 86 passed and the two established exact barycentric failures, 106 warnings. The archived control reproduced both. |
| Historical and supplemental arrays | All 868 historical arrays, 16 native observation occurrences, 632 supplemental FITS occurrences, 570 spectral fingerprints and 17 process-ingestion cases preserved. |
| Desktop and time series | 36,578 S.3 equal-input comparison values, zero difference. All 18 S.4 typed/export cases, 126 pinned reference tables and prior S.5F fingerprints matched. |
| Scientific serialization and lifecycle | All 132 S.5G exact export configurations preserved. Nine focused streaming tests and existing lifecycle tests passed. |
| Independent SSDDR with pinned RAW | 382 passed, one PowerShell-dependent skip, 162 warnings. Ran the full independent app suite including offscreen Qt and headless workflows. |
| Online scoped compatibility | 42 analysis, binary and viewer tests passed. |

The expected RAW failures concern archive pair admission and concurrent shared-path JSON writes. Existing ACF, ERFA and SSDDR Astropy setup warnings persisted. No new regression was found. The two native astronomy failures remain the [deferred Shapiro validation](deferred-research.md). Earlier ignored original S.2–S.5E captures were already unavailable at S.5H. The tracked references and verified later replays retain the coverage recorded in S.6C. No cross-architecture accuracy claim is made.

## Lightweight latency and allocation check

Fedora 44 x86-64 on the i5-11400F host, CPython 3.12.16, NumPy 2.4.2, Astropy 7.2.0 and fitsio 1.4.2. Warm independent SSDDR and SALSA processes used the same saved scientific plans, resource bytes, single native numerical thread and reference-compatible dispatch. Times are median milliseconds. Peaks are traced Python/NumPy allocation per warmed operation and exclude prepared inputs when reused. They do not model process RSS. Repeated RAW-to-FITS writes include creating and removing the timed output.

| Complete or reused workflow | FS SSDDR → SALSA ms | On-off SSDDR → SALSA ms | FS / on-off SALSA peak MiB |
|---|---:|---:|---:|
| Compact RAW scan load | 354.35 → 270.99 | 697.95 → 525.78 | 5.25 / 10.46 |
| Complete RAW to FITS | 373.62 → 283.46 | 717.84 → 538.12 | 5.97 / 11.89 |
| Reuse already reduced RAW or prepared view, finish product | 6.76 → 5.45 | 10.75 → 8.93 | 0.57 / 1.15 |
| Reuse prepared view with full SALSA traces | — / 5.48 | — / 9.09 | 1.98 / 3.95 |
| Refit one scan, restack and rebuild product with SALSA | — / 0.60 | — / 0.59 | 0.20 / 0.47 |

| SALSA component | FS ms | On-off ms | FS / on-off peak KiB |
|---|---:|---:|---:|
| Prepare loaded observation | 0.305 | 0.489 | 199 / 395 |
| Individual scan with fit trace | 0.211 | 0.194 | 200 / 195 |
| All scan operations with traces | 4.561 | 7.905 | 1,943 / 3,483 |
| One ordered stack | 0.037 | 0.086 | 115 / 452 |
| One final baseline and trace | 0.198 | 0.210 | 133 / 165 |
| One calibration decision and product polarization | 0.059 | 0.043 | 34 / 65 |
| Construct paired product | 0.032 | 0.039 | 65 / 129 |
| FITS write | 4.896 | 4.436 | 154 / 163 |

The established RAW implementation difference dominates the full-path timing difference. SSDDR's complete control also retains review state and includes application publication. The reused control restores original borrowed pair rows before rebuilding its isolated app review. The compared SALSA compact path borrows prepared rows and keeps its working product only. The optional prepared view retains about 156 KiB and 309 KiB respectively, while the existing pair arrays span 1.25 MiB and 2.50 MiB and are shared. Compact reused reduction peaks at about 0.57/1.15 MiB versus 0.84/2.02 MiB for the legacy control. It retains about 103/199 KiB for the resulting scientific product and scoped allocations, compared with about 1.92/3.68 MiB for SALSA's optional full traces. Replacing a single scan reduced the median scientific recomputation to about 0.60 ms in both supplied plans. These measurements exercise the library path and established optional reuse without changing any scientific algorithm. [Local measured samples](../../build/s6d/measurements/)

## Reproduce the complete gate

Use the S.6A independent replay protocol and save the complete reference to a new directory. Pass the verified local DE430 and the archive directory from the SSDDR source pin. Apply the reference-compatible dispatch only to the scoped historical runs. The same candidate command with matched native dispatch takes the independent native replay.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL PYTHONPATH="$PWD" \
  .venv/bin/python -B tests/reference/ssddr/verify_observation_reduction.py \
  --ssddr-archives /path/to/archived-ssddr --de430 /path/to/verified/de430.bsp \
  --replay build/s6d/reference-replay --output build/s6d/verified-observations
```

Local reports, disposable source runs, candidate products and checks are under `build/s6d/`. [Public operation and ownership contract](programmatic.md) · [Application integration plan](s6e-integration.md)
