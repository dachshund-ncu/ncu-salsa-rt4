# S.6C independent verification

SALSA entered at `19a66109028fed21f73471674c765d69b35cbaf9` and SSDDR at `421f70b80b619b5427fa7eeb2994cce332c99934`. Both `main` working trees were clean and matched their local `origin/main` refs. SSDDR matches the S.6B source exactly. Its executable reference used historical SALSA RAW `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, the pinned barycorrpy fork and checksum-verified local astronomy and calibration resources. The disposable independent execution used the frozen SSDDR scientific code and saved decisions. [Reference manifest](../../tests/reference/ssddr/manifest.json) · [Replay protocol](baseline.md)

## Calibration coverage

| Independent evidence | Outcome |
|---|---|
| `boundaries` reference | Six exact arrays of effective epochs and six exact arrays of factors for CALTAB_M, CALTAB_X and the duplicate-epoch/unequal-coverage synthetic pair. Thirty evaluations across six supplied query sets compared in six exact output arrays. Exact hits, brackets, explicit lower and upper endpoints and strict out-of-range behavior were exercised. |
| Real products | CALTAB_M explicit endpoint factors 14.90271095610358 and 16.449729466419953 Jy/K. In-range factors 14.8946743899715 and 12.660855124954951 Jy/K. On-off manual factors 1.15 and 1.35 Jy/K. Per-pol resources, generation, checksum, MJD, coverage and epoch brackets matched the recorded provenance. |
| Numerical outputs from five frozen final pairs | Ten exact `final.calibrated_or_original` rows, ten final RMS and ten final SNR scalars, and five exact `final.stokes_i` arrays. Comparisons start with the ten frozen `final.unscaled` rows. The five working V arrays, 10,304 samples, match one half of the frozen historical V bit-for-bit. |
| Rejections and recovery | Eleven independent calibration failure cases reproduced by category and failure condition, with zero new warnings. Supplemental tests cover snapshot affiliation/checksum/coverage, frequency endpoints, ambiguous or absent resources, readonly samples, manual-factor errors and overflow, reapplication, optional metadata, output collision and write failure recovery. |
| No calibration at 22 GHz | The real on-off observation's saved unscaled rows were written with explicit resource-unavailable decisions. Samples remained unscaled, `TUNIT1/2` were K, and each `CALMETH` was `NONE` with undefined coefficient and no table provenance. The source and first-scan metadata survived readback. |

These S.6C comparisons cover 53 historical output array entries or scalars and the five separately authorized V arrays. Some quantities, including final diagnostics, also appeared in S.6B verification. The supplied query arrays, RAW metadata, native grids and unscaled final rows are inputs here. The full independent replay matched all **1,703 historical array fingerprints**, six metadata records and five historical FITS files. S.6B's operation-by-operation replay separately matched **1,541** applicable arrays and seven failure paths under both reference and matched native dispatch. Complete reduction orchestration is an S.6D acceptance gate. [S.6C tests](../../tests/reference/ssddr/test_calibration_products.py) · [S.6B verifier](../../tests/reference/ssddr/verify_kernels.py)

## Scientific FITS equivalence

| Product | Channels | State | Reference-compatible bytes | Matched native SSDDR bytes |
|---|---:|---|---:|---|
| `fs-endpoint` | 2,048 | CALTAB_M explicit endpoint | 28,800 exact | Exact |
| `fs-interpolated` | 2,048 | CALTAB_M in-range | 28,800 exact | Exact |
| `onoff-manual` | 4,096 | Independent manual factors | 43,200 exact | Exact |
| `fs-automatic` | 2,048 | Uncalibrated, effective model decisions replayed | 25,920 exact | Exact |
| `synthetic-short` | 64 | Uncalibrated, explicitly mismatched grids | 11,520 exact | Exact |

Writer inputs were reconstructed from the independent effective decisions and the frozen raw settings, grid and unscaled arrays. Coordinates, source and timestamp metadata available only as recorded cards were supplied from those records. The verifier compared every typed header card, in order with comments, both HDU types and layouts, column definitions, finite masks, lane ordering and reversed Float32 sample bits. Every file matched completely, including padding and the explicit historical producer release 1.30. There were no scientific metadata, serialization-only or volatile metadata differences in the controlled comparison. `VERSION` remains an explicit input and the original format emits no generation-time card.

Readback held bitwise for the original and new files through `FitsSpectrum`, `NativeSpectrum.from_fits`, `SpectralDataset.from_fits`, and the writable spectrum and cube adapters. Comparisons included both circular rows, I, V, native velocity, edge zeros, RMS, system temperatures, unit declarations, typed metadata and calibration cards. The separate comparison against the working velocity grid used the existing 1e−9 km/s acceptance. Analytical positive, negative and equal circular cases checked (R − L)/2 after Float32 conversion and reader masking. [FITS verifier](../../tests/reference/ssddr/verify_calibration_products.py) · [Original products and hashes](../../tests/reference/ssddr/manifest.json)

### Dispatch comparison

Under matched native dispatch, all five new files matched the independently executed native SSDDR files byte-for-byte, with corresponding final science comparisons passing. Comparing the independent native and historical reference dispatch runs to one another, 622 arrays differed in bits and none differed in finite or signed-zero classifications. The largest unscaled difference was 2.98e−9 K in the saved factory-decision case. That case was the sole FITS payload difference across dispatches. Native execution changed 1,288 of its Pol 1 Float32 samples by at most 1.49e−8 K and 92 Pol 2 samples by at most 1.86e−9 K. Every header card matched across dispatches. The difference already occurs in SSDDR's own least-squares reduction and is reproduced by SALSA under matched settings. Cross-architecture reproducibility remains unmeasured.

## Warm operation measurements

Fedora 44 x86-64, i5-11400F, CPython 3.12.16, NumPy 2.4.2, Astropy 7.2.0 and fitsio 1.4.2. Both groups ran in one process with a single native numerical thread and reference-compatible dispatch. Times are medians and p95 from 120 alternating warm calls per implementation, measured without tracing. Peak is the operation's traced allocation, including the returned result, using warmed Python/NumPy tracemalloc. It does not estimate full process RSS. Fixtures were prepared outside the timing.

| Operation | SSDDR → SALSA median µs | SSDDR → SALSA p95 µs | SSDDR → SALSA peak bytes |
|---|---:|---:|---:|
| Parse the four supplied curves and validate snapshot | 2,328 → 2,334 | 2,428 → 2,448 | 319,962 → 336,244 |
| Select and calculate both factors with provenance | 16.97 → 19.69 | 21.26 → 22.43 | 34,416 → 34,416 |
| Apply both factors, 2 × 2,048 channels | 10.95 → 14.53 | 12.90 → 16.39 | 37,378 → 50,938 |
| Construct working pair and diagnostics | 47.16 → 92.01 | 49.72 → 100.79 | 50,320 → 68,250 |
| Write 28,800-byte FITS and remove output | 5,576 → 4,989 | 5,893 → 5,275 | 227,421 → 157,295 |
| Read frozen/generated FITS into native record | 1,635 → 1,632 | 1,702 → 1,757 | 145,715 → 145,715 |

The control computes combined spectra and diagnostics on already-held working arrays. SALSA additionally validates grids and captures typed immutable row, grid and Stokes metadata. The added cost was about 45 µs. The write comparison includes SSDDR staging/publication and SALSA's direct exclusive write. The two read samples use byte-identical independently generated files and the same SALSA reader. These are warm operation measurements on a single case. [Raw timing and traced allocation results](../../build/s6c/measurements/matched.json)

## Regression matrix

| Run | Outcome |
|---|---|
| Current SALSA, reference-compatible and native dispatch separately | 385 passed, 2 established RAW xfails, 48 warnings per run. Includes 27 new S.6C cases and prior S.6A/S.6B tests. |
| Historical SALSA suite, reference-compatible dispatch | 88 passed, 106 warnings. |
| Historical SALSA suite, native dispatch | 86 passed and 2 established failures, 106 warnings. The archived control reproduced the multi-block exact barycentric and synthetic Shapiro mask failures. |
| Historical arrays and native observations | 868 historical arrays and 16 native observation occurrences matched the archived control and S.5F history. |
| Supplemental FITS, spectral and ingestion | 632 supplemental FITS occurrences and 570 spectral fingerprints matched exactly. The regular verification covered the 17 process-ingestion cases. |
| Desktop and time series | 36,578 S.3 equal-input comparison values, zero difference. All 18 S.4 typed/export cases and 126 pinned Desktop tables, plus S.5F fingerprints, matched the recorded controls. |
| Scientific serialization and resource ownership | 132 exact S.5G export configurations, nine dedicated streaming tests and all current lifecycle tests passed. |
| Independent full SSDDR unit/integration suite, pinned RAW dependency | 382 passed, one skipped, 162 warnings. The skipped fixture requires PowerShell 7. The offscreen Qt, programmatic and manual paths ran on the disposable reference tree. |
| Online scoped compatibility | 42 analysis, binary and viewer tests passed. |

The expected failures concern semantic RAW pairing and concurrent shared-path JSON writes. Existing optimized ACF and ERFA boundary warnings persist. SSDDR also emits existing test-environment Astropy warnings. The two native barycentric failures remain the separately tracked [deferred validation](deferred-research.md). Earlier ignored original S.2–S.5E captures were already unavailable at S.5H. The preserved tracked references and verified later replays were used as recorded in S.6B. Independent scientific calibration truth for endpoints and added observing bands, and cross-architecture numerical validation, remain outside this behavioral verification.

## Repeat the product gates

Use the S.6A replay protocol for the pinned, network-independent SSDDR execution. Apply the reference-compatible environment only to the scoped historical commands. Local outputs and detailed regression, replay and measurement records are under `build/s6c/`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL \
  .venv/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider tests/reference/ssddr
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL PYTHONPATH="$PWD" \
  .venv/bin/python -B tests/reference/ssddr/verify_calibration_products.py --output build/s6c/verified-fits
PYTHONPATH="$PWD" .venv/bin/python -B tests/reference/ssddr/verify_calibration_products.py \
  --replay build/s6c/reference-native --output build/s6c/verified-native-fits
```
