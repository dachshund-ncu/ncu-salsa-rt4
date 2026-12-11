# S.6B verification and measurements

## SSDDR revision and independence

The inspected SSDDR checkout is clean on `main` at `421f70b80b619b5427fa7eeb2994cce332c99934`. Its local `origin/main` and the GitHub `main` query resolve to the same SHA. GitHub reports zero commits ahead or behind the frozen S.6A source. The remote-tracking ref now includes the previously local commits. Latest local release tag is `v1.30` at `11a901936af2901e91baa877381b234e0df34176`. There is no source delta on the inspected branch in numerical algorithms, defaults, decisions, calibration, FITS writing, application/GUI logic or packaging. Keep `421f70b80b619b5427fa7eeb2994cce332c99934` as the proposed origin of the later `salsa-backend-migration` branch, subject to approval. [GitHub main commit](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/commit/421f70b80b619b5427fa7eeb2994cce332c99934)

The frozen app is replayed with RAW pin `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, the existing independent barycorrpy fork and resource/fixture checksums. The replay uses S.6A effective plans and loads no new SALSA reduction kernel. No replacement reference is necessary for the inspected SSDDR tree.

## Independent numerical comparison

| Reference case | Exact historical array fingerprints matched by new kernels | V samples separately compared to authorized v2 |
|---|---:|---:|
| FS endpoint, 30 raw scans | 327 | 2,048 |
| FS interpolated, 20 raw scans | 217 | 2,048 |
| On-off with manual factors, 40 raw scans | 395 | 4,096 |
| FS saved factory decisions | 455 | 2,048 |
| Short mismatched synthetic input | 142 | 64 |
| Mask, interpolation and estimator boundaries | 5 | — |
| **Total** | **1,541** | **10,304** |

All verified values match exact historical shape, dtype byte order, masks, and array bits in reference dispatch. The harness uses full paired inputs from independently recreated SSDDR artifacts to apply each saved scan decision, check baseline diagnostics and contributed residuals, stack in the recorded order, and compare the final edits. Grid comparisons use the existing 1e-9 acceptance rule and matched the reference diagnostics. Seven recorded validation failures also match their historical exception type, message and warning sequence. The two shorter stored-reference layers serve as independent input integrity and ordinary test coverage. [Harness](../../tests/reference/ssddr/verify_kernels.py) · [Baseline source](baseline.md)

The other 162 fingerprint entries comprise 73 RAW and auxiliary observation input/diagnostic arrays, 20 caller-supplied membership/weight bookkeeping arrays, 32 saved model-label arrays, 30 calibration inputs or products, five historical V arrays and two synthetic boundary inputs. Those entries are not output guarantees of the migrated kernels. The complete independent replay preserves all 1,703 entries, the six metadata records and all five FITS files byte-for-byte in the reference configuration. The new V implementation is checked against separate analytical cases and exactly one half of the frozen working V on these real and synthetic inputs. [Historical replay checker](../../tests/reference/ssddr/check_replay.py) · [Authorized correction details](polarization.md)

### Native-dispatch comparison

An independent SSDDR replay under host-native NumPy/OpenBLAS shows polynomial output changes before involvement of the migrated code. The resulting matched-native kernel comparison also matches all 1,541 applicable fingerprints against that independently executed same-environment source. Between those two SSDDR control executions, 622 arrays differed in bits, with zero finite/nonfinite or signed-zero classification differences. The saved factory case had the largest final unscaled difference, about 2.98e-9 K. Its largest Float32 FITS sample difference was 1.49e-8 K. The other four FITS cases' column bits matched across settings. Kernel preservation was therefore judged under matched dispatch, and historical reference acceptance remains byte-exact with the scoped reference configuration. The native run's diagnostic changes do not authorize a new polynomial tolerance or displace the historical files.

## Lightweight matched timing

Fedora 44 x86-64 on the i5-11400F development host, CPython 3.12.16 and NumPy 2.4.2, one native numerical thread with Haswell reference dispatch. SSDDR and SALSA run in one process on the same extracted reference arrays. Warm 240 alternating calls per operation. Values are median µs, with traced peaks measured separately in bytes. Timing excludes imports, reference fixture decoding and tracing. The test only measures the scientific functions in a warm process.

| Workload / operation | SSDDR → SALSA median µs | SSDDR → SALSA traced peak bytes |
|---|---:|---:|
| 4,096-channel FS repair | 17.52 → 18.29 | 132,440 → 132,440 |
| 4,096-channel FS scan fit and fold | 285.74 → 292.79 | 312,752 → 312,752 |
| 10 × 2,048 FS stack | 16.12 → 38.86 | 182,056 → 182,272 |
| 2,048-channel FS final repair and fit | 146.60 → 158.96 | 100,208 → 100,208 |
| 4,096-channel on-off fit | 283.25 → 288.73 | 346,136 → 346,136 |
| 13 × 4,096 on-off stack | 34.38 → 69.83 | 460,584 → 460,800 |
| 4,096-channel on-off final repair and fit | 176.42 → 189.66 | 164,264 → 164,264 |
| 4,096-channel edge RMS | 6.52 → 6.73 | 5,016 → 5,016 |
| 128-channel short synthetic fit | 85.94 → 92.03 | 10,000 → 10,000 |

Public stack admission validates each borrowed row at the operation boundary. The SSDDR stack timing measures its bare mean on rows already admitted by the mutable session. Extra validation is about 23–35 µs in these representative cases, with essentially the same peak work storage. The new FS fit retains a separate unfolded trace for interactive use, about 37 KiB additional traced retained result memory for the representative 4,096-channel input. On-off can share its owned residual and contribution. Tracemalloc peaks describe Python/NumPy-traced scope, rather than total process RSS. All measured kernels remain row or explicitly supplied stack scoped. P95, retained result size, raw results and benchmark driver are in the [temporary measurement directory](../../build/s6b/measurements/kernel-matched.json). This is a lightweight regression check.

## Regression gates

| Suite | Observed outcome |
|---|---|
| Current SALSA, reference and native dispatch separately | 358 passed, two RAW expected failures, 48 warnings per run. Includes 23 new focused kernel/analytical tests and the six existing S.6A artifact/reader checks. |
| Frozen historical and astronomy, reference dispatch | 88 passed, 106 warnings. |
| Frozen historical and astronomy, native dispatch | 86 passed and the two established native exact barycentric failures, with 106 warnings. The archived S.5F control reproduces both failures. |
| Historical compatibility fingerprints | 868 historical arrays and 16 native observation occurrences matched the archived control and S.5F replay records. |
| Independent FITS and spectral | 632 supplemental FITS occurrences and 570 spectral operation fingerprints exact. All 17 process-ingestion cases included in current suite. The original ignored S.2–S.5E captures remain unavailable, with the supplied later replay artifacts distinguished from those originals. |
| Tagged Desktop and time series | 36,578 S.3 equal-input comparison values, zero difference. 18 independent S.4 typed/export cases, 126 pinned reference tables, S.5F operation, rank, workflow and edge fingerprints match recorded prior results. |
| Serialization and lifecycle | All 132 exact S.5G export configurations preserved along with existing streaming, FITS ingestion, and lifetime tests. |
| Current SSDDR on exact independent RAW pin | Whole unit/integration suite 382 passed, one PowerShell fixture skipped, zero deselected, 162 warnings. |
| Online scoped compatibility | 42 analysis, binary and viewer tests passed. |

The two current RAW xfails concern semantic archive pairing and overlapping writes to a shared JSON path. Existing ACF divide/invalid/cast warnings and frozen ERFA diagnostic warnings persist. SSDDR also reports its existing Astropy test-environment warnings. Native astronomy remains a separate [deferred scientific validation item](deferred-research.md).

Separate detailed outputs and machine-readable inventories are under `build/s6b/verification/`. Exact independent verification is reproducible with the [S.6A replay protocol](baseline.md), the following scoped settings, and the same dependency/resource pins.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL PYTHONPATH="$PWD" \
  .venv/bin/python -B tests/reference/ssddr/verify_kernels.py --full-replay build/s6b/reference-replay
.venv/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider tests/reference/ssddr
```
