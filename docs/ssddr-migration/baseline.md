# Independent reference baseline and replay

## Source and environment

| Item | Recorded state |
|---|---|
| SALSA workspace | `/home/michu/git/ncu-salsa-rt4`, `main`, clean at entry, `ecd8d4f5dc216c79cec4a63a5635cf9251c3a324` matching `origin/main`. Project declares 0.2.0, Python ≥3.11, with no local release tags. |
| SSDDR workspace | `/home/michu/git/simpleSingleDishDataReductor`, `main`, clean at entry, `421f70b80b619b5427fa7eeb2994cce332c99934`, two commits ahead of `origin/main` `f03d0649b7ab2f425179beec6e2b130ee2a1b05d`. Latest local release tag `v1.30` is `11a901936af2901e91baa877381b234e0df34176`. Current source declares 1.31, Python ≥3.11. |
| Independent RAW dependency | SSDDR's `pyproject.toml` and `uv.lock` pin SALSA `9aeeb15dc6bbd3adba2a7e074186ffa2877d7a7f`, with Git LFS enabled. Both it and current SALSA declare the barycorrpy fork at `3251953265fe65344a8fa3e4e8ee374ce883a955`. Frozen replay verifies actual source files. |
| Runtime | Fedora 44 i5-11400F x86-64. SSDDR and reference CPython 3.12.16; SALSA tests CPython 3.11.18. Numerical fixture capture used NumPy 2.4.2, Astropy 7.2.0, ERFA 2.0.1.5, fitsio 1.4.2, jplephem 2.24, barycorrpy 0.5.0, one native thread and the reference Haswell/AVX2 dispatch settings. SSDDR GUI/ML used PyQt6 6.11.0 and CPU ONNX Runtime 1.32.0. Both use pytest 9.0.2. |
| Local environment corrections | The existing SSDDR venv resolved SALSA from the current workspace and had barycorrpy 0.4.4. The independent case runs used archived sources for the locked RAW reader and the verified 0.5.0 fork copied into the disposable import path. The local venv retained installed SSDDR distribution metadata 1.30, which controls only the recorded primary FITS producer `VERSION`. |
| Dependency declarations | SALSA uses the existing NumPy, Astropy/PyERFA, fitsio, barycorrpy/jplephem, pandas, mpmath and Werkzeug stack. SSDDR adds Qt6/pyqtgraph, ONNX Runtime (Intel macOS stays on 1.23.2 per lock), requests, validators, platformdirs, packaging and filelock. Hatchling builds SSDDR and PyInstaller 6.21.0 builds its standalone bundle. No declarations were changed. |
| Existing test setup | SALSA current and frozen pytest suites, pinned Desktop references from S.5F and checksum-verified Phase 2 RAW resources. SSDDR's autouse fixtures isolate user directories, block external network activity and use local IERS B/DE430. Linux Qt runs used the offscreen backend. Detached object access supplied the SSDDR historical Git source fixture `2185bc6` without creating a branch. |

The initial reference inputs and pinned astronomy resources are listed with exact source and payload hashes. The reference capture explicitly initialized with the existing IERS A, cached PINT IERS B, separate bundled UT1-merge B, Bulletin C 72 leap seconds, and JPL DE430. This retains the verified astronomy convention and tracks derivation from the pinned reader. Network acquisition is outside replay. [Manifest](../../tests/reference/ssddr/manifest.json) · [Astronomy manifest](../../tests/data/regression/manifest.json)

## Cases and captured evidence

| Case | Real or synthetic | RAW scans → output channels | Accepted pairs LHC/RHC | Baselines/edits and calibration |
|---|---|---:|---:|---|
| FS endpoint | g30p398, 2016-05-17 | 30 → 2,048 | 10/11 | Explicit per-pol scan and final orders, scan RFI and final interpolation. The observation predates CALTAB_M coverage, so the plan explicitly requests endpoint fallback. 14.9027109561 and 16.4497294664 Jy/K. |
| FS interpolated | Cep A, 2022-02-08 | 20 → 2,048 | 6/7 | Independent accept/reject, point and interval edits, scan order 6/4 with specific per-scan variants, final order 4/3. In-range CALTAB_M 14.8946743900 and 12.6608551250 Jy/K. |
| On-off manual | g111p25, 2017-03-18 | 40 → 4,096 | 13/15 | Unfolded, heterogeneous per-pol final settings and manual 1.15/1.35 Jy/K. Existing resources contain no band at 22.235 GHz. |
| FS factory decisions | Same g30p398 archive | 30 → 2,048 | 15/15 | Current CPU factory model ran on the frozen application. Effective scan and final plans, model identity, labels and fit/edit selections are saved. The deterministic replay uses those plans without inference. Uncalibrated. |
| Short mismatched grids | Synthetic two Gaussian components, fixed corruption and distinct per-side settings | 10 synthetic scan metadata rows → 64 | 3/4 | Native 128 inputs, hardware IDs separate from slots, explicit grid mismatch approval, omitted RHC Tsys and undefined correction terms. Uncalibrated. |
| Kernel and calibration boundary fixture | Synthetic arrays and supplied real/synthetic tables | Various | — | Reversed/merged intervals, interpolation and nonfinite anchors, signed zero, Decimal edge selection, RMS minimum length, duplicate times, exact/interpolated/endpoints and 18 named error cases. |

The three distinct real archives provide 90 unique raw scans across two modes and distinct output widths. Final SNR spans roughly 13–2,135 among the real products under the SSDDR estimator, enough to exercise markedly different signal strengths. The synthetic two-component case supplies known component locations and short-row edge behavior. No independently labeled astrophysical weak-line or calibrated multi-component observational truth dataset was available. These are behavior references.

The manifest records hashes, shapes, byte-ordered dtypes and compressed payloads. Complete replay holds 1,703 arrays across the products and boundary probes. To keep the durable fixtures compact, selected full per-scan examples supplement all masks, fit coefficients, accepted residual collections, weights, stack results, final arrays, diagnostics and axes. Complete untracked arrays can be reproduced and checked individually. The compaction retains both the synthetic and boundary arrays in full. For each real case it retains pair index 0 and the union of the first two accepted pair indices for each polarization as `input.example_pairs` alongside the sorted zero-based indices. It keeps all stage arrays except per-scan fit `y`, unfolded residuals, evaluated baselines and edited rows outside the first two accepted pairs for that polarization. Those excluded arrays remain in the full replay and have mandatory fingerprints. The five FITS files are original SSDDR output, including headers and field types; the separate JSON records distinguish explicit decisions, FITS headers and expected warnings. The ~6.83 MiB durable payload does not include raw archives or DE430.

## Calibration resources and replay

CALTAB_M and CALTAB_X came from the local SSDDR application snapshot with generation `9f99ca4608174dd4a14e6cd46436f3bc`. The table text bytes are retained in four compressed snapshots, with original source URLs, ranges, generation, coverage, hashes of decompressed bytes, and source dataset checksum. No local workstation paths or acquisition credentials are required. CALTAB_M covers 5.9–7 GHz and MJD 59140–61386 in both polarizations. CALTAB_X covers 8–14 GHz and MJD 58705–59740. The capture loads those exact bytes through the pinned cache schema/parser with no refresh. It records per-pol factors and product metadata. The 2016 endpoint verification is an explicit behavioral test; it provides no evidence of improved calibration for that epoch.

S.6C should accept supplied paired text or a complete validated scientific table snapshot. The application remains responsible for source URLs, acquisition, HTTP validators, local path imports, atomic promotion of a complete generation, default storage, update cadence and user fallback choice. Persist the applied table generation, source epochs and factor with each saved result. A refresh can change what is available without changing a published result. Keep a supplied table snapshot immutable across one observation, including independent polarization epoch coverage and exact duplicate policy.

## Reproduce from a fresh machine

1. Obtain and verify the external archives in `cases.json` from the exact SSDDR source revision. Use the independent SSDDR and RAW commits in `manifest.json` and the unmodified barycorrpy fork. A reference-only Git archive or detached local checkout suffices for capture. Running the whole SSDDR test suite also needs access to legacy Git revision `2185bc6`.
2. Build an isolated Python environment from those immutable dependencies and match the capture versions for bitwise comparison. Use the Phase 2 resource checksums and provide a local DE430 kernel. The fixture reader assertions run with the normal SALSA environment and bundled FITS files alone.
3. Set the test configuration below before importing NumPy. Use a new output directory. Capture replays the frozen effective plans by default. The optional `--infer` path requires the pinned factory models and ONNX Runtime for the original decision collection only. All other fixture comparisons can use an environment without Qt or ONNX if valid package metadata is available.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL
python tests/reference/ssddr/capture.py --ssddr /path/to/archived-ssddr \
  --raw-reader /path/to/archived-raw-reader --de430 /path/to/verified/de430.bsp \
  --output build/s6a/reproduced
python tests/reference/ssddr/check_replay.py build/s6a/reproduced
python -m pytest -q -o addopts= -p no:cacheprovider tests/reference/ssddr
```

With a fresh 1.31 package installation, use `check_replay.py --allow-producer-version-difference` after recording the version. The exception covers that primary card and its file-byte effects only. All arrays, extension cards, comments, masks, errors and warning records remain checked. Uncontrolled environments may report differences that require independent interpretation; the verifier uses exact fingerprints.

## Regression results

| Run | Result |
|---|---|
| SALSA current existing suite, reference dispatch | 329 passed, 2 established xfails, 48 warnings. |
| SALSA current suite including new fixture checks, native dispatch | 335 passed, 2 established xfails, 48 warnings. |
| SALSA frozen historical and astronomy, reference dispatch | 88 passed, 106 warnings. |
| SALSA frozen historical and astronomy, native dispatch | 86 passed and the two established native exact barycentric failures, 106 warnings. |
| SSDDR whole unit + integration suite, pinned RAW dependency | 382 passed, one skipped, zero deselected, 162 warnings. The skipped Windows version test requires PowerShell 7. Manual-equivalent, factory automatic, offscreen GUI, legacy Git comparison and headless workflows ran. |
| SSDDR whole unit + integration suite, current SALSA reader compatibility smoke | 382 passed, one skipped, zero deselected, 162 warnings with current SALSA source. This supplementary run is separate from the independent pinned-reader capture. |
| New independent capture and explicit-decisions replay | All 1,703 array fingerprints, six metadata records and five FITS files matched exactly. All five products admitted by current SALSA with six new offline integrity and product-reader tests total. |
| Current SALSA vs pinned reader boundary | All paired input spectra, barycentric terms, signed-zero masks and pair MJD exact over the three real inputs. LSR maximum absolute difference is 1.42e-14 km/s within the established 1e-9 km/s tolerance; no downstream sample differed. |

SALSA's known xfails cover archive semantic pairing and concurrent shared-path JSON writers. Native exact failures remain the multi-block barycentric and synthetic Shapiro mask comparisons. Frozen and current RAW loads retain the established optimized ACF divide/invalid/cast warnings; frozen snapshots also exercise ERFA boundary warnings. SSDDR warnings include the existing RAW warnings and isolated Astropy directory setup warnings. Full per-class warning and skip summaries live under `build/s6a/verification`.

Historical SALSA tracked references were preserved. Recent S.5F/S.5G and S.5H verified artifacts remain available locally. Earlier ignored S.2–S.5E artifacts were already unavailable at the S.5H audit, and their absence is separate from the current executed scientific gates. [Historical regression](../../AGENTS.md#phase-s5h--final-performance-concurrency-and-deployment-readiness-audit)
