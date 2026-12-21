# S.T2.2 · Barycentric reproducibility for SALSA 0.3.0

## Executive summary

All three original failures are resolved under the default CPU dispatch. SALSA now uses `np.vecdot` at the three expressions where the independent scalar implementation uses a real three-component `np.dot`. The test harness gives its private frozen IERS table a fixed clock. Production still enforces the predictive-age limit. The numerical acceptance criteria, ephemeris, astronomical constants, REST registry and scientific references are unchanged.

**No measured change to any of the 560 genuine scan corrections or 280 pairs.** All 96 complete FITS files matched across revisions, including the 32 historical replays. Across the four dispatch configurations tested here, the batch reproduces the scalar value and nonfinite class within each configuration. Different scalar BLAS implementations can themselves disagree near singularities.

This closes the reproducibility issues for release review. Physical interpretation of synthetic conjunctions, the historical early-epoch time convention and independent validation of polar motion outside IERS B coverage remain separate questions.

## Original failure reproduction

The starting point was clean `main` at `478a72741d78e85f8d900336b0db042f86a62c79`, including S.T2.3. The first run used the existing interpreter with no CPU or thread overrides. The [28 barycentric tests](../tests/regression/test_barycentric.py) gave **25 passed and 3 failed**. A fresh archive of that revision with the full fixture set and one BLAS thread gave **669 passed, 3 failed, 2 xfailed, 0 skipped** in 176.19 s. The [transition audit](spectral-transition-audit.md), [S.T1/S.T2](spectral-transitions-st1-st2.md), [S.T2.3](spectral-transitions-st2-3.md) and [S.6D](ssddr-migration/s6d-verification.md) retain their original results.

| Environment | Observed value |
|---|---|
| Host | Fedora Linux 44, kernel 7.3.9-200.fc44.x86_64, Intel Core i5-11400F, 6 cores, 12 logical CPUs |
| Instructions | x86-64, SSE through SSE4.2, AVX, AVX2, FMA, AVX-512 including F, DQ, CD, BW, VL, IFMA, VBMI, VBMI2 and VNNI. NumPy baseline X86_V2, available X86_V3, X86_V4 and AVX512_ICL |
| Software | CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0, astropy-iers-data 0.2026.2.23.0.48.33, PyERFA 2.0.1.5, C ERFA 2.0.1, SOFA 20231011, jplephem 2.24, fitsio 1.4.2, mpmath 1.4.0 |
| Scalar implementation | dachshund-ncu/barycorrpy 0.5.0, installed Git revision `3251953265fe65344a8fa3e4e8ee374ce883a955`, `get_BC_vel` → `BCPy` |
| NumPy BLAS | scipy-openblas 0.3.31.dev ILP64, dynamic architecture. The loaded library reported SkylakeX and 12 threads by default. Its build configuration mentions Haswell. Effective core and thread counts were queried directly. |
| Process | `LANG=pl_PL.UTF-8`, `PYTHONDONTWRITEBYTECODE=1`. Initially `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES` and `SALSA_DE430_FILE` unset. Controlled runs used one BLAS and OMP thread. |

Local audit outputs are under [build/barycentric-st2-2](../build/barycentric-st2-2/), including `host.txt`, `production-dispatch.json`, `barycorrpy.json`, `before.log`, `pre-suite.log` and `final-suite.log`. Generated data are excluded from Git. The commands below recreate the measurements.

## A · Predictive UT1 and historical time

| Question | Finding |
|---|---|
| Original behavior | `test_batched_time_station_planets_and_occurrences` stopped on the thirteenth time, index 12, during scalar UTC → UT1 conversion. |
| Confirmed cause | The frozen `IERS_Auto` table compared the host clock with its first prediction. On 2026-12-21 the predictions were about 24.62 days old against a 15-day limit. |
| Affected conditions | UTC 2027-12-02 00:00:00, MJD 61741, one day before the last row. This is an in-range prediction with UT1−UTC −0.2738201 s. |
| Correction | [The historical context](../tests/regression/environment.py) sets only this new table's `_time_now` to MJD 61371, 2026-11-27 UTC, its first predictive day. |
| Regression protection | Measured B, measured A and predictive A status checks, actual UT1 conversions, leap-second labels, the original exact time/station/planet tests and a [fresh offline worker](../tests/test_astronomy_initialization.py) at ages 15 and 16 days. |
| Scientific consequences | All input timestamps, files, interpolation and the production clock are preserved. No freshness override is installed in SALSA. |
| Verification | All 13 occurrences completed with exact scalar/batch agreement. Predictions passed at age 15 and raised at 16. The measured case remained identical. |

### Why time advanced past the frozen snapshot

The installed fork sets `iers.conf.auto_max_age` to 15 during PINT import. `BCPy` obtains TDB and TT through `utc_tdb.JDUTC_to_JDTDB`. [SALSA](../ncu_salsa_rt4/_barycentric.py) also uses Astropy `Time.tdb` and `Time.tt`. Both use `PINT_erfautils.gcrs_posvel_from_itrf`, which asks for `Time.ut1`. The original boundary test asks for it directly first. Astropy `Time._get_delta_ut1_utc` calls `earth_orientation_table.get().ut1_utc`, then `_interpolate` and `IERS_Auto._check_interpolate_indices`. The check applies when both conditions hold.

- The maximum integer input MJD is strictly greater than the first predictive MJD, the earlier of the first UT1 and polar motion predictions in A.
- The table's `time_now.mjd` minus that predictive MJD is strictly greater than the configured maximum age.

The age measures time since prediction onset. The observation's distance into the prediction interval and the file mtime play no part. Disabling downloads prevents a refresh but leaves the check active. Requesting status instead of a normal interpolation bypasses the check, so the new tests exercise actual conversions. Time objects are rebuilt to avoid cached UT1 values.

### Resource identities and boundaries

The [Phase 2 manifest](../tests/data/regression/manifest.json) supplies file identities, URLs and byte counts. Digests below cover the uncompressed files. No bytes were changed.

| Resource | SHA-256 |
|---|---|
| finals2000A.all | `341b52348ea8ce02ca137744a7072c60504fc27d69a2a57b02d891daaa8ccfe4` |
| PINT eopc04.1962-now | `181f46ce94684cd82718d9bb56a575b432515e5ed5cbfb99daa7403a1dd052b0` |
| Bundled eopc04 for the UT1 merge | `74427ae574a96153b1bf9e541440f2926f3d4a2be7a4a049d06d7b76c1ef1d96` |
| Bulletin C 72 Leap_Second.dat | `6cb6f5d4b819f2e568e25db4b0b26d89dedf031fdffb18bc94d40f4e94e268d7` |
| JPL de430.bsp | `6e1b277c5f07135a84950604b83e56b736be696a7f3560bcddb1d4aeb944fca1` |

The frozen resources reproduce the recorded mixed-vintage setup. They do not have uniform coverage. Astropy merges A with bundled B through MJD 61056 where available. The merged table covers MJD 41684–61742. February 26, 2026 (61097) uses measured B entries in finals2000A. Separate PINT B spans 37665–61031. PINT uses `np.interp` endpoints for pole offsets and polar motion beyond its coverage. At 37665, UT1 is before the A table and uses its first value. The far prediction at 61741 lies beyond Bulletin C 72's expiry on 2027-06-28. These boundary cases test computational agreement and cannot establish astronomical accuracy at those epochs.

**Historical replay.** Fresh isolated cache, verified bytes, no downloads, fixed table-local test hook documented by the installed Astropy `IERS.time_now` property. The context completes Astropy's one-time UTC initialization offline before setting ERFA's historical leap table. The clock moves neither the observation nor any production process. The regression checks the hook's effective value.

**Current readiness.** Inspect the worker's coverage, prediction onset, configured age, leap expiry and the observation epoch. Check actual conversion in that worker. [Explicit initialization](../ncu_salsa_rt4/astronomy.py) validates local inputs and reports coverage. Successful initialization alone cannot promise freshness for every future request.

**Unavailable data.** The installed worker with the same files and the real clock rejected predictions at MJD 61372 and 61741. Measured 61097 worked. Automatic setup retains its dependency cache and refresh behavior. Explicit offline workers cannot refresh. Missing required resources still fail initialization and stale predictions still raise during conversion. Provision suitable verified resources in a fresh worker for current predictions. No update is required for historical verification.

### Early-epoch qualification

A cross-check of the installed wheel identified an existing difference between two time contexts. The Phase 2 fixture sets ERFA directly to Bulletin C 72, whose entries start in 1972. The explicit worker also retains ERFA's earlier entries. In this ERFA build, the direct installation yielded TAI−UTC **17.914944 s** on 1973-07-01. The explicit worker yielded **12 s**, consistent with the Bulletin C row. The same fixture behavior was reproduced before and after the patch (`erfa-check.log`). The difference starts at TT and propagates through TDB, station and planetary states. At identical input angles 42 of the 44 synthetic 1973 results differed between contexts. The other three dates agreed.

The original replay remains intact. A separate worker regression checks the 1973 offset and reruns the full 176-case scalar comparison with the complete ERFA history and resident kernel. This distinguishes a time-context discrepancy from an optimization error. Changing historical early-epoch semantics requires independent review. There is no 1973 observation in the genuine workload.

## B · Multiple blocks and the observer–source projection

| Question | Finding |
|---|---|
| Original behavior | `test_multiple_blocks_preserve_occurrences` differed at zero-based index 124 of 131, by −3.328359809984249 × 10⁻¹¹ km/s (batch minus scalar). |
| Confirmed cause | The first unequal product reduction is the Sun alignment. The result-changing operation is the final β · direction. The two paths round its addition to 1 differently. |
| Affected conditions | On this host the SkylakeX short dot contracts multiply-adds. Separate array multiplication and summation round products first. The same occurrence differed even in a one-element batch. |
| Correction | Evaluate the projection with `np.vecdot(beta, direction)`. Preserve every reduction where the scalar uses `np.sum`. |
| Regression protection | Original exact equality, duplicate timestamp and block-size checks, plus repeated placements of the affected direction including scalar setup and a one-element tail. |
| Scientific consequences | Exact scalar velocity restored. An ordinary tuning can round to the same sky frequency. At a constructed threshold, even this small delta can reverse the FFT half. |
| Verification | All 131 values agree exactly across 13 block sizes and four orders in each tested configuration. |

### Intermediate comparison

[The diagnostic](../benchmarks/barycentric_replay.py) observes the installed `BCPy` and `CalculatePositionVector` returns and the actual batch's four-body loop and redshift. It re-evaluates scalar dot products on captured operands and checks reconstructed Shapiro sums and redshifts against the observed values. Each run writes paired arrays and JSON with per-occurrence differences. Coordinates are degrees, position vectors are metres, velocities are m/s until the final km/s result. The sign convention for each relative vector is observer minus body.

The affected occurrence is **2026-02-26T00:00:00.123456 UTC**, RA **340.76335877862596°**, DEC **81.69230769230768°**. UTC, TT, TDB and UT1 JD parts, GCRS position and velocity, Earth and other DE430 states, trigonometric direction, normalized direction, zero motion, observer position, relativistic velocity, β, potential, gravity and γ matched exactly. Nominal RA × 15 and the epoch argument 2000 were retained.

| Quantity | Scalar | Original batch |
|---|---:|---:|
| Sun alignment | 0.010958704087476677 | 0.010958704087476678 |
| Accumulated Shapiro | 7.667712075134264e−13 | 7.667712075134262e−13 |
| −1 − Shapiro | −1.0000000000007667 | −1.0000000000007667 |
| β · direction | −3.7604952244307814e−5 | −3.760495224430782e−5 |
| 1 + β · direction | 0.9999623950477557 | 0.9999623950477556 |
| Redshift | −3.7589170853724596e−5 | −3.758917085383562e−5 |
| Final km/s | −11.268949924420054 | −11.268949924453338 |

The absolute difference was 3.328359809984249e−11 km/s, relative 2.9535669537155565e−12, **18,737 ULP** at the final value. Swapping the two Shapiro sums independently left the result unchanged. Swapping the β projections reproduced the whole difference. Of 131 projections, 63 differed before the addition to 1 and only one survived into the redshift.

The original automatic path evaluates occurrence zero through the dependency, then groups 64, 64 and 2. Tests used sizes 1, 2, 4, 8, 16, 32, 63, 64, 65, 127, 128, 129 and 131 with original, reversed, seeded permutation and index-124-first orders. The old discrepancy followed index 124 whenever batched, disappearing only when moved to scalar initialization. All 52 restored sequences per dispatch now agree irrespective of placement.

## C · Conjunctions and Shapiro cancellation

| Question | Finding |
|---|---|
| Original behavior | `test_shapiro_conjunctions_preserve_singular_masks` stopped on six positive-infinity mismatches. The full audit found 19 classification changes and 20 unequal finite pairs. |
| Confirmed cause | Dot rounding at alignment close to −1 changes `1 + along` by up to 2.22e−16. Cancellation can change the denominator to or from exactly zero. The transverse dot also used a different reduction. |
| Affected conditions | Four UTC dates, four bodies and eleven signed angular offsets per target. The worst finite difference was 47.61089910181685 km/s. |
| Correction | Use row-wise `np.vecdot` for both the alignment and transverse projection, retaining the original formula, masses, signs, body order and division. |
| Regression protection | Exact NaN, positive-infinity and negative-infinity masks, exact finite results, both automatic and initialized-worker paths. |
| Scientific consequences | Scalar-compatible singular results remain observable. No clipping, epsilon, nonfinite substitution, sample exclusion or exceptional scalar fallback. |
| Verification | All 176 values and classes agree with the corresponding scalar in each dispatch, including independently regenerated and fixed inputs. |

Dates were July 1, 1973, December 31, 1999, December 31, 2016 and February 26, 2026 at 00:00 UTC. Each date uses Sun, Earth, Jupiter and Saturn, with the same offset added to RA and DEC in degrees, in order 0, ±10⁻¹⁰, ±10⁻⁸, ±10⁻⁶, ±10⁻⁴ and ±0.01. The offset is a coordinate perturbation. It is not a great-circle separation.

| Native result class | Scalar | Original batch | Corrected batch |
|---|---:|---:|---:|
| Finite | 129 | 120 | 129 |
| NaN | 2 | 2 | 2 |
| +∞ | 24 | 30 | 24 |
| −∞ | 21 | 24 | 21 |

The six original +∞ mismatches were indices **25, 66, 99, 101, 121, 143**. The −∞ mask differed at **11, 12, 14, 24, 36, 45, 47, 91, 122, 124, 135, 144, 146**. The NaN positions agreed. Counts of zero transitions by body were 4 Sun, 8 Earth, 3 Jupiter and 4 Saturn. Finite discrepancies occurred at **17, 27, 29, 38, 40, 41, 52, 60, 61, 63, 93, 94, 95, 104, 126, 128, 140, 150, 160, 162**.

[Per-case record](../build/barycentric-st2-2/dispatch/before/native/report.json) under `conjunction.changes` includes all 39 rows with epoch, target, perturbation, angles, directions, station, observer, relative vectors, dot products, full denominators, Shapiro terms, final classifications and first divergence. The accompanying `conjunction.npz` contains all 176 pairs. `directions.npz` covers the 131 directions. The [corrected report](../build/barycentric-st2-2/dispatch/after/native/report.json) has zero mismatches at every captured stage.

### Example at index 93

Sun, 2016-12-31 UTC, +10⁻⁶° on each axis, RA 280.3434054061128°, DEC −23.097718867788796°. Both paths used observer position (−23789541307.13265, 133669826107.47687, 57925006577.93728) m and relative vector (−24296401853.91731, 133121138765.87769, 57712585805.139885) m.

| Quantity | Scalar | Original batch |
|---|---:|---:|
| Alignment | −0.9999999999999999 | −0.9999999999999998 |
| Transverse projection | −1.7566180470560573e−12 | −1.7566180449298e−12 |
| 1 + alignment | 1.1102230246251565e−16 | 2.220446049250313e−16 |
| c² × distance × (1 + alignment) | 1467923066194.3494 | 2935846132388.6987 |
| Shapiro sum | 0.0003176257291132946 | 0.00015881286430873015 |
| Velocity in km/s | −95.11724339098274 | −47.50634428916589 |

An independent 80-decimal-digit geometry calculation with mpmath gave 2.8117716296950978e−16 for the alignment factor from the recorded binary64 angles and relative vector. At Earth index 11 the diagnostic gave about 2.47e−32, while binary64 produced 1.11e−16 and zero. These estimates illustrate loss of significant digits. They neither recover the true source geometry nor prescribe a physical limit at a singularity. High precision is confined to the diagnostic.

## CPU dispatch and implemented fix

Each row used a separate interpreter per revision, effective BLAS thread count 1. The NumPy columns show the running float64 sin/cos and arctan2 kernels. All four original runs hit the time issue. The conjunction columns count classification changes plus unequal finite pairs against the local scalar. Fixed rows reuse the exact initial native angles and JD parts.

| Run | BLAS | NumPy trig / arctan2 | Old 131 | Old 176 local | Old 176 fixed | After, all three tests |
|---|---|---|---:|---:|---:|---|
| Native | SkylakeX | V4 / V4 | 1 | 19 + 20 | 19 + 20 | Pass |
| Reference | Haswell | V3 / V2 | 0 | 0 + 0 | 0 + 0 | Pass |
| BLAS switch only | Haswell | V4 / V4 | 0 | 0 + 0 | 0 + 0 | Pass |
| NumPy switch only | SkylakeX | V3 / V2 | 1 | 18 + 19 | 19 + 20 | Pass |

`np.lib.introspect.opt_func_info` also reported V3 for multiply/add and baseline V2 for square root throughout. NumPy dispatch affected local synthetic coordinate generation, with 11 changed angle entries and maximum 2.84e−14°. Holding inputs fixed removed that difference. Switching BLAS changed 44 station entries by at most 9.31e−10 in position, with identical observer positions after adding Earth. Within a dispatch, scalar and batch time conversion, station transformations, direction and DE430 states matched. This separates these observations from the actual failure.

The NumPy wheel's OpenBLAS `ddot_k_SKYLAKEX` jumps to a short `dot_compute` path containing scalar fused multiply-add (`vfmadd231sd`). The equivalent Haswell path uses separate `vmulsd` and `vaddsd`. Local disassemblies are `SKYLAKEX.s` and `HASWELL.s`. An independent libm `fma` replay held all operands fixed for four alignments, four transverse projections and the final velocity projection per occurrence. On native SkylakeX the chained fused calculation matched **1,179/1,179** direction products and **1,584/1,584** conjunction products. Separate multiplication and summation disagreed at 433 and 414 products respectively. Haswell matched all separate reductions. This is a rounding difference between valid evaluation paths. There is no evidence for a dependency formula defect.

On real float64 vectors, `np.vecdot` performs the row-wise inner product with the required scalar behavior on these builds. It agreed with `np.dot` at both 1- and 2-element strides and each 8-byte start offset modulo 64. The declared NumPy floor of 2.0 already provides it. Only the two Shapiro products and final observer projection changed. Norms, velocity composition, gamma, zero-motion arithmetic, the final subtraction, time and kernel handling all retain their previous evaluation. No new scalar call, branch threshold, dependence on batch neighbors, process-global override or dependency change is needed.

## Scientific regression and downstream consequences

**Synthetic sensitivity.** The local `downstream.py` replay used the existing `Scan` tuning and FFT on a two-lag ACF (1, 0.5), 4 MHz bandwidth, 20 km/s systemic velocity, 1.25 km/s LSR, LO 5901 MHz and BBC 767 MHz. It records both paths in `downstream.json`.

- At index 124 with REST 6668.519 MHz, Vdop changed by the barycentric difference but both paths rounded to 6667.85126492999 MHz. Channel 872, phase, FFT half and samples were identical. A first-scan `DOPP_VOB` FITS card would still encode distinct values. Automatic setup already uses the scalar for that first scan.
- At REST 6668.518 MHz with BBC set one floating-point step below the scalar IF, the same correction error moved video frequency from +1.14e−13 to −7.96e−13 MHz. Channel 1 became 4096, `fc` changed from 3070.9999999998836 to −1023.9999999991851, and the FFT half flipped. The maximum selected-sample difference was 0.000767 on this synthetic scale. Float32 bytes differed.
- At Sun index 93 the old batch shifted sky frequency by 1.0590466064 MHz. Channel 3058 became 47, the half flipped and selected samples differed by up to 0.809. In 14 other cases only the old batch failed integer conversion and in five only the scalar failed. Exact compatibility preserves the scalar singularities and downstream failure behavior.
- The [reduction grid](../ncu_salsa_rt4/reduction.py) is determined by REST, bandwidth, systemic velocity, channel count and mode. The per-scan diagnostic velocity anchors can move while this grid remains fixed. [FITS serialization](../ncu_salsa_rt4/reduced_fits.py) records the first barycentric term separately and writes the reduced circular samples. Existing ULP-neighbor tuning tests and the complete genuine writer comparisons passed.

**Genuine RAW.** The [S.T2.3 driver](../benchmarks/spectral_transitions.py) ran the same 18 distinct input hashes at both revisions, with four K-band inputs from the local read-only Desktop checkout. A separate `f4bac30` source supplied historical and no-replacement controls. The [comparison](../build/barycentric-st2-2/raw-check.json) checked dtype, shape and bytes, all non-timing metrics, declarations and complete files. The previous S.T2.3 metrics also matched after removing timing and peak-memory measurements.

| REST policy | Scans / pairs | Matched science and stage digests | Matched saved arrays | Complete FITS files |
|---|---:|---:|---:|---:|
| `legacy_bounded` | 560 / 280 | 36 / 36 | 652 / 652 | 32 / 32 |
| `native` | 560 / 280 | 36 / 36 | 652 / 652 | 32 / 32 |
| `legacy_exact` | 560 / 280 | 36 / 36 | 652 / 652 | 32 / 32, also exact against historical files |

The same observations are counted under each policy. Digests cover barycentric, solar LSR and combined velocities, effective REST and tuning, channel indices, fractional rotations, phases, windowed ACF, FFT input and output, selected calibrated scan samples, ordered pairs, residuals, stacks, masks, calibration, final circular and Stokes spectra, noise, SNR, grids and both axes. **Zero numerical changes** on this workload, including below tolerance. No historical product was updated.

A separate all-archive pass compared all 560 `legacy_bounded` barycentric velocities directly to independent scalar calls, byte for byte (`raw-scalar.json`). Instrumentation counted exactly 18 existing automatic first-scan initializations and **zero exceptional fallbacks**. The explicitly initialized worker uses the batch from the first ordinary scan.

## Performance

[Benchmark driver](../benchmarks/barycentric_performance.py), [raw samples](../build/barycentric-st2-2/times.jsonl) and [summary](../build/barycentric-st2-2/performance.json). Sixty fresh processes on logical CPU 2 alternated revision order over five rounds, one native BLAS thread, identical checksum-verified local data and explicit offline initialization. No profiling was active. Initializer wall time over 30 workers per revision was 1010.68 ± 7.49 → 1012.33 ± 11.80 ms. The first call includes lazy kernel verification and mapping. Cold here means a fresh process, with filesystem caching allowed.

The archive is the entire 30-scan `g30p398_20160517` constructor. Other rows time the production correction entry point for UTC occurrences one second apart with varying directions and 64-row internal blocks. Input creation is outside the correction timing. Each entry below gives before → after. Times are median ± median absolute deviation in ms. Throughput is warm scans or occurrences per second. Peak is the maximum warm process RSS in MiB with the Linux high-water mark reset for each phase.

| Workload | First call, 5 runs | Warm call | Warm change | Throughput | Peak RSS |
|---|---|---|---:|---|---|
| 1 | 77.73 ± 0.66 → 77.80 ± 0.43 | 1.471 ± 0.052 → 1.501 ± 0.088 | +2.05% | 680 → 666 | 115.06 → 115.05 |
| 30-scan archive | 459.82 ± 3.08 → 470.90 ± 16.79 | 370.73 ± 2.68 → 371.43 ± 5.90 | +0.19% | 80.9 → 80.8 | 152.39 → 152.80 |
| 64 | 83.79 ± 1.49 → 82.26 ± 0.82 | 5.710 ± 0.094 → 5.750 ± 0.101 | +0.70% | 11,208 → 11,130 | 115.03 → 115.02 |
| 131 | 90.83 ± 0.61 → 89.01 ± 0.18 | 12.594 ± 0.265 → 12.483 ± 0.191 | −0.88% | 10,402 → 10,494 | 115.04 → 115.01 |
| 1,000 | 162.41 ± 1.13 → 162.57 ± 1.29 | 84.79 ± 0.56 → 86.03 ± 1.26 | +1.47% | 11,794 → 11,623 | 115.70 → 115.68 |
| 10,000 | 928.94 ± 2.96 → 918.60 ± 6.75 | 852.78 ± 4.12 → 843.42 ± 6.63 | −1.10% | 11,726 → 11,856 | 122.37 → 122.48 |

Warm results use 10 samples per revision for the archive and 10,000, and 15 for all others. Short calls were grouped in sets of 20, 5 and 3 for 1, 64 and 131 respectively, with per-call timing. The artifacts include CPU timings, raw elapsed samples, thread counts and first-use peaks. No observed warm slowdown approached 5%. Differences of this size on a shared workstation do not establish a general speedup or a consistent penalty.

## Final verification and remaining limitations

| Check | Result |
|---|---|
| Full SALSA suite, all available fixtures, default CPU and thread settings | **676 passed, 0 failed, 0 skipped, 2 xfailed**, 160 warnings, 186.60 s |
| Reference-compatible `tests/regression` and `tests/test_astronomy_initialization.py` | **100 passed**, 106 warnings |
| Three original failures | 3 passed in each of four fresh dispatch processes |
| Packaging | Built sdist and wheel, installed the wheel into a separate CPython 3.11.18 environment offline, `uv pip check` passed for 42 packages |
| Installed wheel, isolated interpreter with network blocked | Genuine G32, 20/20 exact scalar velocities, slot 3 `fc=0.23851291125174612`. Resident DE430 and independent scalar agree on all 131 and 176 fixed inputs in worker time context. |

Four new tests cover historical UT1 and leap seconds, the sensitive occurrence in different positions, real offline age enforcement and explicit-worker conjunctions. The two existing expected failures still expose unvalidated pair semantics and overlapping writers to a shared JSON path. Existing ACF divide/cast and ERFA dubious-year warnings remain visible. Exact assertions, the 1e−9 km/s science tolerance and historical reference files were preserved.

This is single-host verification. The equality claim is against the scalar in the **same** environment. Different OpenBLAS cores can produce different scalar answers near conjunctions. Preserve the CPU, NumPy, BLAS, time context, resource identities and input angles when replaying them. A cross-platform physical validity policy for those directions remains outside this patch. The early ERFA convention and PINT endpoint behavior above remain limitations. The historical table hook is specific to Astropy and guarded by a test. The diagnostic's low-level dispatch queries target this Linux ILP64 wheel.

## Reproduction commands

Use Bash in the patched checkout with the [existing offline resources](../AGENTS.md#astronomy-and-external-fixtures), the local Desktop archive set and previously verified optional Desktop fixtures. Keep existing products intact by creating a new output directory. Set `SALSA_DE430_FILE` first if the verified kernel is outside the Astropy cache.

```bash
P=$PWD
D=$(realpath ../simpleSingleDishDataReductor)
PY=$P/.venv/bin/python
mkdir -p build/barycentric-st2-2
T=$(mktemp -d "$P/build/barycentric-st2-2/run.XXXXXXXX")
export P T D PY TMPDIR=$T MPLCONFIGDIR=$T/mpl PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
mkdir "$T"/{base,f4,desktop,package}
git archive 478a72741d78e85f8d900336b0db042f86a62c79 | tar -xf - -C "$T/base"
git archive f4bac30279d120b29acb9d840cd32f215eccd5a5 | tar -xf - -C "$T/f4"
unset OPENBLAS_CORETYPE NPY_DISABLE_CPU_FEATURES OPENBLAS_NUM_THREADS OMP_NUM_THREADS
(cd "$T/base" && PYTHONPATH=$T/base SALSA_SSDDR_ROOT=$D "$PY" -m pytest -q -o addopts= -p no:cacheprovider tests/regression/test_barycentric.py)
```

The preceding control is expected to fail. The following fixture setup uses the pinned adapter and current Desktop writer in private directories.

```bash
export SALSA_SSDDR_ROOT="$T/pin"
mkdir -p "$T/pin"/{src/simpleSingleDishDataReductor/data,tests/sample_data_k}
for file in src/simpleSingleDishDataReductor/data/{numerics,observation}.py; do
  git -C "$D" show c44cf546474b50a7046ab2fc8a2011c7e494dffd:"$file" > "$T/pin/$file"
done
cp "$D/tests/sample_data_k/g111p25_20170318.tar.bz2" "$T/pin/tests/sample_data_k/"
cp "$D/src/simpleSingleDishDataReductor/data/exports.py" "$T/pin/src/simpleSingleDishDataReductor/data/"
cp -R "$D/src" "$T/desktop/"
export SALSA_DESKTOP_REFERENCE="$P/build/s5f/verification/desktop-s2-verified"
export SALSA_TIME_SERIES_REFERENCE="$P/build/s5f/verification/desktop-s4-verified/captures"
(cd "$T/base" && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$T/base:$T/desktop/src "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider)
PYTHONPATH=$P:$T/desktop/src "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL PYTHONPATH=$P:$T/desktop/src \
  "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider tests/regression tests/test_astronomy_initialization.py
unset SALSA_SSDDR_ROOT
```

Run each comparison in a new interpreter. The first native capture supplies the fixed rows for all subsequent processes. See `dispatch/<phase>/<mode>/report.json` for effective configuration, exact stage counts, mismatch records and alignment tests.

```bash
for phase in before after; do
  src=$P
  if [[ $phase == before ]]; then src=$T/base; fi
  for mode in native reference blas numpy; do
    (
      unset OPENBLAS_CORETYPE NPY_DISABLE_CPU_FEATURES
      if [[ $mode == reference || $mode == blas ]]; then export OPENBLAS_CORETYPE=Haswell; fi
      if [[ $mode == reference || $mode == numpy ]]; then export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL; fi
      fixed=()
      if [[ $phase != before || $mode != native ]]; then
        fixed=(--fixed "$T/dispatch/before/native/conjunction.npz")
      fi
      cd "$src"
      export PYTHONPATH=$src
      "$PY" "$P/benchmarks/barycentric_replay.py" "$T/dispatch/$phase/$mode" "${fixed[@]}"
      "$PY" -m pytest -q -o addopts= -p no:cacheprovider tests/regression/test_barycentric.py \
        -k 'batched_time or multiple_blocks or shapiro'
    )
  done
done
```

Run the following sequentially with CPU 2 available for the benchmark. The local companion scripts `verify-replay.py`, `scalar-raw.py`, `downstream.py` and `summary.py` under the original build directory retain the additional comparisons. The tracked replay and timing drivers do not require those files.

```bash
driver=$P/benchmarks/spectral_transitions.py
(cd "$T/f4" && PYTHONPATH=$T/f4 "$PY" "$driver" "$D" "$T/control")
(cd "$T/base" && PYTHONPATH=$T/base "$PY" "$driver" "$D" "$T/raw-before" --baseline "$T/control")
PYTHONPATH=$P "$PY" "$driver" "$D" "$T/raw-after" --baseline "$T/control" --native-baseline "$T/raw-before"
diff -qr --exclude='*.json' --exclude='*.npz' "$T/raw-before" "$T/raw-after"
PYTHONPATH=$P taskset -c 2 "$PY" benchmarks/barycentric_performance.py "$T/base" "$T/times.jsonl"
cp -R pyproject.toml README.md LICENSE ncu_salsa_rt4 "$T/package/"
export UV_OFFLINE=1 UV_LINK_MODE=copy
(cd "$T/package" && uv build --python "$PY" --out-dir "$T/dist")
uv venv --python "$PY" "$T/wheel"
uv pip freeze --python "$PY" | grep -vE '(^-e |^ncu-salsa-rt4)' > "$T/installed-versions.txt"
uv pip install --python "$T/wheel/bin/python" --constraint "$T/installed-versions.txt" "$T"/dist/*.whl
uv pip check --python "$T/wheel/bin/python"
```

For an additional pass using the retained local scripts, run these from the same shell. The original artifact directory includes a `SHA256SUMS` manifest covering the measurements, control products and comparison scripts.

```bash
evidence=$P/build/barycentric-st2-2
(cd "$evidence" && sha256sum --quiet -c SHA256SUMS)
PYTHONPATH=$P "$PY" "$evidence/verify-replay.py" > "$T/raw-check.json"
PYTHONPATH=$P "$PY" "$evidence/scalar-raw.py"
PYTHONPATH=$P "$PY" "$evidence/downstream.py" > "$T/downstream.json"
"$PY" "$evidence/summary.py"
(cd "$T" && "$T/wheel/bin/python" -IB "$evidence/wheel-check.py")
```

## Release readiness

**Proceed to SALSA 0.3.0 release review for S.T2.2.** Historical replay is independent of wall-clock aging under the recorded inputs and software. Production predictive freshness remains enforced. Optimized velocities and exceptional conjunction classifications match the local independent scalar. No genuine reduced spectrum changed. This conclusion does not resolve separate downstream migration questions or authorize a release, tag, dependency update or a scientific reinterpretation of singularities.
