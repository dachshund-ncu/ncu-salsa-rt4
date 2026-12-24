# RT4-042 · Production spectral identification from RAW to FITS

**Decision of 24 December 2026.** PI Michał Durjasz approved 13 closed
identification intervals for SALSA. This supersedes the pending window
recommendations in [#30](https://github.com/dachshund-ncu/rt4-docs/issues/30)
and [S.T2.3](spectral-transitions-st2-3.md). All 13 are active. Three existing
intervals are unchanged. The decision concerns operational labels only.
The project retains 6668.518 MHz for monitoring continuity.

The starting tree was clean SALSA 0.3.0 at
`c199912732b4abd4a26e991a12bcd5eeaa5b806c`, exactly the requested control.
The only production edit is the [packaged registry](../ncu_salsa_rt4/configs/transitions.yaml).
Schema 2 and the loader stay unchanged. These are canonical snapshot
SHA-256 digests, independent of YAML order, formatting and comments.

| Registry | Entries | Digest |
|---|---:|---|
| 2.0 | 13 | `5a541eab82dc74e6bd6f41eb9180f887a15b0fb2b53a02d4056eea34cfc3468e` |
| 2.1 | 16 | `eb127f62f96b107c7f893849eb4afdb36d830db7f6c10316f961b57824436f37` |

## Inventory and [Online #9](https://github.com/dachshund-ncu/rt4-docs/issues/9) handoff

The first 15 rows follow the historical template order. The last two have
no replay bucket. All frequencies and bounds in the table are integer Hz.
“Exact” and “unknown” describe 2.0. “Range” denotes a retained interval.
All active 2.1 rows use inclusive ranges. Correction means permission under
`legacy_bounded`. None of the 16 entries defines a label alias.

| # | SALSA ID | Molecule / setting | FITS label | Nominal | Lower | Upper | 2.0 | Correction | Legacy label or caution |
|---:|---|---|---|---:|---:|---:|---|---|---|
| 1 | `hi_1420` | HI | HI 1420 | 1420405751 | 1419405751 | 1421405751 | Exact | None | Historical writer unknown |
| 2 | `oh_1612` | OH | OH 1612 | 1612231010 | 1611231010 | 1613231010 | Exact | None | Satellite |
| 3 | `oh_1665` | OH | OH 1665 | 1665401840 | 1664901840 | 1665901840 | Exact | None | Keep gap to 1667 |
| 4 | `oh_1667` | OH | OH 1667 | 1667359030 | 1666859030 | 1667859030 | Exact | None | Keep gap to 1665 |
| 5 | `oh_1720` | OH | OH 1720 | 1720529980 | 1719529980 | 1721529980 | Exact | None | Satellite |
| 6 | `ch3oh_6668` | CH3OH | CH3OH 6668 | 6668518000 | 6652518000 | 6684518000 | Range | [6668516000, 6668520000] → 6668518000 | Historical key, check X conflicts |
| 7 | `exoh_6031` | OH, excited | exOH 6031 | 6030747000 | 6029747000 | 6031747000 | Exact | None | Historical key, keep 6031 |
| 8 | `exoh_6035` | OH, excited | exOH 6035 | 6035092000 | 6034092000 | 6036092000 | Exact | None | Historical key |
| 9 | `exoh_6049` | OH, excited | exOH 6049 | 6049084000 | 6048084000 | 6050084000 | Exact | None | Distinct from 6035 |
| 10 | `exoh_6017` | OH, excited | exOH 6017 | 6016746000 | 6015746000 | 6017746000 | Exact | None | Keep 6017 |
| 11 | `exoh_4765` | OH, excited | exOH 4765 | 4765562000 | 4764562000 | 4766562000 | Exact | None | Separate multiplet |
| 12 | `h213co_4592` | H213CO | H213CO 4592.976 | 4592976000 | 4592926000 | 4593026000 | Unknown | None | Crosses 4593 MHz |
| 13 | `h213co_4593` | H213CO | H213CO 4593.098 | 4593098000 | 4593048000 | 4593148000 | Unknown | None | Same rotational line as #12 |
| 14 | `h2co_4829` | H2CO | H2CO 4829.664 | 4829664000 | 4828664000 | 4830664000 | Unknown | None | Hyperfine blend possible |
| 15 | — | Unresolved | UNKNOWN | 2178595000 | — | — | Unknown | None | Replay only, never redirect to X |
| 16 | `ch3oh_12178` | CH3OH | CH3OH 12178 | 12178595000 | 12162595000 | 12194595000 | Range | None | Old four-key writer unknown |
| 17 | `h2o_22235` | H2O | H2O 22235 | 22235080000 | 22219080000 | 22251080000 | Range | None | Historical key, old spelling `H20 22235` |

**Compatibility.** Keep IDs and case-sensitive ASCII labels intact.
The 2022 [Desktop writer](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/blob/3dd1dc083b3fcc59113f89d9c2dbb222c08c0bfc/data/dataClass.py#L443)
used broad branches, including `exOH 6031` below 6034 MHz and a fallback
`H20 22235` with a zero. Treat those as review clues. They cannot establish
identity. The frozen replay writer recognizes only the four marked keys at
exact LHC MHz. Preserve the rounded 6017 and 6031 names across consumers.

Online owns its separate archive registry and admission rules. Review label
conflicts and partial hands there. Include the registry digest and REST policy
in cache identities, and reload observations to change snapshots. Never use
ID equality as a velocity-grid test. No consumer pin, alias, archive rule,
flag, index or automatic synchronization changed.

## Data flow and interval safety

1. [ScanSet](../ncu_salsa_rt4/scan_set.py) binds one immutable registry
   before parsing. [Scan](../ncu_salsa_rt4/scan.py) preserves each slot's
   original token and binary64 MHz value. Both Doppler paths resolve
   settings once before computing sky frequency.
2. [RestFrequencyRecord](../ncu_salsa_rt4/scientific_contracts.py) checks
   exact decimal token Hz against integer endpoints. The
   [registry](../ncu_salsa_rt4/transitions.py) returns `exact` at the
   nominal, `range` elsewhere inside and `unknown` outside. The comparison
   precedes conversion to a display float. No nearest line, epsilon or
   integer rounding participates.
3. `native` retains the declaration. The default `legacy_bounded` can
   change only row 6 inside its correction interval. The ten older HI/OH
   reduction frequencies remain as configured. The three new entries use
   only identification frequencies and ranges with source references.
   Recognition can change `unidentified` to `correction_not_configured`.
   No laboratory field or identification width authorizes replacement.
4. `legacy_exact` and `legacy` use the unchanged 15 binary64 constants in
   order, testing the original integer-MHz vector. Each positive bucket
   runs from the integer part through the next integer exclusive. For
   example, 4593.010 MHz identifies as #12 but replays at 4593.098 MHz
   (#13). 2178.596 replays at 2178.595 and remains unknown. Declaration
   identity and effective identity are retained separately.
5. Effective MHz alone enters existing tracking, rotation, FFT and calibrated
   pairs. [Preparation](../ncu_salsa_rt4/_prepared_observation.py) binds
   first-scan grids, raw records and diagnostic differences. The
   [reduction plan](../ncu_salsa_rt4/programmatic.py) checks identity and
   policy, fits, folds where applicable, stacks, applies final edits and
   selects calibration by effective frequency, hand and epoch. The
   [product](../ncu_salsa_rt4/reduced_product.py) retains the grids and
   provenance through export.

Identification widths express no laboratory uncertainty, Doppler tolerance
or receiver bandwidth. Across the 15 adjacent pairs of sorted closed
intervals every upper endpoint is strictly below the next lower one.
Equal endpoints collide. The equal half-width limit is half the nominal
separation, strictly excluded.

| Neighbors | Separation Hz | Half-width Hz | Upper → next lower Hz | Open gap width Hz | Unknown midpoint Hz |
|---|---:|---:|---|---:|---:|
| OH 1665 / 1667 | 1957190 | 500000 < 978595 | 1665901840 → 1666859030 | 957190 | 1666380435 |
| H₂¹³CO #12 / #13 | 122000 | 50000 < 61000 | 4593026000 → 4593048000 | 22000 | 4593037000 |
| exOH 6031 / 6035 | 4345000 | 1000000 < 2172500 | 6031747000 → 6034092000 | 2345000 | 6032919500 |

The first two gaps contain 957189 and 21999 integer Hz respectively.
[Registry tests](../tests/test_transitions.py) specify all 16 expectations
independently, check both sides of each nominal, both endpoints, ±1 Hz
outside, adjacent floats, decimal offsets of 10⁻¹² Hz, all gap midpoints,
reordering, digest stability, immutable snapshots and concurrent overrides.
Validation rejects overlaps, touching intervals, contained singletons,
duplicate IDs, label and alias conflicts, invalid numbers and bounds,
excluded nominals and invalid correction permissions. Existing validation
was sufficient.

## Observational census

[Grouped JSON](spectral-transitions-rt4-042-census.json) ·
[read-only inventory tool](../benchmarks/transition_census.py).
Counts refer to the available files on this host. The requested
`~/Data/metvar_archive` path was absent. The local collection was at
`~/metvar_archive/fits_sources`. No flag filter or admission decision was
applied. We counted identical files once by SHA-256, with archive precedence
over sample copies. RAW, reduced products and frozen tests are separate
populations. Do not sum them as independent observations.

### RAW declarations

42 archives examined across SALSA tests (14), SSDDR Desktop tests (12 M
and four K) and automated_data_reductor tests (12 M). After removing 24
duplicate copies, 18 genuine observations provided 560 scans, 280 pairs
and 2240 declarations. Every scan had four identical REST tokens in
slot order with POL A/C/A/C. Hardware IDs were 1/2/3/4 except both 2022
archives with 7/2/3/8. The comparison plan selects LHC slot 3 and RHC
slot 2. No general hand assignment is inferred from POL alone.

| Band, BW MHz | Original token MHz | Parsed Hz | Offset Hz | Archives / scans / declarations | Scan counts by UTC year | Default effective MHz / change Hz |
|---|---|---:|---:|---|---|---|
| M, 4 | `6668.518` | 6668518000 | 0 | 10 / 320 / 1280 | 2013 60, 2014 60, 2016 60, 2017 30, 2018 90, 2020 20 | 6668.518 / 0 |
| M, 4 | `6668.519` | 6668519000 | +1000 | 4 / 80 / 320 | 2022 40, 2026 40 | 6668.518 / −1000 |
| K, 8 | `22235.080` | 22235080000 | 0 | 4 / 160 / 640 | 2016 80, 2017 80 | 22235.080 / 0 |

RAW offsets span [0, +1000] Hz for 6668 and [0, 0] Hz for water.
Native preserved all 2240 values. Exact replay matched bounded on this
corpus. The JSON groups by actual scan date, original token, frequency,
bandwidth and slot/BBC/POL triples. `75p76_20180701` has 2018-08-01
headers and `g111p25_20161026` has 2016-10-25 headers. Dates come from
the observation, irrespective of the filename.

### Reduced FITS

59,692 archive paths yielded 59,688 distinct files after removing four
byte-identical M copies. The table counts distinct products by HDU 1
`FREQ`. Every `RESTFRQ` agreed and no `RESTFREQ` was present.
The JSON gives exact first and last `DATE-OBS`, calendar-year counts,
primary software/version and present provenance cards for every group.

| Band | Hz | Offset Hz | Unique products | Years | MOLECULE / evidence |
|---|---:|---:|---:|---|---|
| M | 6668518070 | +70 | 42406 | 2009–2022 | CH3OH 6668 |
| M | 6668518000 | 0 | 16454 | 2022–2026 | CH3OH 6668 |
| X | 12178594730 | −270 | 481 | 2019–2022 | **CH3OH 6668 conflicts with frequency** |
| X | 12178595000 | 0 | 305 | 2021–2022 | CH3OH 12178 |
| K | 22235080000 | 0 | 4 | 2016–2017 | H2O 22235, Online 0.2.0 |
| K | 22235080000 | 0 | 38 | 2016–2017 | H2O 22235, Online 0.5.0 |

M offsets span [0, +70], X [−270, 0], K [0, 0] Hz. Only K had
`FREQ1/2` and both equal `FREQ`. Only the 38 newer K products carried
`RDECL1/2` (both 22235080000), `RESTPOL=legacy_bounded`, exact
`h2o_22235` in both hands and registry 2.0 provenance, with zero changes.
Original declarations for the others remain unavailable from their FITS.
The 481 X conflicts break down as 127, 99, 247 and 8 by year from 2019.
Classify by frequency for this check and retain the discrepancies for
archive review.

SALSA's 18 FITS samples added five distinct 6668518000 Hz files, the
viewer's five added none, and 992 RT4SV++ samples added two at 6668518070 Hz.
That gives 59,695 different product files across those collections.
Among them 28 additional records share an earlier (OBJECT, DATE-OBS, FREQ)
key, leaving 59,667 distinct keys. These may be re-exports. Neither a
unique file nor a unique key proves a distinct acquisition. Two loose
Desktop 1.31 water exports also matched existing K source/date/frequency
keys and were excluded. The five frozen SSDDR products (three M, one K,
one synthetic mismatch) were inventoried separately. Generated benchmark
copies and reduced ASCII AVR files were excluded.

**New observational matches, zero.** For each of rows 1–5 and 7–15 there
were zero RAW declarations and zero real FITS settings, hence no observed
offset extrema, dates or label comparisons. Row 16 has FITS evidence only.
All observed classifications agree between snapshots. Missing eras,
unrelated lines within a window, alternative component choices, mislabeled
files and deliberately offset tuning limit the inference possible here.
No width was adjusted from these counts.

## Spectroscopy and unresolved intent

Published frequencies below are in MHz. Parentheses give uncertainty in
the last quoted digits. Do not assign a common statistical confidence to
different measurements. [Lovas, 2004, Table 4 and its introduction](https://www.nist.gov/system/files/documents/srd/jpcrd644.pdf)
use expanded uncertainties (k = 2) and distinguish measured Type B values
taken from the cited sources from calculated Type A values. These data
support molecular attribution. A catalogue neighbor alone cannot identify
the observer's chosen rest convention.

* **H I.** The 21 cm ground-state hyperfine transition F=1→0 has an
  unperturbed measurement of 1420.405751768 MHz with quoted uncertainty
  0.002 Hz in [Hellwig et al., p. 207](https://tf.nist.gov/general/pdf/13.pdf#page=8).
  The operational integer nominal is 0.768 Hz lower.
* **Ground OH.** For ²Π₃/₂, J=3/2, in order of increasing frequency,
  F=1→2, 1→1, 2→2, 2→1 correspond to 1612.230825(15),
  1665.401803(12), 1667.358996(4) and 1720.529887(10).
  The [2015 comparison of Lev and Hudson measurements](https://iopscience.iop.org/article/10.1088/1367-2630/17/4/045014)
  also lists the earlier values matching the RT4 templates.
* **Excited OH.** [Lovas, pp. 186–187](https://www.nist.gov/system/files/documents/srd/jpcrd644.pdf#page=10)
  lists 4765.562(3) for ²Π₁/₂ J=1/2 F=1→0. For ²Π₃/₂ J=5/2 the
  6016.746(8), 6030.747(5), 6035.092(5) and 6049.084(8) components
  are F=2→3, 2→2, 3→3 and 3→2. Label rounding does not change frequency.
* **Methanol.** [Müller, Menten & Mäder, Tables 1–2](https://www.aanda.org/articles/aa/pdf/2004/48/aa1384.pdf#page=7)
  give 6668.5192(8) for 5₁→6₀ A⁺. The 800 Hz uncertainty is at
  [2σ for Breckenridge & Kukolich](https://iopscience.iop.org/article/10.1088/0004-637X/738/1/26).
  RT4 retains its 1200 Hz lower convention. For 2₀→3₋₁ E,
  [Table 2](https://www.aanda.org/articles/aa/pdf/2004/48/aa1384.pdf#page=8)
  gives Gaines et al. 12178.595(3), while Table 1 gives 12178.597(4).
  The registry retains the former. The original 1995 ADS PDF could not
  be reopened here. The comparison uses the published compilations and
  [earlier SALSA review](spectral-transitions-st2-3.md).
* **Water.** [Lovas, Table 4](https://www.nist.gov/system/files/documents/srd/jpcrd644.pdf)
  lists multiple 6₁₆→5₂₃ components, including 22235.044(5),
  22235.077(6) and 22235.120(5). RT4 uses 22235.080 as a setting.

### Formaldehyde

[Lovas, Table 4, pp. 185–186](https://www.nist.gov/system/files/documents/srd/jpcrd644.pdf#page=9)
identifies distinct measured H₂¹³CO 1₁₀–1₁₁ components near both
settings (laboratory key Tuc71). These are **two RT4 settings for the
same rotational transition**. The tabulated quantum labels below identify
candidate components only. Δ is operational minus published frequency.

| RT4 MHz | Candidate MHz | Δ Hz | Tabulated hyperfine labels | Other candidates in the window, MHz |
|---:|---:|---:|---|---|
| 4592.976 | 4592.9759(3) | +100 | (3/2, 1/2) → (1/2, 3/2) | 4592.9738, 4592.9857 |
| 4593.098 | 4593.0985(2) | −500 | (1/2, 3/2) → (3/2, 3/2) | 4593.0961, 4593.0994 |
| 4829.664 | 4829.6639(2) | +100 | F=2→1 | 4829.6594, 4829.6664 |

The last row refers to H₂CO 1₁₀–1₁₁ (Kuk75). All six listed
components from 4829.6412 to 4829.6710 MHz fit its interval. Even the
narrow isotope windows include multiple components. The 4593.098
setting differs from the candidate by more than its quoted 200 Hz.
The evidence supports the requested isotope-specific ASCII labels,
without establishing that RT4 selected any one component, a blend or
a centroid. No laboratory value, uncertainty or reduction target was
assigned to these three entries. Seek receiver definitions or observing
logs before drawing such conclusions.

### 2178.595 MHz

The supplied [A2S list](legacy_code/a2s.f#L47) and
[integer selection](legacy_code/a2s.f#L327) retain the literal value.
[RT4S](legacy_code/rt4s.f) supplies no clarifying assignment.
[Desktop's initial a3s.py](https://github.com/dachshund-ncu/simpleSingleDishDataReductor/blob/064d47c84ab42e6c9ac9419c5c7830e58eda0054/a3s.py#L58)
already copied it, with integer selection at lines 394–401. The later
catch-all writer is weak evidence. Searches of the available source,
archive scripts and observed settings found no authoritative receiver
definition, telescope record or 2.178 GHz declaration identifying this
line. A missing leading digit remains a hypothesis. Leave the historical
bucket and modern unknown behavior intact.

## FITS and scientific compatibility matrix for [#14](https://github.com/dachshund-ncu/rt4-docs/issues/14)

The [writer](../ncu_salsa_rt4/reduced_fits.py) serializes supplied or
reduced values without normalization. Both `STRICT` and `SSDDR_SUPPLIED`
use reversed Float32 circular columns. The LHC grid supplies `FREQ`
and `RESTFRQ`. `FREQ1/2` retain the respective effective MHz × 10⁶.
The registry policy uses the first selected BBC record in scan zero for
each hand when its effective frequency agrees with the row, preserving
token precision. Otherwise it classifies the row frequency. Unbound
supplied data get `RESTPOL=unknown` with no invented declaration,
correction, decision, change or hand-count cards.

| Hands | Registry MOLECULE | TRNCONF | Grid evidence |
|---|---|---|---|
| 6035.100 / 6035.100 | exOH 6035 | False | Same |
| 6030.800 / 6030.801 | exOH 6031 | False | Different, normal strict reduction refused without explicit mismatch permission |
| 4592.977 / 4593.100 | UNKNOWN | True | Two known IDs |
| 4829.665 / 4828.600 | H2CO 4829.664 | True | Qualified LHC only |
| 1665.950 / 1665.450 | UNKNOWN | True | RHC alone cannot set label |
| 2178.595 / 2178.595 | UNKNOWN | False | Same |
| 4593.026000000000000001 / 4593.026 | UNKNOWN | True | Same binary64 grid, only RHC inside |

[RAW tests](../tests/test_rest_policy.py) use isolated four-scan G32
copies with substituted REST fields. The lags remain genuine but all
these tunings are synthetic, including deliberately unrealistic mixed
bands. The differential tests reconstruct 2.0 and verify its original
digest. Eleven cases cover every new window under bounded processing,
both serialization profiles and both label policies. They compare
the scan, pair, fold, stack, calibration, grids, samples, header cards,
table bytes and readback. The 6035.100 case uses the supplied CALTAB
snapshot. A separate exact/alias replay checks the integer boundary and
2178 bucket under both profiles. Other tests cover all 15 historical
buckets and Native controls. These experiments establish software
behavior only.

* `RESTPOL`, `RDECL1/2`, `RCHANG1/2`, `RCORR1/2`, `RHDIFF`, numerical
  tuning cards and `GRIDMATCH` stayed fixed for a given input and policy.
  `TUNDIFF1/2` and `TUNGRID1/2` accompany strict selection records.
  Supplied rows have no selection history. Check cross-scan differences
  independently of the first-scan label.
* Permitted differences are `TRNVER`, `TRNSHA`, `TRNID1/2`, `TRNMAT1/2`,
  `TRNCONF`, `MOLECULE`, transition HISTORY and the bounded explanation
  `RDECIS1/2`. For example 6035.100, 6030.800, 1665.450 and 4593.100
  become range matches with zero correction under Native and bounded.
  6668.600 and 12178.594730 also stay unchanged. 6668.519 stays native
  or changes by −1000 Hz under bounded.
* Legacy labels still use the frozen four-key lookup. Native and bounded
  products retain RAW provenance even with legacy labels. Exact replay
  plus legacy labels omits new cards. Archive the provenance separately.
  The [reader](../ncu_salsa_rt4/fits_spectrum.py) reverses back, masks 25
  edge channels, derives I and V and reconstructs its usual shared axis.

### Matched runs

Fedora 44 x86-64, CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0,
fitsio 1.4.2, PyYAML 6.0.3, pytest 9.0.2 and barycorrpy fork
`3251953265fe65344a8fa3e4e8ee374ce883a955`. Default CPU dispatch,
one OpenBLAS and OMP thread. The [frozen harness](../tests/regression/environment.py)
validated DE430, leap seconds and IERS resources with downloads disabled
and a fixed table-local test clock. The full suite used the local S.2/S.4
Desktop captures, pinned SSDDR observation adapter and Desktop 1.41
source at `9cd1f5f`. Historical audit failure counts predate the
[barycentric fix](barycentric-reproducibility-st2-2.md).

[Capture driver](../benchmarks/spectral_transitions.py) on both versions,
identical inputs within each policy, 18 archives × Native, bounded and
exact. Each pass used 560 scans and 280 ordered pairs, slots 3/2, all
pairs in order, first-order baseline over channels 1–4096 with 1% edge
exclusion, no final fit or RFI edits. M used frequency switching (2048
channels) and K used ON–OFF (4096). Each pass wrote 18 unscaled K-unit
products and 14 M-band table-calibrated Jy products with producer `audit`.

| Operation | Evidence and criterion | Result |
|---|---|---|
| Declarations and REST | Tokens, scan and slot indices, decisions, effective MHz, signed Hz change | All 54 declaration records (6720 slot occurrences) identical |
| RAW astronomy and DSP | Doppler km/s, sky and video MHz, rotation indices/phase, ACF, complex FFT inputs, transforms and calibrated mK arrays | 54/54 identical science and stage fingerprints |
| Pairs, baseline, fold, stack, calibration | K rows, contributions, masks, gains, K/Jy circular and Stokes spectra, RMS and SNR | 54/54 exact, no changed factors or decisions |
| Axes and export | Working MHz and km/s arrays, numerical headers, Float32 rows and SALSA velocity/LHC/RHC/I/V readback | 96/96 exact. Only TRNVER and TRNSHA changed on the 64 modern products |
| Historical reproduction | Exact tuning, legacy labels, same producer and astronomy | 32/32 complete files byte-identical to both 2.0 and a separate `f4bac30` control |
| Frozen SSDDR | [Strict reference files](../tests/reference/ssddr/test_calibration_products.py) and [supplied hashes](../tests/reference/ssddr/test_supplied_compatibility.py) | 5/5 strict byte comparisons and 10/10 supplied SHA-256 checks passed |

The differential criterion was exact equality. Independent grid formula
checks retained 10⁻¹⁰ MHz and 10⁻⁹ km/s absolute tolerances. No reference
product or tolerance changed. This does not certify absolute sky
frequencies, other hardware, unobserved epochs or archive eligibility.

| pytest scope | Baseline | 2.1 |
|---|---|---|
| Transition and REST policy | 111 passed, 6 warnings | 154 passed, 6 warnings |
| RAW regression and frozen SSDDR | Included in full run | 206 passed, 106 warnings separately |
| Full suite | 676 passed, 2 xfailed, 160 warnings | 719 passed, 2 xfailed, 160 warnings |

Zero failures or skips. Expected failures remain unvalidated pair semantics
and overlapping writers to a shared JSON path. Existing ACF divide/cast
and ERFA dubious-year warnings remain visible. Ruff passed on the three
changed Python files. An isolated CPython import directly from the
offline-built wheel resolved all 16 entries with the same digest.

## Reproduction

Use Bash in SALSA with the prepared [astronomy inputs](../AGENTS.md#astronomy-and-external-fixtures)
and existing local Desktop S.2/S.4 captures. Set `SALSA_DE430_FILE` for
a verified local kernel if it is absent from the Astropy cache. Sibling
checkouts are read-only sources. The commands create private outputs
under the ignored build directory. Use a fresh directory on each run.

```bash
P=$PWD
D=$(realpath ../simpleSingleDishDataReductor)
PY=$P/.venv/bin/python
mkdir -p build
T=$(mktemp -d "$P/build/rt4-042.XXXXXXXX")
export T PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SALSA_SSDDR_ROOT="$T/pin" PYTHONPATH="$P:$D/src"
export SALSA_DESKTOP_REFERENCE="$P/build/s2/desktop"
export SALSA_TIME_SERIES_REFERENCE="$P/build/s4/desktop/captures"
mkdir -p "$T"/{base,f4,pin/src/simpleSingleDishDataReductor/data,pin/tests/sample_data_k}
git archive c199912732b4abd4a26e991a12bcd5eeaa5b806c | tar -xf - -C "$T/base"
git archive f4bac30279d120b29acb9d840cd32f215eccd5a5 ncu_salsa_rt4 tests | tar -xf - -C "$T/f4"
for f in src/simpleSingleDishDataReductor/data/{numerics,observation}.py; do
  git -C "$D" show c44cf546474b50a7046ab2fc8a2011c7e494dffd:"$f" > "$T/pin/$f"
done
cp "$D/tests/sample_data_k/g111p25_20170318.tar.bz2" "$T/pin/tests/sample_data_k/"
cp "$D/src/simpleSingleDishDataReductor/data/exports.py" "$T/pin/src/simpleSingleDishDataReductor/data/"

opts=(-q -ra -o addopts= -p no:cacheprovider)
for src in "$T/base" "$P"; do
  (
    cd "$src"
    export PYTHONPATH="$src:$D/src"
    "$PY" -m pytest "${opts[@]}" tests/test_rest_policy.py tests/test_transitions.py
    "$PY" -m pytest "${opts[@]}"
  )
done
"$PY" -m pytest "${opts[@]}" tests/regression tests/reference/ssddr
ruff check --no-cache benchmarks/transition_census.py tests/test_rest_policy.py tests/test_transitions.py

"$PY" -m benchmarks.transition_census "$T/base/ncu_salsa_rt4/configs/transitions.yaml" \
  "$HOME/metvar_archive/fits_sources" "$P/.." > "$T/census.json"
```

The census also reads sibling `automated_data_reductor`, `rt4svpp` and
`rt4-simple-fits-viewer` samples. Missing collections or live archive
changes will affect counts. For the matched replay the following uses
the existing capture driver in each source context, including its
historical controls. The 2.0 and 2.1 runs used the same `capture`
function. Ignore only timing and traced peak in metrics.

```bash
driver=$P/benchmarks/spectral_transitions.py
(cd "$T/f4" && PYTHONPATH="$T/f4" "$PY" "$driver" "$D" "$T/historical")
(cd "$T/base" && PYTHONPATH="$T/base" "$PY" "$driver" "$D" "$T/old" --baseline "$T/historical")
"$PY" "$driver" "$D" "$T/new" --baseline "$T/historical"
"$PY" - <<'PY'
import json, os
from pathlib import Path
from astropy.io import fits
from ncu_salsa_rt4 import FitsSpectrum

root = Path(os.environ["T"])
old, new = root / "old", root / "new"
def metrics(p):
    data = json.loads(p.read_bytes())
    for name in ("seconds", "peak_mib"):
        data.pop(name, None)
    return data

runs = list(new.glob("*/*/metrics.json"))
files = list(new.glob("*/*/*.fits"))
assert (len(runs), len(files)) == (54, 96)
for p in runs:
    q = old / p.relative_to(new)
    assert metrics(p) == metrics(q)
    assert p.with_name("declarations.json").read_bytes() == q.with_name("declarations.json").read_bytes()
for p in files:
    q = old / p.relative_to(new)
    if p.parent.name == "legacy_exact":
        historical = root / "historical" / p.parent.parent.name / "legacy" / p.name
        assert p.read_bytes() == q.read_bytes() == historical.read_bytes()
    with fits.open(p) as a, fits.open(q) as b:
        assert a[0].header == b[0].header
        assert a[1].data.tobytes() == b[1].data.tobytes()
        for h in (a[1].header, b[1].header):
            for key in ("TRNVER", "TRNSHA"):
                h.remove(key, ignore_missing=True)
        assert a[1].header.tostring() == b[1].header.tostring()
    x, y = FitsSpectrum(str(p)), FitsSpectrum(str(q))
    for key in ("velocity_table", "lhc_tab", "rhc_tab", "i_tab", "v_tab"):
        assert getattr(x, key).tobytes() == getattr(y, key).tobytes()
PY
```
