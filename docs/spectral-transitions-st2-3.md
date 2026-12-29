# Configurable historical REST normalization in SALSA 0.3.0

**RT4-073 clarification.** The PI confirmed frequency switching for G111.25 on 2017-03-18. The historical ON/OFF runs for this archive are computational stress tests. Processing choices for the other K-band fixtures also carry no independent evidence of acquisition mode. Use FS for scientific comparisons of the confirmed observation.


S.T2.3 · 21 December 2026 · PI decision and implementation review

**The production default reproduced the historical scientific results on all 18 genuine archives, 560 scans and 280 pairs.** Four methanol observations required a −1000 Hz adjustment. The other fourteen observations retained every declaration. Complete historical replay reproduced all 32 FITS files byte for byte. Explicit Native matched the [S.T1/S.T2 implementation](spectral-transitions-st1-st2.md) on all 18. The modern FITS profile adds provenance and changes the header bytes.

## Known scientific limitation: Historical 6.7 GHz methanol rest frequency

**The project Principal Investigator explicitly retains 6668.518 MHz for continuity with long-term RT4 monitoring products.** This historical value is less accurate as a representation of the published laboratory reference. Never present it as the best available laboratory determination. Consider the difference when comparing absolute velocities with independently reduced datasets.

[Breckenridge & Kukolich (1995), ApJ 438, 504–505, Table 1](https://articles.adsabs.harvard.edu/pdf/1995ApJ...438..504B) measured the CH₃OH 5₁ → 6₀ A⁺ transition using pulsed-beam Fourier transform microwave spectroscopy. They give **6668.5192 ± 0.0008 MHz**. The table note specifies **2σ** for the indicated uncertainties. [Müller, Menten & Mäder (2004), *Accurate rest frequencies of methanol maser and dark cloud lines*, A&A 428, 1019, Table 1](https://www.aanda.org/articles/aa/pdf/2004/48/aa1384.pdf#page=7) tabulate 6668.5192(8) MHz and attribute it to that measurement. The last-place uncertainty is **800 Hz**. The **±2000 Hz** correction interval around the historical value is an operational project decision.

The RT4 value is **1200 Hz below** the laboratory center. For the radio definition `v = c(1 − f/f₀)`, changing the reference at a **fixed sky frequency** near line center gives a scale of `299792.458 × 1200 / 6668519200 ≈ 0.054 km/s`. The lower reference gives a lower velocity at fixed positive frequency. This comparison does **not** establish a measured absolute error of 0.054 km/s in each spectrum. Real tuning changes the rotation, samples and reconstructed grid together. The genuine Native comparison below involves a different, 1000 Hz input difference.

## Historical and numerical contracts

The maintainer traces the convention to the A2S/RT4S workflow around 2008. The supplied `a2s.f` is dated 5 May 2011. Its changes since January 2008 mention per-BBC REST, lines 47–49 list all 15 constants, and lines 327–335 select a value by integer MHz, falling back to the declaration. The supplied `rt4s.f` belongs to the downstream workflow. I found the substitution itself in A2S. The dates do not pinpoint the first implementation. The [earlier audit](spectral-transition-audit.md#literal-settings-and-exact-matching-intervals) traces the rule through SSDDR and SALSA.

| `rest_policy` on `Scan` or `ScanSet` | Scientific input | Profile |
|---|---|---|
| `legacy_bounded` (default) | Use the configured historical value only in a closed correction interval. Otherwise retain the parsed declaration. | `SALSA_RAW_BOUNDED` |
| `native` | Use every declared binary64 MHz value unchanged, as at `0e61363b02d31945ef1dcf20c63a428e94045f9d`. | `SALSA_RAW_NATIVE` |
| `legacy_exact` or `legacy` | Apply the ordered 15-template algorithm of `f4bac30279d120b29acb9d840cd32f215eccd5a5`. | `SALSA_RAW` |

`RestFrequencyPolicy.LEGACY` preserves the old string in provenance. Its `canonical` value is `LEGACY_EXACT`, so either spelling satisfies the same plan assertion. Exact replay alone takes the integer mask of the original MHz vector, then writes each match in order. For positive template `T` its bucket is `[int(T), int(T)+1)` MHz. The last matching assignment would win. No current buckets overlap. The original binary64 constants, including 2178.595, remain frozen in [scan.py](../ncu_salsa_rt4/scan.py). The historical FITS lookup is separately frozen. Both are replay contracts. The packaged YAML is the sole configurable catalog.

Every genuine RAW record has its own token. SALSA parses it once as the historical binary64 MHz science input. For identification and interval decisions it also shifts the original decimal token by exactly six powers of ten to Hz, then compares it to integer endpoints. No rounding to Hz, integer-MHz fallback, nearest line, uncertainty multiplier or epsilon is used. Even an out-of-range token that would round to an endpoint in binary64 cannot authorize normalization. The selected integer Hz reference is divided by one million for the original MHz calculations. `replaced` compares actual numerical MHz settings. `correction_hz` is zero when unchanged, otherwise the signed difference between the decimal effective reference and original token in Hz. A repeated tuning entry never feeds the normalized value back into the rule. Reprocessing an already processed scan remains unsafe for unrelated stateful stages.

The only changed numerical input is REST. The same existing Doppler, LO, channel, phase, FFT, temperature, pairing, folding, fitting, stacking, noise, calibration and FITS reader code operates on that input. A calibration band still uses effective MHz / 1000. Band admission, ONNX features, model or application decisions and archive policies have no new rules here.

## Registry and validation

[Packaged registry](../ncu_salsa_rt4/configs/transitions.yaml) · [loader](../ncu_salsa_rt4/transitions.py) · schema 2 · registry `2.0` · SHA-256 `5a541eab82dc74e6bd6f41eb9180f887a15b0fb2b53a02d4056eea34cfc3468e`

The 13 active identities are listed here. Frequencies and closed bounds are in Hz. Exact means the identification nominal alone. A dash means no configured value. Only one row permits correction.

| Identifier | FITS label | Identification nominal | Identification interval | Reduction | Correction |
|---|---|---:|---|---:|---|
| `ch3oh_6668` | CH3OH 6668 | 6668518000 | 6652518000–6684518000 | 6668518000 | 6668516000–6668520000 |
| `ch3oh_12178` | CH3OH 12178 | 12178595000 | 12162595000–12194595000 | — | — |
| `h2o_22235` | H2O 22235 | 22235080000 | 22219080000–22251080000 | — | — |
| `hi_1420` | HI 1420 | 1420405751 | Exact | 1420405751 | — |
| `oh_1612` | OH 1612 | 1612231010 | Exact | 1612231010 | — |
| `oh_1665` | OH 1665 | 1665401840 | Exact | 1665401840 | — |
| `oh_1667` | OH 1667 | 1667359030 | Exact | 1667359030 | — |
| `oh_1720` | OH 1720 | 1720529980 | Exact | 1720529980 | — |
| `exoh_4765` | exOH 4765 | 4765562000 | Exact | 4765562000 | — |
| `exoh_6017` | exOH 6017 | 6016746000 | Exact | 6016746000 | — |
| `exoh_6031` | exOH 6031 | 6030747000 | Exact | 6030747000 | — |
| `exoh_6035` | exOH 6035 | 6035092000 | Exact | 6035092000 | — |
| `exoh_6049` | exOH 6049 | 6049084000 | Exact | 6049084000 | — |

The three wide intervals preserve S.T1 identification. Excited OH did not inherit those widths. The eight added exact settings have independently supported identities. Their new printable labels are SALSA metadata choices. No corresponding downstream admission has been assumed.

**Laboratory metadata.** For the 12.2 GHz 2₀ → 3₋₁ E line, [Müller et al., Table 2](https://www.aanda.org/articles/aa/pdf/2004/48/aa1384.pdf#page=8) give Gaines et al. (1974) at 12178.595(3) MHz. The registry records 12178595000 ± 3000 Hz for that specific reference. Table 1 and Breckenridge & Kukolich give 12178.597(4) MHz. The two sources do not resolve the historical 2178.595 question. The water identification is the established 6₁₆ → 5₂₃ setting. [Lovas (2004), Table 4](https://www.nist.gov/system/files/documents/srd/jpcrd644.pdf) lists multiple hyperfine components around 22235.080 MHz. The registry assigns no single laboratory frequency or uncertainty to this operational setting. The other laboratory values are listed below.

### Schema and extensions

The root requires `schema_version`, a printable string `registry_version` and a nonempty mapping `transitions`. A custom file replaces the entire catalog for that load. For example, these **synthetic test definitions** demonstrate how to add an identity and an asymmetric rule.

```yaml
schema_version: 2
registry_version: "test-1"
transitions:
  test_a:
    molecule: TEST
    fits_label: TEST A
    identification_frequency_hz: 4100000000
    identification_range_hz: [4099000000, 4101000000]
  test_b:
    molecule: TEST
    fits_label: TEST B
    reduction_frequency_hz: 4200000000
    identification_range_hz: [4199999000, 4200001000]
    correction_range_hz: [4199999999, 4200000003]
    notes: "Synthetic asymmetric test only"
```

To widen the upper side of the test rule by 2 Hz, change only `correction_range_hz` to `[4199999999, 4200000005]`, give the file a new registry version and reload the archive. Changing the identification bounds alone never expands this permission. Do not copy illustrative widths into an observing configuration without approval.

- The key is the stable ID. Require `molecule` and `fits_label`. IDs begin with a lowercase ASCII letter and use lowercase letters, digits or underscores. Labels and optional `aliases` are unique, printable, FITS-sized ASCII. `UNKNOWN` is reserved. Aliases work only for explicit label lookup.
- Set `identification_frequency_hz` separately or omit it to use `reduction_frequency_hz` as the identification nominal. One of these is required. Omitted `identification_range_hz` gives a singleton. Identification contains its nominal. Omitted `correction_range_hz` gives **no** replacement, even with a reduction frequency. Correction must contain its reduction reference and stay wholly inside identification. A shared endpoint between identities is ambiguous and invalid, so correction intervals are also disjoint.
- Numerical tuning references, identification nominals and interval endpoints are positive integer Hz through 2⁵³. Optional `laboratory_frequency_hz` and `laboratory_uncertainty_hz` allow finite fractional Hz up to 2⁵³, positive for frequency and nonnegative for uncertainty. The optional `laboratory_reference` mapping has `authors` and integer `year`. Reference or uncertainty requires a laboratory value. Use `references` for a list of source strings and `notes` for text. Laboratory fields never enter numerical reductions.
- PyYAML safe loading rejects malformed documents, duplicate or non-text keys, unknown fields, explicit nulls, invalid labels and invalid numbers before exposing the frozen snapshot. Nested sequences become tuples. The complete digest covers normalized definitions sorted by identification bounds, schema and registry versions, including references and notes. Compact ASCII JSON with sorted object keys feeds SHA-256. Mapping order and YAML formatting do not change it. Even metadata-only edits change the digest and require a new load for a different snapshot.
- **Schema 1 compatibility** uses the original `rest_frequency_hz`, `frequency_range_hz` and optional `description` fields and preserves the old digest. It rejects correction fields. The original packaged v1 file still gives `b1452789aa5369b92bb57365ca3c086a54d4acb984035b7274cd4ff0b1f2767f`. Under bounded processing that file always preserves declarations. For migration rename these three fields to `identification_frequency_hz`, `identification_range_hz` and `notes`. Add a numerical rule only after review. The Python `Transition` retains the original identification accessors alongside the explicit names.

## Loading, reduction and provenance

```python
from pathlib import Path
from ncu_salsa_rt4 import ScanSet, load_transition_registry
from ncu_salsa_rt4 import programmatic as api
from ncu_salsa_rt4.calibration import no_calibration
from ncu_salsa_rt4.reduced_fits import write_reduced_fits

source = Path("tests/data/archives/g32p74_20260226.tar.bz2")
registry = load_transition_registry()  # Or load_transition_registry("custom.yaml")
raw = ScanSet(source, registry=registry, compact_memory=True)
prepared = api.prepare_observation(raw, rest_policy="legacy_bounded")
record = prepared.scans[0].rest_frequencies[2]
assert (record.token, record.effective_mhz, record.correction_hz) == ("6668.519", 6668.518, -1000)
print(record.identification.kind, record.identify().kind)  # range, exact
print(prepared.tuning_diagnostics(3))

ids = tuple(range(len(prepared.pairs)))
fit = api.ScanBaseline(1, ((1, 4096),), edge_fraction=0.01)
decisions = tuple(api.ScanDecision(i, fit) for i in ids)

def hand(slot):
    return api.PolarizationPlan(slot, decisions, ids, api.FinalDecision(None), no_calibration())

plan = api.ReductionPlan(hand(3), hand(2), rest_policy="legacy_bounded", registry=registry)
result = api.reduce_observation(prepared, plan)
write_reduced_fits(result.product, "bounded.fits", producer_release="audit")

native = ScanSet(source, rest_policy="native")
exact = ScanSet(source, rest_policy="legacy_exact")
replay = api.reduce_observation(exact, api.ReductionPlan(hand(3), hand(2)))
write_reduced_fits(replay.product, "historical.fits", producer_release="audit", label_policy="legacy")
```

The example uses the comparison plan with fresh destinations and prepared astronomy resources. The windows illustrate a reproducible test. Assess channel and pair choices separately for scientific work.

`Scan(filename, onOFF=False, *, rest_policy=..., registry=..., scan_index=0)` and `ScanSet` bind a validated snapshot before any tuning. Explicit files are read once when the caller loads them. The package uses a memoized `importlib.resources` snapshot. There is no global setter or lookup in Desktop, Online or the archive. Both Doppler entry points, scalar and optimized ACF and serial and threaded processing share the decision path. The standalone scan exposes records after tuning.

Each frozen `RestFrequencyRecord` retains zero-based scan occurrence, one-based BBC slot, original token, declared and effective MHz, policy, declared identification, configured historical and laboratory values when known, registry version and digest. `identification.transition` carries the full definition including uncertainty. `identify()` describes the effective value. A mismatch in supplied snapshot is an error. Bounded decisions distinguish `already_at_reference`, `normalized`, `outside_correction_range`, `correction_not_configured` and `unidentified`. The other two decisions are `native` and `legacy_exact`. Replay can replace an unidentified declaration. The complete history survives in `raw.reduction_provenance`, `prepared.raw_provenance`, `result.raw_provenance` and `result.product.observation.raw_provenance`.

Preparation and `ReductionPlan` can assert policy and registry. The selected settings follow prepared identity, stack selection, final edits and calibration. An existing prepared observation cannot be retuned. Load again and invalidate derived work when changing settings. Retain the source hash, resource and reduction choices, policy, registry file and digest with cached work. Never mix contributions across prepared identities, even if they have the same REST. External inputs without history remain unbound.

### Cross-scan and polarization diagnostics

The first scan still defines each working grid. `prepared.tuning_diagnostics(slot, accepted)` uses selected pair occurrences in order. `selection.differences` survives into each hand. A changed declaration with unchanged effective REST has `same_effective_rest=True`. Inspect the records for recognized out-of-bounds settings even when **all** scans have the same setting. An effective change can indicate an incompatible grid with the same line ID. Different recognized IDs indicate a transition conflict. Hardware, POL, observing frequency, BBCFR, FREQA and LO differences remain visible. An odd frequency-switch member differing only in switch-related settings is a possible phase change. Parity alone cannot prove it. ON–OFF has no such flag.

Native and bounded stacking warn for differences beyond possible phase-only changes. Exact retains historical warning behavior. There is no new filtering, resampling, automatic rejection or phase inference. Existing grid mismatch and selection checks still apply. The two hand slots are independent. Compare their original declarations even when final grids match.

## FITS contract

Both strict and SSDDR supplied profiles retain their existing sample orientation and Float32 circular columns. The default label policy is `registry`. The writer never performs tuning. It uses the bound snapshot, rejecting a conflicting one. Unbound external products can use an explicit identification snapshot. With no RAW history, `RESTPOL=unknown` and no invented original declarations, changes or decisions.

| HDU 1 | Meaning |
|---|---|
| `RESTPOL` | Recorded policy spelling, including `legacy_bounded` for the new default |
| `FREQ`, `RESTFRQ`, `FREQ1`, `FREQ2` | Effective Hz, shared from LHC and separately LHC/RHC, using the existing MHz × 1e6 arithmetic |
| `RDECL1/2`, `RCHANG1/2` | First scan’s declared Hz and actual numerical change flags for the selected slots |
| `RDECIS1/2`, `RCORR1/2` | First scan’s decision and signed adjustment in Hz |
| `RHDIFF` | Number of all RAW occurrences with unequal declarations for the two selected slots, before pair selection |
| `TRNVER`, `TRNSHA` | Registry version and complete digest |
| `TRNID1/2`, `TRNMAT1/2`, `TRNCONF`, `MOLECULE` | Effective per-hand IDs, match kinds, disagreement flag and reference label |
| `TUNDIFF1/2`, `TUNGRID1/2`, `GRIDMATCH` | Changed selected occurrences, within-hand compatibility and final inter-hand grid agreement |

Two different known IDs yield `UNKNOWN` with conflict history. Known LHC and unknown RHC retain the qualified LHC-only label. An unidentified LHC never inherits the RHC label. A shared ID need not mean compatible grids. The in-memory records retain every token. Laboratory values are available through the bound registry, never written into the frequency cards.

G32 on 26 February gave `RESTPOL=legacy_bounded`, all four effective cards 6668518000 Hz, both declared cards 6668519000 Hz, both flags true, both adjustments −1000 Hz and `MOLECULE=CH3OH 6668`. The legacy label policy uses the old four-key LHC lookup. It accepts no explicit writer registry. For native and bounded RAW it still emits RAW provenance. Exact tuning plus legacy labels restores the original schema without new cards. Matching bytes also requires identical observation, scientific resources, settings, decisions and producer version. Preserve replay provenance externally.

## All 15 historical templates

Rows are in original assignment order. **Every row** historically replaced its entire integer-MHz bucket and still does in exact mode. A label in the use column denotes a historical FITS writer key. A dash in that column indicates template use only. “None” in the local column means zero matching genuine RAW declarations and no corresponding product in the local header census. Catalog detections elsewhere support identities without establishing RT4 intent. Laboratory uncertainties below are quoted as tabulated, without assuming one common confidence convention.

| # | Historical MHz | Identity and confidence | Laboratory or candidate frequency MHz ± uncertainty Hz | Historical label / local evidence | Recommended identification / correction |
|---:|---:|---|---|---|---|
| 1 | 1420.405751 | H I 21 cm, high, also identified in SALSA history | 1420.405751768 ± 0.002 Hz [H] | — / none | Exact / none |
| 2 | 1612.23101 | OH ground satellite, high | 1612.230825 ± 15 Hz [G] | — / none | Exact / none |
| 3 | 1665.40184 | OH ground main, high | 1665.401803 ± 12 Hz [G] | — / none | Exact / none |
| 4 | 1667.35903 | OH ground main, high | 1667.358996 ± 4 Hz [G] | — / none | Exact / none |
| 5 | 1720.52998 | OH ground satellite, high | 1720.529887 ± 10 Hz [G] | — / none | Exact / none |
| 6 | 6668.518 | CH₃OH 5₁ → 6₀ A⁺, high | 6668.5192 ± 800 Hz, 2σ [M] | CH3OH 6668 / 400 scans, 58,864 M headers | ±16 MHz / ±2 kHz approved |
| 7 | 6030.747 | OH J=5/2, F=2→2, high | 6030.747 ± 5000 Hz [L] | exOH 6031 / none | Exact / none |
| 8 | 6035.092 | OH J=5/2, F=3→3, high | 6035.092 ± 5000 Hz [L] | exOH 6035 / none | Exact / none |
| 9 | 6049.084 | OH J=5/2, F=3→2, high | 6049.084 ± 8000 Hz [L] | — / none | Exact / none |
| 10 | 6016.746 | OH J=5/2, F=2→3, high | 6016.746 ± 8000 Hz [L] | — / none | Exact / none |
| 11 | 4765.562 | OH J=1/2, F=1→0, high | 4765.562 ± 3000 Hz [L] | — / none | Exact / none |
| 12 | 4592.976 | Plausible H₂¹³CO 1₁₀–1₁₁, component uncertain | One nearby component 4592.9759 ± 300 Hz [L] | — / none | Defer / none |
| 13 | 4593.098 | Plausible H₂¹³CO 1₁₀–1₁₁, component uncertain | One nearby component 4593.0985 ± 200 Hz [L] | — / none | Defer / none |
| 14 | 4829.664 | Plausible H₂CO 1₁₀–1₁₁, selected component uncertain | F=2→1 at 4829.6639 ± 200 Hz, F=2→2 at 4829.6594 ± 200 Hz [L] | — / none | Defer / none |
| 15 | 2178.595 | Unresolved, no secure identity | No verified assignment or uncertainty | — / none | Defer / none |

- **[H]** [Hellwig et al., p. 207](https://tf.nist.gov/general/pdf/13.pdf#page=8) report the unperturbed hydrogen hyperfine measurement. The nominal integer Hz is retained for identification.
- **[G]** [Ground-state OH measurements, New Journal of Physics 17, 045014](https://iopscience.iop.org/article/10.1088/1367-2630/17/4/045014/pdf#page=14) compare the earlier values matching the four templates with the Hudson et al. main-line and Lev et al. satellite-line results. The latter two experiments supply the registry laboratory data.
- **[M]** [Breckenridge & Kukolich, Table 1](https://articles.adsabs.harvard.edu/pdf/1995ApJ...438..504B) and [Müller et al., Tables 1–2](https://doi.org/10.1051/0004-6361:20041384) are discussed above.
- **[L]** [F. J. Lovas, NIST Recommended Rest Frequencies, 2004, Table 4](https://www.nist.gov/system/files/documents/srd/jpcrd644.pdf) gives the measured values, uncertainties, underlying references and astronomical detections. See also the [excited-OH observing table](https://articles.adsabs.harvard.edu/pdf/1985ApJ...295..183J#page=2). Multiple formaldehyde components lie near each candidate. Proximity does not identify which reference the observer intended.

The [audit census procedure](spectral-transition-audit.md#verification-and-reproduction) was repeated read-only. It found 18 distinct tracked RAW archives with the same three declarations and 59,654 local FITS headers. M-band contained 42,406 products at 6668518070 and 16,458 at 6668518000 Hz. X-band contained 305 CH3OH 12178 headers at 12178595000 and **481 conflicting CH3OH 6668** headers at 12178594730 Hz. Four K-band products used 22235080000 Hz. A FITS header does not establish the original RAW setting. No original file or admission rule changed.

### Recommendations for future maintainer approval

| Settings | Recommendation | Evidence needed before any further correction |
|---|---|---|
| 6668 | Keep only the approved closed interval. Retain the published measurement separately. | Independent absolute velocity references and an explicit, versioned PI decision for a future convention |
| 12178 and 22235 | Keep identification only. Both lack historical integer buckets. | Genuine X RAW, producer history for the two X settings, and a water component or centroid convention with off-nominal RAW data |
| H I and four ground OH lines | Keep exact identification, defer intervals for each individual line. | Receiver line lists, period-specific settings, original RAW and independent velocity checks |
| Five excited OH settings | Keep singleton settings. Avoid a common broad interval across overlapping lines. | Per-hyperfine tuning records, simultaneous hands and verified reductions |
| 4592, 4593, 4829 | Withhold automatic identity and correction pending a component assignment. | Original instrument list with isotopologue and quantum labels. The first two settings are just 122 kHz apart. |
| 2178 | Retain only for exact replay. Never redirect it to X-band. | Authoritative hardware or source history resolving the possible missing digit |

Every unapproved non-nominal declaration in a historical bucket stays native under the packaged default. For example, 6035.092001 remains unchanged while exact replay subtracts 1 Hz. 2178.596 remains unidentified and unchanged while exact subtracts 1000 Hz. Likewise 6668.999 is recognized but retained, whereas exact subtracts **481000 Hz**. These changes could affect rotation, samples and downstream products. No such input was found among the 18 genuine archives.

## Boundary verification

All entries in this table identify as `ch3oh_6668`. The [RAW tests](../tests/test_rest_policy.py) exercise real parsing and the [registry tests](../tests/test_transitions.py) cover each configured endpoint and both directions of error.

| RAW MHz | Bounded MHz | Native MHz | Exact MHz | Bounded adjustment Hz |
|---:|---:|---:|---:|---:|
| 6668.515999 | 6668.515999 | 6668.515999 | 6668.518000 | 0 |
| 6668.516000 | 6668.518000 | 6668.516000 | 6668.518000 | +2000 |
| 6668.518000 | 6668.518000 | 6668.518000 | 6668.518000 | 0 |
| 6668.518070 | 6668.518000 | 6668.518070 | 6668.518000 | −70 |
| 6668.519000 | 6668.518000 | 6668.519000 | 6668.518000 | −1000 |
| 6668.519200 | 6668.518000 | 6668.519200 | 6668.518000 | −1200 |
| 6668.520000 | 6668.518000 | 6668.520000 | 6668.518000 | −2000 |
| 6668.520001 | 6668.520001 | 6668.520001 | 6668.518000 | 0 |
| 6668.525000 | 6668.525000 | 6668.525000 | 6668.518000 | 0 |
| 6668.999000 | 6668.999000 | 6668.999000 | 6668.518000 | 0 |

Coverage includes adjacent binary64 MHz values at both correction endpoints, longer decimal tokens just outside, scientific notation, one-Hz steps, adjacent Hz floats at every identification endpoint, all 15 historical buckets, an asymmetric −1/+3 Hz test rule, changed laboratory data and expanded identification. Simultaneous loads of the same four-member input with disjoint snapshot choices retained independent outputs. Mixed declarations normalized to a common grid remained traceable alongside changed transitions, incompatible grids and possible phase-only differences.

## Genuine comparison and acceptance

[Benchmark](../benchmarks/spectral_transitions.py) · [Figure generator](../benchmarks/spectral_transition_report.py) · [S.T1/S.T2 protocol](spectral-transitions-st1-st2.md#genuine-observations-and-benchmarks)

The installed wheel was compared with two independent, disposable Git archives. Unmodified `f4bac30` supplied historical outputs. A second control used that source with the template list cleared after parsing. Unmodified `0e61363` supplied the S.T1/S.T2 Native control. The ten available S.T2.1 scratch fingerprints for the five mandatory observations in both modes also matched the independent controls. No standalone S.T2.1 report was located.

The harness verified the frozen IERS, leap and DE430 resources and disabled downloads. BLAS used one thread. Sequential, optimized, full-buffer RAW reduction processed 14 SALSA observations and all four additional Desktop water observations. FS used 4 MHz and 2048 output channels. Water used ON–OFF, 8 MHz and 4096 channels. LHC used slot 3 and RHC slot 2. All adjacent pairs were accepted in order, first-order baseline over channels 1 through 4096 with 1% edge exclusion, no RFI edits and no final baseline. All were reduced in K. The 14 eligible observations also used the frozen CALTAB snapshot with time endpoint fallback allowed. Water had no table. No automatic selection or scientific truth claim is part of this comparison.

| Gate | Result |
|---|---|
| Effective REST and numerical comparisons against exact | **18/18 identical**, 560 scans and 280 pairs per policy. All 32 bounded scientific payloads and shared historical card values agreed. |
| Complete historical FITS export | **32/32 byte-identical** to `f4bac30`, comprising 18 unscaled and 14 calibrated products. |
| Native replay | **18/18 identical** S.T1/S.T2 scientific fingerprints, calibration factors and 32 FITS payloads. The old registry version and digest changed. The new separate provenance cards were added. |
| Same settings across all three | 14/18 identical including G30 and all four water observations. No mask or calibration-factor differences in any of the 18. |
| Bounded decisions on 2240 slots | 1280 already at reference, 320 normalized by −1000 Hz, 640 water settings without a correction rule. |

SHA-256 comparisons include array shape, dtype and bytes. The original science fingerprint retains every scan’s four-slot tuning, barycentric and LSR values, integer channels, fractional rotation and phase, calibrated samples, ordered pair rows, final grids, circular samples, noise and SNR for both export variants. The additional stage fingerprint includes windowed ACF, rotation buffers, full FFTs, intermediate tuning values and temperatures, fit residuals, contributions, masks, stacks, both axes and all working LHC, RHC, I and V rows. Comparisons also check calibration factors, peaks, integrals, noise, FITS payload bytes and card values. There was no tolerance relaxation or reference regeneration.

### Per-observation results

B, N, E stand for bounded, native and exact. N equals the original MHz declaration. B and E coincide throughout. Rotation is the first scan’s slot 3 `fc` in channels. Wall time includes loading, unscaled reduction and writing, then calibrated reduction and writing when available. Memory is the `tracemalloc` peak, excluding untracked native allocations. Additional trace collection is outside the measurement. Medians B/N/E were 1.857/1.812/1.856 s and 53.94/53.94/53.95 MiB. Shared-host single runs do not establish a performance ranking.

| Archive | Scans | N MHz | B=E MHz | B=E rotation | N rotation | Seconds B / N / E | MiB B / N / E |
|---|---:|---:|---:|---:|---:|---:|---:|
| `212p06_20140810` | 30 | 6668.518 | 6668.518 | 0.0894269 | 0.0894269 | 1.80 / 1.80 / 1.87 | 53.95 / 53.94 / 54.39 |
| `75p76_20180701` | 30 | 6668.518 | 6668.518 | 2.4364183 | 2.4364183 | 1.84 / 1.98 / 1.85 | 53.94 / 53.94 / 53.95 |
| `cepa_20220208` | 20 | 6668.519 | 6668.518 | 2.8890663 | 1.8650666 | 1.32 / 1.29 / 1.30 | 36.21 / 36.20 / 36.21 |
| `g111p25_20220225` | 20 | 6668.519 | 6668.518 | 4.2847552 | 3.2606328 | 1.29 / 1.31 / 1.29 | 36.21 / 36.20 / 36.21 |
| `g12p89_20160517` | 30 | 6668.518 | 6668.518 | -2.9856180 | -2.9856180 | 1.90 / 1.89 / 1.86 | 53.94 / 53.94 / 53.95 |
| `g21p023_20200313` | 20 | 6668.518 | 6668.518 | 0.3347213 | 0.3347213 | 1.30 / 1.27 / 1.30 | 36.21 / 36.21 / 36.21 |
| `g22p356_20131204` | 60 | 6668.518 | 6668.518 | 0.2961094 | 0.2961094 | 3.49 / 3.54 / 3.61 | 107.38 / 107.37 / 107.38 |
| `g23p207_20180120` | 30 | 6668.518 | 6668.518 | -3.5055083 | -3.5055083 | 1.87 / 1.76 / 1.77 | 53.94 / 53.94 / 53.95 |
| `g24p148_20170102` | 30 | 6668.518 | 6668.518 | -3.9350752 | -3.9350752 | 1.79 / 1.79 / 1.82 | 53.94 / 53.94 / 53.95 |
| `g25p411_20140920` | 30 | 6668.518 | 6668.518 | -3.1956223 | -3.1956223 | 1.89 / 1.77 / 1.79 | 53.94 / 53.94 / 53.95 |
| `g28p817_20180803` | 30 | 6668.518 | 6668.518 | -1.2360587 | -1.2360587 | 1.82 / 1.83 / 1.94 | 53.94 / 53.94 / 53.95 |
| `g30p398_20160517` | 30 | 6668.518 | 6668.518 | 0.8244273 | 0.8244273 | 1.92 / 1.99 / 1.94 | 53.94 / 53.94 / 53.95 |
| `g32p74_20260225` | 20 | 6668.519 | 6668.518 | -1.2263802 | -2.2503928 | 1.25 / 1.23 / 1.22 | 36.21 / 36.20 / 36.21 |
| `g32p74_20260226` | 20 | 6668.519 | 6668.518 | 0.2385129 | -0.7855010 | 1.32 / 1.27 / 1.22 | 36.21 / 36.20 / 36.22 |
| `g111p25_20160913` | 40 | 22235.080 | 22235.080 | -1.0941173 | -1.0941173 | 2.40 / 2.49 / 2.44 | 72.35 / 72.35 / 72.35 |
| `g111p25_20161026` | 40 | 22235.080 | 22235.080 | -2.7757081 | -2.7757081 | 2.42 / 2.44 / 2.43 | 72.35 / 72.35 / 72.36 |
| `g111p25_20170205` | 40 | 22235.080 | 22235.080 | 1.3632108 | 1.3632108 | 2.44 / 2.51 / 2.43 | 72.35 / 72.35 / 72.36 |
| `g111p25_20170318` | 40 | 22235.080 | 22235.080 | -1.7015413 | -1.7015413 | 2.40 / 2.45 / 2.42 | 72.35 / 72.35 / 72.36 |

### Where Native differs

Only the four observations declaring 6668.519 MHz differ from B or E. All have 20 scans with the same declaration in all slots. Below, Δ means Native minus bounded. The first rotation is slot 3. Spectral differences are maximum absolute, by sample index, in Float64 working Jy. The G32 February 26 unscaled differences are 0.745730943 K LHC and 0.729536478 K RHC.

| Observation | First `kanalf` B → N | Δ`fc` channels | Max LHC | Max RHC | Max I | Max V |
|---|---|---:|---:|---:|---:|---:|
| Cep A 2022-02-08 | 3069 → 3070 | −1.023999725 | 253.1693 | 8.42393 | 126.5874 | 126.5818 |
| G111.25 2022-02-25 | 3067 → 3068 | −1.024122360 | 2.74025 | 6.63251 | 4.49806 | 3.35728 |
| G32.74 2026-02-25 | 3073 → 3074 | −1.024012626 | 11.0911 | 10.4025 | 10.7468 | 0.59347 |
| G32.74 2026-02-26 | 3071 → 3072 | −1.024013942 | 10.8339 | 10.0063 | 10.4201 | 0.95963 |

Each entry below gives B (= E) / N. For a reproducible feature comparison use the largest signed working Stokes I sample excluding 25 channels at each end. The measurement CSV also retains full-row maxima. A maximum can switch between competing features. For example, the full G111.25 I maximum lies at channel 2043 / 2044. Integrals use signed trapezoids over all working samples on each product’s own velocity grid. They include baseline and switch features and should not be interpreted as isolated astrophysical line fluxes. Noise uses the established pooled final-spectrum windows `[20:400]` and `[-400:-20]`.

| Observation | Interior peak channel, one-based | Velocity km/s | Peak Jy | Integral Jy km/s | Noise Jy |
|---|---|---|---|---|---|
| Cep A 2022-02-08 | 1038 / 1039 | −2.407039 / −2.363115 | 580.380 / 581.009 | 73.93285 / 73.83645 | 0.363403 / 0.363254 |
| G111.25 2022-02-25 | 441 / 442 | −64.132224 / −64.088296 | 2.63536 / 2.63099 | 8.96886 / 8.93599 | 0.327198 / 0.326175 |
| G32.74 2026-02-25 | 1092 / 1093 | 37.962838 / 38.006762 | 48.8632 / 48.8390 | 23.69184 / 23.74416 | 0.174394 / 0.174310 |
| G32.74 2026-02-26 | 1092 / 1093 | 37.962838 / 38.006762 | 47.3288 / 47.3013 | 24.15901 / 24.22950 | 0.191220 / 0.191191 |

With 976.5625 Hz per RAW channel the extra 1000 Hz corresponds to about 1.024 channels before the Doppler factor. The four measured maxima moved one sampled channel, about +0.04392 km/s. The maximum change of the velocity array **at equal index** was only 6.742 × 10⁻⁶ km/s because both the reconstructed center and the radio denominator follow REST. The astronomy terms, factors and masks stayed equal. Among shared historical FITS values, differences were confined to `FREQ`, `RESTFRQ`, `FREQ1/2`, `FRQ_BEG/MID/END`, `VEL_BEG/END` and the per-hand frequency and velocity extrema. Historical extreme G23 amplitudes remain in all three modes.

### Generated scientific figures and records

Under `build/spectral-transitions-st2-3/` the generated files are local review artifacts. They are outside the packaged library and Git tracking.

| File | Contents |
|---|---|
| `comparison.pdf` | 20 pages with the transfer functions, measurement comparisons and a page per archive, starting with Cep A |
| `normalization.png` | Identity, exact bucket and bounded mapping, open and closed endpoints, ±2 kHz inset and laboratory center |
| `measurements.png` | Peak displacement, amplitudes, integrals and pooled noise in the four affected observations |
| `cepa_20220208.png` and 17 other archive PNGs | Each includes full spectra, a peak zoom and all three pairwise residuals for both hands and both Stokes rows. Plots use Jy when calibrated and K for water. Equal curves overlap. |
| `data/comparison.json` and `data/measurements.csv` | All 54 runs with input hashes, numerical fingerprints, decisions, noise, factors, elapsed time and traced peak. CSV includes 384 polarization measurements across K and Jy. |
| `data/headers.json` and `data/<archive>/<policy>/` | All 96 table headers and FITS products, individual `metrics.json`, `declarations.json`, `rows.npz` and `diagnostics.npz` with each scan’s four-slot tuning, rotation integer and fractional parts (truncation toward zero), actual `fc` and `fr`, stacks, masks, axes and Float64 spectra |
| `verification/` | Local control fingerprints, test logs, isolated smoke scripts and the exact YAML snapshot |

## Tests, packaging and downstream verification

All comparisons used separate disposable sources or application copies. The principal scientific environment was CPython 3.11.18, NumPy 2.4.2, Astropy 7.2.0, fitsio 1.4.2, PyYAML 6.0.3 and the existing barycorrpy fork at `32519532` on Linux x86-64.

| Check | Control | S.T2.3 |
|---|---|---|
| SALSA complete suite, pinned sibling adapter and optional Desktop fixtures | `0e61363`, 623 passed, 3 failed, 2 xfailed in 174.81 s | **669 passed, 3 failed, 2 xfailed** in 168.97 s. No skips. |
| Focused policy and registry tests | Earlier tests included in control | **111 passed** |
| Desktop 1.41, `9cd1f5f`, unit reduction | `f4bac30`, 99 passed | 99 passed |
| Online 0.4.1, `9bee5e3`, automation, review, reduction, viewer, transitions and archive pilot | `f4bac30`, 126 passed, 3 failed | 126 passed, same 3 failures |

**Existing astronomy failures.** `test_batched_time_station_planets_and_occurrences` hit the 15-day predictive IERS limit. `test_multiple_blocks_preserve_occurrences` failed exact equality at 1/131 values by 3.32836 × 10⁻¹¹ km/s. `test_shapiro_conjunctions_preserve_singular_masks` differed at 6/176 mask positions. The same three failed on the unmodified control. Under reference-compatible dispatch the latter two passed and the IERS failure persisted. No time, cache-age, resource, astronomy or tolerance policy was changed. The two expected failures concern unvalidated pair semantics and concurrent writes to one JSON destination. Ruff on the changed Python files reports only three pre-existing unused locals in `scan.py`. The existing divide/cast and ERFA warnings remain.

**Installation.** Dependency resolution covered 50 packages with development groups in a disposable copy. The editable install and wheel built from the sdist passed `uv pip check` on 3.11.18. Fresh wheels also passed dependency checks on 3.12.16, 3.13.18 and 3.14.11. The sdist and wheel both include the YAML. Missing 3.12/3.13 dependencies were fetched at installation. After installation, an isolated interpreter outside the source tree, with DNS and socket connections blocked, verified registry lookup, genuine G32 RAW reduction, programmatic preparation and FITS construction on all four interpreters. All returned the same digest and first slot 3 `fc=0.23851291125174612`. This is a functional cross-version check. Only 3.11 ran the full science comparison.

**Consumers.** Both checked-out dependency pins remained `f4bac30`. The installed wheel was placed first in the disposable test environments. The three Online failures were `test_bad_fields[legacy_frequencies-value27]`, `test_canonical_immutable_snapshot` and `test_reclassify_range_legacy_and_directory_without_decoding`. They reflect the prior archive transition assumptions. The read-only census independently found the same 481 X-band conflicts. No archive file was rewritten.

Both application loaders and writers processed genuine G32 and a synthetic four-scan X case. They exported the correct labels and 6668518000 / 12178595000 Hz effective settings. Online retained `RESTPOL=legacy_bounded`. Desktop’s supplied projection rebuilds metadata without the RAW record and therefore writes `unknown`. Each private Online staging check reported Ready with an identical-spectrum warning. Mixing Native and bounded G32 retained the existing `transition_mismatch` and `incompatible_grid` diagnostics. Only temporary copies and private test directories were used. No import or deployment occurred.

## Reproduction

Use Bash in this checkout, a prepared [astronomy environment](../AGENTS.md#astronomy-and-external-fixtures), the two local consumers and fresh scratch paths. Run the old driver from the exact S.T1/S.T2 revision to establish its Native result. Run the extended driver against `f4bac30` separately to include additional array checks. Never point a destination at a reference directory. The report below goes into a fresh subdirectory so earlier runs remain intact.

```bash
P=$PWD
D=$(realpath ../simpleSingleDishDataReductor)
V=$(realpath ../rt4-simple-fits-viewer)
T=$(mktemp -d)
PY=$P/.venv/bin/python
mkdir -p build/spectral-transitions-st2-3
O=$(mktemp -d "$P/build/spectral-transitions-st2-3/run.XXXXXXXX")
export P T D V O TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=$T/mpl
mkdir "$T"/{base,st1,package,check}
git archive f4bac30279d120b29acb9d840cd32f215eccd5a5 | tar -xf - -C "$T/base"
git archive 0e61363b02d31945ef1dcf20c63a428e94045f9d | tar -xf - -C "$T/st1"
cp -R pyproject.toml README.md LICENSE ncu_salsa_rt4 "$T/package/"
if test -f uv.lock; then cp uv.lock "$T/package/"; fi
(cd "$T/package" && uv lock --python "$PY" && uv sync --locked --no-dev --python "$PY" &&
  uv pip check --python .venv/bin/python && uv build --python .venv/bin/python --out-dir "$T/dist")
uv pip install --no-deps --target "$T/installed" "$T"/dist/*.whl
uv venv --python "$PY" "$T/wheel"
uv pip freeze --python "$T/package/.venv/bin/python" |
  grep -vE '(^-e |^ncu-salsa-rt4)' > "$T/runtime.txt"
uv pip install --python "$T/wheel/bin/python" --constraint "$T/runtime.txt" "$T"/dist/*.whl
uv pip check --python "$T/wheel/bin/python"
for v in 12 13 14; do
  uv venv --python "3.$v" "$T/v$v"
  uv pip install --python "$T/v$v/bin/python" "$T"/dist/*.whl
  uv pip check --python "$T/v$v/bin/python"
done
driver=$P/benchmarks/spectral_transitions.py
(cd "$T/base" && PYTHONPATH=$T/base "$PY" "$driver" "$D" "$T/complete")
(cd "$T/st1" && PYTHONPATH=$T/st1 "$PY" benchmarks/spectral_transitions.py "$D" "$T/native" --baseline "$T/complete")
(cd "$T/check" && PYTHONPATH=$T/installed:$P "$PY" "$driver" "$D" "$O/data" \
  --baseline "$T/complete" --native-baseline "$T/native")
uv pip install --python "$T/v12/bin/python" matplotlib==3.11.2
"$T/v12/bin/python" -IB benchmarks/spectral_transition_report.py "$O"
```

The old script reads the same `science`, `factors`, FITS and `rows.npz` as the original controls. For this review the old driver also ran separately against the unmodified `f4bac30` source. The extended control retains that fingerprint. Matplotlib is only used for the figures.

```bash
export SALSA_SSDDR_ROOT="$T/pin"
mkdir -p "$T/pin"/{src/simpleSingleDishDataReductor/data,tests/sample_data_k}
for file in src/simpleSingleDishDataReductor/data/{numerics,observation}.py; do
  git -C "$D" show c44cf546474b50a7046ab2fc8a2011c7e494dffd:"$file" > "$T/pin/$file"
done
cp "$D/tests/sample_data_k/g111p25_20170318.tar.bz2" "$T/pin/tests/sample_data_k/"
cp "$D/src/simpleSingleDishDataReductor/data/exports.py" "$T/pin/src/simpleSingleDishDataReductor/data/"
mkdir -p "$T/desktop"
cp -R "$D/src" "$T/desktop/"
export SALSA_DESKTOP_REFERENCE="$P/build/s5f/verification/desktop-s2-verified"
export SALSA_TIME_SERIES_REFERENCE="$P/build/s5f/verification/desktop-s4-verified/captures"
(cd "$T/st1" && PYTHONPATH=$T/st1:$T/desktop/src "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider)
PYTHONPATH=$P:$T/desktop/src "$PY" -m pytest -q -ra -o addopts= -p no:cacheprovider
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL \
  "$PY" -m pytest -q -o addopts= -p no:cacheprovider tests/regression/test_barycentric.py \
  -k 'batched_time or multiple_blocks or shapiro'
"$PY" -m pytest -q -o addopts= -p no:cacheprovider tests/test_rest_policy.py tests/test_transitions.py
```

For the isolated application suites follow the [consumer copy and pytest commands](spectral-transitions-st1-st2.md#consumer-checks) with `$T/base` then `$T/installed`. For S.T2.3 the G32 smoke test expects 6668518000 Hz and bounded provenance in Online. Use the independent Native G32 export for the mixed-grid trial. To repeat the offline check with the local verification scripts, run `(cd "$T/check" && "$T/wheel/bin/python" -IB "$P/build/spectral-transitions-st2-3/verification/offline.py")` and repeat with the other Python environments. Set `P` to this checkout as above so the script can find only the test resources after importing the installed wheel.

## Migration and remaining review

- Before 0.3.0, integer matching was implicit. Request `legacy_exact` (or the preserved `legacy` spelling) and historical labels for replay. From the intermediate S.T1/S.T2 candidate, explicitly request `native` to retain that default. The packaged configuration no longer changes any unapproved setting.
- Bind any custom snapshot on `ScanSet`, before preparation. Archive the original tokens, registry, policy and plan. Upgrade cache keys and propagate `ProductObservation` or its actual RAW provenance through supplied export paths before any consumer migration. Surface cross-hand and cross-scan differences to operators.
- **Open for 0.3.0 review** are the three existing astronomy failures, the separate Online archive test assumptions, Desktop provenance handoff and review of consumer decisions before changing pins. Genuine X, OH, H I and putative formaldehyde RAW controls remain unavailable. Confirm the new exact-only labels, component assignments, unresolved 2178 template, observing-era evidence and any further intervals independently. The 481 conflicting X headers need their own archival decision.
- No new numerical regression was detected on the tested workload. The comparison establishes replay on these inputs and resources. It cannot certify absolute frequency accuracy, other observing eras, automatic selection behavior or platform-wide bitwise equivalence. No release, downstream migration or historical data change was performed.
