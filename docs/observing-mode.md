# RT4-075 · Observing mode detection and resolution

Run the diagnostic on the unedited `PreparedObservation` already held by the application. Apply the PI-approved selection policy separately to its result. Both calls leave the prepared observation, admission checks and scientific defaults unchanged.

```python
from ncu_salsa_rt4 import ScanSet, programmatic
from ncu_salsa_rt4.observing_mode import (
    ModeRequest, ModeOrigin, detect_observing_mode, resolve_observing_mode,
)

# Keep the requested mode explicit. A diagnostic open allows the Tsys
# policy to reject individual pairs instead of losing the other slots.
raw = ScanSet(path, on_off=operator_on_off, compact_memory=True, allow_nonfinite_tsys=True)
prepared = programmatic.prepare_observation(raw)
result = detect_observing_mode(prepared)
print(result.suggestion.name, result.reason)
for slot in result.slots:
    print(slot.slot, slot.usable_pairs, slot.reason)
choice = resolve_observing_mode(ModeRequest.AUTO, result)
print(choice.requested, choice.suggestion, choice.effective, choice.origin, choice.reason)
if choice.origin is ModeOrigin.FALLBACK:
    print("FS · Auto fallback · detection indeterminate")
if choice.conflict:
    print("Manual selection conflicts with the detector")
```

## Selection policy

| Requested | Detector | Effective `RawMode` | Origin |
|---|---|---|---|
| AUTO | FREQUENCY_SWITCH | FREQUENCY_SWITCH | AUTOMATIC |
| AUTO | ON_OFF | ON_OFF | AUTOMATIC |
| AUTO | INDETERMINATE | FREQUENCY_SWITCH | FALLBACK |
| FREQUENCY_SWITCH | Any | FREQUENCY_SWITCH | MANUAL |
| ON_OFF | Any | ON_OFF | MANUAL |

`resolve_observing_mode` accepts a `ModeRequest`, an explicit `RawMode` or their string values (`auto`, `frequency_switch`, `on_off`). The caller must pass a detection. Missing or invalid input is an error. An indeterminate result retains the evidence and its original reason, including contradictions between spectral and timing evidence. `conflict` means a manual choice contradicts a determinate suggestion. An explicit choice with no suggestion is manual. Auto fallback only selects FS geometry. Even an observation with no usable pairs may receive that choice and must still fail scientific admission.

Future Desktop and Online integrations must display the effective mode and its origin, including a visible **FS · Auto fallback · detection indeterminate** indication. Keep the requested choice, diagnostic, effective mode, origin, reason and conflict in session and batch records. Evaluate each observation independently. Reuse its diagnostic when the operator changes the request. Warn on conflict and respect the explicit choice. No application defaults or existing explicit APIs have changed.

Resolution does not apply the mode to an existing grid. A caller changing modes must rebuild the mode-dependent grid and provenance as well as downstream decisions from the prepared pre-folding rows. Replacing just `prepared.on_off` leaves an inconsistent grid.

The detector reads original scan settings, relative timing and the existing paired K rows before any continuum fit or folding. It does no archive access, ACF correction or FFT. It skips nonfinite rows and uses the automatic Tsys limits on both original members of each slot. Missing original readings or substitution flags cannot produce votes. A slot with changing tuning or insufficient support abstains. The detector never grants an override.

## Evidence

- `pairs` counts input pairs. `slots` follows one-based file order. `displacement` is in unfolded bins. The standard hypothesis is two quarter-band LO steps. For a known alternative pass the full separation in MHz as `switch_throw_mhz`. Fractional-bin or out-of-range displacements are unsupported. This option only changes the diagnostic hypothesis.
- Each usable slot needs at least four pairs. Median profiles from the earlier and later halves are filtered separately. A seven-channel median, a coarse continuum and a nine-channel width test reduce sensitivity to narrow interference. Scores use median absolute deviation scaled by 1.4826. They are descriptive and have no probability interpretation.
- `correlation` and `autocorrelation` hold, respectively, Pearson correlation on the overlap and linear inner product divided by full energy, one value per block at the expected lag. `opposite_score` measures common resolved positive and displaced negative structure. FS requires repeatable profiles in multiple slots.
- `positive_score` and `positive_channel` describe a persistent excess and its zero-based channel when sufficiently one-sided. Tentative ON/OFF requires aligned excess in multiple slots, a repeated timing pattern compatible with slews and no strong displaced pair. The static pointing headers do not record actual OFF coordinates. Timing is a proxy. Shared interference, lost phases, OFF emission, absorption and different observing scripts can defeat these heuristics.

## Cadence boundaries and regression contract

At MJD 58000, adjacent binary64 dates are about 0.629 µs apart. The subtraction of two rounded dates carries up to two half-spacing errors. The detector uses one spacing at the largest absolute input MJD, converted to seconds. It allows a tie within that bound at Δt ≥ 2 × INT. For the strict return-minus-outward median gap > 0.25, it compares lower return bounds with upper outward bounds after dividing each interval by its own INT. A possible tie fails that test. This calculation only affects diagnostic comparisons. It leaves astronomy and Doppler timestamps intact.

The test-only [manifest](../tests/regression/switching_expected.csv) binds each original RAW hash and labelled path to its reviewed suggestion at `5f86207`. There are 37 FS suggestions, two ON/OFF suggestions and eight indeterminate FS observations. Auto therefore selects FS 45 times, including eight fallbacks, and ON/OFF twice. One fallback is ineligible for reduction. No expected classifications changed in this review. Any future change requires an explicit explanation and case-by-case review.

See [rt4-docs #74](https://github.com/dachshund-ncu/rt4-docs/issues/74) and the companion report in `docs/rt4-075/` of rt4-docs. Real ON/OFF evidence is limited to two sessions on one source. The validation set has no independent ON/OFF population. The tests in `tests/regression/test_switching.py` use two opens solely to check mode independence. `tests/test_observing_mode.py` covers synthetic counterexamples.
