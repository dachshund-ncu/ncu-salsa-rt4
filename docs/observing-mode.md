# RT4-075 · Advisory observing mode

Use the unedited `PreparedObservation` already held by the application. This is a diagnostic call. It does not select a reduction, authorize a stack or change any scan, mask, mode or provenance.

```python
from ncu_salsa_rt4 import ScanSet, programmatic
from ncu_salsa_rt4.observing_mode import ModeSuggestion, detect_observing_mode

# Keep the requested mode explicit. A diagnostic open allows the Tsys
# policy to reject individual pairs instead of losing the other slots.
raw = ScanSet(path, on_off=operator_on_off, compact_memory=True, allow_nonfinite_tsys=True)
prepared = programmatic.prepare_observation(raw)
result = detect_observing_mode(prepared)
print(result.suggestion.name, result.reason)
for slot in result.slots:
    print(slot.slot, slot.usable_pairs, slot.reason)
if result.suggestion is ModeSuggestion.INDETERMINATE:
    print("No reliable suggestion")
```

`FREQUENCY_SWITCH` and `ON_OFF` are suggestions. Explicit settings remain authoritative, including when a suggestion disagrees. Evaluate each observation independently. There is no implicit Auto policy. A future caller changing modes must rebuild the mode-dependent grid and provenance as well as downstream decisions. Replacing just `prepared.on_off` leaves an inconsistent grid.

The detector reads original scan settings, relative timing and the existing paired K rows before any continuum fit or folding. It does no archive access, ACF correction or FFT. It skips nonfinite rows and uses the automatic Tsys limits on both original members of each slot. Missing original readings or substitution flags cannot produce votes. A slot with changing tuning or insufficient support abstains. The detector never grants an override.

## Evidence

- `pairs` counts input pairs. `slots` follows one-based file order. `displacement` is in unfolded bins. The standard hypothesis is two quarter-band LO steps. For a known alternative pass the full separation in MHz as `switch_throw_mhz`. Fractional-bin or out-of-range displacements are unsupported. This option only changes the diagnostic hypothesis.
- Each usable slot needs at least four pairs. Median profiles from the earlier and later halves are filtered separately. A seven-channel median, a coarse continuum and a nine-channel width test reduce sensitivity to narrow interference. Scores use median absolute deviation scaled by 1.4826. They are descriptive and have no probability interpretation.
- `correlation` and `autocorrelation` hold, respectively, Pearson correlation on the overlap and linear inner product divided by full energy, one value per block at the expected lag. `opposite_score` measures common resolved positive and displaced negative structure. FS requires repeatable profiles in multiple slots.
- `positive_score` and `positive_channel` describe a persistent excess and its zero-based channel when sufficiently one-sided. Tentative ON/OFF requires aligned excess in multiple slots, a repeated timing pattern compatible with slews and no strong displaced pair. The static pointing headers do not record actual OFF coordinates. Timing is a proxy. Shared interference, lost phases, OFF emission, absorption and different observing scripts can defeat these heuristics.

See [rt4-docs #74](https://github.com/dachshund-ncu/rt4-docs/issues/74) and the companion report in `docs/rt4-075/` of rt4-docs. Real ON/OFF evidence is limited to two sessions on one source. The validation set has no independent ON/OFF population. The tests in `tests/regression/test_switching.py` use two opens solely to check mode independence. `tests/test_observing_mode.py` covers synthetic counterexamples.
