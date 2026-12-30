"""Adversarial and permutation controls independent of the labelled RT4 spectra."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from astropy.time import Time

from ncu_salsa_rt4 import RawMode
from ncu_salsa_rt4.observing_mode import (
    ModeOrigin,
    ModeRequest,
    ModeSuggestion as Mode,
    detect_observing_mode as detect,
    resolve_observing_mode,
)
from ncu_salsa_rt4.programmatic import prepare_observation


def synthetic(pattern="fs", *, n=1024, throw=None, count=8, slow=False, bad=(), changed=False):
    """Feed prepared K differences. A header adapter supplies original scan readings."""
    rng = np.random.default_rng(42)
    x = np.arange(n)
    centre = n // 5
    spacing = n // 2 if throw is None else throw

    def feature(channel):
        return 12 * np.exp(-0.5 * ((x - channel) / 6) ** 2)

    on = feature(centre)
    fs = on - feature(centre + spacing)
    spike = np.zeros(n)
    spike[centre - 2 : centre + 3] = 1e5
    signals = {
        "fs": fs,
        "on": on,
        "off": -on,
        "both": on - feature(n // 2),
        "weak": fs * 0.01,
        "empty": np.zeros(n),
        "rfi": spike,
        "double_rfi": spike - np.roll(spike, spacing),
    }
    scans, pairs = [], []
    time = 0
    for i in range(count):
        for phase in (0, 1):
            temps = [30.0] * 4
            replaced = [False] * 4
            if phase:
                for slot in bad:
                    temps[slot - 1] = (float("nan"), -7.0, 301.0, 30.0)[slot - 1]
                    replaced[slot - 1] = slot == 4
            scans.append(
                SimpleNamespace(
                    sourcename="anonymous",
                    mjd=55000 + time / 86400,
                    INT=10,
                    isotime="2009-06-18T00:00:00",
                    rah=0,
                    ram=0,
                    ras=0,
                    decd=0,
                    decm=0,
                    decs=0,
                    AZ=0,
                    EL=0,
                    NNch=n,
                    rest=[22235.08] * 4,
                    bw=[8.0] * 4,
                    vlsr=[0.0] * 4,
                    tsys=[30000.0] * 4,
                    original_tsys_k=temps,
                    tsys_substituted=replaced,
                    bbcnr=[1, 2, 3, 4],
                    bbcfr=[500.0 + int(changed and i == 1)] * 4,
                )
            )
            time += (25 if phase == 0 else 35) if slow else 12
        kinds = [pattern] * 4 if isinstance(pattern, str) else pattern
        rows = np.stack([signals[k] for k in kinds]) + rng.standard_normal((4, n))
        pairs.append(SimpleNamespace(pols=rows, mjd=scans[-1].mjd))
    return prepare_observation(SimpleNamespace(scans=scans, mergedScans=pairs, isOnOff=True, mjd=55000))


@pytest.mark.parametrize("n,throw", [(512, 256), (1024, 256), (1536, 640), (2048, 1024)])
def test_geometry(n, throw):
    obs = synthetic(n=n, throw=throw)
    result = detect(obs, switch_throw_mhz=8 * throw / n)
    assert result.suggestion == Mode.FREQUENCY_SWITCH
    assert all(s.fs_pattern and s.displacement == throw for s in result.slots)
    if throw != n // 2:
        assert detect(obs).suggestion == Mode.INDETERMINATE
    assert detect(obs, switch_throw_mhz=8.0).suggestion == Mode.INDETERMINATE


@pytest.mark.parametrize("pattern", ["weak", "empty", "rfi", "double_rfi", "off", "both"])
@pytest.mark.parametrize("slow", [False, True])
def test_ambiguous_line_or_interference(pattern, slow):
    assert detect(synthetic(pattern, slow=slow)).suggestion == Mode.INDETERMINATE


def test_repeated_evidence_and_quality():
    assert detect(synthetic(count=3)).suggestion == Mode.INDETERMINATE
    assert detect(synthetic(changed=True)).suggestion == Mode.INDETERMINATE
    assert detect(synthetic(bad=(1, 2, 3, 4))).suggestion == Mode.INDETERMINATE
    one = detect(synthetic(bad=(1, 2, 4)))
    assert one.suggestion == Mode.INDETERMINATE
    assert [s.usable_pairs for s in one.slots] == [0, 0, 8, 0]
    assert detect(synthetic(bad=(2, 4))).suggestion == Mode.FREQUENCY_SWITCH
    assert detect(synthetic(("fs", "fs", "rfi", "empty"))).suggestion == Mode.FREQUENCY_SWITCH


def test_conflicting_evidence_and_required_cadence():
    assert detect(synthetic("on")).suggestion == Mode.INDETERMINATE
    assert detect(synthetic("fs", slow=True)).suggestion == Mode.INDETERMINATE
    both = ("fs", "on", "on", "fs")
    for slow in (False, True):
        assert detect(synthetic(both, slow=slow)).suggestion == Mode.INDETERMINATE
    # A single transient pair cannot decide a batch of otherwise empty scans.
    quiet = synthetic("empty")
    fs = synthetic()
    assert detect(replace(quiet, pairs=fs.pairs[:1] + quiet.pairs[1:])).suggestion == Mode.INDETERMINATE


def test_mixed_batch_has_no_state_or_policy_side_effects():
    fs, ps, blank = synthetic(), synthetic("on", slow=True), synthetic("empty")
    batch = [fs, ps, blank, ps, fs]
    expected = [Mode.FREQUENCY_SWITCH, Mode.ON_OFF, Mode.INDETERMINATE, Mode.ON_OFF, Mode.FREQUENCY_SWITCH]
    for obs, mode in zip(batch, expected, strict=True):
        before = obs.pair(0).row(1).copy()
        assert detect(obs).suggestion == mode
        assert obs.on_off is True
        np.testing.assert_array_equal(before, obs.pair(0).row(1))
    with pytest.raises(ValueError, match="throw"):
        detect(fs, switch_throw_mhz=np.nan)


def test_decision_is_independent_of_identity_absolute_date_and_requested_mode():
    a = synthetic()
    scans = tuple(
        replace(s, filename="other.DAT", mjd=s.mjd + 365, utc="2010-06-18T00:00:00") for s in a.scans
    )
    pairs = tuple(
        replace(p, members=scans[2 * i : 2 * i + 2], mjd=p.mjd + 365) for i, p in enumerate(a.pairs)
    )
    b = replace(a, on_off=False, metadata=replace(a.metadata, source="other"), scans=scans, pairs=pairs)
    assert detect(a) == detect(b)
    missing = replace(scans[0], original_tsys_k=())
    fewer = replace(pairs[0], members=(missing, scans[1]))
    assert all(s.usable_pairs == len(pairs) - 1 for s in detect(replace(b, pairs=(fewer, *pairs[1:]))).slots)


def timed_on_observation(epoch, offsets, durations=(16,) * 8):
    """Convert each UTC start separately, as the real DAT reader does."""
    obs = synthetic("on", count=4)
    times = Time([epoch + timedelta(seconds=float(t)) for t in offsets], scale="utc")
    scans = tuple(
        replace(scan, mjd=mjd, utc=utc, int_header=duration)
        for scan, mjd, utc, duration in zip(obs.scans, times.mjd, times.isot, durations, strict=True)
    )
    pairs = tuple(
        replace(p, members=scans[2 * i : 2 * i + 2], mjd=scans[2 * i + 1].mjd)
        for i, p in enumerate(obs.pairs)
    )
    return replace(obs, scans=scans, pairs=pairs)


@pytest.mark.parametrize("epoch", [datetime(1994, 6, 8), datetime(2017, 9, 4), datetime(2026, 1, 1, 23, 58)])
def test_cadence_translation(epoch):
    starts = np.array([0, 32, 87, 122, 177, 212, 267, 302])
    for shift in (0, 15, 123.456789):
        result = detect(timed_on_observation(epoch, starts + shift))
        assert result.slew_like_cadence
        assert result.suggestion is Mode.ON_OFF


@pytest.mark.parametrize("shift", [0, 15])
@pytest.mark.parametrize("step_us", [-5, 0, 5])
def test_cadence_boundaries(shift, step_us):
    epoch = datetime(2017, 9, 4) + timedelta(seconds=shift)
    delta = step_us / 1e6
    # Change only the first interval. The inclusive cutoff is twice INT.
    starts = np.array([0, 32, 87, 122, 177, 212, 267, 302], dtype=float)
    starts[1:] += delta
    inclusive = detect(timed_on_observation(epoch, starts))
    assert inclusive.suggestion is (Mode.ON_OFF if step_us >= 0 else Mode.INDETERMINATE)

    # Outward intervals of 35 s require returns strictly longer than 39 s.
    starts = np.cumsum([0, 35, 39 + delta, 35, 39 + delta, 35, 39 + delta, 35])
    strict = detect(timed_on_observation(epoch, starts))
    assert strict.suggestion is (Mode.ON_OFF if step_us > 0 else Mode.INDETERMINATE)


def test_cadence_normalizes_each_interval_before_comparing_medians():
    durations = np.array([8, 16, 16, 32, 24, 16, 32, 8])
    gaps = durations[:-1] * np.array([2, 2.25, 2, 2.25, 2, 2.25, 2])
    for extra, mode in ((0, Mode.INDETERMINATE), (0.00001, Mode.ON_OFF)):
        adjusted = gaps.copy()
        adjusted[1::2] += extra
        obs = timed_on_observation(datetime(2017, 9, 4), np.r_[0, adjusted.cumsum()], durations)
        assert detect(obs).suggestion is mode


@pytest.mark.parametrize("request_mode", list(ModeRequest))
@pytest.mark.parametrize(
    "pattern,slow,suggestion",
    [
        ("fs", False, Mode.FREQUENCY_SWITCH),
        ("on", True, Mode.ON_OFF),
        ("empty", False, Mode.INDETERMINATE),
        ("fs", True, Mode.INDETERMINATE),  # conflicting evidence
    ],
)
def test_resolution_matrix(request_mode, pattern, slow, suggestion):
    detection = detect(synthetic(pattern, slow=slow))
    decision = resolve_observing_mode(request_mode, detection)
    assert decision.requested is request_mode
    assert decision.suggestion is detection.suggestion is suggestion
    assert detection.reason in decision.reason
    if request_mode is ModeRequest.AUTO:
        assert decision.effective is (
            RawMode.ON_OFF if suggestion is Mode.ON_OFF else RawMode.FREQUENCY_SWITCH
        )
        if suggestion is Mode.INDETERMINATE:
            assert decision.origin is ModeOrigin.FALLBACK and "fallback" in decision.reason
        else:
            assert decision.origin is ModeOrigin.AUTOMATIC
        assert not decision.conflict
    else:
        assert decision.origin is ModeOrigin.MANUAL
        assert decision.effective is RawMode(request_mode.value)
        assert decision.conflict is (
            suggestion is not Mode.INDETERMINATE and suggestion.value != request_mode.value
        )
        assert resolve_observing_mode(decision.effective, detection) == decision


def test_resolution_is_per_observation_and_never_treats_invalid_input_as_abstention():
    fs, ps, blank = map(detect, [synthetic(), synthetic("on", slow=True), synthetic("empty")])
    batch = [("auto", ps), ("auto", blank), (RawMode.ON_OFF, fs), ("auto", fs), ("auto", ps)]
    decisions = [resolve_observing_mode(request, evidence) for request, evidence in batch]
    assert [d.origin for d in decisions] == [
        ModeOrigin.AUTOMATIC,
        ModeOrigin.FALLBACK,
        ModeOrigin.MANUAL,
        ModeOrigin.AUTOMATIC,
        ModeOrigin.AUTOMATIC,
    ]
    assert [d.conflict for d in decisions] == [False, False, True, False, False]
    assert decisions[0] == decisions[-1]
    with pytest.raises(ValueError):
        resolve_observing_mode("unknown", blank)
    with pytest.raises(TypeError):
        resolve_observing_mode("auto", None)
    with pytest.raises(ValueError):
        resolve_observing_mode("auto", replace(blank, suggestion="unknown"))
