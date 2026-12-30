"""Exercise the resolved mode at the RAW boundary until the apps offer AUTO."""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from ncu_salsa_rt4 import programmatic as api
from ncu_salsa_rt4.observing_mode import (
    ModeOrigin, ModeRequest, ModeSuggestion, detect_observing_mode, resolve_observing_mode,
)
from ncu_salsa_rt4.scientific_contracts import RawMode
from tests.regression.environment import load_manifest, reference_astronomy
from tests.regression.switching import (
    ARCHIVES, NEGATIVE, check_inputs, check_modes, load, plan, verify_product,
)


def resolve_and_reduce(path, detection, request, out):
    """The decision drives the real open, grid, masks, fold and FITS writer."""
    decision = resolve_observing_mode(request, detection)
    raw = load(path, decision.effective == RawMode.ON_OFF)
    obs = api.prepare_observation(raw)
    assert obs.on_off == (decision.effective == RawMode.ON_OFF)
    accepted = check_inputs(raw, obs)
    if path.name == NEGATIVE:
        assert not any(accepted)
        with pytest.raises(ValueError, match="exceeds limit"):
            api.reduce_observation(obs, plan(obs, ((0,),) * 4))
        assert not out.exists()
        return decision, raw, None
    product, record = verify_product(raw, obs, accepted, out)
    working = [a for hand in (product.lhc, product.rhc)
               for a in (hand.spectrum.samples, hand.grid.frequency_mhz, hand.grid.velocity_kms)]
    reopened = [record.velocity, record.lhc, record.rhc, record.stokes_i, record.stokes_v,
                np.array([record.rms.i, record.rms.v, record.rms.lhc, record.rms.rhc])]
    return decision, raw, {
        "working_sha256": sha256(b"".join(a.tobytes() for a in working)).hexdigest(),
        "fits_sha256": sha256(out.read_bytes()).hexdigest(),
        "reopened_sha256": sha256(b"".join(a.tobytes() for a in reopened)).hexdigest(),
        "channels": record.channel_count,
    }


def exercise(path, root):
    label = RawMode.ON_OFF if path.parent.name == "ps" else RawMode.FREQUENCY_SWITCH
    other = RawMode.FREQUENCY_SWITCH if label == RawMode.ON_OFF else RawMode.ON_OFF
    # Always start with opposite geometry. The label is never passed to AUTO.
    detection = detect_observing_mode(api.prepare_observation(load(path, other == RawMode.ON_OFF)))
    auto, raw, output = resolve_and_reduce(path, detection, ModeRequest.AUTO, root / "auto.fits")
    manual, explicit, control = resolve_and_reduce(path, detection, label, root / "manual.fits")
    forced, opposite, alternative = resolve_and_reduce(path, detection, other, root / "forced.fits")
    check_modes(explicit, opposite)
    uncertain = detection.suggestion == ModeSuggestion.INDETERMINATE
    assert auto.origin == (ModeOrigin.FALLBACK if uncertain else ModeOrigin.AUTOMATIC)
    assert auto.effective == manual.effective == label and forced.effective == other
    assert manual.origin == forced.origin == ModeOrigin.MANUAL
    assert not manual.conflict and forced.conflict == (not uncertain)
    assert output == control
    if output:
        assert {output["channels"], alternative["channels"]} == {2048, 4096}
    return auto, forced, output, alternative


def test_resolved_geometry(tmp_path):
    with Path(__file__).with_name("switching_expected.csv").open() as stream:
        cases = {row["sha256"]: row["suggestion"] for row in csv.DictReader(stream)}
    # Include determinate FS, ON/OFF, fallback with data and fallback without data.
    selected = set()
    with reference_astronomy(load_manifest()):
        for path in ARCHIVES:
            suggestion = cases[sha256(path.read_bytes()).hexdigest()]
            key = suggestion, path.name == NEGATIVE
            if key in selected:
                continue
            root = tmp_path / path.name
            root.mkdir()
            decision, _, _, _ = exercise(path, root)
            assert decision.suggestion.value == suggestion
            selected.add(key)
    assert len(selected) == 4
