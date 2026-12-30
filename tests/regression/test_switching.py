"""RT4-075. Directory labels are used for independent explicit-mode verification only."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ncu_salsa_rt4 import RawMode, ScanSet, programmatic as api
from ncu_salsa_rt4.observing_mode import (
    ModeOrigin,
    ModeRequest,
    ModeSuggestion as Mode,
    detect_observing_mode,
    resolve_observing_mode,
)
from ncu_salsa_rt4.scan import Scan

from .environment import sha256
from .switching import ARCHIVES, DATA, NEGATIVE, check_inputs, check_modes, load, plan, verify_product

# Reviewed SALSA 5f86207 results, frozen before the cadence correction.
# Changes require review of individual cases, never recalculation by the detector.
with Path(__file__).with_name("switching_expected.csv").open(newline="") as stream:
    EXPECTED = {
        DATA / row["archive"]: (row["sha256"], Mode(row["suggestion"])) for row in csv.DictReader(stream)
    }


def test_inventory():
    assert len(ARCHIVES) == 47 and set(ARCHIVES) == EXPECTED.keys()
    assert Counter((p.parent.name, mode) for p, (_, mode) in EXPECTED.items()) == {
        ("fs", Mode.FREQUENCY_SWITCH): 37,
        ("fs", Mode.INDETERMINATE): 8,
        ("ps", Mode.ON_OFF): 2,
    }
    assert NEGATIVE in {p.name for p in ARCHIVES}


@pytest.mark.usefixtures("astronomy")
@pytest.mark.parametrize("path", ARCHIVES, ids=lambda p: p.name)
def test_labelled_archive(path, tmp_path, monkeypatch):
    digest, expected = EXPECTED[path]
    assert sha256(path) == digest
    on_off = path.parent.name == "ps"
    raw = load(path, on_off)
    obs = api.prepare_observation(raw)
    accepted = check_inputs(raw, obs)
    other = load(path, not on_off, compact=True)
    check_modes(raw, other)
    alternate = api.prepare_observation(other)

    def unexpected_work(*args, **kwargs):
        pytest.fail("Detection and resolution must reuse the prepared rows")

    with monkeypatch.context() as guard:
        guard.setattr(ScanSet, "_ScanSet__unpack_archive", unexpected_work)
        guard.setattr(Scan, "correct_auto", unexpected_work)
        guard.setattr(Scan, "correct_auto_optimized", unexpected_work)
        guard.setattr(Scan, "perform_fourier_transform", unexpected_work)
        result = detect_observing_mode(obs)
        assert result == detect_observing_mode(alternate)
        resolved = resolve_observing_mode(ModeRequest.AUTO, result)

    assert result.suggestion is resolved.suggestion is expected
    assert tuple(s.usable_pairs for s in result.slots) == tuple(map(len, accepted))
    assert resolved.origin is (
        ModeOrigin.FALLBACK if expected is Mode.INDETERMINATE else ModeOrigin.AUTOMATIC
    )
    assert resolved.effective is (RawMode.ON_OFF if on_off else RawMode.FREQUENCY_SWITCH)
    assert not resolved.conflict
    del alternate, other
    output = tmp_path / "diagnostic.fits"
    if path.name == NEGATIVE:
        assert result.suggestion == Mode.INDETERMINATE
        assert len(obs.pairs) == 45 and not any(accepted)
        for slot in range(1, 5):
            for pair in obs.pairs:
                with pytest.raises(ValueError, match="exceeds limit"):
                    obs.require_tsys(pair.index, slot)
        assert np.min(obs.raw_tsys_k) == 482.6
        with pytest.raises(ValueError, match="nonempty stack"):
            api.reduce_observation(obs, plan(obs, accepted))
        with pytest.raises(ValueError, match="exceeds limit"):
            api.reduce_observation(obs, plan(obs, ((0,),) * 4))
        assert not output.exists()
    else:
        assert accepted[0] and accepted[1]
        verify_product(raw, obs, accepted, output)


@pytest.mark.parametrize("bw,first_if,on_off", [(0.5, -637.0, False), (16.0, 708.0, True)])
def test_reference_tone_in_new_geometries(bw, first_if, on_off):
    """Known sky offsets for both mixer signs at the LSB and position-switch bandwidths."""
    from tests.test_rt4_tone import measure

    for offset in (-1, 0, 1):
        a, _, rows = measure(bw=bw, first_if=first_if, offset=offset, on_off=on_off)
        assert np.any(a.fvideo < 0) and np.any(a.fvideo > 0)
        np.testing.assert_array_equal(rows.argmax(axis=1), rows.shape[1] // 2 - offset)
