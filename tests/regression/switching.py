"""RT4-075 explicit-mode oracle shared by pytest and the offline audit."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.testing import assert_allclose, assert_array_equal

from ncu_salsa_rt4 import NativeSpectrum, ScanSet, programmatic as api, reduction
from ncu_salsa_rt4.calibration import no_calibration
from ncu_salsa_rt4.reduced_fits import write_reduced_fits

DATA = Path(__file__).resolve().parents[1] / "sample_data"
ARCHIVES = sorted(DATA.glob("[fp]s/*.tar.bz2"))
NEGATIVE = "cepa_12_20180511.tar.bz2"
C = 299792.458


def load(path, on_off, *, compact=False):
    return ScanSet(path, on_off=on_off, compact_memory=compact, allow_nonfinite_tsys=True)


def check_inputs(raw, obs):
    """Check declared and effective tuning, sideband orientation and both members of every slot."""
    assert len(raw.scans) == 2 * len(obs.pairs) > 0
    first = obs.scans[0]
    assert first.rest_mhz[0] in (1612.231, 6030.747, 6035.092, 22235.080)
    assert obs.rest_policy.value == "legacy_bounded"
    for s, m in zip(raw.scans, obs.scans, strict=True):
        assert m.polarizations == tuple("ACAC")
        assert m.hardware_ids == (1, 2, 3, 4)
        assert m.rest_mhz == (first.rest_mhz[0],) * 4
        assert m.bandwidth_mhz == (first.bandwidth_mhz[0],) * 4
        for record in m.rest_frequencies:
            assert float(record.token) == record.declared_mhz == record.effective_mhz == m.rest_mhz[0]
        lo = m.declared_lo_mhz[0] - m.bandwidth_mhz[0] / 4
        sky = s.rest - s.rest * (s.vlsr - (m.barycentric_kms + m.lsr_kms)) / C
        video = sky - lo - np.copysign(m.bbcfr_mhz, sky - lo)
        assert s.lo[0] == lo
        assert_array_equal(s.fsky, sky)
        assert_array_equal(s.fvideo, video)
        assert np.all(video < 0 if first.rest_mhz[0] == 1612.231 else video > 0)
        # Direct cosine sum on the real lags, independent of rotation, FFT and half selection.
        # At array index j the sampled video frequency is video + BW * (1/4 - j/K).
        k = s.NNch
        assert k == 4096
        indices = np.array([0, k // 4 - 1, k // 4, k // 4 + 1, k // 2, 3 * k // 4, k - 1])
        bins = k * (video / s.bw)[:, None] + k / 4 - indices
        matrix = np.cos(np.pi / k * bins[:, :, None] * np.arange(k))
        expected = 2 * np.einsum("ijk,ik->ij", matrix, s.auto[:, 1:]) - s.auto[:, 1, None]
        assert_allclose(s.spectr_bbc_final[:, indices] / s.tsys[:, None], expected, rtol=0, atol=1e-9)

    accepted = []
    for slot in range(1, 5):
        usable = []
        for pair in obs.pairs:
            i = pair.index
            a, b = raw.scans[2 * i : 2 * i + 2]
            assert_array_equal(
                pair.row(slot),
                (a.spectr_bbc_final[slot - 1] / 1000 - b.spectr_bbc_final[slot - 1] / 1000) / 2,
            )
            checks = obs.check_tsys(i, slot)
            for s, check in zip((a, b), checks, strict=True):
                value = s.original_tsys_k[slot - 1]
                assert check.reading.measured_k == value and check.limit_k == 300
                valid = np.isfinite(value) and 0 < value <= 300 and not s.tsys_substituted[slot - 1]
                assert (not check.reason) == valid
            if not any(check.reason for check in checks):
                usable.append(i)
        accepted.append(tuple(usable))
    return tuple(accepted)


def check_modes(raw, other):
    """Two independent production opens. An audit control, never part of detection."""
    assert raw.isOnOff != other.isOnOff
    for a, b in zip(raw.scans, other.scans, strict=True):
        assert_array_equal(a.fvideo, b.fvideo)
        assert_array_equal(a.rotation_bins, b.rotation_bins)
        assert_array_equal(a.spectr_bbc_final, b.spectr_bbc_final)
    for a, b in zip(raw.mergedScans, other.mergedScans, strict=True):
        assert_array_equal(a.pols, b.pols)


def plan(obs, accepted):
    ranges = reduction.default_scan_ranges(4096, on_off=obs.on_off)
    assert ranges == (((11, 1800), (2201, 4086)) if obs.on_off else ((10, 824), (1224, 2872), (3272, 4086)))
    fit = api.ScanBaseline(1, ranges, 0.01)
    decisions = tuple(api.ScanDecision(p.index, fit) for p in obs.pairs)

    def hand(slot):
        return api.PolarizationPlan(
            slot, decisions, accepted[slot - 1], api.FinalDecision(None), no_calibration()
        )

    return api.ReductionPlan(hand(1), hand(2))


def check_hand(obs, trace, hand, ids):
    slot = hand.bbc_slot
    assert hand.selection.accepted == ids and not hand.selection.differences
    x = np.arange(1.0, 4097.0)
    rows = []
    for i, scan in enumerate(trace.scans):
        if i not in ids:
            assert scan.fit is None and scan.contribution is None
            continue
        row = obs.pair(i).row(slot)
        mask = np.zeros(x.size, dtype=bool)
        for start, end in reduction.default_scan_ranges(x.size, on_off=obs.on_off):
            mask[start - 1 : end] = True
        mask[:40] = mask[-40:] = False
        assert_array_equal(scan.fit.fit.mask, mask)
        # Closed-form linear regression cross-check, then exact arithmetic on the actual residual.
        dx = x[mask] - x[mask].mean()
        slope = (dx @ row[mask]) / (dx @ dx)
        model = row[mask].mean() + slope * (x - x[mask].mean())
        residual = scan.fit.fit.residual
        assert_allclose(residual, row - model, rtol=0, atol=1e-11)
        expected = residual if obs.on_off else (residual[:2048] - residual[2048:]) / 2
        assert_array_equal(scan.contribution.samples, expected)
        rows.append(expected)
    mean = np.mean(rows, axis=0)
    assert_array_equal(trace.stack.mean, mean)
    assert_array_equal(hand.spectrum.samples, mean)
    assert hand.spectrum.amplitude_unit == "K"
    assert mean.size == (4096 if obs.on_off else 2048)
    s = obs.scans[0]
    rest, bw, velocity = s.rest_mhz[slot - 1], s.bandwidth_mhz[slot - 1], s.systemic_kms[slot - 1]
    central = rest * np.sqrt((C - velocity) / (C + velocity))
    freq = central + (mean.size // 2 - np.arange(mean.size)) * (bw / 4096)
    assert_allclose(hand.grid.frequency_mhz, freq[::-1], atol=2e-11, rtol=0)
    assert_allclose(hand.grid.velocity_kms, C * (1 - freq / rest), atol=2e-10, rtol=0)


def verify_product(raw, obs, accepted, path):
    result = api.reduce_observation(obs, plan(obs, accepted), retain_intermediates=True)
    product = result.product
    hands = product.lhc, product.rhc
    for trace, hand in zip(result.traces, hands, strict=True):
        check_hand(obs, trace, hand, accepted[hand.bbc_slot - 1])
    write_reduced_fits(product, path, producer_release=None)
    reopened = NativeSpectrum.from_fits(path)
    meta = reopened.metadata
    s = obs.scans[0]
    assert reopened.zeroed_edges == 24
    assert_array_equal(reopened.velocity, product.lhc.grid.velocity_kms)
    with fits.open(path) as hdus:
        h = hdus[1].header
        assert h["OBJECT"] == meta.source_name == raw.scans[0].sourcename
        assert h["DATE-OBS"] == meta.iso_time == s.utc
        assert h["RESTFRQ"] == meta.rest_frequency_hz == s.rest_mhz[0] * 1e6
        assert h["RESTPOL"] == obs.rest_policy.value
        assert h["TUNMODE"] == ("on_off" if obs.on_off else "frequency_switch")
        assert h["RT4AXIS"] == "rt4-full-band-v2" and h["RT4REF"] == reopened.channel_count // 2
        assert h["ROTVER"] == "rt4-rotation-v2" and h["GRIDMATCH"]
        assert h["FRQ_RANG"] == s.bandwidth_mhz[0] / (1 if obs.on_off else 2)
        assert_allclose(
            [h["FRQ_BEG"], h["FRQ_END"]], product.lhc.grid.frequency_mhz[[0, -1]], rtol=0, atol=2e-11
        )
        tuning = hdus["RT4TUNE"].data
        assert len(tuning) == 2 * sum(map(len, accepted[:2]))
        for slot, hand in enumerate(hands, 1):
            assert h[f"BBC{slot}"] == h[f"BBCID{slot}"] == hand.bbc_slot == slot
            assert h[f"TUNIT{slot}"] == "K" and h[f"RDECL{slot}"] == h["RESTFRQ"]
            assert h[f"SIDE{slot}"] == ("LSB" if s.rest_mhz[0] == 1612.231 else "USB")
            scans = [i for pair in accepted[slot - 1] for i in (2 * pair, 2 * pair + 1)]
            tsys = np.mean([raw.scans[i].original_tsys_k[slot - 1] for i in scans], dtype=np.float64)
            assert_allclose(h[f"TSYS{slot}"], tsys, atol=1e-12, rtol=0)
            assert h[f"TSYS{slot}"] == (meta.tsys_lhc_k, meta.tsys_rhc_k)[slot - 1]
            rows = tuning[tuning["HAND"] == slot]
            assert_array_equal(rows["SCAN"], np.asarray(scans) + 1)
            assert_array_equal(rows["SLOT"], slot)
            for key, values in {
                "LO1RAW": [obs.scans[i].declared_lo_mhz[0] for i in scans],
                "LO1EFF": [raw.scans[i].lo[0] for i in scans],
                "FVIDEO": [raw.scans[i].fvideo[slot - 1] for i in scans],
                "REST": [raw.scans[i].rest[slot - 1] for i in scans],
            }.items():
                assert_array_equal(rows[key], np.array(values) * 1e6)
            values = hand.spectrum.samples.astype(np.float32)
            assert_array_equal(hdus[1].data[f"Pol {slot}"], values[::-1])
            values[:24] = values[-24:] = 0
            assert_array_equal((reopened.lhc, reopened.rhc)[slot - 1], values)
    assert_array_equal(reopened.stokes_i, (reopened.lhc + reopened.rhc) / 2)
    assert_array_equal(reopened.stokes_v, (reopened.rhc - reopened.lhc) / 2)
    return product, reopened
