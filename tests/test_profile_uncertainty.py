import numpy as np
import pytest
from ncu_salsa_rt4 import profile_uncertainty as p


def estimate(x, y, pol="I", rms=1, method=p.ANALYTIC, **kw):
    return p.profile_uncertainty(
        x, y, rms, pol, observation_id="epoch", method=method, **kw
    )


@pytest.mark.parametrize("hann", [False, True])
@pytest.mark.parametrize(
    "x", [[1.0, 4.0], [6.0, 5.0, 1.0], [-5.0, -3.0, -2.0, 1.0, 1.2, 3.0]]
)
def test_dense(x, hann):
    x = np.array(x)
    n = len(x)
    y = np.arange(n, dtype=float) * 6
    mask = y == 0
    taper = p.Taper.RT4_PI if hann else p.Taper.UNKNOWN

    def run(x, y, mask):
        return estimate(x, y, deterministic=mask, provenance=taper, rms=0.7)

    r = run(x, y, mask)
    lag = abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cov = (
        np.choose(lag.clip(max=3), [1, 2 / 3, 1 / 6, 0]) if hann else np.eye(n)
    ) * 0.7**2
    cov[mask, :] = cov[:, mask] = 0
    a = np.abs(np.trapezoid(np.eye(n), x))
    b = a * x
    v = b @ y / (a @ y)
    va, vb, c = a @ cov @ a, b @ cov @ b, a @ cov @ b
    sigma = (vb + v * v * va - 2 * v * c) / (a @ y) ** 2
    np.testing.assert_allclose(
        [
            r.analytical.area_error**2,
            r.analytical.var_moment,
            r.analytical.covariance,
            r.analytical.sigma**2,
        ],
        [va, vb, c, sigma],
        atol=2e-13,
    )
    for result in (run(x[::-1], y[::-1], mask[::-1]), run(x + 10000, y, mask)):
        assert result.analytical.sigma == pytest.approx(r.analytical.sigma, abs=1e-10)


def test_signed_gaps_detection_and_ties():
    x = np.arange(5.0)
    r = estimate(x, [0, 5, np.nan, 5, 0])
    assert np.isnan(r.centroid.value) and np.isnan(r.fwhm.value) and r.peak.value == 1
    assert estimate(x[::-1], [0, 5, 0, 5, 0]).peak.value == 1
    assert estimate(x, [0, 5, 0, 5, 0]).fwhm.value == 1
    assert np.isnan(estimate(x, [0, 4.99, 0, 0, 0]).peak.value)
    assert estimate(x, [-2, -1, -1, -1, -2], "V").peak.value == 1
    assert estimate(x, [0, 0, 1, 0, 0], rms=0).centroid.sigma == 0
    assert np.isnan(estimate(x, [0] * 5, rms=0).peak.value)
    r = estimate(x, [0, 8, 0, -7.95, 0], "V")
    assert r.centroid.value < 0 and r.centroid.status == "disconnected"
    assert np.isnan(r.centroid.sigma) and len(r.analytical.sets) == 2
    assert np.isnan(estimate(x, [0, 8, 0, -8, 0], "V").centroid.value)
    assert estimate(x, [0, 8, 0, -10, 0], "V").analytical.area < 0


def test_quadratic():
    for a, b, c, kind in [
        (0, 1, 1, "ray"),
        (0, 0, 1, "empty"),
        (-1, 0, -1, "all_real"),
        (-1, 0, 1, "disconnected"),
        (1, 0, -1, "bounded"),
        (1, 0, 0, "bounded"),
    ]:
        k, sets = p.fieller(a, b, c)
        assert k == kind
        for t in np.arange(-3, 3, 0.25):
            assert (a * t**2 + 2 * b * t + c <= 0) == any(
                lo <= t <= hi for lo, hi in sets
            )


def test_mc_and_bootstrap():
    eps = p.gaussian(np.random.default_rng(42), 120000, 6, True)
    np.testing.assert_allclose(np.cov(eps.T)[0], [1, 2 / 3, 1 / 6, 0, 0, 0], atol=0.012)
    x = np.arange(9.0)
    y = [0, 0, 20, 0, 0, 0, 20, 0, 0]

    def run(**kw):
        return estimate(
            x, y, method=p.PERTURB, draws=5000, provenance=p.Taper.HANNING, **kw
        )

    r = run()
    assert r.peak.status == "disconnected" and set(r.peak_set) == {2, 6}
    assert 0.46 < r.retention < 0.54 and r.probabilities == run().probabilities
    assert r.fwhm.lower < 1 < r.fwhm.upper and r.detections == 5000
    assert run(seed=7).fwhm.upper != r.fwhm.upper
    with pytest.raises(InterruptedError):
        run(progress=lambda *_: False)
    assert len(p.blocks([[1, 2, np.nan, 4, 5], [6, 7]], 3)) == 0
    b = estimate(
        x, y, method=p.BLOCK, draws=256, block_length=3, regions=[[1, 2, 3, 4]]
    )
    assert b.block_starts == 2 and b.detection_fraction == 1
    assert (
        estimate(x, y, method=p.BLOCK, draws=256, block_length=8).peak.status
        == "no_blocks"
    )
    z = estimate(
        x, y, method=p.PARAMETRIC, latent=np.zeros_like(x), signal="null", draws=256
    )
    assert z.peak.status == "insufficient" and z.peak.value == 2
