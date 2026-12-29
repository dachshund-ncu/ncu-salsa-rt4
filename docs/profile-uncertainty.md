# Experimental native profile intervals (RT4-069)

## Point measurements (RT4-082)

Use `ncu_salsa_rt4.profile.measure_profile(axis, samples, rms, polarization,
first_channel=1)` for a single native slice. Use `measure_profiles` for
rows of equal length with either a common axis or a matrix of individual
monotone axes and one scalar RMS or a vector of row RMS values.
Select the centers first, retaining native order and gaps. Exclude
flagged observations before assembling the rows. Pass the original one-based
channel of the first sample, also for decreasing velocity. Neither function
resamples or selects a noise estimator.

The result fields are `centroid`, `fwhm`, `peak_velocity` in km/s,
`peak_flux` in the input amplitude unit, `peak_channel` and `status`.
The maximum finite sample remains available on rejection. Missing numerical
values are NaN. A rejected peak channel is None (batch sentinel −1).
Empty or entirely nonfinite rows give `unavailable`. Absent, nonfinite
or negative RMS gives `missing_rms`. For I, LHC and RHC a peak strictly
below five RMS gives `below_5sigma`. A zero peak at zero RMS is
`zero_signal`. V rejects a zero maximum if no sample is negative after
the RMS check. Use NaN or NumPy masks for missing samples. Infinities are
invalid in FITS. For synthetic inputs the historical signed test counts
negative infinity as negative, although it cannot be a peak.
Accepted rows give `detected` or `signed_v`. The peak is
the signed maximum, with ties resolved at lower physical velocity.

The centroid divides the signed first trapezoidal moment by signed area
using absolute native separations. Width requires a positive peak and
the nearest half-height crossing on each side, interpolated linearly.
Missing neighbors stop the search. Even on acceptance a gap or zero
area can leave the centroid unavailable and a truncated crossing can
leave the width unavailable. The same kernel processes replicas.

## Intervals

This opt-in API accepts one contiguous, uncompressed native slice in km/s, the corresponding amplitudes and the measured post-reduction RMS. Preserve NaNs, supply a boolean mask for deterministic positions and pass the actual observation taper. Never infer a mask from numerical zeros. Use one call per observation and polarization. Retain the selection, noise windows, input revision and returned metadata with the results.

```python
from ncu_salsa_rt4.profile_uncertainty import profile_uncertainty, PERTURB, Taper
result = profile_uncertainty(
    [-2., -1., 0., 1., 2.], [0., 3., 12., 3., 0.], 1., "I",
    observation_id="example-1", method=PERTURB, provenance=Taper.HANNING,
    level=.9545, draws=2000, seed=69,
)
print(result.fwhm, result.detection_fraction, result.valid_fractions)
```

- `ANALYTIC` requires zero draws. The centroid uses the full Fieller set in `analytical.sets`. Its local delta sigma is diagnostic when the denominator is unstable. Do not plot finite bars for rays, all-real or disconnected sets.
- `PERTURB` adds Gaussian noise to an already noisy observation. It measures repeatability under this perturbation. Percentiles can be biased and have no guaranteed confidence coverage. `PARAMETRIC` requires a separately supplied latent row and signal model name.
- `BLOCK` resamples measured residuals. Pass separate disjoint emission-free regions with excluded slots marked NaN, a block length and optionally a named latent row. The analytical companion still uses the selected covariance. No automatic block length is selected.
- Replicas repeat signed V or positive 5σ detection, native peak selection and nearest crossings. Percentiles condition on detection and validity. Fewer than 32 valid replicas marks an interval insufficient. This experimental reporting guard has no effect on the original measurement. Peak probabilities and the highest-mass ranking use zero-based slice indices. A single-channel result says nothing about sub-channel accuracy.
- RNG streams use NumPy PCG64 seeded by BLAKE2b-128 of UTF-8 `seed:polarization:observation_id`, little endian. Supply a stable identity. Returning False from the progress callback stops the next tile. Cache only completed results for the same inputs and settings.

No calibration, resolution, rest-frequency or baseline-fit error is included. Results from different Stokes products are not independent. Never use these intervals automatically for time-series weighting.
