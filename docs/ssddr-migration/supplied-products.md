# Supplied spectral products and SSDDR FITS compatibility

Use the default writer with `ReducedProduct` for SALSA reduction results. Use `SuppliedSpectralProduct` when the caller owns the working samples, coordinates and metadata. Serialization of a supplied product requires `FitsSerializationProfile.SSDDR_SUPPLIED`. Both paths use the same FITS schema, header construction, Float32 circular columns and exclusive path writer. [Validated products and writer](fits-products.md)

## REST provenance and labels in 0.3.0

Pass the original `ProductObservation` from preparation when possible. The keyword-only fields `raw_provenance` and `registry` preserve the RAW history and an optional identification snapshot. Without provenance the writer records `RESTPOL=unknown`. Both writer calls support `label_policy="registry"` by default, an explicit `registry` snapshot, or `label_policy="legacy"` to replay the old four-key metadata. Supplied settings never undergo RAW matching. [FITS contract](../spectral-transitions-st1-st2.md#fits-contract)

## Public interfaces

| Public interface | Contract |
|---|---|
| `ncu_salsa_rt4.reduced_product.ProductObservation(source, observation_mjd, first_utc, ra, dec, az_deg, el_deg, lsr_kms=None, barycentric_kms=None, integration_seconds=None, observation_id=None, *, raw_provenance=None, registry=None)` | Explicit metadata. Supply a printable ASCII source, finite MJD and pointing, ISO UTC with the `T` separator and three numeric sexagesimal components for each sky coordinate. Pass signed zero as `"-0"` when applicable. Optional ID and integration time remain in memory. The supplied path treats first-scan fields as caller declarations. |
| `ncu_salsa_rt4.reduced_product.SuppliedPolarization(samples, frequency_mhz, velocity_kms, *, rest_mhz, bbc_slot, systemic_kms, amplitude_unit, hardware_id=None, first_tsys_mk=None, calibration=None)` | A real numeric row and two independent finite one-dimensional coordinate arrays with the same nonzero size. Frequency uses the historical FITS row order. Velocity and circular samples use working row order. Preserve dtype and order on all three arrays. Pass a finite positive rest frequency representable in Hz, finite systemic velocity, a one-based BBC slot from 1 to 4, and an integer hardware ID when known. `amplitude_unit` is text or `None`. |
| `ncu_salsa_rt4.reduced_product.SuppliedSpectralProduct(observation, lhc, rhc)` | Two supplied rows of equal length and explicit `ProductObservation` metadata. `grid_differences` is the maximum velocity and frequency difference by channel index, or `None` if both rest frequencies match exactly and the differences are each at most 1e−9 in their respective units. Either row may have a different grid, unit label or calibration declaration. |
| `ncu_salsa_rt4.calibration.ImportedCalibration(factor, method, table_identity=None, table_checksum=None, generation=None, observation_mjd=None, epochs=None, coverage_mjd=None, polarization=None, bbc_slot=None, hardware_id=None, rest_mhz=None)` | A frozen declaration about supplied samples. A known factor is finite and positive, including 1.0. Use method `"NONE"` and factor `None` for an explicitly unapplied calibration. Use `None` for unknown fields. `epochs` and `coverage_mjd` each accept a pair of finite epochs or unknown endpoints. The rest frequency, BBC, polarization and observation epoch describe the original binding when known. |
| `ncu_salsa_rt4.calibration.unscale_supplied_calibrated_row(samples, factor)` | Convert a one-dimensional supplied row to a new writable Float64 array and divide it in place by the finite positive saved factor. The caller's array is untouched. |
| `ncu_salsa_rt4.reduced_fits.build_reduced_fits(product, *, producer_release, profile=FitsSerializationProfile.STRICT, label_policy=TransitionLabelPolicy.REGISTRY, registry=None)` | Return caller-owned Astropy HDUs. Pass the producer release as text or `None`. `STRICT` requires a `ReducedProduct` with more than 50 channels. `SSDDR_SUPPLIED` requires a `SuppliedSpectralProduct` and accepts as few as one channel. |
| `ncu_salsa_rt4.reduced_fits.write_reduced_fits(product, destination, *, producer_release, profile=FitsSerializationProfile.STRICT, label_policy=TransitionLabelPolicy.REGISTRY, registry=None)` | Apply the same profile validation and create a new local file. Existing destinations raise `FileExistsError`. The library attempts to remove a partial file on write failure. The caller retains destination selection, atomic publication and overwrite policy. |

Supplied rows snapshot mutable storage into immutable bytes. Complete contiguous inputs already backed by immutable bytes share that storage. Array access returns a fresh read-only NumPy view. The product holds the two row objects without another spectrum copy. The writer allocates the same reversed Float32 columns and FITS table as the ordinary path.

Invalid shape, empty rows, active masks, nonfinite sample or axis values, bad metadata and Float32 overflow raise `ValueError`. A product passed to the wrong profile raises `TypeError`, and an unknown profile value raises `ValueError`. The caller selects the profile before writing. Axis order and repeat values are part of the supplied serialization input. The supplied representation has no native-axis admission, computed Stokes, diagnostics, reduction trace or retained unscaled checkpoint.

## Provenance and calibration

A `ReducedProduct` retains SALSA-computed spectra and diagnostics, including the underlying `UnscaledSpectrum` and the effective `Calibration` decision. A table decision retains its verified source snapshot and its binding to the selected polarization, frequency and observation epoch. A supplied product carries external samples and optional `ImportedCalibration` declarations. Import validates field structure. Source verification, band selection, factor evaluation and physical validation require the normal calibration path. A declaration is a different type from `Calibration` and is ineligible for `apply_calibration`.

The serializer writes supplied amplitudes as given, with the established reversal and Float32 conversion. K and Jy are declared labels. A factor of 1.0 remains an applied factor. The writer omits a unit card when its label is missing or cannot be encoded as printable FITS ASCII. Original coverage, polarization, BBC and rest frequency stay in the imported declaration when known. Preserve these original fields even when the working grid or observation metadata changes. Calibration undo and recalibration from original samples require a separate retained unscaled row.

`CALCOEFn` and `CALMETHn` record known declarations and are undefined for unknown fields. For historical uncalibrated SSDDR output, use `ImportedCalibration(None, "NONE")`. For an applied factor with no historical source record, the SSDDR app projects method `"MANUAL"`. When an epoch pair is present and the method differs from `"NONE"`, the writer emits `CALTABn`, `CALSHAn`, `CALGENn`, `CALOBSn` and `CALMJDnA/B`. Unknown table text, checksum and generation use `UNKNOWN` in the FITS projection. Unknown numeric fields are undefined. A missing epoch pair omits those table cards. The declaration retains its original values in memory.

Use `unscale_supplied_calibrated_row` only when intentionally reconstructing the working row from a new assignment of calibrated samples. The operation divides in Float64, preserving the historical rounding and NumPy floating-point behavior for empty and nonfinite rows and overflow. Ordinary sample admission can reject those values later. Nonnumeric samples, dimensions other than one, and invalid factors raise an error. Reconstructed values can differ from an original unscaled checkpoint because the earlier scaling and this division each round.

## Coordinate and reader boundaries

The shared `FRQ_BEG/MID/END/RANG` cards use the LHC frequency endpoints, including the signed difference for `FRQ_RANG`. The shared `VEL_BEG/END` cards use the last and first LHC working velocity values. The per-polarization min/max cards use extrema even for non-increasing axes. The recorded mismatch uses the LHC reference for shared cards and the existing index-wise pairing HISTORY. The writer reverses only the circular payload for FITS storage. It never pads, aligns, resamples, interpolates, sorts or converts supplied axes.

The current reader rejects files of 50 channels or fewer and rejects a nonpositive advertised bandwidth. A longer file with increasing endpoints can be admitted even when a supplied axis is nonmonotonic between the endpoints. Reader coordinates come from its existing scalar-card reconstruction and the reader still zeroes 25 channels at each edge. Use the in-memory supplied rows to access their exact coordinates and samples.

## Examples

Use a loaded RAW or prepared observation and an explicit `ReductionPlan` for ordinary reduction. [Executable plan construction](programmatic.md#executable-python-examples)

```python
from ncu_salsa_rt4.programmatic import reduce_observation
from ncu_salsa_rt4.reduced_fits import write_reduced_fits

def write_observation(raw_or_prepared, plan, path):
    result = reduce_observation(raw_or_prepared, plan)
    write_reduced_fits(result.product, path, producer_release=None)
    return result.product
```

The next block writes a long supplied pair with already calibrated Jy samples and an imported LHC table declaration. The example uses explicit metadata and toy samples. The original LHC calibration was bound to a different rest setting and observation epoch.

```python
import numpy as np

from ncu_salsa_rt4.calibration import ImportedCalibration
from ncu_salsa_rt4.reduced_fits import FitsSerializationProfile, write_reduced_fits
from ncu_salsa_rt4.reduced_product import ProductObservation, SuppliedPolarization, SuppliedSpectralProduct

obs = ProductObservation("Example", 60000.25, "2023-02-25T06:00:00",
                         (6, 8, 3.25), ("-0", 2, 9), 13.45, 23.45)
table = ImportedCalibration(2.0, "INTERP", table_identity="CALTAB_M/CALTAB_L1",
                            observation_mjd=59990., epochs=(59980., 60000.),
                            polarization="LHC", rest_mhz=6035.092, bbc_slot=2)
manual = ImportedCalibration(1.0, "MANUAL")
freq = np.linspace(6667., 6670., 64)
vel = np.linspace(-6., 6., 64)
left_jy = np.linspace(-1., 3., 64)
right_jy = np.linspace(0., 4., 64)
left = SuppliedPolarization(left_jy, freq, vel, rest_mhz=6668.518, bbc_slot=2,
                            hardware_id=72, systemic_kms=1., amplitude_unit="Jy", calibration=table)
right = SuppliedPolarization(right_jy, freq, vel, rest_mhz=6668.518, bbc_slot=1,
                             systemic_kms=1., amplitude_unit="Jy", calibration=manual)
profile = FitsSerializationProfile.SSDDR_SUPPLIED
write_reduced_fits(SuppliedSpectralProduct(obs, left, right), "external.fits",
                   producer_release=None, profile=profile)
```

Continue with a historical three-channel uncalibrated row whose frequency endpoints descend and whose velocity extrema are in different positions.

```python
short = SuppliedPolarization(np.array([2., 4., -0.]),
                             np.array([6669., 6670., 6668.]),
                             np.array([2., -4., 1.]),
                             rest_mhz=6668.518, bbc_slot=1, systemic_kms=1.,
                             amplitude_unit="K", calibration=ImportedCalibration(None, "NONE"))
write_reduced_fits(SuppliedSpectralProduct(obs, short, short), "short.fits",
                   producer_release=None, profile=profile)
```

For a new calibrated working-row assignment, pass the saved factor to the division operation.

```python
from ncu_salsa_rt4.calibration import unscale_supplied_calibrated_row

assigned_jy = np.array([1.25, 2.5, 3.75], dtype=np.float32)
working_unscaled = unscale_supplied_calibrated_row(assigned_jy, 3.0)
```

[S.6F.1 independent evidence and SSDDR handoff](s6f1-verification.md)
