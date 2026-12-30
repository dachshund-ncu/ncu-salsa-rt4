# S.6C scientific working products and FITS

## RT4-101 · Accepted RAW temperature v1

New RAW reductions write `TSYS1` for LHC and `TSYS2` for RHC in kelvin.
For each hand, take the final ordered list of accepted pair indices and
the selected one-based BBC slot. Read the original measurements for both
members of each pair. Sum in float64 and divide by twice the number of
accepted pairs. Every contributing scan has equal weight. Calibration,
spectral editing and the other hand's selection do not change this mean.
A valid measurement admitted by a manual upper limit contributes normally.

The writer requires unique, nonempty membership, original measurements
and substitution flags. Incomplete provenance or a nonpositive, nonfinite
or substituted contributor prevents publication. Excluded scans contribute
nothing. `first_tsys_mk` still describes the historical reader value.
First-scan timing, pointing, tuning and velocity corrections are unchanged.

On readback SALSA retains both cards and reports their arithmetic mean
when both are finite. This gives each hand equal weight even if the hands
contain different numbers of scans. The reader retains its historical
single-card `TSYS` fallback. Existing FITS files are unchanged.

Externally supplied rows without RAW provenance retain their supplied
temperature metadata. For supplied rows with RAW tuning provenance but
no selection the writer omits the temperature and records why in HISTORY.

## RT4-015 · Tuning provenance

The strict writer appends a fixed-width RT4TUNE v1 binary table when a
reduced product carries captured mixer settings and accepted pairs.
The two spectral columns stay in HDU 1. Readers must never apply a
sideband or Doppler adjustment from this diagnostic information.
Unrecorded tuning is unknown. Historical replay retains its layout.

For each hand (1 LHC, 2 RHC), TUNREF gives the first accepted raw scan
in stack order. LO1RAW, LO1EFF, BBCFR and signed FVIDEO at that scan
are in Hz. TUNBBC identifies the hardware at that reference. TUNVAR
covers every recorded change, including sky tracking. SIDE summarizes
the selected scans as USB, LSB, ZERO or MIXED. Missing selection is
UNKNOWN. The full table records each scan, slot, hardware ID, pair and
phase ordinal with double-precision frequencies and actual ROTBIN.
ROTVER records the captured `RawReductionProvenance.rotation_convention`.
The versioned REST profiles retain their historical descriptions.
Phase ordinals describe
pair order and do not establish physical switch states.

## Previous product profiles

`ncu_salsa_rt4.reduced_product` assembles an SSDDR working-spectrum product. `ncu_salsa_rt4.reduced_fits` constructs and writes its historical FITS projection. The product holds scientific inputs and results while the application owns destinations and publication. See the [S.6A FITS acceptance criteria](scientific-contracts.md#fits-writer-acceptance).

## 0.3.0 metadata selection

Both writers use registry labels by default. Bind `registry=load_transition_registry(path)` at RAW load. A writer override must match that digest. Unbound external products accept an identification snapshot at export. Choose `label_policy="legacy"` for historical labels. For the historical REST and label conventions select `rest_policy="legacy_exact"` and legacy labels. The historical table below describes the earlier profile. The [current FITS cards and conflict rules](../spectral-transitions-st2-3.md#fits-contract) document how the production profile extends it.

## Working product

| Input or result | Contract |
|---|---|
| `ProductObservation` | Explicit source and observation-average MJD, first-raw-scan UTC, sexagesimal RA/DEC, azimuth and elevation, and optional per-scan LSR/barycentric terms. The site/instrument values for this product profile are RT4/MYLOVE. Optional observation identity and integration time are retained in memory when supplied. No integration time is estimated from scan epochs. |
| `ProductPolarization` | Applied-calibration result (including explicit no calibration), S.6B `ReductionGrid`, one-based BBC slot, systemic velocity, optional hardware ID and first-scan system temperature in mK. Frequency increases in FITS row order. Radio velocity increases in working row order. Frozen scalar metadata and immutable Float64 grid storage own their values. RMS and SNR follow SSDDR's established final working-row estimators. |
| `ReducedProduct` | Explicit LHC and RHC, equal channel counts, and matching calibration applicability. The prohibition on mixing applied and unapplied rows is the SSDDR paired-product contract. Unit labels alone never reject valid samples. A table decision must correspond to the product polarization, rest frequency and observation epoch. S.6B grid comparison controls `GRIDMATCH`. An explicit `allow_grid_mismatch=True` permits historical index-wise pairing and preserves both grids. |
| `product.stokes` | Read-only I and V in working order from the original resulting circular rows. Uses `ssddr_working_stokes_v2` and preserves the split-halves evaluation order for I. `V=(R−L)/2` is applied once. Precision stays at the working dtype. |

Use the per-BBC `ReductionGrid` from S.6B. The writer projects its historical endpoints, and the reader reconstructs channel centers from the scalar cards. Assembly snapshots only the selected final spectra and axes. Application arrays are borrowed synchronously for validation or copying. The product owns its Stokes storage and refers to its two immutable circular results. Unscaled and calibrated views remain independently available. There is no full-observation copy, application session, alignment step or hidden state.

## Historical FITS profile

The migrated scientific functions originate with SSDDR `data/exports.py` `primary_hdu`, `format_coordinates`, `add_spectral_header` and the column portion of `write_fits`. GUI confirmation and the programmatic workspace call those through `dataContainter._write_fits/saveReducedDataToFits`. The implementation uses NumPy and the existing Astropy FITS dependency. The observed gate compares exact bytes against all five independent FITS files.

| Portion | Scientific and serialization contract |
|---|---|
| Primary HDU | Empty. SSDDR compatibility producer ORIGIN, SOFTWARE, AUTHOR and CONTACT cards. Supply the producer's version explicitly as `producer_release` or `None` when unavailable. The observed producer version was installed SSDDR 1.30. There is no generated timestamp or FITS CHECKSUM/DATASUM. |
| HDU 1 | Unnamed binary table with two scalar `E` columns, `Pol 1` LHC and `Pol 2` RHC. Reverse the working rows, then convert to Float32 at serialization. Keep signed zeros and reject nonfinite Float32 values, including overflow. No Stokes columns and no FITS numeric scaling. The new path writer admits rows with a surviving channel after the existing reader's two 25-channel edge masks. |
| Source and time | Preserve `OBJECT`, `SRC_RA`, `SRC_DEC`, 2000.0 `EQUINOX`, `DATE-OBS` and `TIME` from the first raw scan. Signed-zero declination retains its negative prefix. Preserve RT4/MYLOVE, undefined `OBSERVER`, source transition label, `SCAN_TYP` and rounded `AZ`/zenith `Z`. No integration duration card in this profile. |
| Coordinate cards | LHC supplies shared `FREQ` and `RESTFRQ` in Hz, `FRQ_BEG/MID/END/RANG` in MHz, `VEL_BEG/END` and `VSYS` in km/s. The range is the span between outer channel centers. `DOPP_VTO` is 0.0 because the grid is already LSR. `DOPP_VSU` and `DOPP_VOB` retain the first raw scan terms or are undefined. Separate BBC slot, hardware ID, rest frequency and min/max axes stay in per-pol cards. Approved mismatches use the existing three HISTORY entries. No new WCS is assigned. |
| Calibration and temperature | `TSYSn` records the accepted RAW mean above. For unbound external products it converts finite supplied mK to K once and is omitted if unavailable. `CALCOEFn` is undefined for method `NONE`. `CALMETHn` preserves `NONE`, `MANUAL`, `EXACT`, `INTERP` or `ENDPOINT`. Table provenance uses `CALTABn`, `CALSHAn`, `CALGENn`, `CALOBSn`, `CALMJDnA/B`. Original amplitude declaration, table contents, manual source, abstention reason and integration time live in memory. |
| Amplitude representation | Historical inputs produce `TUNIT1/2` of K for established uncalibrated K or Jy for applied physical factors. Unknown declarations omit the corresponding card. A declaration that cannot be represented as printable FITS ASCII remains available in the working result, with no card written. Labels never change the sample values or validity. |

## Destination and lifecycle

`write_reduced_fits(product, path, producer_release=...)` writes to an explicitly named new local path. It prepares the scientific HDUs before creating the file, creates it exclusively, and owns and closes its descriptor. An existing pathname raises `FileExistsError`. A failed write closes the handle and attempts to remove the partial file, with cleanup errors attached to the original exception. The caller controls the destination while serialization is in progress. This is a direct write and the file can be visible while being written. SSDDR controls staging, atomic publication/replacement, cancellation, naming and workspace state.

`build_reduced_fits(product, producer_release=...)` returns a caller-owned Astropy `HDUList`. Use a context manager and Astropy's serializer for a caller-owned binary stream or application staging path. Stream positioning, flushing and disposition in that case belong to the caller. Scientific allocations are the two temporary reversed Float32 rows, the FITS table and metadata, plus Astropy's operation-local output handling. The SALSA path writer creates no staging directory or second file.

## Reader boundary

Read the resulting file through `FitsSpectrum`, `NativeSpectrum.from_fits`, or `SpectralDataset.from_fits`. Reader reversal follows Float32 conversion, and the reader zeroes 25 channels at each end. It derives I and V and its own RMS on these masked values and reconstructs its velocity grid from the advertised scalar cards. Reader amplitude labels and calibration cards remain available through metadata. Legacy spectrum and cube adapters retain their existing copy and mutability contracts. These views represent the reader's conventions, including its own (R − L)/2, and the working product retains its full edges and precision.

[Original writer](../../../simpleSingleDishDataReductor/src/simpleSingleDishDataReductor/data/exports.py#L71) · [Working product](../../ncu_salsa_rt4/reduced_product.py) · [FITS implementation](../../ncu_salsa_rt4/reduced_fits.py) · [Reader](../../ncu_salsa_rt4/fits_spectrum.py) · [Verification](s6c-verification.md)

S.6F.1 adds an explicit profile for externally supplied samples, including historical short rows and non-increasing axes. Ordinary `ReducedProduct` writing uses the strict validation described here. [Supplied-product API and reader limits](supplied-products.md)
