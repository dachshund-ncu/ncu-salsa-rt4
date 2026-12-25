# Reading a series of reduced RT4 FITS files

Use `FitsSpectrum` for one input. Use `SpectralDataset.from_fits` when the result should own immutable native records and apply explicit flags. Use `FitsSpectrumBatch` when an application needs the writable spectrum API, an admission check on the decoded table and a projection of the two original headers.

```python
from ncu_salsa_rt4 import FitsSpectrumBatch
from ncu_salsa_rt4.noise import POOLED_NOISE

def read_local(paths, sample_limit):
    def admit(rows, record_bytes):
        if used + rows > sample_limit:
            raise ValueError("Too many channels")
        # A memory ledger can also charge for rows * record_bytes here,
        # plus its own estimates for outputs and temporary allocations.

    def project(primary, extension):
        frames.append((primary.get("SPECSYS"), extension.get("SPECSYS")))

    used = 0
    frames = []
    batch = FitsSpectrumBatch(noise_estimator=POOLED_NOISE)
    for path in paths:
        used += batch.add(path, admit=admit, headers=project)
    return list(zip(batch.finish(), frames, strict=True))
```

The example checks channels only. A server remains responsible for bounding incoming bytes, staging, header memory, table allocations, derived arrays, concurrent requests and response memory. The default estimator matches the single-spectrum constructor. Pass the intended estimator explicitly.

## Ownership and errors

- Create one batch per operation and use it serially. Supply a local path, optionally with `filename=` for a staged upload's original basename. The caller owns the path and may remove it as soon as `add` returns or raises. For streams, use the existing single-spectrum or dataset API, or stage them under the caller's own limits.
- SALSA owns one CFITSIO handle and respects the backend reentrancy check. The optional synchronous admission callback receives the number of binary table rows and the decoded fitsio record size in bytes before the complete table read. If inspection fails, decoding fails. The optional headers callback sees borrowed FITSHDR objects after validation of the table. Copy only the values needed. Never publish callback results until `finish` succeeds.
- No handle or FITSHDR is attached to the result. The ordinary extension card snapshot remains available for record conversion and provenance. The list returned by `finish` owns ordinary mutable spectra in **input order**. A failed operation or a second call to `finish` cannot release a partial result. Discard the batch and any local projections on failure. Callback exceptions propagate. Decoder errors carry the source filename and field.
- Canonical timestamps with ordinary seconds and up to six fractional digits first pass the existing ERFA status probe. This checks calendar validity and warning status at the original point before table allocation. Leap seconds, noncanonical syntax, invalid dates and warning cases still use scalar Astropy. For eligible strings, blocks of up to 64 use Astropy UTC ISOT array conversion once per distinct spelling in the block. The scalar path handles a failed array parse in input order. A scalar result must still be finite. Keep time configuration and ERFA tables stable throughout a transaction. Set `batch_utc=False` when an immediate scalar comparison is required.
- The serial native loader keeps the bounded scalar cache for short lists, streams and repeated identical epochs. Path lists of 64 or more can start batching once the epoch varies. It drains pending records after 64 entries or after the table and derived array estimate reaches 4 MiB. One wide observation can exceed this trigger. This limits temporary adapters and does not cap the returned dataset. Native materialization and stable MJD sorting retain separate occurrences, native widths, precision and grids.
- Threads still require verified reentrant CFITSIO. Spawned native loading still requires an explicitly entered `FitsIngestionPool` owned by the caller, with one active transaction, bounded shards and serial fallback. Keep a pool within its creating process and close it before shutdown. Replace it after worker failure. The batch API never creates workers.

Run `python -m pytest -q tests/test_fits_batch.py tests/test_fits_metadata_sharing.py tests/test_fits_process_ingestion.py`. The companion RT4 Online tree contains the joint benchmark driver in `benchmarks/run-local.sh` and the measurements in `docs/rt4-017.md`. The benchmark uses local data and source overrides only.

## RT4-014 · Native velocities of finished spectra

The additive public value type `SpectralAxis` describes input count, REST in Hz, zero-based
reference (possibly fractional), reference velocity and signed step in km/s. The sign
defines direction. `SpectralAxis.full_band(n, rest_hz, bandwidth_mhz, tracking_kms)`
takes the sum VSYS + DOPP_VTO. It uses relativistic tuning and a radio velocity
at index n//2, with positive step c × (bandwidth_mhz/n)/(rest_hz/1e6).
`reversed()` maps the reference to n−1−index and negates the step.

The common decoder exposes `s.input_axis` and stores it on
`record.metadata.input_axis`. Use `s.velocity_table` or `record.velocity`
for actual samples, especially after selection, mutation or a nonuniform slice.
Input provenance survives slicing. The exact-byte axis pool can share identical
values while each observation retains its own declarations. Worker transport
includes coordinate_policy. Curve and spectrum exports include it in input provenance.

* `rt4-full-band-v1` uses nominal FRQ_RANG in MHz. Legacy FRQ_BEG/MID/END alone
  carry no independent sample calibration.
* `rt4-row-centres-v1` uses a producer's redundant linear LHC calibration. With
  GRIDMATCH and VEL_BEG present, verify FREQ1 against FREQ, FRQ_BEG/MID/END
  against FRQ_RANG and LHC extrema, VEL_END/BEG against LHC extrema and radio
  frequencies. Here FRQ_RANG spans n−1 steps. Inconsistent supplied rows fall
  back to full-band reconstruction with `axis_warning`. Check this diagnostic
  before physical interpretation. GRIDMATCH false still triggers existing
  polarization diagnostics and strict checks. No registration is applied.
* The historical SALSA_FITS and DESKTOP profiles remain available for provenance.
  The active FITS profiles are RT4_FULL_BAND and RT4_ROW_CENTRES. RAW processing
  and `reduction_grid` retain their existing contract.

Run `python -m pytest -q tests/test_rt4_axis.py`. The table in
`tests/data/rt4_014.txt` comes from the independent Decimal generator in
`rt4-docs/docs/rt4-014/scripts/vectors.py`. The original FITS snapshots remain
on disk. The regression harness projects only affected fields from the frozen
15 full-band observations. It uses an independent tuning formula, the frozen
cube at the newly selected channel and the analytical step ratio for fixed
trapezoids. No RAW reference is transformed.
