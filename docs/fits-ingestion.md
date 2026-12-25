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

* `rt4-full-band-v2` applies to every full-band product, including old SSDDR
  files with GRIDMATCH and coherent endpoint cards. FREQ in Hz, FRQ_RANG
  in MHz and the actual row count determine the step. The existing tuning
  uses VSYS + DOPP_VTO only. Optional RT4REF is the one-based tuning row
  in increasing frequency, n−n//2. Unknown RT4AXIS or a conflicting RT4REF
  fails admission. Inspect `axis_warning` for conflicting ancillary cards.
* Explicit `RT4AXIS=rt4-row-centres-v1` selects independent linear LHC
  calibration. Require a consistent radio pair of frequency and velocity
  endpoints, FREQ1 and LHC extrema. Here FRQ_RANG spans n−1 steps and
  FRQ_MID is the mean of the two ends. A conflict fails admission.
* `RT4AXIS=rt4-explicit-v1` preserves externally supplied coordinates,
  including irregular grids. The writer stores RT4VEL1/2 (km/s) and
  RT4FRQ1/2 (MHz) in double precision in table order. RT4VEL1 reversed
  gives the increasing shared velocity axis. There is no linear step.
  GRIDMATCH false retains the mismatch and existing strict checks.
  No resampling takes place. Keep the original file for both grids.

`reduction_grid` folds the raw bandwidth and row count once for FS,
and keeps both for ON/OFF. New full-band products retain the nominal
width in `nominal_bandwidth_mhz` and FRQ_RANG. FRQ_MID gives the tuning
frequency. FRQ_BEG/END and VEL_BEG/END describe the first and last row
centres. Hand extrema describe each hand separately. The polynomial fit
retains its legacy abscissa in `PreparedBBC.fit_velocity_kms` to preserve
the numerical residuals. Use `grid.velocity_kms` for decisions and plots.
For supplied arrays, pass nominal bandwidth only for a matching full
grid. Otherwise the writer stores explicit coordinates and reports
the frequency span. Reserve `historical_layout=True` for byte replay
of reference files, as it omits the independent arrays. Transition
labelling alone never selects a coordinate convention.

The historical SALSA_FITS, DESKTOP and SSDDR profiles are provenance.
Use the product's `fits_profile` and reader's `coordinate_policy`
for the actual coordinate convention.

Run `python -m pytest -q tests/test_rt4_axis.py`. The table in
`tests/data/rt4_014.txt` comes from the independent Decimal generator in
`rt4-docs/docs/rt4-014/scripts/vectors.py`. The original FITS snapshots remain
on disk. The regression harness projects only affected fields from the frozen
15 full-band observations. It uses an independent tuning formula, the frozen
cube at the newly selected channel and the analytical step ratio for fixed
trapezoids. No RAW reference is transformed.
