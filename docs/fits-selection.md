# Choosing the FITS sample

All SALSA loaders apply flags **only when supplied by the caller**. This
includes loading an entire archive. No loader searches for or checks the
existence of a flag file in the working directory, input directories or
their parents. The application owns the archive policy. Record the ordered
input manifest, flags, selected filenames and MJDs alongside the result.

## Migration from 1.0.0

A directory or list loaded through `FitsCube` can now include more epochs.
For an archive that requires exclusions, pass the correct flag file
explicitly. A missing required file will stop the load. If the application
already filtered the list, pass that list without any flags.

```python
from pathlib import Path
from ncu_salsa_rt4 import SpectralDataset, FitsCube

directory = Path("/path/to/archive")
files = sorted(directory.glob("*.fits"))
flag_file = directory / "flagged_obs.dat"

# No flags, including when a flag file exists
dataset = SpectralDataset.from_directory(directory)
cube = FitsCube(directory)
dataset = SpectralDataset.from_fits(files)
cube = FitsCube(fits_files=files)

# Apply the selected archive file
dataset = SpectralDataset.from_directory(directory, flag_file=flag_file)
cube = FitsCube(directory, flag_file=flag_file)
dataset = SpectralDataset.from_fits(files, flag_file=flag_file)
cube = FitsCube(fits_files=files, flag_file=flag_file)

# Alternatively apply a collection of basenames
dataset = SpectralDataset.from_directory(directory, flagged_names=["bad.fits"])
cube = FitsCube(directory, flagged_names=["bad.fits"])
dataset = SpectralDataset.from_fits(files, flagged_names=["bad.fits"])
cube = FitsCube(fits_files=files, flagged_names=["bad.fits"])
```

Prefer `SpectralDataset` for new ingestion code. `FitsCube` remains supported.
If an earlier native call combined two sources, choose one or construct the
intended set explicitly before calling SALSA. If an earlier cube used a
working-directory flag file, supply the original file explicitly.

## Shared rules

- Both keyword-only arguments default to `None`. Omitting both leaves
  flagging disabled. `flagged_names=[]` is an explicit empty source.
  Supplying both raises `ValueError`, even with an empty collection.
- Explicit lists (including `[]`) preserve input order before stable MJD
  sorting. Resolve relative paths before changing working directories.
  Directory loads use case-insensitive FITS extensions. Native discovery
  sorts filenames and includes hidden matches. It requires a directory.
  The compatibility cube retains filesystem discovery order, skips hidden
  names and allows a missing directory to produce an empty cube.
- The UTF-8 flag file uses the historical whitespace-separated format with
  `#` comments and a consistent number of columns across data rows. Prefer
  one basename per line. Blank or comment-only files exclude nothing.
  A missing explicit file, dangling
  link, unreadable file or directory in its place raises an I/O error.
  Invalid encoding, inconsistent rows and invalid basenames raise
  `ValueError` instead of silently admitting every observation.
- Pass an iterable of string basenames to `flagged_names`. A bare string or
  non-string entry raises `TypeError`. Empty names, path components, control
  characters and directory separators are invalid. Matching is exact and
  case-sensitive. Duplicate flags are idempotent. `cube.flagged_obs` lists
  the unique names in sorted order, including unmatched flags.
- Every matching path occurrence is excluded, even across directories. Use
  separate selections for different archives if identical basenames have
  different policies. Mixed lists use the same rules. A stream uses its
  filesystem name and an upload uses its supplied filename. A matching name
  shared by a stream and any other input raises `ValueError` before decoding.
  Anonymous inputs remain admitted. Neither the HTML form field nor an
  invented display name such as `spectrum.fits` identifies an observation.

## Reading the result

```python
info = dataset.load_diagnostics  # Also available on cube.load_diagnostics
print(info.flag_mode, info.flag_file, info.input_count, info.loaded_count)
for entry in info.excluded:
    print(entry.input_index, entry.filename, entry.reason)
for record in dataset:
    print(record.identity.filename, record.metadata.mjd)
```

`FitsLoadDiagnostics` captures the original operation, including when every
observation was excluded. An ordinary load satisfies
`input_count == loaded_count + len(excluded)`. Exclusions carry a zero-based
input or discovery index, basename and reason `flagged`. The report omits
directory paths. `unnamed_indices` identifies streams without a usable name.
`loaded_indices` maps each position in the initial MJD-sorted cube back to
the input order. For example, `files[info.loaded_indices[0]]` identifies
the earliest admitted input in a nonempty explicit load. Native conversion
preserves those indices, including gaps left by exclusions.

| Field | Interpretation |
| --- | --- |
| `flag_mode` | `explicit` for names or a file, `disabled` with neither, `inherited` for an existing dataset |
| `flag_file` | Basename of the supplied file. In explicit mode, `None` identifies a collection |
| `flag_file_exists` | `True` for a read file, `None` without lookup |
| `flags_empty` | Whether the supplied or inherited names are empty, `None` without a source |
| `archive_exists` | Whether the requested FitsCube directory exists, `None` for native loads, lists and conversions |

The report holds no spectral arrays. `strict` still checks compatibility at
joint analysis. Decoding uses the same bounded `max_workers` policy and
stable MJD sort. A failed read raises the original exception, including
`FitsLoadError` with its filename and field where available. No partial
cube is returned. Keep raw I/O exceptions out of public service responses.

A cube slice or subsequent edit of `cube.spectra` retains the initial report.
Inspect the live spectra for current membership. `FitsCube.from_dataset`
and `SpectralDataset.to_fits_cube` count the supplied records and inherited
exclusions. Their indices refer to the original dataset input. Native slices
and cube-to-dataset snapshots report inherited membership. The native
`excluded` records can retain local paths. For external reporting use
`load_diagnostics.excluded`, which omits paths.

## Verify the analysis

The [executable S7 example](../examples/fits_quickstart.py) uses the five
[public files](https://github.com/dachshund-ncu/rt4-online/tree/f4fe1a939ef74738f67570be27750c7793e42928/sample_data).
It stops before computing a result for a missing directory, missing sample,
or unexpected count. A library caller can still intentionally create an
empty cube. Its empty mean has shape `(0, 5)`.

For integration, require integers and check `1 <= first < last <= N` on
**each** spectrum. Reject zero, reversed endpoints and values above N
before calling the method. Its historical mask can silently clip inputs,
so 0–1253 can produce the same result as 1–1253. One sample supplies no
velocity interval. SALSA returns MJD and four NaNs for that case.
The example rejects it. A closed interval 1238–1253 selects 16 centers
(Python slice `[1237:1253]`) and 15 trapezoids. The BW/N axis, native
polarizations, noise estimators and integration arithmetic are unchanged.

The mean columns are velocity in km/s and I, V, LHC, RHC in native amplitude.
The integrated curve starts with MJD in days followed by the same four
polarizations in native amplitude times km/s. The sample leaves amplitude
units undeclared. Do not infer K or Jy from the spectra.

## RT4 consumer audit

| Call site reviewed | Source and former behavior | After migration |
| --- | --- | --- |
| SALSA `tests/test_fits_file_loading.py` | Directory fixtures with archive exclusions | Explicit file for the filtered case |
| SALSA `benchmarks/{concurrency_cases,fits_resources,workloads}.py`, `tests/regression/{capture,test_fits}.py` | Controlled paths and uploads, no matching implicit exclusions | Exact requested samples |
| SALSA list, lifecycle, grid, import and input validation tests | Paths and streams, one assertion deliberately reproduced CWD filtering | Check independence and opt-in reproduction in `test_input_validation.py` |
| SALSA native dataset and SSDDR reference tests | Already selected native records or explicit test inputs | Preserve membership and inherited exclusions |
| Online `f4fe1a9`, `src/rt4_online/datasets.py`, `Dataset.cube` and analysis/binary tests | Empty cube populated from admitted spectra. `flags.py` handles component-specific archive selection and explicit upload flags. CLI ignores CWD flags | Same application selection, no second filtering. Use the application manifest for membership after population |
| SSDDR Desktop `bd7c643` | RAW processing and FITS writer, no `FitsCube` consumer | No integration change |
| RT4SV++ Desktop `5b3b2d6`, `data/spectral_container.cpp` | Independent C++ loader resolves default flags beside the first selected file | Unchanged by PI decision. Manual selection can still differ from Online and SALSA |
| RT4 docs `ab9b603`, `docs/rt4-058/scripts/science.py` | Historical S7 reproduction | Replaying the CWD case now retains five epochs |

Online also constructs a single-record native dataset in `api/analysis.py`
for already admitted spectra. Its ingestion benchmark uses explicit inputs
and the science benchmark chooses a file explicitly when available.
The SSDDR applications do not rely on SALSA flag discovery. Historical
rt4-docs benchmarks use explicit inputs and optional caller-selected files.
No production caller reviewed depended on SALSA to discover archive flags.
No consumer pin needs to point at a development branch.
