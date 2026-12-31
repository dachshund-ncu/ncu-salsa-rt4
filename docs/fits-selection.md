# Choosing the FITS sample

RT4-113 changes how `FitsCube` selects observations. A script that previously
relied on implicit filtering of a list can now include more epochs. Before
repeating an analysis, check filenames and MJD as well as counts. Save the
input manifest and the exact flags alongside the result.

## Migration from 1.0.0

| Input | Previous selection | Current selection |
| --- | --- | --- |
| `FitsCube(directory)` | Archive flag file | Same optional `directory/flagged_obs.dat` |
| `FitsCube()` | Current directory as archive | Same |
| `FitsCube(fits_files=paths)` | String paths filtered against the working directory | No flags |
| `FitsCube(directory, paths)` | String paths filtered against that directory | No flags, even for files inside the directory |
| Streams and uploads | No matching, even with a catalog | No flags by default, explicit matching for named inputs |
| Explicit flags | No dedicated arguments | Exactly one source, replacing any automatic lookup |
| Dataset conversion | Already selected | Already selected, no further lookup |

For an archive subset, make the former dependency explicit. Use the actual
historical source, which may have been the process working directory.

```python
from pathlib import Path
from ncu_salsa_rt4 import FitsCube

archive = Path("/path/to/archive")
files = sorted(archive.glob("*.fits"))
cube = FitsCube(fits_files=files, flag_file=archive / "flagged_obs.dat", strict=True)
info = cube.load_diagnostics
print(info.flag_mode, info.flag_file, info.input_count, info.loaded_count)
for entry in info.excluded:
    print(entry.input_index, entry.filename, entry.reason)
for spectrum in cube.spectra:
    print(spectrum.fits_original_fname, spectrum.mjd)
```

- Both new arguments are keyword-only. `None` means omitted. Passing
  `flagged_names=[]` explicitly applies an empty set even to a directory.
  Passing both arguments raises `ValueError`, including for an empty iterable.
  An application that already filtered a list can pass the list directly.
- A directory load discovers non-hidden FITS files in that directory only,
  with case-insensitive extensions. A missing directory still permits an empty
  cube. Check `archive_exists` and the expected count before analysis.
  An explicit list, including `[]`, suppresses all discovery. Resolve relative
  paths in advance if the process changes its working directory.
- The UTF-8 flag file uses the historical whitespace-separated format with
  `#` comments and a consistent number of columns across data rows. Prefer
  one basename per line. Blank or comment-only files exclude nothing.
  A missing automatic file is optional. A missing explicit file, dangling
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
| `flag_mode` | `automatic` for archive discovery, `explicit` for a supplied source, `disabled` for a list without flags, `inherited` for an existing dataset |
| `flag_file` | Basename of the requested or discovered source, otherwise `None` |
| `flag_file_exists` | `True` for a read file, `False` for an absent optional file, `None` without lookup |
| `flags_empty` | Whether the supplied or inherited names are empty, `None` without a source |
| `archive_exists` | Whether the requested directory exists, `None` for lists and conversions |

The report holds no spectral arrays. `strict` still checks compatibility at
joint analysis. Decoding uses the same bounded `max_workers` policy and
stable MJD sort. A failed read raises the original exception, including
`FitsLoadError` with its filename and field where available. No partial
cube is returned. Keep raw I/O exceptions out of public service responses.

A slice or subsequent edit of `cube.spectra` retains the initial report.
Inspect the live spectra for current membership. `FitsCube.from_dataset`
and `SpectralDataset.to_fits_cube` count the supplied records and inherited
exclusions. Their indices refer to the original dataset input. The separate
native `SpectralDataset.from_fits` and `from_directory` APIs retain their
existing explicit flag options. To discover archive flags through this
guide's policy, use `FitsCube(directory).to_dataset()`.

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
| SALSA `tests/test_fits_file_loading.py`, `test_fits_files_processing.py` | Directory fixtures with archive exclusions | Same automatic filtering |
| SALSA `benchmarks/{concurrency_cases,fits_resources,workloads}.py`, `tests/regression/{capture,test_fits}.py` | Controlled paths and uploads, no matching implicit exclusions | Exact requested samples |
| SALSA list, lifecycle, grid, import and input validation tests | Paths and streams, one assertion deliberately reproduced CWD filtering | Check independence and opt-in reproduction in `test_input_validation.py` |
| SALSA native dataset and SSDDR reference tests | Already selected native records or explicit test inputs | Preserve membership and inherited exclusions |
| Online `f4fe1a9`, `src/rt4_online/datasets.py`, `Dataset.cube` and analysis/binary tests | Empty cube populated from admitted spectra. `flags.py` handles component-specific archive selection and explicit upload flags. CLI ignores CWD flags | Same application selection, no second filtering. Use the application manifest for membership after population |
| SSDDR Desktop `bd7c643` | RAW processing and FITS writer, no `FitsCube` consumer | No integration change |
| RT4SV++ Desktop `5b3b2d6`, `data/spectral_container.cpp` | Independent C++ loader resolves default flags beside the first selected file | Unchanged by PI decision. Manual selection can still differ from Online and SALSA |
| RT4 docs `ab9b603`, `docs/rt4-058/scripts/science.py` | Historical S7 reproduction | Replaying the CWD case now retains five epochs |

No external caller depended on SALSA to filter an archive passed as a list.
No consumer pin needs to point at a development branch.
