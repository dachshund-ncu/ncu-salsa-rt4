# NCU SALSA 💃
**Nicolaus Copernicus University Spectroscopic Autocorrelator Library for Signal Analysis**

NCU SALSA is the shared Python library for RT4 single-dish spectroscopy. It converts raw autocorrelation functions (ACF) into calibrated, Doppler-corrected spectra and measures spectral features on native FITS channel grids.

## Version 1.0.0

The [release notes](CHANGELOG.md#100) and [scientific qualification report](https://github.com/dachshund-ncu/rt4-docs/blob/035d8a08345d2466b20610f739ab3e7b155d942f/docs/rt4-015/qualification/README.md) cover RAW reduction, FITS export and analysis. The observations used for validation include frequency switching (FS), position switching (ON/OFF), and both effective sidebands.

Use the [observing mode API](docs/observing-mode.md) before folding. Auto falls back to FS when the suggestion is indeterminate. Applications can display that decision and allow a manual override.

For RAW reduction, the automatic Tsys limit is 70 K for `ch3oh_6668` and 300 K otherwise. Both scans of a pair must pass for the selected slot. Nonpositive, nonfinite or substituted readings remain excluded under a manual upper limit. The FITS writer computes the mean from the accepted scans separately for each polarization.

## RAW archive decoding

`ScanSet` reads unchanged .tar.bz2 observations. The default `auto` policy
uses indexed-bzip2 2.1.0 when possible. The normal install requests this
wheel on the supported CPython targets listed in pyproject.toml. FITS reads
do not import the decoder. Configure individual loads with immutable options.

```python
from ncu_salsa_rt4 import ArchiveDecoder, ScanSet

observation = ScanSet(path, compact_memory=True, decoder=ArchiveDecoder("auto", threads=4))
print(observation.archive_diagnostics)
```

With no explicit options the process launch settings are
`SALSA_RAW_DECODER=auto` and `SALSA_RAW_THREADS=4` by default. Keep these
defaults for Desktop. For Online set `SALSA_RAW_THREADS=1` in the service
environment **before starting the server and workers**, including upload
validation. Use explicit options for concurrent per-request choices.
Threads must be positive and are capped by the available CPU count and
affinity. Configure lower worker or container budgets explicitly.

- `stdlib` forces the original streaming reader with one thread.
- `indexed` requires a compatible archive and extension. Selection failures
  raise `ArchiveDecoderError`. Input integrity and resource errors still fail.
- `auto` selects stdlib if the extension is missing or incompatible, or if
  the charged input exceeds the 16 MiB buffer, lacks a BZh9 header, shows
  a possible second stream or uses historical block randomization. A late
  randomized block discards the entire partial extraction and restarts from
  the same counted bytes under the same checks. See
  `archive_diagnostics.fallback_reason`. Other failures propagate without retry.

RAW DAT `RADEC` accepts exactly 60 integer seconds of right ascension
with valid hours and minutes. SALSA carries the minute before computing
decimal hours and `SRC_RA`, including the wrap from 23h59m60s to 00h00m00s.
Declination and time fields retain their own validation rules.

RAW pairing uses regular files in archive order. At least two scans are
required. After validating the entire archive, SALSA drops only a final
unpaired scan before reading any DAT, including for AUTO. It does not infer
internal gaps. `archive_diagnostics` records `original_scan_count`,
`retained_scan_count`, and, for an odd count, `discarded_scan_position`
(one-based) and `discarded_scan_name` (relative to the archive root).
Each such opening emits one `UnpairedScanWarning` with the same
`diagnostics`, available even if a retained DAT later fails. Tsys selection
applies separately to the retained pairs.

Existing `archive_limits` apply independently of decoder choice. Expanded
byte limits constrain decoded output and logical member sizes. Native
block buffers can use substantially more memory. Allow headroom for
parallel decoding and allocator retention. The compact path omits the
four diagnostic input lists while ordinary scans retain independent copies.

## Spectral profile uncertainties in 0.8.0 (RT4-069)

Use the experimental [native profile API](docs/profile-uncertainty.md) to
estimate centroid uncertainty or study how noise changes FWHM and peak
velocity. Pass the original RMS, native slice, mask and smoothing history.
Fieller confidence sets are available for the centroid. Simulation quantiles
condition on detection and validity and can exclude the measured width.
Existing reduction and measurement defaults are unchanged.

## Baseline fitting in 0.7.1 (RT4-073)

Use `reduction.default_scan_ranges(size, on_off=...)` on unfolded pairs
(one-based inclusive) and `reduction.default_final_ranges(size)` on the
actual stack (zero-based half-open). The established 4096 → 2048
frequency-switch ranges are unchanged. ON/OFF defaults now cover both
sides of the band. Keep explicit operator intervals when supplied and
check for emission outside the default gaps.

Inspect `BaselineFit.mask` and `BaselineFit.coverage` for the samples
used after edge exclusion and the extent of extrapolation.
See the [kernel conventions](docs/ssddr-migration/kernels.md) and
[compatibility notes](CHANGELOG.md#071).

## Integrated flux uncertainties in 0.7.0 (RT4-068)

Use `integrated_flux_density(dataset, selection, model=IntegrationModel.AUTO)`
from `spectral_analysis` (enum exported by the package), or
`spectrum.integrated_curve(selection)` / `cube.integrated_curve(selection)`.
Legacy array methods retain their return types. Each curve row exposes
`channel_rms`, `flux`, `independent_uncertainty`, `hanning_uncertainty`,
`integration_uncertainty` (effective) and `model_choice`. CSV appends these
diagnostics and a reason per observation. Channel RMS is in the original
amplitude unit. Integrated errors are in amplitude times km/s.

AUTO accepts a unique spectral table `RT4SMTH='HANN1FULL'` (one full-rate
Hanning pass), emitted by the RAW pipeline. The PI also confirms this history
for native historical RT4 spectra including AVR. No configuration or FITS
rewrite is required. The reader recognizes the RT4 telescope, MYLOVE if
specified, and the native 2048-row Pol 1/Pol 2 binary table on the default
full-band axis. It exports provenance `rt4_native_pi_hanning_v1` with reason
`pi_confirmed_rt4_history`. Filenames never establish this history.

Both headers are checked for conflicting telescopes, duplicate declarations
and incompatible processing (e.g. SMOOTH, NSMOOTH, DECIM, REBIN, RESAMPLE,
REGRID). Such evidence blocks Hanning. Unknown history, including other
observatories without a declaration, gives independent errors in AUTO.
Use `declared=True` per call for other verified datasets or explicit
`IntegrationModel.HANNING_SINGLE_PASS` for an assumption on unknown inputs.
`IntegrationModel.INDEPENDENT` reproduces historical weights.
The analytical column for unknown history is conditional on that assumption.
The analytical variance uses measured RMS squared times the sum of squared
native weights plus 4/3 and 1/3 times their lag-one and lag-two products.
Only this model removes deterministic edge noise. Missing flux has no
analytical error. The result excludes baseline and calibration uncertainty.
Use `legacy_integral=True` on text, streaming and file exports to reproduce the original columns for independent errors.

Integrated fluxes stay unchanged. For 160 uniformly spaced channels without
deterministic masks, the new uncertainty is about 1.6307 times the independent
estimate. See the [release notes and validation](CHANGELOG.md#070).

## Historical AVR conversion in 0.6.0

Read historical RT4 observations with `ncu_salsa_rt4.avr.read_avr` or convert
one file or a batch to verified reduced FITS offline. The converter keeps
the original REST and uses LHC and RHC as the authoritative spectra.
See the [public AVR API, supported layouts and limitations](docs/avr.md).

## Reduced FITS analysis in 0.5.0

The default FITS noise estimator is now [regional 3σ clipping followed by
pooled standard deviation](docs/noise-estimation.md). This affects all FITS
constructors, including batch and native datasets. Reading zeros the outer
24 samples per side. Widths below 49 have no usable interior. The strict
writer retains its existing minimum for compatibility with older readers.

**API migration.** `FitsSpectrum.get_integrated_flux_density(a, b)` and
the corresponding cube method now include both one-based endpoints.
To request the old interior explicitly, use `a+1, b-1` for a nonempty
interior. Channels 1205–1252 contribute 48 centers and 47 trapezoids.
Adjacent velocity widths are positive in either direction and amplitudes
retain their signs. Fewer than two valid centers give NaN area and error.
A one-center velocity average still returns the sample with its epoch RMS.
Physical intervals select each grid separately, including descending
`NativeVelocityAxis` values. No interpolation or extrapolation occurs.
For exact historical reproduction, retain the original software version,
input bytes, flag selection and estimator. Changing only the estimator cannot
restore the 25-channel edge mask or the old interval semantics.

## REST handling in 0.3.0

**The default `legacy_bounded` policy normalizes each RAW declaration only
inside an explicitly approved interval.** The packaged rules map 6668.516
through 6668.520 MHz inclusive to 6668.518 MHz. All other declarations
survive unchanged, including 6668.999 MHz, which is still identified as
`CH3OH 6668`.

The packaged [registry 2.1](ncu_salsa_rt4/configs/transitions.yaml) identifies
16 settings by closed integer-Hz intervals. For example, 6030.800 MHz
identifies as `exOH 6031` and remains 6030.800 MHz under both the default
and `native`. The two H₂¹³CO settings have distinct IDs. 2178.595 MHz
remains unknown. Check the actual velocity grids before combining spectra.
See [RT4-042](docs/spectral-transitions-rt4-042.md) for all bounds,
FITS labels, observational coverage and replay checks.

### Known scientific limitation: Historical 6.7 GHz methanol rest frequency

The Principal Investigator retains 6668.518 MHz for continuity with long-term
RT4 monitoring. It is a less accurate representation of the published
[6668.5192 ± 0.0008 MHz laboratory measurement](https://articles.adsabs.harvard.edu/pdf/1995ApJ...438..504B).
Account for the 1200 Hz difference when comparing absolute velocities. The
fixed-sky-frequency scale of about 0.054 km/s is not a measured error for
every spectrum.

```python
from ncu_salsa_rt4 import ScanSet, load_transition_registry

registry = load_transition_registry()  # Or supply an explicit YAML path
raw = ScanSet(tar_bz2_archive, registry=registry)
setting = raw.scans[0].rest_frequencies[2]  # First scan, BBC slot 3
print(setting.token, setting.decision, setting.effective_mhz, setting.correction_hz)
native = ScanSet(tar_bz2_archive, rest_policy="native")  # Keep each RAW REST
historical = ScanSet(tar_bz2_archive, rest_policy="legacy_exact")  # Alias "legacy"
```

For complete historical replay also pass `label_policy="legacy"` to
`write_reduced_fits`. Use a fresh load for each policy or registry.
See [configuration, caveats and measurements](docs/spectral-transitions-st2-3.md)
and the [changelog](CHANGELOG.md).

## 🌌 Core Purpose
In digital radio spectroscopy, signals are digitized and quantized (typically 2-level or 3-level). This process introduces non-linear distortions in the correlation. NCU SALSA implements the **Van Vleck Correction** to recover the true analog correlation from quantized samples, alongside precise Earth-rotation and orbital velocity compensations.

## ✨ Key Features

* **Vectorized Van Vleck Reconstruction:** Optimized 2D-vectorized implementations of the Borkowski (A2S) legacy code. It handles both low and high-bias regimes without Python loops.
* **Precision Doppler Engine:**
    * Barycentric velocity correction via `barycorrpy`.
    * Local Standard of Rest (LSR) motion calculation.
* **Spectroscopic Rotation:** Complex-domain ACF rotation to align spectral lines with target rest frequencies before Fourier Transformation.
* **Calibration Suite:**
    * $T_{sys}$ (System Temperature) scaling to mK.
    * Automated statistical estimation of digitization bias (Nmax/multiple).



## 🚀 Performance Design
NCU SALSA is engineered to solve the "Python Bottleneck" in radio astronomy data reduction:

* **2D Broadcasting:** By replacing scalar Python loops with NumPy 2D broadcasting, the library processes multiple Base Band Converters (BBC) simultaneously in the C-layer.
* **Serialization Optimization:** The pipeline favors high-speed sequential vectorization over Multiprocessing to avoid the "Pickling Tax" (the overhead of moving large ACF arrays between CPU cores).
* **Horner's Method:** Polynomials for Van Vleck corrections are evaluated using nested multiplications to minimize floating-point operations.

## 🛠 Installation

Use Python 3.11 or later with Git available.

```bash
git clone --branch v1.0.0 https://github.com/dachshund-ncu/ncu-salsa-rt4.git
cd ncu-salsa-rt4
uv sync
```

To install the release directly into an existing Python environment, run

```bash
python3 -m pip install "ncu-salsa-rt4 @ git+https://github.com/dachshund-ncu/ncu-salsa-rt4.git@v1.0.0"
```

The default installation includes both RAW and FITS support. NumPy 2.0 or later
is required for FITS flux integration. Use `uv sync --no-dev` for a runtime-only
environment, or `uv sync` to include pytest and typing stubs for development.

The full installation fetches a commit-pinned barycorrpy 0.5.0 fork that fixes
scalar time promotion. This is a temporary downstream dependency until those
fixes are accepted and released upstream.

FITS loading works offline with an empty astronomy cache. The first raw reduction
initializes barycorrpy and loads IERS B on demand. For offline raw processing, prepare
the Astropy cache with the Earth-orientation and leap-second data for the observation
epochs and the JPL DE430 kernel. See the [offline worker setup](AGENTS.md#phase-7g-explicit-raw-astronomy-readiness)
and [verified regression resources](AGENTS.md#astronomy-and-external-fixtures).
An offline worker still checks the age of IERS predictions at UT1 conversion.
Check coverage and freshness before accepting observations that need predictions.
The [historical replay clock and barycentric comparison](docs/barycentric-reproducibility-st2-2.md)
apply only to verification. Near conjunctions, use the same numerical environment
when reproducing a scalar result, including its nonfinite classification.

## 📖 Quick start

### Reduced FITS observations

Run the [S7 example](examples/fits_quickstart.py) with this checkout installed
and the five public [Cep A FITS files in rt4-online](https://github.com/dachshund-ncu/rt4-online/tree/f4fe1a939ef74738f67570be27750c7793e42928/sample_data).
Use an unmodified copy of that directory. Adjust the argument to its location.

```bash
python examples/fits_quickstart.py ../rt4-online/sample_data
```

The example checks the directory, prints selection diagnostics and verifies
5, 5 and 4 epochs respectively before computing each mean and integrated curve.
The third case deliberately excludes the first file. The originals stay intact.

```python
from pathlib import Path
from ncu_salsa_rt4 import SpectralDataset, FitsCube

directory = Path("../rt4-online/sample_data")
if not directory.is_dir():
    raise FileNotFoundError(directory)
files = sorted(directory.glob("*.fits"))
if len(files) != 5:
    raise ValueError("Expected five public S7 files")

archive = SpectralDataset.from_directory(directory)
selected = SpectralDataset.from_fits(files)
subset = SpectralDataset.from_fits(files, flagged_names=[files[0].name])
print(subset.load_diagnostics)

# Equivalent FitsCube selection
cube = FitsCube(directory)
subset_cube = FitsCube(fits_files=files, flagged_names=[files[0].name])
```

**Migration from 1.0.0.** All FITS loaders require explicit flags, including
directory loads. SALSA never probes for a flag file. When the application
has identified an archive flag file, pass it to the chosen loader.

```python
flag_file = directory / "flagged_obs.dat"
dataset = SpectralDataset.from_directory(directory, flag_file=flag_file)
cube = FitsCube(directory, flag_file=flag_file)
```

This last example requires an existing flag file. The public S7 sample
does not include one. Use only one of `flag_file` and `flagged_names`.
The [selection and migration guide](docs/fits-selection.md) covers missing
sources, duplicate names, streams, diagnostics and the consumer audit.

Use **one-based, inclusive** channel bounds. The example checks
`1 <= first < last <= len(s.i_tab)` for every epoch. Channels 1238–1253
cover 16 samples and 15 trapezoids. One sample gives an undefined area.
Mean velocities are in km/s. Amplitudes retain the native scale, which S7
leaves undeclared. Areas use native amplitude times km/s.

### RAW observations

```python
from ncu_salsa_rt4 import ScanSet
scan_set = ScanSet(
    archive_filename=tar_bz2_archive, 
    on_off=False, 
    debug=False, 
    use_optimized_methods=False, 
    use_multithreaded_utils=False)
for scan in scan_set.scans:
    final_spectrum = scan.spectr_bbc_final
```

## 🏫 Institutional Context
Developed for the Institute of Astronomy, Nicolaus Copernicus University (Toruń, Poland). This library is a modern Python port and optimization of long-standing radio spectroscopy algorithms used in and single-dish observations.
