# NCU SALSA 💃
**Nicolaus Copernicus University Spectroscopic Autocorrelator Library for Signal Analysis**

NCU SALSA is a high-performance Python library developed for processing of the spectroscopic data from autocorrelator correlators. It provides a specialized pipeline for transforming raw autocorrelation functions (ACF) into calibrated, Doppler-corrected power spectra.



## REST handling in 0.3.0

**RAW reduction now preserves the declared rest frequency of every scan and BBC.**
For example, 6668.519 MHz remains 6668.519 MHz for tuning and calibration and
is exported as 6668519000 Hz with the label `CH3OH 6668`. Reprocessing an
observation can change the spectrum if earlier software replaced its REST.

```python
from ncu_salsa_rt4 import RestFrequencyPolicy, ScanSet, load_transition_registry

raw = ScanSet(tar_bz2_archive)  # Native REST
setting = raw.scans[0].rest_frequencies[2]  # First scan, BBC slot 3
match = setting.identify(load_transition_registry())
print(setting.declared_mhz, setting.effective_mhz, match.fits_label, match.offset_hz)
historical = ScanSet(tar_bz2_archive, rest_policy=RestFrequencyPolicy.LEGACY)
```

For a complete historical replay also pass `label_policy="legacy"` to
`write_reduced_fits`. The default metadata registry supports two methanol
lines, water and two excited OH lines. Identification never retunes the data.
See [policy, examples, compatibility and measurements](docs/spectral-transitions-st1-st2.md)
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
git clone https://github.com/dachshund-ncu/ncu-salsa-rt4.git
cd ncu-salsa-rt4
uv sync
```

For an existing Python environment, run `python3 -m pip install .` from the checkout.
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

## 📖 Quick start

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
