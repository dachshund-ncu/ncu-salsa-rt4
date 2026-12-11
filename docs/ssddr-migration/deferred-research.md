# Barycentric Correction — Numerical Stability and Independent Validation

Deferred scientific validation. S.5 is closed. Work on this item requires separate authorization, a scientifically justified reference/domain, and a named contract if behavior changes.

The S.5H comparison kept geometry and ephemeris data fixed and compared native OpenBLAS SkylakeX with Haswell. In the 176 fixed synthetic conjunction cases, native comparison against the historical scalar changed 18 finite/nonfinite classifications and reached 47.61 km/s finite difference. One synthetic result propagated into a changed FFT-half selection. A separate 131-occurrence comparison differed by about 3.33e-11 km/s at one index without a downstream sample difference. The 150 selected real historical scans were byte-identical across the tested dispatches through tuning and spectra. That observed domain supports the historical replay. Unrestricted native RAW directions and epochs remain unqualified. The separate historical exact reference environment still uses scoped Haswell and NumPy feature configuration for tests.

An independently authorized investigation should:

1. Select an independently validated correction implementation and reference resources. Establish meaningful uncertainty and the physically supportable observation domain before deciding how to interpret the singular regime.
2. Collect real observations covering varying epochs, directions, elevation and relevant angular separations. Separate actual instrument pointing and ephemeris uncertainty from synthetic exact controls.
3. Sweep controlled small angular separations around the Sun, Earth, Jupiter and Saturn, including exact and near-conjunction boundary cases and finite differences outside that regime.
4. Compare equivalent operation inputs and intermediate geometry, station state, direction, denominators, Shapiro terms, correction velocities and warning/finite classifications across CPU architectures, BLAS implementations and dispatch configurations.
5. Propagate case-level mismatches to Vdop, frequency tuning, FFT selection and final spectral arrays. Record the intended and supported input domain and explicit validity behavior before proposing a correction.

[S.5H measurements and attribution](../../AGENTS.md#phase-s5h--final-performance-concurrency-and-deployment-readiness-audit) · [Detailed historical report](../../build/s5h/scientific-reproducibility.md)
