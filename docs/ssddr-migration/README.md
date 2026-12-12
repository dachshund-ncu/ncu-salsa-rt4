# SSDDR migration reference and scientific backend

S.6A freezes the scientific behavior of SSDDR `421f70b80b619b5427fa7eeb2994cce332c99934` for later migration into SALSA. SSDDR remains the reference implementation and a standalone application. SALSA already supplies its pinned RAW reader. Subsequent comparisons must run the frozen SSDDR source and pinned reader independently of the new reduction implementation, or compare the new implementation to these frozen outputs.

| Deliverable | Location |
|---|---|
| Current architecture, scientific ownership and source-to-destination inventory | [Architecture and candidate matrix](architecture.md) |
| Historical numerical conventions, FITS product schema and acceptance | [Scientific contracts](scientific-contracts.md) |
| Independent source and resource checksums, decisions, numerical products and FITS | [Reference manifest](../../tests/reference/ssddr/manifest.json) · [Frozen cases](../../tests/reference/ssddr/cases.json) · [Decisions](../../tests/reference/ssddr/decisions) · [Products](../../tests/reference/ssddr/products) |
| S.6B interface, polarization, and verification | [Implemented kernels](kernels.md) · [Working Stokes convention](polarization.md) · [Verification and measurements](s6b-verification.md) |
| S.6C calibration and working products | [Calibration sources, API and provenance](calibration.md) · [Scientific products and FITS writer](fits-products.md) · [Independent comparisons, performance and regressions](s6c-verification.md) |
| S.6D complete and interactive reduction | [Programmatic API and examples](programmatic.md) · [Complete observation and FITS verification, performance and regressions](s6d-verification.md) · [S.6E integration plan](s6e-integration.md) |
| S.6F.1 supplied spectra and explicit compatibility serialization | [Public API and examples](supplied-products.md) · [Verification and S.6F.2 handoff](s6f1-verification.md) |
| Deferred barycentric research | [Numerical stability and independent validation](deferred-research.md) |
| Calibration strategy, reference replay and regression results | [Baseline and reproducibility](baseline.md) |
| Proposed API, workflow, branch, dependency and packaging policy, S.6B–S.6F sequence and risks | [Migration plan](migration-plan.md) |

Use the [consolidated engineering guide](../../ENGINEERING.md) for the larger SALSA architecture. Ignored execution logs, full-size captures and disposable sources are under `build/s6a/`. The tracked manifest, representative arrays, FITS files, recorded decisions and replay tools are sufficient to work without those local artifacts. Historic SALSA tests and reference data keep their existing roles.

## Binding S.6B decisions

Intended working Stokes uses I = (R + L)/2 and V = (R − L)/2. Preserve the historical SSDDR captures and the current SALSA FITS reader. Calibration is optional, including at 22 GHz. S.6C stores uncalibrated amplitude declarations and per-polarization provenance for applied factors. ASCII AVR ingestion stays outside SALSA 1.0. The near-conjunction astronomy issue remains deferred, with scoped reference settings for verification.
