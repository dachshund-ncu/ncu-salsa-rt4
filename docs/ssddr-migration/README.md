# SSDDR migration baseline

S.6A freezes the scientific behavior of SSDDR `421f70b80b619b5427fa7eeb2994cce332c99934` for later migration into SALSA. SSDDR remains the reference implementation and a standalone application. SALSA already supplies its pinned RAW reader. Subsequent comparisons must run the frozen SSDDR source and pinned reader independently of the new reduction implementation, or compare the new implementation to these frozen outputs.

| Deliverable | Location |
|---|---|
| Current architecture, scientific ownership and source-to-destination inventory | [Architecture and candidate matrix](architecture.md) |
| Historical numerical conventions, FITS product schema and acceptance | [Scientific contracts](scientific-contracts.md) |
| Independent source and resource checksums, decisions, numerical products and FITS | [Reference manifest](../../tests/reference/ssddr/manifest.json) · [Frozen cases](../../tests/reference/ssddr/cases.json) · [Decisions](../../tests/reference/ssddr/decisions) · [Products](../../tests/reference/ssddr/products) |
| Calibration strategy, reference replay and regression results | [Baseline and reproducibility](baseline.md) |
| Proposed API, workflow, branch, dependency and packaging policy, S.6B–S.6F sequence and risks | [Migration plan](migration-plan.md) |

Use the [consolidated engineering guide](../../ENGINEERING.md) for the larger SALSA architecture. Ignored execution logs, full-size captures and disposable sources are under `build/s6a/`. The tracked manifest, representative arrays, FITS files, recorded decisions and replay tools are sufficient to work without those local artifacts. Historic SALSA tests and reference data keep their existing roles.
