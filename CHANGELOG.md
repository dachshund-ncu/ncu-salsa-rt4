# Changelog

## 0.3.0 — Unreleased

- **Scientific default change.** RAW processing now uses each scan's declared REST for each BBC. Earlier releases replaced settings in 15 integer-MHz intervals. Affected observations can have different rotations, samples, velocity grids, noise estimates and calibration selections. Use `ScanSet(..., rest_policy="legacy")` to reproduce the earlier numerical policy. Existing astronomy, DSP, grid, calibration and statistical algorithms are unchanged.
- Added immutable per-occurrence REST provenance, preparation and plan checks, selected-scan tuning diagnostics and FITS provenance cards.
- Both FITS writers identify lines from a packaged, validated YAML registry. This includes 12.2 GHz methanol. Unknown settings remain exportable. For historical bytes, also pass `label_policy="legacy"` to the writer with the same input, resources, decisions and producer version.
- PyYAML ≥6.0 is a direct dependency. No sibling repository or archive configuration is required.

See [the migration guide and verification results](docs/spectral-transitions-st1-st2.md).
