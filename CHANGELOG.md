# Changelog

## 0.3.0 — Unreleased

- [RT4-042](docs/spectral-transitions-rt4-042.md) updates the packaged schema-2 registry to 2.1. Ten H I and OH settings now accept the approved identification intervals. Three new IDs distinguish two H₂¹³CO settings and one H₂CO setting. Modern FITS identification, decision and registry cards can change. REST correction permissions and historical replay are unchanged.
- Batched RAW barycentric corrections now use row-wise dot products for the scalar reference's Shapiro and velocity projections. This restores exact agreement on the tested CPU settings, including singular conjunctions. Historical tests use a fixed IERS table clock. Production freshness checks and astronomy resources are unchanged. See [S.T2.2 verification](docs/barycentric-reproducibility-st2-2.md).
- **RAW REST default** is now `legacy_bounded`. The only packaged correction maps 6668516000–6668520000 Hz inclusive to the historical 6668518000 Hz. The PI retains this setting for monitoring continuity. It is 1200 Hz below the published laboratory central value. Review absolute velocity comparisons.
- Select `native` for the S.T1/S.T2 declared frequencies or `legacy_exact` (alias `legacy`) for all 15 historical integer-MHz buckets. Reload RAW after changing policy or registry. The original astronomy, DSP, grid, calibration and statistical algorithms remain unchanged.
- Schema 2 separates identity, historical settings, laboratory data and the two independent intervals. Schema 1 stays identification-only. Each scan and BBC retains its original token, decision, correction and registry identity. Preparation, plans and FITS export check the bound snapshot.
- Both FITS writers identify lines from a packaged, validated YAML registry. This includes 12.2 GHz methanol. Unknown settings remain exportable. For historical bytes, also pass `label_policy="legacy"` to the writer with the same input, resources, decisions and producer version.
- PyYAML ≥6.0 is a direct dependency. No sibling repository or archive configuration is required.

See [the migration guide and verification results](docs/spectral-transitions-st2-3.md).
