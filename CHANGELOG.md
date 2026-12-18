# Changelog

## Unreleased

- Calibrate V3 tolerances per swatch, preserve close color boundaries and filter small heading fragments in legend columns.
- Include the Baghat calibration profile and second-generation patch matcher trained on Shiraz and Baghat.
- Document all three workflows in Persian and add a reproducible synthetic map with V3 output previews.
- Add the V3 legend-constrained workflow with local neural weights, training script and per-sheet tree votes.
- Detect printed swatches, suppress text fragments and keep uncertain polygons within the legend classes.
- Add a macOS launcher, queued processing, an in-browser quality summary and editable detected legends.

## v0.2.0 · 2026-12-15

- Added a web view that highlights polygons awaiting review.
- Added counts and grid-area fractions for unresolved polygons, plus color fidelity measurements in `quality.json`.
- Updated thin-bed recovery, overprint repair and pattern matching during polygon classification.
- Known limitation: the Shiraz development scan produced 36 of 37 expected units. The missing Qssi unit and an extra REVIEW identifier illustrate why counting IDs alone is insufficient.

## v0.1.0 · 2026-12-15

Initial source snapshot with the classic pipeline, local V2 workspace, scan-specific legend profiles, geological polygon extraction and GIS export checks.

Release tags track the whole repository. The V2 name identifies a workflow available across releases.
