# Geological unit validation

These results describe two development scans processed with the v0.2.0 workflow at a work size of 3400 pixels. Both runs used existing legend and georeferencing profiles. The scans are excluded from this repository.

| Sheet | Profile units | Units found | Polygons marked REVIEW | Checked points matching the expected code |
| --- | ---: | ---: | ---: | ---: |
| Asmari | 14 | 14 | 21 of 624 | 25 of 25 |
| Shiraz | 37 | 36 | 494 of 1,866 | 47 of 52 |

## Why a count can hide a missing unit

Shiraz produced 37 distinct polygon IDs. One represented unresolved polygons and the expected unit Qssi was absent. Compare both sets of IDs and inspect every missing or unexpected entry before accepting an export.

## How to repeat the checks

1. Use the exact scan associated with a profile and run the [V2 workflow](../README.md#command-line) with `--work-side 3400`. Verify that the scan hash matches the stored profile.
2. Open the `geology` layer in `digital_map.gpkg`. Compare distinct `unit_id` values against the profile entries, treating `REVIEW` separately.
3. For Asmari use [visual_checkpoints](../profiles/asmari.json). For Shiraz use only [points marked source_checked](../profiles/shiraz_validation.json). Convert source pixel centers to map coordinates with `GeoContext.pixel_to_world(x + 0.5, y + 0.5)`.
4. Count a point as a match only when a single intersecting polygon has the expected `FORMATION` code. Check disagreements on the original image.

The points were used in development. No Shiraz checkpoint covers Qssi. These results cannot establish whole-map accuracy or performance on unseen sheets. Independent reference polygons, boundary measurements and control points are part of the [evaluation plan](../ROADMAP.md).
