# Roadmap

## Next milestone · Legend consistency
- Compare confirmed legend IDs with polygon IDs after reading back each export.
- Report missing and unexpected units. Keep ambiguous polygons separate from geological classes.
- Require review before final delivery when the sets differ or unresolved areas remain.

## Accuracy evaluation
- Test thin units, similar fills, printed labels and hatch patterns against independent annotations.
- Report per-class precision, recall and overlap alongside boundary and georeferencing errors.

## Django integration
- Extract a reusable processing entry point shared by the CLI and a background worker.
- Add private job storage, progress reporting, versioned legend corrections and owner-only downloads.
