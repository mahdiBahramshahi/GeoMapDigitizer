# GeoMapDigitizer

[![Python tests](https://github.com/mahdiBahramshahi/GeoMapDigitizer/actions/workflows/tests.yml/badge.svg)](https://github.com/mahdiBahramshahi/GeoMapDigitizer/actions/workflows/tests.yml)

Georeference scanned geological maps, classify units from map legends, and export reviewable polygons to GeoPackage, Shapefile, and QGIS.

**V3 workspace · Experimental · Python 3.11+ · Persian web interface**
[راهنمای فارسی](docs/WEB_GUIDE_FA.md) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) · [Validation results](docs/VALIDATION.md)

## Run locally

On macOS or Linux, clone the repository and create an isolated environment.

```bash
git clone https://github.com/mahdiBahramshahi/GeoMapDigitizer.git
cd GeoMapDigitizer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-digital.txt
python web_app.py --port 8773 --open
```

Open [the digitization workspace](http://127.0.0.1:8773/v3). The local workflow runs without an API key. For automatic corner reading, install Tesseract with English language data. You can also mark the four frame corners and enter their bounds and CRS manually.

1. Upload a JPG, PNG or TIFF. Check the frame, coordinate system and extent. Automatic corner reading targets Iranian geographic map sheets.
2. V3 looks for columns of swatches outside the map frame. Check temporary L codes against the printed legend. Edit codes or exclude spurious samples in the workspace and rerun. If detection fails, provide a complete set of manual samples or a profile for this scan.
3. Inspect the polygons against the scan. Check ambiguous areas in the pending view and compare the units with the printed legend before using the data.
4. Extract the full ZIP before opening the QGIS project. Keep the Shapefile sidecar files together.

On macOS you can also double-click `Start AutoGeoref.command` after setup. The optional Minab demo requires your own `data/maps/minab.jpg`.

## Local model

V3 combines a small neural patch matcher with trees fitted to the current legend. The included weights in `data/models/legend_match_v1.npz` run on CPU. Optional retraining with `python train_v3.py` requires the original Shiraz scan at `data/maps/shiraz.jpg` matching the profile hash. The model uses augmented swatch patches and approximate labels near printed codes. Always check the detected legend and boundaries.

## Reviewing results

Use the pending view to isolate uncertain polygons. In `quality.json`, `review_fraction_grid_area` measures how much of the valid grid needs review. The `color_fidelity` section compares polygon colors with the scan. Neither metric measures geological accuracy.

## Command line

For a georeferenced GeoTIFF cropped to the map frame, try a first pass with temporary color groups. Choose a new output directory for each run.

```bash
python run_v2.py --map /path/to/sheet.tif --output outputs/first-pass
python run_v3.py --map /path/to/full-scan.jpg --output outputs/legend-pass
python run_v3.py --help
```

The classic workflow remains available through `run_map.py --help` and the [original interface](http://127.0.0.1:8773/). Some classic modes send image crops to a configured vision provider. See [.env.example](.env.example) and the [configuration guide](docs/WEB_GUIDE_FA.md).

## Data and validation

Bring your own scans. The example profiles in `profiles/` are bound to specific image hashes. Scans, reference GIS layers, OCR models and generated jobs are excluded. Classic bilingual legend OCR expects `eng.traineddata` and `fas.traineddata` under `data/ocr/tessdata/`.

Run `python -m unittest discover -s tests -v` from the activated environment. Two image tests require local files at `data/maps/GORGAN.jpg` and `tests/fixtures/asmari_water_label.png`.

Geometry checks do not establish geological accuracy. A unit may be missing even when the number of unique output IDs equals the number of legend entries. Exclude review markers and compare individual IDs. Validate boundaries and georeferencing against independent references.

## راه‌اندازی فارسی

پس از اجرای دستورهای نصب، [کارگاه دیجیت](http://127.0.0.1:8773/v3) را باز کنید. تصویر را بارگذاری کنید، قاب را بررسی کنید و نمونه‌های راهنمای شناسایی‌شده را با اسکن تطبیق دهید. پیش از استفاده از خروجی، واحدهای راهنما و مرزها را با اسکن اصلی تطبیق دهید. [راهنمای گام‌به‌گام فارسی](docs/WEB_GUIDE_FA.md)
