# GeoMapDigitizer

[![Python tests](https://github.com/mahdiBahramshahi/GeoMapDigitizer/actions/workflows/tests.yml/badge.svg)](https://github.com/mahdiBahramshahi/GeoMapDigitizer/actions/workflows/tests.yml)

Georeference scanned geological maps, classify units from map legends, and export reviewable polygons to GeoPackage, Shapefile, and QGIS.

**V3 workspace · Experimental · Python 3.11+ · Persian web interface**
[راهنمای فنی فارسی، نسخه‌های ۱ تا ۳](docs/TECHNICAL_GUIDE_FA.md) · [کار با رابط وب](docs/WEB_GUIDE_FA.md) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) · [Validation results](docs/VALIDATION.md)

| Input sheet and legend | Detected contacts | V3 polygons |
| --- | --- | --- |
| ![Synthetic Fold Creek map with five legend swatches](docs/example/fold-creek.png) | ![Traced contacts over the rectified map](docs/example/contacts.jpg) | ![Geological polygons rendered in five legend colors](docs/example/formations.png) |

On this synthetic sheet, V3 detected five swatches, traced 35 polygons and flagged one polygon for a color mismatch. The last two images come directly from the run. A single geological unit can occur in several separate polygons.

| Workflow | How it assigns a unit | External vision API |
| --- | --- | --- |
| [Classic](docs/TECHNICAL_GUIDE_FA.md#v1) | Classifies pixels against a reviewed profile or extracted legend | Optional for frame and legend extraction |
| [V2](docs/TECHNICAL_GUIDE_FA.md#v2) | Traces contacts, then labels regions from a profile, manual samples or provisional color groups | None |
| [V3](docs/TECHNICAL_GUIDE_FA.md#v3) | Detects swatches, adjusts color tolerances and checks polygon interiors against the current legend | None |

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

## Reproduce the example

Run this in a second terminal with the virtual environment activated, or stop the web server first. The [frame file](docs/example/frame.json) supplies four corners and fictional coordinates. V3 finds the legend in the image. No additional downloads or API keys are needed after setup.

```bash
python run_v3.py --map docs/example/fold-creek.png --options docs/example/frame.json --output outputs/fold-creek-v3
```

Compare [the detected swatches](docs/example/swatches.png) with the input legend. Open `outputs/fold-creek-v3/geology.qgz` in QGIS and filter the geology layer with `"candidates" IS NOT NULL` to see the flagged area. Use a fresh output directory for each run.

## Local model

V3 fits 96 trees to the current sheet and combines their votes with a neural patch matcher trained on 90,900 pairs. The included [model weights](data/models/legend_match_v2.npz) run on CPU. Color tolerances adapt to print variation and shrink when two legend colors are close. Check detected swatches before interpreting class counts.

Optional retraining with `python train_v3.py` requires the original `data/maps/shiraz.jpg` and `data/maps/baghat.jpg` scans matching the [training hashes](data/models/legend_match_v2.json). The scans are excluded from this repository. The Baghat profile contains 45 transcribed units and 106 calibration boxes across 41 units.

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

For your own sheets, use profiles bound to the exact image hash. Original geological scans, reference GIS layers, OCR models and generated jobs are excluded. Classic bilingual legend OCR expects `eng.traineddata` and `fas.traineddata` under `data/ocr/tessdata/`.

Run `python -m unittest discover -s tests -v` from the activated environment. Two image tests require local files at `data/maps/GORGAN.jpg` and `tests/fixtures/asmari_water_label.png`.

Geometry checks do not establish geological accuracy. A unit may be missing even when the number of unique output IDs equals the number of legend entries. Exclude review markers and compare individual IDs. Validate boundaries and georeferencing against independent references.

## راه‌اندازی فارسی

در [راهنمای فنی فارسی](docs/TECHNICAL_GUIDE_FA.md) مراحل هر سه نسخه، فرمول آستانهٔ رنگ، آموزش مدل محلی، کنترل کیفیت خروجی GIS و نمونهٔ فراخوانی API را بخوانید. برای آزمایش بدون اسکن شخصی، دستور بخش «Reproduce the example» را اجرا کنید.

پس از اجرای دستورهای نصب، [کارگاه دیجیت](http://127.0.0.1:8773/v3) را باز کنید. تصویر را بارگذاری کنید، قاب را بررسی کنید و نمونه‌های راهنمای شناسایی‌شده را با اسکن تطبیق دهید. پیش از استفاده از خروجی، واحدهای راهنما و مرزها را با اسکن اصلی تطبیق دهید. [راهنمای گام‌به‌گام فارسی](docs/WEB_GUIDE_FA.md)
