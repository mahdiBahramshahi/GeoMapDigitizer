"""Extract a source-backed, reviewable geological legend, without classifying maps.

All boxes are in original scan pixels in the exported table. Vision sees square
images to avoid ambiguous normalized coordinates. Wide bilingual legends are
stacked into two overlapping panels so small Persian text stays readable.
"""
from collections import Counter
from dataclasses import dataclass
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
import subprocess
import time
import unicodedata
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCHEMA_VERSION = "legend-1.0"
GEOMETRIES = {"Polygon", "LineString", "Point", "Unknown"}

LOCATE_PROMPT = """Find ALL LEGEND areas on this scanned geological map sheet.
Positions are normalized 0..1000 on the ENTIRE SQUARE image, including white
padding. Exclude the main map, index/inset maps, cross sections, explanatory
paragraphs, title and page border. Include ALL geological units, intrusive rocks,
and symbols. A region must include both the samples AND their English/Persian
explanations. Give separate regions for the unit table and EACH reading column
of the SYMBOLS legend, keeping both languages of that column together. Leave
small margins. For a wide bilingual unit table use layout=bilingual_wide;
otherwise layout=column. Do not omit nearly white legend samples. JSON only:
{"regions":[{"name":"...","kind":"units or symbols",
"layout":"bilingual_wide or column","bbox":[left,top,right,bottom]}]}"""

ENTRY_SCHEMA = """{"geometry_type":"Polygon|LineString|Point|Unknown",
"code_raw":null,"code_base":null,"code_superscript":null,"code_subscript":null,
"description_en":null,"description_fa":null,"group_en":null,"group_fa":null,
"patterned":null,"pattern_description":null,
"anchor_bbox":[left,top,right,bottom],"sample_bbox":null,
"uncertainties":[],"truncated":false}"""

READ_PROMPT = """Transcribe EVERY distinct legend entry in this geological map
legend tile. Do not identify features from the map itself. Do not translate,
complete from geological knowledge, normalize spelling or invent missing text.
Use null for absent/unreadable fields and state the uncertainty. Explanations
must be copied in the language printed: Persian in description_fa, English in
description_en. Preserve actual code letter case, superscripts and subscripts
SEPARATELY. code_raw is the visible transcription, not an expanded rock name.
One composite sample may represent multiple units: return a separate entry for
EACH explicitly described code, and flag a shared/ambiguous sample. Headings
and shared age/formation brackets belong in group fields, not invented classes.
Geometry: rock units/area swatches=Polygon, linear symbols=LineString, individual
symbols=Point. Use Unknown and uncertainty when ambiguous. Include roads/rivers
and other legend symbols as printed; do not silently drop non-geological items.
For estimated strike/dip variants, preserve each printed range and shared title.

IMAGE LAYOUT: {layout}
The gray header labels and panel divider are annotations, NOT legend content.
anchor_bbox MUST tightly enclose the code/description line IN THE TOP PANEL.
sample_bbox MUST enclose ONLY this entry's actual swatch/symbol in the TOP PANEL,
excluding its explanatory text. Use null if no isolated sample can be identified.
All boxes use 0..1000 coordinates on the ENTIRE SQUARE CANVAS, including padding.
For bilingual tiles, Persian text can be in the bottom panel: match by the SAME
source row. Never return a bottom-panel box. Include partially cut entries but
mark truncated=true. Set more_entries=true only if output limits prevented all
entries being returned. JSON only, no prose:
{{"entry_count":N,"more_entries":false,"items":[{schema}],"notes":[]}}"""

AUDIT_PROMPT = """Independently check this legend tile against the extracted list
below. Check ALL visible legend entries: omitted codes/symbols, superscript and
subscript mistakes, wrong language/row association, fabricated or incomplete
text, and a sample box pointing to text rather than the actual swatch. Do not
translate or guess illegible text. Ignore annotations, headings and padding.
IMAGE LAYOUT: {layout}
All boxes refer to the ENTIRE SQUARE canvas 0..1000; only TOP-panel boxes are
allowed. Missing entries must use the same schema as extraction: {schema}
Return JSON only: {{"missing_entries":[],"issues":[{{"item_index":0,
"reason":"specific issue"}}],"notes":[]}}
EXTRACTED LIST (indices are zero based):
{summary}"""


class LegendError(ValueError):
    """Incomplete, ambiguous or malformed extraction; never silently certify it."""


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def image_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return {"image_path": str(path), "image_sha256": digest.hexdigest()}


def normalize_code(value):
    # Preserve script structure: Q^{al} and Q_{al} must never collapse together.
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", value or ""))


def _box(value, size, *, normalized=False):
    try:
        a = np.array(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise LegendError("Bounding box must contain four finite numbers") from exc
    if a.shape != (4,) or not np.isfinite(a).all():
        raise LegendError("Bounding box must contain four finite numbers")
    if normalized:
        if (a < 0).any() or (a > 1000).any():
            raise LegendError("Normalized box is outside 0..1000")
        a *= np.array([size[0], size[1], size[0], size[1]]) / 1000
    l, t, r, b = a
    if not (0 <= l < r <= size[0] and 0 <= t < b <= size[1]):
        raise LegendError("Bounding box is reversed, empty or outside the image")
    return [int(math.floor(l)), int(math.floor(t)), int(math.ceil(r)), int(math.ceil(b))]


@dataclass
class LegendTile:
    image: Image.Image
    region: dict
    source_top: int
    source_bottom: int
    top_width: int
    header: int = 56

    @property
    def layout_description(self):
        if self.region["layout"] == "bilingual_wide":
            return ("TOP panel = left 70% of source row including samples/codes/English; "
                    "BOTTOM panel = right 45% of SAME rows including Persian. "
                    "There is 15% overlap; repeated words are NOT new entries.")
        return "Only TOP panel contains source content; the rest is blank padding."

    def to_source(self, box):
        l, t, r, b = _box(box, self.image.size, normalized=True)
        height = self.source_bottom-self.source_top
        if not (self.header <= t < b <= self.header+height and r <= self.top_width):
            raise LegendError("Entry box points to padding/header/bottom panel")
        x0 = self.region["bbox"][0]
        return [x0+l, self.source_top+t-self.header,
                x0+r, self.source_top+b-self.header]


def build_tile(image, region, top, bottom):
    l, rt, r, rb = _box(region["bbox"], image.size)
    if not rt <= top < bottom <= rb:
        raise LegendError("Tile must be inside its legend region")
    width, height = r-l, bottom-top
    wide = region["layout"] == "bilingual_wide"
    top_width = int(math.ceil(width*.70)) if wide else width
    header = 56
    side = max(top_width, height*(2 if wide else 1)+header*(2 if wide else 1))
    canvas = Image.new("RGB", (side, side), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, side, header-1), fill="#dedede")
    draw.text((12, 16), "A: SOURCE ROWS / SAMPLES + CODES + TEXT", fill="black")
    canvas.paste(image.crop((l, top, l+top_width, bottom)), (0, header))
    if wide:
        y = header+height
        draw.rectangle((0, y, side, y+header-1), fill="#dedede")
        draw.text((12, y+16), "B: SAME ROWS / RIGHT-SIDE TEXT", fill="black")
        right_start = l+int(width*.55)
        canvas.paste(image.crop((right_start, top, r, bottom)), (0, y+header))
    return LegendTile(canvas, region, top, bottom, top_width, header)


def _text(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise LegendError("Text fields must be strings or null")
    return value.strip() or None


def decode_entry(raw, tile, size):
    if not isinstance(raw, dict) or raw.get("geometry_type") not in GEOMETRIES:
        raise LegendError("Unknown or missing geometry_type")
    anchor = tile.to_source(raw.get("anchor_bbox"))
    _box(anchor, size)
    sample = tile.to_source(raw["sample_bbox"]) if raw.get("sample_bbox") is not None else None
    if sample is not None:
        _box(sample, size)
    keys = ("code_raw", "code_base", "code_superscript", "code_subscript",
            "description_en", "description_fa", "group_en", "group_fa", "pattern_description")
    result = {key: _text(raw.get(key)) for key in keys}
    code = result["code_base"]
    if code:
        if result["code_subscript"]:
            code += "_{" + result["code_subscript"] + "}"
        if result["code_superscript"]:
            code += "^{" + result["code_superscript"] + "}"
    result["code_latex"] = code or result["code_raw"]
    result["code_normalized"] = normalize_code(result["code_latex"])
    reasons = []
    uncertainties = raw.get("uncertainties", [])
    if not isinstance(uncertainties, list) or any(not isinstance(v, str) for v in uncertainties):
        raise LegendError("uncertainties must be a list of strings")
    reasons.extend(uncertainties)
    if not result["description_en"] and not result["description_fa"]:
        reasons.append("missing_description")
    if raw["geometry_type"] == "Polygon" and not result["code_latex"]:
        reasons.append("missing_unit_code")
    if raw["geometry_type"] == "Unknown":
        reasons.append("unknown_geometry")
    if sample is None:
        reasons.append("missing_sample")
    if raw.get("truncated") is not False:
        reasons.append("truncated_or_unconfirmed_row")
    if raw.get("patterned") is not None and type(raw.get("patterned")) is not bool:
        raise LegendError("patterned must be true, false or null")
    pad = max(12, int(.006*max(size)))
    y0 = min(anchor[1], sample[1] if sample else anchor[1])
    y1 = max(anchor[3], sample[3] if sample else anchor[3])
    result.update(
        geometry_type=raw["geometry_type"], patterned=raw.get("patterned"),
        anchor_bbox=anchor, sample_bbox=sample,
        row_bbox=[tile.region["bbox"][0], max(tile.region["bbox"][1], y0-pad),
                  tile.region["bbox"][2], min(tile.region["bbox"][3], y1+pad)],
        region_id=tile.region["region_id"], review_reasons=sorted(set(reasons)),
        review_status="needs_review" if reasons else "unreviewed",
        alternatives=[], source_tiles=[],
    )
    return result


def _overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return intersection/max(smaller, 1)


def _same_entry(a, b):
    if a["geometry_type"] != b["geometry_type"] or a["region_id"] != b["region_id"]:
        return False
    ca, cb = a["code_normalized"], b["code_normalized"]
    if ca or cb:
        if ca != cb:
            return False
    else:
        texts_a = {re.sub(r"\s+", " ", a.get(k) or "").casefold()
                   for k in ("description_en", "description_fa")} - {""}
        texts_b = {re.sub(r"\s+", " ", b.get(k) or "").casefold()
                   for k in ("description_en", "description_fa")} - {""}
        if not texts_a.intersection(texts_b):
            return False
    return _overlap(a["anchor_bbox"], b["anchor_bbox"]) > .45


def merge_entries(entries):
    merged = []
    for entry in entries:
        current = next((v for v in merged if _same_entry(v, entry)), None)
        if current is None:
            merged.append(dict(entry, review_reasons=list(entry["review_reasons"]),
                               alternatives=list(entry["alternatives"]),
                               source_tiles=list(entry["source_tiles"])))
            continue
        for key in ("code_raw", "description_en", "description_fa", "group_en", "group_fa"):
            a, b = current.get(key), entry.get(key)
            if not a and b:
                current[key] = b
            elif a and b and re.sub(r"\s+", " ", a) != re.sub(r"\s+", " ", b):
                current["alternatives"].append({"field": key, "value": b, "source_tiles": entry["source_tiles"]})
                current["review_reasons"].append("conflicting_"+key)
        current["review_reasons"] = sorted(set(current["review_reasons"]+entry["review_reasons"]))
        current["source_tiles"] = sorted(set(current["source_tiles"]+entry["source_tiles"]))
        current["review_status"] = "needs_review" if current["review_reasons"] else "unreviewed"
    return sorted(merged, key=lambda v: (v["region_id"], v["anchor_bbox"][1], v["anchor_bbox"][0], v["code_normalized"]))


def sample_appearance(sample, geometry_type):
    rgb = np.asarray(sample.convert("RGB"))
    if min(rgb.shape[:2]) > 12:
        dy, dx = max(1, rgb.shape[0]//12), max(1, rgb.shape[1]//12)
        rgb = rgb[dy:-dy, dx:-dx]
    pixels = rgb.reshape(-1, 3)
    if geometry_type != "Polygon":
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3)
        foreground = (hsv[:, 1] > 40) | (hsv[:, 2] < 180)
        pixels = pixels[foreground]
    if not len(pixels):
        return {"color_hex": None, "color_rgb": None, "color_candidates": []}
    quantized = pixels.astype(np.int32)//16
    bins, counts = np.unique(quantized, axis=0, return_counts=True)
    colors = []
    for index in np.argsort(-counts)[:4]:
        selected = pixels[np.all(quantized == bins[index], axis=1)]
        color = np.median(selected, axis=0).astype(int).tolist()
        colors.append({"rgb": color, "fraction": round(int(counts[index])/len(pixels), 5)})
    color = colors[0]["rgb"]
    return {"color_hex": "#"+"".join(f"{v:02x}" for v in color),
            "color_rgb": color, "color_candidates": colors}


def save_legend(entries, image, output_dir, context, report=None):
    """Save full Unicode texts, exact source crops and an escaped review report."""
    output_dir = Path(output_dir)
    (output_dir/"rows").mkdir(parents=True, exist_ok=True)
    (output_dir/"samples").mkdir(exist_ok=True)
    path = output_dir/"legend.json"
    previous = []
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("source", {}).get("image_sha256") == context["image_sha256"]:
            previous = old.get("entries", [])
    saved, used = [], set()
    for raw in entries:
        entry = dict(raw)
        match = next((v for v in previous if v["legend_id"] not in used and _same_entry(v, entry)), None)
        if match is None:
            # Correcting an OCR code/geometry must not change a physical row's ID.
            spatial = [v for v in previous if v["legend_id"] not in used
                       and v["region_id"] == entry["region_id"]
                       and _overlap(v["anchor_bbox"], entry["anchor_bbox"]) > .8]
            if len(spatial) == 1:
                match = spatial[0]
        signature = json.dumps([context["image_sha256"], entry["region_id"], entry["geometry_type"],
                                entry["code_normalized"], entry["anchor_bbox"]], ensure_ascii=False)
        legend_id = match["legend_id"] if match else "lg_"+uuid.uuid5(uuid.NAMESPACE_URL, signature).hex[:20]
        used.add(legend_id)
        entry.update(legend_id=legend_id, row_image=f"rows/{legend_id}.png", sample_image=None)
        image.crop(entry["row_bbox"]).save(output_dir/entry["row_image"])
        if entry["sample_bbox"]:
            sample = image.crop(entry["sample_bbox"])
            entry["sample_image"] = f"samples/{legend_id}.png"
            sample.save(output_dir/entry["sample_image"])
            entry.update(sample_appearance(sample, entry["geometry_type"]))
            if entry["color_hex"] is None:
                entry["review_reasons"] = sorted(set(entry["review_reasons"]+["empty_sample_foreground"]))
                entry["review_status"] = "needs_review"
        else:
            entry.update(color_hex=None, color_rgb=None, color_candidates=[])
        saved.append(entry)
    report = dict(report or {}, entry_count=len(saved),
                  review_counts=dict(Counter(e["review_status"] for e in saved)))
    payload = {"schema_version": SCHEMA_VERSION, "source": context,
               "notice": "Machine transcription. unreviewed is NOT verified; model confidence is not accuracy.",
               "report": report, "entries": saved}
    _write_json(path, payload)
    fields = ["legend_id", "geometry_type", "code_raw", "code_base", "code_superscript", "code_subscript",
              "code_latex", "code_normalized", "description_en", "description_fa", "group_en", "group_fa",
              "color_hex", "color_rgb", "color_candidates", "patterned", "pattern_description",
              "review_status", "review_reasons", "region_id", "anchor_bbox", "row_bbox", "sample_bbox",
              "row_image", "sample_image", "source_tiles", "alternatives", "ocr_engine_score"]
    csv_path = output_dir/"legend.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for entry in saved:
            writer.writerow({k: json.dumps(entry.get(k), ensure_ascii=False) if isinstance(entry.get(k), (list, dict))
                             else entry.get(k) for k in fields})
    review_path = output_dir/"legend_review.html"
    esc = lambda value: html.escape(str(value or ""), quote=True)
    rows = []
    for e in saved:
        sample_html = f'<a href="{esc(e["sample_image"])}"><img src="{esc(e["sample_image"])}" width="150"></a>' if e["sample_image"] else "—"
        rows.append(f'<tr><td>{esc(e["legend_id"])}<br>{esc(e["geometry_type"])}</td>'
                    f'<td><code>{esc(e["code_latex"])}</code><br>{sample_html}<br>{esc(e["color_hex"])}</td>'
                    f'<td>{esc(e["description_en"])}<p dir="rtl">{esc(e["description_fa"])}</p></td>'
                    f'<td>{esc(e["group_en"])}<p dir="rtl">{esc(e["group_fa"])}</p></td>'
                    f'<td>{esc(e["review_status"])}<br>{esc("; ".join(e["review_reasons"]))}</td>'
                    f'<td><a href="{esc(e["row_image"])}"><img src="{esc(e["row_image"])}" width="420"></a></td></tr>')
    document = ('<!doctype html><html lang="fa"><meta charset="utf-8"><title>Legend review</title>'
                '<style>body{font-family:system-ui;margin:24px}table{border-collapse:collapse;width:100%}'
                'td,th{border:1px solid #bbb;padding:10px;vertical-align:top}img{max-width:100%;height:auto}'
                'code{white-space:pre-wrap}p{line-height:1.8}</style>'
                '<h1 dir="rtl">جدول دیجیتال راهنما — بازبینی استخراج ماشینی</h1>'
                '<p dir="rtl">unreviewed به معنی تأییدشده نیست. متن و کدها را با تصاویر منبع مقایسه کنید. '
                'رنگ از پیکسل‌های نمونه اندازه‌گیری شده و به‌تنهایی شناسهٔ کلاس نیست.</p>'
                f'<p>{esc(context.get("image_path"))}</p><p>{esc(json.dumps(report or {}, ensure_ascii=False))}</p>'
                '<table><thead><tr><th>ID / Geometry</th><th>Code / Sample</th><th>Description</th>'
                '<th>Printed groups</th><th>Review</th><th>Original row</th></tr></thead><tbody>'
                + "\n".join(rows) + '</tbody></table></html>')
    review_path.write_text(document, encoding="utf-8")
    return {"json": str(path), "csv": str(csv_path), "html": str(review_path), "count": len(saved)}


class LegendExtractor:
    def __init__(self, image, output_dir, ask, extract_json, *, model,
                 min_interval=30, force_refresh=False):
        self.image = image.convert("RGB")
        self.output_dir = Path(output_dir)
        self.cache_dir = self.output_dir/"cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ask, self.extract_json, self.model = ask, extract_json, str(model)
        self.min_interval, self.force_refresh = min_interval, force_refresh
        self.last_call = 0

    def request(self, image, prompt, tokens):
        digest = hashlib.sha256()
        digest.update(image.convert("RGB").tobytes())
        digest.update(json.dumps([image.size, prompt, self.model, SCHEMA_VERSION, tokens]).encode())
        path = self.cache_dir/(digest.hexdigest()+".json")
        if path.is_file() and not self.force_refresh:
            cached = json.loads(path.read_text(encoding="utf-8"))
            return cached["parsed"]
        delay = max(0, self.min_interval-(time.monotonic()-self.last_call))
        if delay:
            print(f"Legend API pacing: {delay:.0f}s", flush=True)
            time.sleep(delay)
        self.last_call = time.monotonic()
        raw = self.ask(image, prompt, tokens)
        try:
            parsed = self.extract_json(raw)
            if not isinstance(parsed, dict):
                raise LegendError("Expected a JSON object")
        except Exception:
            _write_json(path.with_suffix(".invalid.json"), {"raw": str(raw), "model": self.model})
            raise
        _write_json(path, {"raw": str(raw), "parsed": parsed, "model": self.model,
                          "schema_version": SCHEMA_VERSION})
        return parsed

    def locate(self, manual_regions=None):
        if manual_regions is None:
            square = Image.new("RGB", (1600, 1600), "white")
            thumb = self.image.copy(); thumb.thumbnail(square.size, Image.Resampling.LANCZOS)
            square.paste(thumb, (0, 0))
            raw_regions = self.request(square, LOCATE_PROMPT, 1800).get("regions")
        else:
            raw_regions = manual_regions
        if not isinstance(raw_regions, list) or not raw_regions:
            raise LegendError("No legend regions found; inspect the overview or set manual pixel regions")
        regions = []
        side = max(self.image.size)
        for i, raw in enumerate(raw_regions, 1):
            if not isinstance(raw, dict) or raw.get("kind") not in ("units", "symbols"):
                raise LegendError("Legend region kind must be units or symbols")
            if raw.get("layout") not in ("bilingual_wide", "column"):
                raise LegendError("Legend region layout must be bilingual_wide or column")
            box = _box(raw.get("bbox"), self.image.size) if manual_regions is not None else _box(
                raw.get("bbox"), (side, side), normalized=True)
            box = _box(box, self.image.size)
            if box[2]-box[0] < 80 or box[3]-box[1] < 80:
                raise LegendError("Detected legend region is too small")
            regions.append({"region_id": f"region_{i:02d}", "name": _text(raw.get("name")) or f"Legend {i}",
                            "kind": raw["kind"], "layout": raw["layout"], "bbox": box})
        _write_json(self.output_dir/"legend_regions.json", {"regions": regions})
        preview = self.image.copy(); preview.thumbnail((1400, 1400))
        scale = np.array(preview.size)/self.image.size
        draw = ImageDraw.Draw(preview)
        for region in regions:
            box = np.array(region["bbox"])*np.tile(scale, 2)
            draw.rectangle(tuple(box), outline="red", width=3)
            draw.text((box[0]+6, box[1]+6), region["region_id"]+": "+region["kind"], fill="red")
        preview.save(self.output_dir/"legend_regions_preview.jpg")
        return regions

    def extract(self, regions, *, tile_height=650, overlap=150, audit=True):
        if tile_height < 100 or not 0 <= overlap < tile_height:
            raise LegendError("Invalid tile height/overlap")
        entries, report = [], {"tiles": [], "failed_tiles": [], "audit_enabled": bool(audit), "stopped_early": False}
        tile_dir = self.output_dir/"tiles"; tile_dir.mkdir(exist_ok=True)
        for region in regions:
            top = region["bbox"][1]
            tile_number = 0
            while top < region["bbox"][3]:
                tile_number += 1
                bottom = min(region["bbox"][3], top+tile_height)
                tile_id = f'{region["region_id"]}_{tile_number:03d}'
                tile = build_tile(self.image, region, top, bottom)
                tile.image.save(tile_dir/(tile_id+".png"))
                print(f"Legend tile {tile_id}: source rows {top}..{bottom}", flush=True)
                tile_report = {"tile_id": tile_id, "bbox": [region["bbox"][0], top, region["bbox"][2], bottom],
                               "status": "pending", "audit_status": "not_run", "invalid_entries": []}
                try:
                    prompt = READ_PROMPT.format(layout=tile.layout_description, schema=ENTRY_SCHEMA)
                    response = self.request(tile.image, prompt, 6000)
                    items = response.get("items")
                    if not isinstance(items, list) or type(response.get("entry_count")) is not int or response["entry_count"] != len(items):
                        raise LegendError("Incomplete item list or inconsistent entry count")
                    if response.get("more_entries") is not False:
                        raise LegendError("Model output was truncated; reduce tile_height")
                    decoded = []
                    for index, raw in enumerate(items):
                        try:
                            e = decode_entry(raw, tile, self.image.size)
                            e["source_tiles"] = [tile_id]; decoded.append((index, e))
                        except LegendError as exc:
                            tile_report["invalid_entries"].append({"item_index": index, "error": str(exc), "raw": raw})
                    if audit:
                        summary = [{"item_index": j, **{k: v.get(k) for k in
                                   ("code_base", "code_superscript", "code_subscript", "description_en", "description_fa")}}
                                   for j, v in enumerate(items)]
                        checked = self.request(tile.image, AUDIT_PROMPT.format(layout=tile.layout_description,
                            schema=ENTRY_SCHEMA, summary=json.dumps(summary, ensure_ascii=False)), 4500)
                        if not isinstance(checked.get("missing_entries"), list) or not isinstance(checked.get("issues"), list):
                            raise LegendError("Malformed audit response")
                        tile_report["audit"] = checked
                        tile_report["audit_status"] = "issues_found" if checked["missing_entries"] or checked["issues"] else "no_issues_reported"
                        for issue in checked["issues"]:
                            for index, entry in decoded:
                                if issue.get("item_index") == index:
                                    entry["review_reasons"].append("audit: "+str(issue.get("reason", "unspecified")))
                                    entry["review_status"] = "needs_review"
                        for raw in checked["missing_entries"]:
                            try:
                                entry = decode_entry(raw, tile, self.image.size)
                                entry["source_tiles"] = [tile_id]
                                entry["review_reasons"].append("found_in_coverage_audit")
                                entry["review_status"] = "needs_review"
                                decoded.append((-1, entry))
                            except LegendError as exc:
                                tile_report["invalid_entries"].append({"error": str(exc), "raw": raw})
                    entries.extend(entry for _, entry in decoded)
                    tile_report.update(status="needs_review" if tile_report["invalid_entries"] else "processed", count=len(decoded))
                    if tile_report["invalid_entries"]:
                        report["failed_tiles"].append(tile_id)
                except Exception as exc:
                    tile_report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    report["failed_tiles"].append(tile_id)
                    print(f"  Incomplete tile: {tile_id}: {type(exc).__name__}", flush=True)
                    if getattr(exc, "status_code", None) in (401, 403, 429) or "connection" in type(exc).__name__.casefold():
                        report["stopped_early"] = True
                report["tiles"].append(tile_report)
                _write_json(self.output_dir/"legend_checkpoint.json", {"entries": entries, "report": report})
                if bottom == region["bbox"][3] or report["stopped_early"]:
                    break
                top = bottom-overlap
            if report["stopped_early"]:
                break
        result = merge_entries(entries)
        # Catch code OCR disagreements on the same physical row across tile overlaps.
        for i, a in enumerate(result):
            for b in result[i+1:]:
                if a["region_id"] == b["region_id"] and a["code_normalized"] != b["code_normalized"] and _overlap(a["anchor_bbox"], b["anchor_bbox"]) > .7:
                    for e in (a, b):
                        e["review_reasons"] = sorted(set(e["review_reasons"]+["overlapping_different_codes"]))
                        e["review_status"] = "needs_review"
        report.update(status="incomplete" if report["failed_tiles"] or not result else "processed_unreviewed",
                      entry_count=len(result), geometry_counts=dict(Counter(e["geometry_type"] for e in result)),
                      review_counts=dict(Counter(e["review_status"] for e in result)))
        _write_json(self.output_dir/"legend_extraction_report.json", report)
        return result, report


def local_ocr_evidence(image, regions, output_dir, tessdata_dir, *, executable="tesseract"):
    """Optional independent, entirely local OCR evidence; NOT an approved table.

    Saves word positions/confidences for both printed languages. Raw OCR can
    misread scripts and must not be used to certify Vision transcriptions.
    """
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    tessdata_dir = Path(tessdata_dir).resolve()
    if not (tessdata_dir/"fas.traineddata").is_file() or not (tessdata_dir/"eng.traineddata").is_file():
        raise LegendError("Local OCR requires eng.traineddata and fas.traineddata")
    manifest = []
    for region in regions:
        crop = image.crop(_box(region["bbox"], image.size)).convert("RGB")
        path = (output_dir/(region["region_id"]+".png")).resolve()
        crop.save(path)
        for language in ("eng", "fas"):
            engine_language = "fas+eng" if language == "fas" else "eng"
            target = output_dir/(region["region_id"]+"_"+language+".tsv")
            print(f"Local OCR evidence: {region['region_id']} / {language}", flush=True)
            run = subprocess.run([executable, str(path), "stdout", "--tessdata-dir", str(tessdata_dir),
                                  "-l", engine_language, "--psm", "11",
                                  "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"],
                                 capture_output=True, timeout=240, check=False)
            if run.returncode:
                raise LegendError("Tesseract failed: "+run.stderr.decode("utf-8", errors="replace")[:400])
            if not run.stdout.startswith(b"level\tpage_num\t"):
                raise LegendError("Tesseract did not return TSV word positions")
            target.write_bytes(run.stdout)
            manifest.append({"region_id": region["region_id"], "language": language, "engine_language": engine_language,
                             "tsv": str(target), "source_bbox": region["bbox"]})
    _write_json(output_dir/"manifest.json", {"status": "raw_ocr_only", "files": manifest})
    return manifest


def propose_regions_local(image, map_corners, output_dir, *, executable="tesseract"):
    """Locate legend headings locally in the side margins of the known map.

    These are reviewable proposals, never a claim that every legend is covered.
    Unusual layouts can be supplied as manual pixel boxes or located by Vision.
    """
    width, height = image.size
    points = np.asarray(list(map_corners.values()), dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise LegendError("Four valid main-map corners are required for local legend layout")
    left, right = points[:, 0].min(), points[:, 0].max()
    bands = []
    if left >= .15*width:
        bands.append((0, 0, int(left)-8, height))
    if width-right >= .15*width:
        bands.append((int(math.ceil(right))+8, 0, width, height))
    if not bands:
        raise LegendError("No wide side margin; use Vision layout or manual legend regions")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    proposals, evidence = [], []
    for band_index, box in enumerate(bands, 1):
        crop = image.crop(box).convert("RGB")
        resize = min(2.0, 2200/crop.width, 6000/crop.height)
        crop = crop.resize((max(1, round(crop.width*resize)), max(1, round(crop.height*resize))), Image.Resampling.LANCZOS)
        sx, sy = (box[2]-box[0])/crop.width, (box[3]-box[1])/crop.height
        path = (output_dir/f"layout_band_{band_index}.png").resolve(); crop.save(path)
        print(f"Local layout OCR: side margin {band_index}", flush=True)
        result = subprocess.run([executable, str(path), "stdout", "-l", "eng", "--psm", "11", "tsv"],
                                capture_output=True, timeout=240, check=False)
        if result.returncode:
            raise LegendError("Local layout OCR failed: "+result.stderr.decode("utf-8", errors="replace")[:300])
        tsv = output_dir/f"layout_band_{band_index}.tsv"; tsv.write_bytes(result.stdout)
        lines = {}
        for word in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE):
            if word["level"] == "5" and word["text"].strip():
                lines.setdefault((word["block_num"], word["par_num"], word["line_num"]), []).append(word)
        headings, footers = [], []
        for words in lines.values():
            text = " ".join(w["text"] for w in words)
            compact = re.sub("[^A-Z]", "", text.upper())
            y0 = min(int(w["top"]) for w in words)*sy
            y1 = max(int(w["top"])+int(w["height"]) for w in words)*sy
            if ("LEGEND" in compact and len(compact) <= 36) or compact in ("EXPLANATION", "EXPLANATIONS") or ("SYMBOL" in compact and len(compact) <= 38):
                headings.append(("symbols" if "SYMBOL" in compact else "units", int(y0), int(y1)))
            if any(s in text.lower() for s in ("this map may", "reproduction of", "copyright", "mentioning the source")):
                footers.append(int(y0))
        evidence.append({"band_bbox": box, "tsv": str(tsv), "headings": headings})
        # Widely spaced headings can be emitted as one OCR block per letter.
        all_words = [word for words in lines.values() for word in words]
        for word in all_words:
            if not re.fullmatch(r"[LEGNDSYMBO]{1,2}", word["text"].upper()):
                continue
            center = int(word["top"])+int(word["height"])/2
            same_row = [w for w in all_words if abs(int(w["top"])+int(w["height"])/2-center) <= max(8, int(word["height"])*.55)]
            compact = re.sub("[^A-Z]", "", "".join(w["text"] for w in sorted(same_row, key=lambda v: int(v["left"]))).upper())
            kind = "units" if "LEGEND" in compact else "symbols" if "SYMBOLS" in compact else None
            if kind:
                y0 = min(int(w["top"]) for w in same_row)*sy
                y1 = max(int(w["top"])+int(w["height"]) for w in same_row)*sy
                if not any(abs(v[1]-y0) < 50 for v in headings):
                    headings.append((kind, int(y0), int(y1)))
        headings.sort(key=lambda v: v[1])
        for index, (kind, y0, y1) in enumerate(headings):
            bottom = headings[index+1][1]-20 if index+1 < len(headings) else min([f-20 for f in footers if f > y1] or [height-30])
            top = y1+10
            if bottom-top < 100:
                continue
            if kind == "units":
                proposals.append({"name": "Geological units", "kind": kind, "layout": "bilingual_wide",
                                  "bbox": [box[0]+12, top, box[2]-12, bottom]})
            else:
                # Many geological sheets place symbols in two bilingual columns.
                # Find a closed large inset rectangle to exclude the index map.
                gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
                edges = cv2.morphologyEx(cv2.Canny(gray, 15, 60), cv2.MORPH_CLOSE,
                                         np.ones((3, 3), dtype=np.uint8))
                contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                middle = (box[0]+box[2])//2
                right_bottom = bottom
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    if (x*sx+box[0] >= middle and y*sy > top
                            and min(w*sx, h*sy) > .10*(box[2]-box[0])
                            and .5 < w*sx/(h*sy) < 2 and cv2.contourArea(contour) > .75*w*h):
                        right_bottom = min(right_bottom, int(y*sy)-20)
                for column, l, r, end in (("left", box[0]+12, middle-10, bottom),
                                          ("right", middle+10, box[2]-12, right_bottom)):
                    if end-top >= 100:
                        proposals.append({"name": "Symbols "+column, "kind": kind, "layout": "column",
                                          "bbox": [l, top, r, end]})
    if not proposals:
        raise LegendError("Legend headings were not found locally; inspect layout OCR or use manual/Vision regions")
    _write_json(output_dir/"local_layout_proposals.json", {
        "status": "unreviewed_layout_proposals", "regions": proposals, "evidence": evidence})
    return proposals


def draft_from_local_ocr(image, regions, manifest):
    """Make an explicitly incomplete OCR draft without any external requests.

    The draft helps review the real source rows while Vision execution is
    unavailable. Script structure, samples and ambiguous geometry remain
    unknown; they must never be guessed from geological knowledge.
    """
    by_file = {(v["region_id"], v["language"]): v["tsv"] for v in manifest}
    entries = []
    for region in regions:
        l, t, r, b = region["bbox"]
        language_lines = {}
        for language in ("eng", "fas"):
            path = by_file.get((region["region_id"], language))
            if not path:
                raise LegendError("Both language evidence files are required for the local draft")
            groups = {}
            with Path(path).open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
                if not {"level", "text", "left", "top", "width", "height", "conf"}.issubset(reader.fieldnames or []):
                    raise LegendError("Local evidence is not valid Tesseract TSV")
                for word in reader:
                    if word["level"] == "5" and word["text"].strip():
                        groups.setdefault((word["block_num"], word["par_num"], word["line_num"]), []).append(word)
            lines = []
            for words in groups.values():
                text = " ".join(w["text"] for w in words)
                x0 = min(int(w["left"]) for w in words)+l
                y0 = min(int(w["top"]) for w in words)+t
                x1 = max(int(w["left"])+int(w["width"]) for w in words)+l
                y1 = max(int(w["top"])+int(w["height"]) for w in words)+t
                confidence = sum(max(0, float(w["conf"]))*len(w["text"]) for w in words)/max(1, sum(len(w["text"]) for w in words))
                lines.append({"text": text, "words": words, "bbox": [x0, y0, x1, y1], "confidence": confidence})
            language_lines[language] = lines
        def persian_fraction(text):
            letters = [v for v in text if v.isalpha()]
            return sum("\u0600" <= v <= "\u06ff" for v in letters)/max(1, len(letters))
        persian = [line for line in language_lines["fas"]
                   if len(re.findall(r"[\u0600-\u06ff]", line["text"])) >= 2
                   and persian_fraction(line["text"]) > .75]
        for line in language_lines["eng"]:
            text, box = line["text"], line["bbox"]
            latin = re.findall(r"[A-Za-z]{3,}", text)
            if not latin or line["confidence"] < 75:
                continue
            if len(latin) == 1 and (latin[0].isupper() or len(latin[0]) < 4):
                continue
            if ("FORMATION" in text and ":" not in text) or text.strip().startswith("("):
                continue
            if re.sub(r"[^A-Z]", "", text.upper()) in ("INTRUSIVEROCKS", "STRIKEANDDIP", "ESTIMATED", "SYMBOLS"):
                continue
            words = line["words"]
            colon_index = next((j for j, w in enumerate(words) if ":" in w["text"]), None)
            code, description = None, text
            body_words = words
            if region["kind"] == "units" and colon_index is not None:
                prefix, _, rest = text.partition(":")
                colon_x = int(words[colon_index]["left"])
                code_words = [w["text"].partition(":")[0] for w in words[:colon_index+1]
                              if colon_x-int(w["left"]) < 180 and re.search(r"[A-Za-z0-9]", w["text"])]
                code, description = " ".join(code_words).strip() or None, rest.strip() or None
                body_words = words[colon_index+1:]
            actual_words = [w for w in body_words if float(w["conf"]) >= 70 and re.search(r"[A-Za-z]{2,}", w["text"])]
            if not actual_words:
                continue
            # Sample glyphs sometimes get merged into the same OCR line. Their
            # tall boxes must not shift the row center onto a neighboring entry.
            box = [min(int(w["left"]) for w in actual_words)+l,
                   min(int(w["top"]) for w in actual_words)+t,
                   max(int(w["left"])+int(w["width"]) for w in actual_words)+l,
                   max(int(w["top"])+int(w["height"]) for w in actual_words)+t]
            if box[0] < l+.14*(r-l):
                continue
            center = (box[1]+box[3])/2
            nearby = [v for v in persian if abs((v["bbox"][1]+v["bbox"][3])/2-center) < max(28, (box[3]-box[1])*1.2)
                      and v["bbox"][0] > box[2]]
            best = min(nearby, key=lambda v: (v["bbox"][0]-box[2], abs((v["bbox"][1]+v["bbox"][3])/2-center)), default=None)
            fa = best["text"] if best else None
            reasons = ["local_ocr_draft", "not_checked_by_vision", "sample_not_extracted",
                       "coverage_not_verified", "persian_row_association_unverified"]
            if region["kind"] == "units":
                geometry = "Polygon"
                reasons.append("code_scripts_not_resolved")
            else:
                lower = text.casefold()
                if any(s in lower for s in ("fault", "axis", "boundary", "river", "rail", "track", "road", "high way", "section", "bedding trace", "escarpment", "qanat")):
                    geometry = "LineString"
                elif any(s in lower for s in ("town", "village", "cultivated area")):
                    geometry = "Polygon"
                else:
                    geometry = "Unknown"
                reasons.append("geometry_inferred_from_ocr")
            pad = max(15, int(.004*max(image.size)))
            entries.append({"geometry_type": geometry, "code_raw": code, "code_base": None,
                            "code_superscript": None, "code_subscript": None, "code_latex": code,
                            "code_normalized": normalize_code(code), "description_en": description,
                            "description_fa": fa, "group_en": None, "group_fa": None,
                            "patterned": None, "pattern_description": None, "anchor_bbox": box,
                            "sample_bbox": None, "row_bbox": [l, max(t, box[1]-pad), r, min(b, box[3]+pad)],
                            "region_id": region["region_id"], "review_status": "needs_review",
                            "review_reasons": reasons, "alternatives": [],
                            "source_tiles": ["local_ocr:"+region["region_id"]],
                            "ocr_engine_score": round(line["confidence"], 2)})
    return merge_entries(entries)
