"""Explicit local draft mode when Vision is unavailable or a quota is reached."""
import json
from pathlib import Path
import re

from PIL import Image

from .grounded_legend import detect_samples
from .legend_extraction import (LegendExtractor, propose_regions_local, local_ocr_evidence,
                               draft_from_local_ocr, save_legend, image_identity)


def prepare_local_legend(image_path, context, output_dir, tessdata_dir):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    identity = image_identity(image_path)
    final = output_dir/"legend.json"
    if final.is_file():
        previous = json.loads(final.read_text(encoding="utf-8"))
        if (previous.get("source", {}).get("image_sha256") == identity["image_sha256"]
                and previous.get("report", {}).get("pipeline_version") == "local-2"
                and previous.get("report", {}).get("map_corners") == json.loads(json.dumps(context.corners))):
            return previous
    image = Image.open(image_path).convert("RGB")
    def offline(*args, **kwargs):
        raise RuntimeError("Offline legend mode must not call an API")
    locator = LegendExtractor(image, output_dir, offline, json.loads, model="local-ocr", min_interval=0)
    proposals = propose_regions_local(image, context.corners, output_dir/"local_layout")
    regions = locator.locate(proposals)
    manifest_path = output_dir/"local_ocr/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"] if manifest_path.is_file() else []
    boxes = {r["region_id"]: r["bbox"] for r in regions}
    if not manifest or any(v["source_bbox"] != boxes.get(v["region_id"]) or
                           (v["language"] == "fas" and v.get("engine_language") != "fas+eng") for v in manifest):
        manifest = local_ocr_evidence(image, regions, output_dir/"local_ocr", tessdata_dir)
    rows = draft_from_local_ocr(image, regions, manifest)
    by_region = {r["region_id"]: r for r in regions}
    samples = {r["region_id"]: detect_samples(image, r, [v for v in rows if v["region_id"] == r["region_id"]]) for r in regions}
    for row in rows:
        region = by_region[row["region_id"]]; anchor = row["anchor_bbox"]
        if region["kind"] == "symbols" and row["geometry_type"] == "Unknown":
            if any(word in (row.get("description_en") or "").casefold() for word in
                   ("spring", "shrine", "airport", "tower", "elevation", "measured", "dip", "locality", "mine")):
                row["geometry_type"] = "Point"
        nearby = [v for v in samples[row["region_id"]] if v["bbox"][0] < anchor[0]
                  and v["bbox"][1] <= anchor[3] and v["bbox"][3] >= anchor[1]
                  and v["bbox"][3]-v["bbox"][1] < max(250, 4*(anchor[3]-anchor[1]))]
        if nearby:
            best = min(nearby, key=lambda v: abs((v["bbox"][1]+v["bbox"][3]-anchor[1]-anchor[3])/2)
                       +.20*abs(v["bbox"][2]-anchor[0]))
            row["sample_bbox"] = best["bbox"]
            row["sample_method"] = "local_position_candidate"
            row["review_reasons"].append("sample_assignment_not_semantically_verified")
        row["region_kind"] = region["kind"]
        row["review_status"] = "needs_review"
    report = {"status": "local_ocr_draft_needs_review", "coverage_verified": False,
              "pipeline_version": "local-2", "map_corners": context.corners,
              "external_api_used": False, "method": "local OCR rows and CV sample-position candidates",
              "notice": "Unresolved scripts, row associations, samples and geometry require review. This is not the completed Vision legend."}
    files = save_legend(rows, image, output_dir, dict(image_identity(image_path), provider="Tesseract (local)", model="eng+fas"), report)
    return json.loads(Path(files["json"]).read_text(encoding="utf-8"))
