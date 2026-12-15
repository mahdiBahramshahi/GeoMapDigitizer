"""End-to-end delivery and batch execution for scanned geological map sheets."""
import argparse
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
from pyproj import CRS
import tempfile
from datetime import datetime, timezone

from affine import Affine
import geopandas as gpd
import numpy as np
from PIL import Image
from shapely import coverage_is_valid

from .geo_context import GeoContext, prepare_georeference, rectify_raster
from .grounded_legend import extract_grounded_legend
from .legend_extraction import image_identity
from .map_digitization import (DigitizationConfig, prepare_work_image, segment_units, legend_matches,
                              polygonize_units, extract_lines, extract_points, join_attributes)
from .gis_export import export_gis
from .digital_layout import export_layout, write_qgis_styles
from .vision_client import GroqVision, extract_json
from .local_legend import prepare_local_legend

SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def run_digitization(image_path, context, legend_payload, output_root, *, config=None, overwrite=False,
                     allow_incomplete_legend=False, export_reference=True):
    """Run locally after georeferencing/legend extraction. No network access."""
    image_path, output_root = Path(image_path).resolve(), Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    config = config or DigitizationConfig()
    identity = image_identity(image_path)
    if context.image_sha256 and identity["image_sha256"] != context.image_sha256:
        raise ValueError("Georeferencing context belongs to another scan")
    coordinate_evidence_verified = context.validate_evidence()
    if legend_payload.get("source", {}).get("image_sha256") != identity["image_sha256"]:
        raise ValueError("Legend belongs to another scan/revision")
    legend_status = legend_payload.get("report", {}).get("status")
    if legend_status != "processed_unreviewed" and not allow_incomplete_legend:
        raise ValueError("Legend extraction is incomplete. Complete it first or explicitly request a draft")
    entries = legend_payload.get("entries", [])
    signature = _hash({"source": identity["image_sha256"], "context": context.to_dict(),
                       "legend": legend_payload, "config": asdict(config), "export_reference": export_reference,
                       "pipeline_version": "digital-2-grid-seeds"})
    final = output_root/"digital"
    if (final/"delivery.json").is_file():
        existing = json.loads((final/"delivery.json").read_text(encoding="utf-8"))
        if existing.get("input_signature") == signature:
            required = [existing["geopackage"], existing["classified_raster"], existing["layout"]["pdf"]]
            if all(Path(p).is_file() for p in required):
                return existing
        if not overwrite:
            raise FileExistsError("Digital results already exist with different inputs; change RUN_ID or use overwrite=True")
    elif final.exists() and not overwrite:
        raise FileExistsError("Incomplete existing digital folder; use a new run or overwrite=True")
    staging = Path(tempfile.mkdtemp(prefix=".digital-build-", dir=output_root))
    try:
        Image.MAX_IMAGE_PIXELS = None
        image = Image.open(image_path).convert("RGB")
        print("Preparing map-only mask, preserving white units", flush=True)
        rgb, mask, pixel_transform = prepare_work_image(image, context, config.work_side)
        print("Unsupervised unit segmentation", flush=True)
        labels, palette, segmentation = segment_units(rgb, mask, config)
        matches = legend_matches(palette, entries, max_distance=config.color_distance_limit, min_margin=config.color_margin)
        # Incomplete legends cannot define a complete semantic class universe.
        if legend_status != "processed_unreviewed":
            for value in matches.values():
                if legend_status == "local_ocr_draft_needs_review" and value["legend_id"]:
                    value["match_status"] = "local_draft_color_candidate"
                else:
                    value["legend_id"] = None; value["match_status"] = "incomplete_legend"
        print("Building geographic polygon coverage", flush=True)
        geology = polygonize_units(labels, mask, pixel_transform, context, palette, matches)
        print("Tracing supported colored line candidates", flush=True)
        lines = extract_lines(rgb, mask, pixel_transform, context, entries, config)
        print("Matching source-backed point-symbol templates", flush=True)
        points = extract_points(image, rgb, mask, pixel_transform, context, entries, config)
        layers = {name: join_attributes(frame, entries) for name, frame in (("geology", geology), ("lines", lines), ("points", points))}
        metric_crs = geology.estimate_utm_crs()
        layers["geology"]["area_m2"] = layers["geology"].to_crs(metric_crs).area
        layers["lines"]["length_m"] = layers["lines"].to_crs(metric_crs).length
        for frame in layers.values():
            frame["map_name"] = image_path.stem
            if not frame.empty and not frame.geometry.is_valid.all():
                raise ValueError("Invalid vector geometry; export stopped")
        classes = [{**palette[k], **matches[k]} for k in sorted(palette)]
        assigned_pixels = sum(palette[k]["pixel_count"] for k in matches if matches[k]["legend_id"])
        qa = {"status": "machine_extracted_requires_review", "accuracy_measured": False,
              "coordinate_evidence_verified": coordinate_evidence_verified,
              "legend_status": legend_status, "legend_coverage_verified": legend_payload.get("report", {}).get("coverage_verified", False),
              "legend_entries": len(entries), "work_image_size": [rgb.shape[1], rgb.shape[0]],
              "native_pixels_per_work_pixel": [pixel_transform.a, pixel_transform.e],
              "semantic_candidate_pixel_fraction": assigned_pixels/int(mask.sum()),
              "unassigned_pixel_fraction": 1-assigned_pixels/int(mask.sum()),
              "polygon_coverage_valid": bool(coverage_is_valid(layers["geology"].geometry.to_numpy())),
              "vector_counts": {name: len(frame) for name, frame in layers.items()},
              "segmentation": segmentation,
              "limitations": ["No independent annotated ground truth: no accuracy claim.",
                              "Four-corner projective correction cannot measure internal scan distortion or verify the datum.",
                              "Similar colors/patterns may remain ambiguous; unassigned units are retained.",
                              "Only colored, thin line evidence is extracted automatically; black lines are not automatically called faults.",
                              "Point matches are templates, not exhaustive symbol recognition; orientation/scale differences can be missed.",
                              "Working resolution controls the smallest recoverable feature; original reference pixels are retained separately."]}
        print("Writing and reading back GeoPackage and Shapefiles", flush=True)
        metadata = {"source": identity, "georeference": context.to_dict(), "config": asdict(config), "qa": qa}
        result = export_gis(layers, entries, classes, staging, metadata)
        result["classified_raster"] = rectify_raster(labels.astype(np.uint16), pixel_transform, context,
                                                    staging/"classified.tif", nearest=True, max_side=config.work_side, nodata=0)
        if export_reference:
            q = np.array(list(context.corners.values()))
            l, t = np.maximum(np.floor(q.min(axis=0)).astype(int)-2, 0)
            r, b = np.minimum(np.ceil(q.max(axis=0)).astype(int)+3, image.size)
            source = np.array(image.crop((int(l), int(t), int(r), int(b))))
            result["reference_raster"] = rectify_raster(source, Affine.translation(l, t), context, staging/"map_georeferenced.tif")
        result["styles"] = write_qgis_styles(layers, staging)
        print("Rendering vector-only map and digital legend", flush=True)
        result["layout"] = export_layout(result["geopackage"], staging/"layout.pdf", title=image_path.stem+" — digital geological map")
        result.update(status=qa["status"], input_signature=signature, source=identity,
                      qa_report=str(staging/"quality_report.json"), created_utc=datetime.now(timezone.utc).isoformat())
        (staging/"quality_report.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging/"classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
        context.save(staging/"geocontext.json")
        (staging/"DELIVERY.txt").write_text(
            "Open digital_map.gpkg in QGIS. Load geology.qml, lines.qml, points.qml as layer styles.\n"
            "The legend and classes tables are linked by legend_id and cluster_id. Full text remains in GeoPackage.\n"
            "Shapefiles are in shapefiles/. Description chunks and their UTF-8 restoration rules are in shapefile_fields.json.\n"
            "layout.pdf and layout.svg contain vector geometry and digital text; original scan is not embedded.\n"
            "Use digital_layout.export_layout(gpkg, pdf, extent=[xmin,ymin,xmax,ymax], extent_crs=...) for any area.\n"
            "All extracted features require review. Read quality_report.json; no independent accuracy is claimed.\n", encoding="utf-8")
        (staging/"delivery.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        # Rewrite absolute links before the atomic folder promotion.
        for path in staging.rglob("*.json"):
            path.write_text(path.read_text(encoding="utf-8").replace(str(staging), str(final)), encoding="utf-8")
        if final.exists():
            final.rename(output_root/("digital_previous_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")))
        staging.rename(final)
        return json.loads((final/"delivery.json").read_text(encoding="utf-8"))
    except Exception as exc:
        (staging/"failure.json").write_text(json.dumps({"status": "incomplete", "error": type(exc).__name__+": "+str(exc)}, indent=2), encoding="utf-8")
        raise


def prepare_project(image_path, project_root, *, run_id="run_digital_v1", vision=None,
                    context=None, legend_payload=None, allow_incomplete_legend=False,
                    offline=False, datum="WGS84", utm_zone=None):
    """Prepare reusable inputs; local fallback is opt-in and never overwrites Vision evidence."""
    root, image_path = Path(project_root).resolve(), Path(image_path).resolve()
    output = root/"outputs"/image_path.stem/run_id
    output.mkdir(parents=True, exist_ok=True)
    if offline and not allow_incomplete_legend and legend_payload is None:
        raise ValueError("Offline OCR requires explicit draft mode (allow_incomplete_legend=True)")
    if context is None:
        if offline:
            cached = output/"geocontext.json"
            if not cached.is_file():
                raise FileNotFoundError("No validated geocontext.json for this scan/run. Run online georeferencing first; coordinates are never guessed.")
            context = GeoContext.load(cached, image_path)
            if CRS(context.crs).is_geographic and CRS(context.crs).to_epsg() != (4326 if datum == "WGS84" else 4230):
                raise ValueError("Cached datum differs; choose a new run folder")
        else:
            # Cached geometry can be used without initializing an API client.
            def ask(image, prompt, tokens):
                nonlocal vision
                vision = vision or GroqVision(root, root/"outputs/shared_vision_cache")
                return vision(image, prompt, tokens)
            context = prepare_georeference(image_path, output, ask, extract_json, datum=datum, utm_zone=utm_zone)
    if legend_payload is None:
        if not offline:
            vision = vision or GroqVision(root, root/"outputs/shared_vision_cache")
            legend_payload = extract_grounded_legend(image_path, context, output/"legend", vision, extract_json,
                                                     vision.model, tessdata_dir=root/"data/ocr/tessdata")
        if offline or (legend_payload.get("report", {}).get("status") != "processed_unreviewed" and allow_incomplete_legend):
            print("Using explicitly requested LOCAL OCR DRAFT; Vision checkpoints are preserved", flush=True)
            legend_payload = prepare_local_legend(image_path, context, output/"legend_local", root/"data/ocr/tessdata")
    return context, legend_payload, output


def run_project(image_path, project_root, *, run_id="run_digital_v1", vision=None, config=None, overwrite=False,
                context=None, legend_payload=None, allow_incomplete_legend=False, offline=False,
                datum="WGS84", utm_zone=None):
    context, legend_payload, output = prepare_project(
        image_path, project_root, run_id=run_id, vision=vision, context=context, legend_payload=legend_payload,
        allow_incomplete_legend=allow_incomplete_legend, offline=offline, datum=datum, utm_zone=utm_zone)
    return run_digitization(image_path, context, legend_payload, output, config=config, overwrite=overwrite,
                            allow_incomplete_legend=allow_incomplete_legend)


def main():
    parser = argparse.ArgumentParser(description="Digitize geological map sheets; outputs remain reviewable, not accuracy-certified")
    parser.add_argument("--map", help="Image filename in data/maps, or absolute image path")
    parser.add_argument("--all", action="store_true", help="Process every supported image in data/maps")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", default="run_digital_v1")
    parser.add_argument("--work-side", type=int, default=2400)
    parser.add_argument("--clusters", type=int)
    parser.add_argument("--overwrite", action="store_true", help="Preserve previous digital folder under a timestamped backup")
    parser.add_argument("--draft", action="store_true", help="Allow a clearly marked local OCR draft when Vision is incomplete; associations need review")
    parser.add_argument("--offline", action="store_true", help="No API calls; requires --draft and a validated geocontext in this run")
    parser.add_argument("--datum", choices=["WGS84", "ED50"], default="WGS84")
    parser.add_argument("--utm-zone", type=int)
    parser.add_argument("--layout", type=Path, help="Existing GeoPackage to lay out without any API calls")
    parser.add_argument("--extent", nargs=4, type=float)
    parser.add_argument("--extent-crs", default=None)
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    if args.layout:
        print(json.dumps(export_layout(args.layout, args.pdf or args.layout.with_name("area_layout.pdf"),
                                      extent=args.extent, extent_crs=args.extent_crs), indent=2)); return
    if bool(args.map) == bool(args.all):
        parser.error("Choose exactly one of --map or --all")
    if args.offline and not args.draft:
        parser.error("--offline requires --draft")
    root = args.root.resolve()
    maps = sorted(p for p in (root/"data/maps").iterdir() if p.suffix.lower() in SUPPORTED_IMAGES) if args.all else [Path(args.map) if Path(args.map).is_absolute() else root/"data/maps"/args.map]
    vision = None if args.offline else GroqVision(root, root/"outputs/shared_vision_cache")
    results = []
    for path in maps:
        print(f"Starting map: {path.name}", flush=True)
        try:
            result = run_project(path, root, run_id=args.run_id, vision=vision,
                                 config=DigitizationConfig(work_side=args.work_side, cluster_count=args.clusters),
                                 overwrite=args.overwrite, allow_incomplete_legend=args.draft,
                                 offline=args.offline, datum=args.datum, utm_zone=args.utm_zone)
            results.append({"map": path.name, "status": result["status"], "geopackage": result["geopackage"]})
        except Exception as exc:
            results.append({"map": path.name, "status": "failed", "error": type(exc).__name__+": "+str(exc)[:500]})
            print("Map failed:", path.name, type(exc).__name__, flush=True)
        output = root/"outputs"/(args.run_id+"_batch.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any(v["status"] == "failed" for v in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
