import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from affine import Affine
import cv2
import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw
import pyogrio
import rasterio
from shapely.geometry import Polygon, box
from shapely import coverage_is_valid

from autogeoref.geo_context import GeoContext, rectify_raster
from autogeoref.map_digitization import (DigitizationConfig, prepare_work_image, segment_units, legend_matches,
                              polygonize_units, trace_skeleton, extract_lines, extract_points, join_attributes)
from autogeoref.gis_export import split_utf8, export_gis
from autogeoref.digital_layout import export_layout, unit_label
from autogeoref.legend_extraction import image_identity
from autogeoref.local_georef import parse_ocr_dms
from autogeoref.vision_client import retry_seconds, GroqVision, VisionQuotaError
from autogeoref.project_pipeline import prepare_project, run_project


def source_map():
    image = Image.new("RGB", (260, 220), "white")
    d = ImageDraw.Draw(image)
    d.rectangle((20, 20, 89, 199), fill=(235, 210, 80))
    d.rectangle((90, 20, 159, 199), fill=(75, 155, 215))
    d.rectangle((160, 20, 239, 199), fill=(252, 252, 249))
    d.rectangle((20, 20, 239, 199), outline="#aaaaaa", width=1)
    corners = {"TL": (20, 20), "TR": (239, 20), "BR": (239, 199), "BL": (20, 199)}
    context = GeoContext.from_corners("synthetic.png", image.size, corners,
                                      {"west": 54., "east": 54.5, "south": 36.5, "north": 37.})
    return image, context


class DigitalTests(unittest.TestCase):
    def test_layout_handles_missing_codes_after_gdal_null_conversion(self):
        row = {"cluster_id": 1, "code_latex": float("nan"), "legend_id": "source01"}
        self.assertEqual(unit_label(row), "Class 1 — candidate")
        row["legend_id"] = float("nan")
        self.assertEqual(unit_label(row), "Class 1 — unassigned")

    def test_coordinate_ocr_preserves_minutes_and_rotated_digit_confusions(self):
        self.assertEqual(parse_ocr_dms("$0.00"), ("lon", 50.0))
        self.assertEqual(parse_ocr_dms("3$30'N"), ("lat", 35.5))
        self.assertEqual(parse_ocr_dms('54°30"'), ("lon", 54.5))
        self.assertIsNone(parse_ocr_dms("54"))
        self.assertIsNone(parse_ocr_dms("54°60'"))

    def test_quota_delay_parses_hours_minutes_and_fractional_seconds(self):
        self.assertAlmostEqual(retry_seconds("Please try again in 1h12m3.5s"), 4323.5)
        self.assertAlmostEqual(retry_seconds("Please try again in 11m43.295s"), 703.295)

    def test_quota_cooldown_still_allows_cached_vision_replies(self):
        import time
        with tempfile.TemporaryDirectory() as folder:
            client = GroqVision.__new__(GroqVision)
            client.cache_dir = Path(folder)
            client.quota_path = Path(folder)/"quota.json"
            client.model = "test"
            client.interval = 0
            client.last_call = 0
            client.output_limit = 950
            class Reply:
                content = '{"ok":true}'
            class LocalFake:
                def invoke(self, *args, **kwargs): return Reply()
            client.llm = LocalFake()
            image = Image.new("RGB", (10, 10), "white")
            self.assertEqual(client(image, "cached"), Reply.content)
            client.quota_path.write_text(json.dumps({"retry_at": time.time()+1000}))
            self.assertEqual(client(image, "cached"), Reply.content)
            with self.assertRaises(VisionQuotaError): client(image, "new request")

    def test_offline_project_never_guesses_missing_georeference(self):
        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder)/"map.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            with patch("autogeoref.project_pipeline.GroqVision", side_effect=AssertionError("No API allowed")):
                with self.assertRaisesRegex(FileNotFoundError, "No validated geocontext"):
                    prepare_project(image_path, folder, offline=True, allow_incomplete_legend=True)

    def test_offline_pipeline_roundtrip_cache_and_source_guard(self):
        image, context = source_map()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"map.png"; image.save(path)
            context.image_path = str(path)
            context.image_sha256 = image_identity(path)["image_sha256"]
            legend = {"source": image_identity(path), "entries": [],
                      "report": {"status": "incomplete", "coverage_verified": False}}
            config = DigitizationConfig(work_side=260, cluster_count=3, superpixel_area=30)
            with patch("autogeoref.project_pipeline.GroqVision", side_effect=AssertionError("No API allowed")):
                result = run_project(path, folder, offline=True, context=context, legend_payload=legend,
                                     config=config, allow_incomplete_legend=True)
                second = run_project(path, folder, offline=True, context=context, legend_payload=legend,
                                     config=config, allow_incomplete_legend=True)
                self.assertEqual(result["input_signature"], second["input_signature"])
                self.assertEqual(result["created_utc"], second["created_utc"])
                self.assertTrue(Path(result["geopackage"]).is_file())
                qa = json.loads(Path(result["qa_report"]).read_text())
                self.assertTrue(qa["polygon_coverage_valid"])
                self.assertFalse(qa["accuracy_measured"])
                Image.new("RGB", image.size, "black").save(path)
                with self.assertRaisesRegex(ValueError, "another scan"):
                    run_project(path, folder, offline=True, context=context, legend_payload=legend,
                                config=config, allow_incomplete_legend=True)

    def test_projective_control_points_and_inverse(self):
        image, context = source_map()
        corners = dict(context.corners, TR=(235, 28), BL=(23, 195))
        context = GeoContext.from_corners("synthetic", image.size, corners, context.bounds)
        expected = {"TL": (54, 37), "TR": (54.5, 37), "BR": (54.5, 36.5), "BL": (54, 36.5)}
        for key, point in corners.items():
            x, y = context.pixel_to_world(point[0]+.5, point[1]+.5)
            np.testing.assert_allclose([x, y], expected[key], atol=1e-10)
            px, py = context.world_to_pixel(x, y)
            np.testing.assert_allclose([px, py], np.array(point)+.5, atol=1e-8)

    def test_white_region_kept_and_polygon_coverage_has_no_overlaps(self):
        image, context = source_map()
        rgb, mask, transform = prepare_work_image(image, context, 300)
        labels, palette, report = segment_units(rgb, mask, DigitizationConfig(cluster_count=3, superpixel_area=30))
        self.assertTrue(np.all(labels[mask] > 0))
        self.assertEqual(labels[80, 180] > 0, True)
        self.assertGreater(max(v["color_rgb"][0] for v in palette.values()), 245)
        matches = legend_matches(palette, [])
        frame = polygonize_units(labels, mask, transform, context, palette, matches)
        self.assertTrue(frame.geometry.is_valid.all())
        self.assertTrue(coverage_is_valid(frame.geometry.to_numpy()))
        self.assertAlmostEqual(frame.geometry.area.sum(), .25, delta=.004)
        self.assertTrue(frame.legend_id.isna().all())

    def test_slanted_neatline_excludes_colored_page_from_training(self):
        image, context = source_map()
        corners = {"TL": (45, 20), "TR": (239, 40), "BR": (214, 199), "BL": (20, 180)}
        context = GeoContext.from_corners("synthetic", image.size, corners, context.bounds)
        image = Image.new("RGB", image.size, (230, 15, 25))
        ImageDraw.Draw(image).polygon(list(corners.values()), fill="white")
        rgb, mask, transform = prepare_work_image(image, context, 300)
        labels, palette, _ = segment_units(rgb, mask, DigitizationConfig(cluster_count=2, superpixel_area=50))
        self.assertTrue(np.all(labels[~mask] == 0))
        self.assertTrue(np.all(labels[mask] > 0))
        self.assertTrue(all(v["color_rgb"][1] > 240 for v in palette.values()))

    def test_equal_color_classes_remain_ambiguous(self):
        palette = {1: {"lab": [100, 0, 0]}}
        legend = [{"legend_id": key, "geometry_type": "Polygon", "code_latex": key,
                   "sample_bbox": [1, 1, 5, 5], "color_rgb": [255, 255, 255]} for key in ("Q1", "Q2")]
        result = legend_matches(palette, legend)
        self.assertEqual(result[1]["match_status"], "ambiguous")
        self.assertIsNone(result[1]["legend_id"])

    def test_raster_rectification_has_same_bounds_as_vectors(self):
        image, context = source_map()
        rgb, mask, transform = prepare_work_image(image, context, 300)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"reference.tif"
            rectify_raster(rgb, transform, context, path)
            with rasterio.open(path) as dataset:
                np.testing.assert_allclose(dataset.bounds, [54, 36.5, 54.5, 37], atol=1e-12)
                self.assertEqual(dataset.crs.to_epsg(), 4326)

    def test_skeleton_keeps_disconnected_lines_and_loops(self):
        mask = np.zeros((80, 80), bool)
        mask[10, 5:35] = True; mask[30, 5:35] = True
        mask[45, 45:65] = True; mask[65, 45:65] = True
        mask[45:66, 45] = True; mask[45:66, 64] = True
        paths = trace_skeleton(mask, 10)
        self.assertEqual(len(paths), 3)
        self.assertTrue(any(np.array_equal(v[0], v[-1]) for v in paths))

    def test_colored_polygon_does_not_become_a_fault_outline(self):
        image, context = source_map()
        rgb, mask, transform = prepare_work_image(image, context, 300)
        rgb = rgb.copy(); rgb[30:140, 30:140] = (220, 20, 40)
        legend = [{"legend_id": "fault", "geometry_type": "LineString", "sample_bbox": [0, 0, 5, 5],
                   "color_rgb": [220, 20, 40], "color_hex": "#dc1428"}]
        lines = extract_lines(rgb, mask, transform, context, legend)
        self.assertTrue(lines.empty)

    def test_colored_line_candidates_keep_gaps_and_legend_attributes(self):
        image, context = source_map()
        draw = ImageDraw.Draw(image)
        draw.line((40, 60, 110, 60), fill=(220, 20, 40), width=2)
        draw.line((140, 60, 210, 60), fill=(220, 20, 40), width=2)
        rgb, mask, transform = prepare_work_image(image, context, 300)
        entry = {"legend_id": "fault", "geometry_type": "LineString", "sample_bbox": [0, 0, 5, 5],
                 "color_rgb": [220, 20, 40], "color_hex": "#dc1428", "description_fa": "گسل"}
        lines = join_attributes(extract_lines(rgb, mask, transform, context, [entry]), [entry])
        self.assertEqual(len(lines), 2)
        self.assertTrue((lines.legend_id == "fault").all())
        self.assertTrue((lines.description_fa == "گسل").all())

    def test_point_template_is_found_inside_frame_and_joined(self):
        image, context = source_map()
        template = Image.new("RGB", (15, 15), "white")
        draw = ImageDraw.Draw(template)
        draw.line((3, 7, 11, 7), fill="black", width=2)
        draw.line((7, 3, 7, 11), fill="black", width=2)
        image.paste(template, (1, 1)); image.paste(template, (110, 100))
        rgb, mask, transform = prepare_work_image(image, context, 300)
        entry = {"legend_id": "symbol", "geometry_type": "Point", "sample_bbox": [1, 1, 16, 16],
                 "description_en": "Test source symbol"}
        config = DigitizationConfig(point_match_threshold=.98)
        points = join_attributes(extract_points(image, rgb, mask, transform, context, [entry], config), [entry])
        self.assertGreaterEqual(len(points), 1)
        expected = context.pixel_to_world(117.5, 107.5)
        distances = np.hypot(points.geometry.x-expected[0], points.geometry.y-expected[1])
        self.assertLess(float(distances.min()), .004)
        self.assertTrue((points.description_en == "Test source symbol").all())

    def test_utf8_chunks_keep_all_characters(self):
        text = "شرح فارسی و English "*100
        chunks = split_utf8(text)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(v.encode("utf-8")) <= 200 for v in chunks))

    def test_gis_round_trip_preserves_long_persian_and_layout_extent(self):
        text = " توضیحات فارسی راهنما با فاصله "*80
        frame = gpd.GeoDataFrame({"feature_id": ["u1"], "cluster_id": [1], "legend_id": ["legend01"],
                                  "code_latex": ["Q^{al}"], "description_en": ["Recent river deposits"],
                                  "description_fa": [text], "color_hex": ["#f0d050"],
                                  "review_status": ["needs_review"],
                                  "geometry": [Polygon([(54, 36.5), (54.5, 36.5), (54.5, 37), (54, 37)])]}, crs=4326)
        with tempfile.TemporaryDirectory() as folder:
            empty = frame.iloc[:0].copy()
            result = export_gis({"geology": frame, "lines": empty, "points": empty},
                                [{"legend_id": "legend01", "description_fa": text}], [], folder, {})
            actual = pyogrio.read_dataframe(result["geopackage"], layer="geology")
            self.assertEqual(actual.description_fa.iloc[0], text)
            pdf = export_layout(result["geopackage"], Path(folder)/"area.pdf", extent=[54.1, 36.6, 54.2, 36.7])
            self.assertTrue(Path(pdf["pdf"]).read_bytes().startswith(b"%PDF"))
            self.assertTrue(pdf["vector_only"])
            self.assertEqual(pdf["visible_classes"], [1])

    def test_layout_omits_class_that_only_touches_extent_boundary(self):
        frame = gpd.GeoDataFrame({"feature_id": ["u1", "u2"], "cluster_id": [1, 2],
                                 "legend_id": [None, None], "code_latex": [None, None],
                                 "color_hex": ["#dddddd", "#eecc55"],
                                 "geometry": [box(54, 36.5, 54.25, 37), box(54.25, 36.5, 54.5, 37)]}, crs=4326)
        with tempfile.TemporaryDirectory() as folder:
            result = export_gis({"geology": frame, "lines": frame.iloc[:0], "points": frame.iloc[:0]}, [], [], folder, {})
            layout = export_layout(result["geopackage"], Path(folder)/"area.pdf", extent=[54, 36.6, 54.25, 36.9])
            self.assertEqual(layout["visible_classes"], [1])


if __name__ == "__main__":
    unittest.main()
