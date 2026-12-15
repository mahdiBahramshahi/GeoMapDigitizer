"""Legend extraction contracts: preserve text, source geometry and uncertainty."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from autogeoref.legend_extraction import (
    LegendError, LegendExtractor, build_tile, decode_entry, merge_entries,
    sample_appearance, save_legend, normalize_code, draft_from_local_ocr,
)


def item(code="Q", description="Recent river deposits"):
    return {"geometry_type": "Polygon", "code_base": code,
            "code_superscript": "al", "code_subscript": "1",
            "code_raw": "Q¹ᵃˡ", "description_en": description,
            "description_fa": "نهشته‌های رودخانه‌ای عهد حاضر",
            "pattern_description": "plain", "patterned": False,
            "anchor_bbox": [300, 100, 900, 170],
            "sample_bbox": [80, 95, 250, 180],
            "uncertainties": [], "truncated": False}


class LegendTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (1000, 1200), "white")
        ImageDraw.Draw(self.image).rectangle((60, 170, 240, 240), fill=(220, 230, 120))
        self.region = {"region_id": "r1", "name": "units", "kind": "units",
                       "layout": "column", "bbox": [0, 100, 1000, 1100]}

    def entry(self):
        tile = build_tile(self.image, self.region, 100, 700)
        return decode_entry(item(), tile, self.image.size)

    def test_scripts_and_original_language_are_preserved(self):
        entry = self.entry()
        self.assertEqual(entry["code_latex"], "Q_{1}^{al}")
        self.assertEqual(entry["description_fa"], item()["description_fa"])
        self.assertEqual(normalize_code(" Q _{1} ^{al} "), "Q_{1}^{al}")
        self.assertEqual(entry["review_status"], "unreviewed")

    def test_anchor_coordinates_map_back_to_source_image(self):
        entry = self.entry()
        self.assertEqual(entry["anchor_bbox"], [300, 144, 900, 214])
        self.assertTrue(0 <= entry["sample_bbox"][0] < entry["sample_bbox"][2] <= 1000)
        self.assertTrue(entry["row_bbox"][1] <= entry["anchor_bbox"][1])

    def test_invalid_geometry_and_hallucinated_positions_fail(self):
        tile = build_tile(self.image, self.region, 100, 700)
        for field, value in (("geometry_type", "Circle"),
                             ("anchor_bbox", [0, 800, 10, 900]),
                             ("anchor_bbox", [0, 0, float("nan"), 50])):
            raw = item(); raw[field] = value
            with self.subTest(field=field), self.assertRaises(LegendError):
                decode_entry(raw, tile, self.image.size)

    def test_unreadable_text_is_flagged_and_never_filled_in(self):
        tile = build_tile(self.image, self.region, 100, 700)
        raw = item(); raw.update(description_en=None, description_fa=None,
                                 code_base=None, code_raw=None, sample_bbox=None)
        entry = decode_entry(raw, tile, self.image.size)
        self.assertIsNone(entry["description_en"])
        self.assertIn("missing_description", entry["review_reasons"])
        self.assertEqual(entry["review_status"], "needs_review")

    def test_overlap_is_deduplicated_but_distinct_classes_are_not(self):
        a = self.entry(); b = dict(a)
        merged = merge_entries([a, b])
        self.assertEqual(len(merged), 1)
        c = dict(a, code_latex="Q^{sc}", code_normalized="Q^{sc}")
        self.assertEqual(len(merge_entries([a, c])), 2)

    def test_conflicting_duplicate_is_kept_as_a_review_issue(self):
        a = self.entry(); b = dict(a, description_fa="متن متفاوت")
        merged = merge_entries([a, b])
        self.assertEqual(len(merged), 1)
        self.assertIn("conflicting_description_fa", merged[0]["review_reasons"])
        self.assertTrue(merged[0]["alternatives"])

    def test_white_fill_is_a_valid_sample_color(self):
        result = sample_appearance(Image.new("RGB", (100, 100), "white"), "Polygon")
        self.assertEqual(result["color_hex"], "#ffffff")
        self.assertIsNone(sample_appearance(Image.new("RGB", (100, 100), "white"), "LineString")["color_hex"])

    def test_long_persian_text_survives_csv_and_html_is_escaped(self):
        entry = self.entry(); entry["description_fa"] = "شرح فارسی "*100
        entry["description_en"] = '<script>alert("x")</script>'
        with tempfile.TemporaryDirectory() as folder:
            result = save_legend([entry], self.image, Path(folder),
                                 {"image_sha256": "a"*64, "image_path": "map.jpg"})
            data = json.loads(Path(result["json"]).read_text())
            self.assertEqual(data["entries"][0]["description_fa"], entry["description_fa"])
            with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["description_fa"], entry["description_fa"])
            html = Path(result["html"]).read_text()
            self.assertNotIn('<script>alert', html)
            self.assertIn('&lt;script&gt;', html)

    def test_repeated_export_keeps_ids_and_saves_real_source_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            context = {"image_sha256": "b"*64, "image_path": "map.jpg"}
            first = save_legend([self.entry()], self.image, Path(folder), context)
            e1 = json.loads(Path(first["json"]).read_text())["entries"][0]
            second = save_legend([self.entry()], self.image, Path(folder), context)
            e2 = json.loads(Path(second["json"]).read_text())["entries"][0]
            self.assertEqual(e1["legend_id"], e2["legend_id"])
            crop = Image.open(Path(folder)/e1["row_image"])
            np.testing.assert_array_equal(np.asarray(crop), np.asarray(self.image.crop(e1["row_bbox"])))

    def test_corrected_code_keeps_existing_physical_row_id(self):
        with tempfile.TemporaryDirectory() as folder:
            context = {"image_sha256": "b"*64, "image_path": "map.jpg"}
            path = save_legend([self.entry()], self.image, Path(folder), context)["json"]
            first = json.loads(Path(path).read_text())["entries"][0]["legend_id"]
            entry = self.entry(); entry.update(code_latex="Q^{corrected}", code_normalized="Q^{corrected}")
            save_legend([entry], self.image, Path(folder), context)
            self.assertEqual(json.loads(Path(path).read_text())["entries"][0]["legend_id"], first)

    def test_plain_text_mislabeled_as_tsv_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bad.tsv"; path.write_text("plain text OCR, not word positions")
            manifest = [{"region_id": "r1", "language": language, "tsv": str(path)} for language in ("eng", "fas")]
            with self.assertRaises(LegendError):
                draft_from_local_ocr(self.image, [self.region], manifest)

    def test_local_draft_uses_description_baseline_and_preserves_uncertainty(self):
        fields = ["level", "page_num", "block_num", "par_num", "line_num", "word_num",
                  "left", "top", "width", "height", "conf", "text"]
        def word(text, x, y, w, h, conf=95):
            return dict(zip(fields, [5, 1, 1, 1, 1, 1, x, y, w, h, conf, text]))
        english = [word("blob", 10, 30, 180, 170, 10), word("Q", 260, 140, 30, 35),
                   word(":", 310, 150, 6, 20), word("Recent", 340, 150, 80, 30),
                   word("river", 430, 150, 60, 30), word("deposits", 500, 150, 90, 30)]
        farsi = [word("نهشته‌های رودخانه‌ای", 700, 152, 250, 30)]
        with tempfile.TemporaryDirectory() as folder:
            manifest = []
            for language, words in (("eng", english), ("fas", farsi)):
                path = Path(folder)/(language+".tsv")
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
                    writer.writeheader(); writer.writerows(words)
                manifest.append({"region_id": "r1", "language": language, "tsv": str(path)})
            entries = draft_from_local_ocr(self.image, [self.region], manifest)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["description_en"], "Recent river deposits")
        self.assertEqual(entries[0]["description_fa"], farsi[0]["text"])
        self.assertEqual(entries[0]["code_raw"], "Q")
        self.assertEqual(entries[0]["review_status"], "needs_review")
        self.assertIsNone(entries[0]["code_superscript"])
        self.assertIsNone(entries[0]["sample_bbox"])

    def test_requests_are_cached_by_image_prompt_and_model(self):
        calls = []
        def ask(image, prompt, tokens):
            calls.append(prompt)
            return '{"ok": true}'
        with tempfile.TemporaryDirectory() as folder:
            extractor = LegendExtractor(self.image, Path(folder), ask, json.loads,
                                         model="test", min_interval=0)
            self.assertTrue(extractor.request(self.image, "prompt", 10)["ok"])
            extractor.request(self.image, "prompt", 10)
            self.assertEqual(len(calls), 1)
            extractor.request(self.image, "different prompt", 10)
            self.assertEqual(len(calls), 2)

    def test_complete_extraction_and_audit_keep_reported_issues(self):
        def ask(image, prompt, tokens):
            if "Independently check" in prompt:
                return json.dumps({"missing_entries": [], "issues": [{"item_index": 0, "reason": "check the superscript"}], "notes": []})
            return json.dumps({"entry_count": 1, "more_entries": False, "items": [item()], "notes": []})
        region = dict(self.region, bbox=[0, 100, 1000, 700])
        with tempfile.TemporaryDirectory() as folder:
            extractor = LegendExtractor(self.image, Path(folder), ask, json.loads, model="fixture", min_interval=0)
            entries, report = extractor.extract([region], tile_height=600, overlap=100)
        self.assertEqual(len(entries), 1)
        self.assertEqual(report["status"], "processed_unreviewed")
        self.assertEqual(entries[0]["review_status"], "needs_review")
        self.assertIn("audit: check the superscript", entries[0]["review_reasons"])

    def test_truncated_or_invalid_entry_does_not_look_successful(self):
        for response in (
            {"entry_count": 1, "more_entries": True, "items": [item()]},
            {"entry_count": 2, "more_entries": False, "items": [item()]},
            {"entry_count": 1, "more_entries": False, "items": [dict(item(), anchor_bbox=[0, 800, 10, 900])]},
        ):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as folder:
                extractor = LegendExtractor(self.image, Path(folder), lambda *args: json.dumps(response),
                                             json.loads, model="fixture", min_interval=0)
                entries, report = extractor.extract([dict(self.region, bbox=[0, 100, 1000, 700])],
                                                      tile_height=600, audit=False)
                self.assertEqual(report["status"], "incomplete")
                self.assertTrue(report["failed_tiles"])
                self.assertEqual(entries, [])

    def test_authorization_failure_stops_further_requests(self):
        class Unauthorized(Exception):
            status_code = 401
        calls = []
        def ask(*args):
            calls.append(1)
            raise Unauthorized("test authorization failure")
        with tempfile.TemporaryDirectory() as folder:
            extractor = LegendExtractor(self.image, Path(folder), ask, json.loads, model="fixture", min_interval=0)
            entries, report = extractor.extract([self.region], tile_height=500, audit=False)
        self.assertEqual(calls, [1])
        self.assertTrue(report["stopped_early"])
        self.assertEqual(report["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
