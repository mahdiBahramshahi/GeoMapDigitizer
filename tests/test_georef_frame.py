"""Regression checks for white map areas and coordinate-backed corner checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from autogeoref.georef_frame import (
    FrameValidationError, check_anchor_alignment, coordinate_crop,
    detect_coordinate_frame, parse_coord, snap_neatline,
    validate_coordinate_labels, validate_geometry, validation_state,
)


def labels():
    texts = {"TL": ("54°00′", "37°00′"), "TR": ("54°30′", "37°00′"),
             "BR": ("54°30′", "36°30′"), "BL": ("54°00′", "36°30′")}
    return {k: {"raw": {"label_1": a, "label_2": b,
                        "corner_near_center": True, "labels_adjacent": True}}
            for k, (a, b) in texts.items()}


def map_image(color=True, skew=False):
    image = Image.new("RGB", (1200, 1000), "white")
    d = ImageDraw.Draw(image)
    # Dark page and legend boundaries are distractions outside the seed band.
    d.rectangle((12, 12, 1187, 987), outline="black", width=3)
    d.rectangle((30, 80, 230, 750), outline="gray", width=2)
    corners = {"TL": (350, 100), "TR": (950, 110 if skew else 100),
               "BR": (960 if skew else 950, 790), "BL": (350, 780 if skew else 790)}
    # White upper two-thirds of the map. A color-only box truncates it at y=550.
    d.rectangle((352, 550, 948, 777), fill=(90, 150, 200) if color else (220, 220, 220))
    d.line([corners[k] for k in ("TL", "TR", "BR", "BL", "TL")], fill=(170, 170, 170), width=2)
    d.line((500, 180, 650, 420, 870, 500), fill=(200, 200, 200), width=2)
    d.rectangle((370, 900, 940, 935), outline="gray", width=2)
    return image, corners


class CoordinateChecks(unittest.TestCase):
    def test_parse_dms_and_persian_digits(self):
        self.assertEqual(parse_coord("۵۴°۳۰′"), ("deg", 54.5))
        self.assertEqual(parse_coord('36°30\'30"N'), ("deg", 36.50833333333333))
        self.assertEqual(parse_coord("54°30′W"), ("deg", -54.5))
        self.assertEqual(parse_coord("1,980,000"), ("grid", 1980000))
        for text in ("54°75′", "54°00′70″", "54°00′ extra 39°", "NaN", None):
            with self.subTest(text=text):
                self.assertIsNone(parse_coord(text))

    def test_four_pairs_match_independently_of_reading_order(self):
        data = labels()
        raw = data["BR"]["raw"]
        raw["label_1"], raw["label_2"] = raw["label_2"], raw["label_1"]
        bounds = validate_coordinate_labels(data)
        self.assertEqual([bounds[k] for k in ("west", "east", "south", "north")],
                         [54, 54.5, 36.5, 37])

    def test_one_unreadable_or_unconfirmed_corner_stops_export(self):
        for key, value in (("label_2", None), ("corner_near_center", False),
                           ("labels_adjacent", False), ("corner_near_center", "true")):
            data = labels()
            data["TL"]["raw"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(FrameValidationError):
                validate_coordinate_labels(data)

    def test_pooled_extrema_cannot_hide_a_wrong_corner(self):
        data = labels()
        # Same global extrema and counts as a valid sheet, but wrong corner association.
        data["TL"]["raw"]["label_1"] = "54°30′"
        data["TR"]["raw"]["label_1"] = "54°00′"
        with self.assertRaises(FrameValidationError):
            validate_coordinate_labels(data)
        data = labels()
        data["BR"]["raw"]["label_2"] = "35°30′"
        with self.assertRaises(FrameValidationError):
            validate_coordinate_labels(data)

    def test_projected_labels_must_agree_on_each_side_too(self):
        data = labels()
        for name, x, y in (("TL", 400000, 4100000), ("TR", 450000, 4100000),
                           ("BR", 450000, 4050000), ("BL", 400000, 4050000)):
            data[name]["raw"].update(label_1=str(x), label_2=str(y))
        self.assertEqual(validate_coordinate_labels(data)["kind"], "grid")
        data["BL"]["raw"]["label_1"] = "420000"
        with self.assertRaises(FrameValidationError):
            validate_coordinate_labels(data)

    def test_refinement_cannot_move_to_color_boundary(self):
        image, corners = map_image()
        evidence = labels()
        for name in corners:
            evidence[name]["corner"] = corners[name]
        check_anchor_alignment(corners, evidence, image.size)
        wrong = dict(corners, TL=(350, 550), TR=(950, 550))
        with self.assertRaises(FrameValidationError):
            check_anchor_alignment(wrong, evidence, image.size)
        with self.assertRaises(FrameValidationError):
            check_anchor_alignment(corners, {}, image.size)

    def test_validation_belongs_to_exact_image_run_geometry_and_bounds(self):
        _, corners = map_image()
        bounds = validate_coordinate_labels(labels())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.bin"
            path.write_bytes(b"scan one")
            state = validation_state(path, "run1", corners, bounds)
            self.assertNotEqual(state, validation_state(path, "run2", corners, bounds))
            changed = dict(corners, TL=(351, 100))
            self.assertNotEqual(state, validation_state(path, "run1", changed, bounds))
            self.assertNotEqual(state, validation_state(path, "run1", corners, dict(bounds, west=53)))
            path.write_bytes(b"new scan different size")
            self.assertNotEqual(state, validation_state(path, "run1", corners, bounds))


class ImageChecks(unittest.TestCase):
    def test_gorgan_complete_frame_excludes_page_border_and_keeps_white_north(self):
        path = Path(__file__).resolve().parents[1] / "data/maps/GORGAN.jpg"
        if not path.is_file():
            self.skipTest("Local GORGAN scan unavailable")
        # Approximate intersections measured from the source scan, independent
        # of color density and of the model's coordinate responses.
        expected = {"TL": (4135, 540), "TR": (9397, 543),
                    "BR": (9426, 7093), "BL": (4135, 7090)}
        seed = {"TL": (4100, 490), "TR": (9400, 490),
                "BR": (9400, 6900), "BL": (4100, 6900)}
        with Image.open(path) as original:
            original_size = original.size
            original.thumbnail((2200, 2200))
            image = original.convert("RGB")
        scale = np.array(image.size) / np.array(original_size)
        actual, _ = snap_neatline(image, {k: np.array(p)*scale for k, p in seed.items()})
        for name, point in expected.items():
            self.assertLess(np.linalg.norm(np.array(actual[name])/scale-point), 35)

    def test_pale_extent_and_skew_are_preserved_with_or_without_color(self):
        for color in (True, False):
            for skew in (True, False):
                with self.subTest(color=color, skew=skew):
                    image, expected = map_image(color, skew)
                    seed = {k: (x+13, y-18) for k, (x, y) in expected.items()}
                    actual, _ = snap_neatline(image, seed)
                    for name in expected:
                        self.assertLess(np.linalg.norm(np.array(actual[name])-expected[name]), 4)

    def test_no_line_evidence_does_not_fall_back_to_seed(self):
        image, corners = map_image()
        with self.assertRaises(FrameValidationError):
            snap_neatline(Image.new("RGB", image.size, "white"), corners)

    def test_square_crop_stays_centered_at_image_boundary(self):
        crop, box = coordinate_crop(Image.new("RGB", (1200, 1000)), (10, 10))
        self.assertEqual(crop.width, crop.height)
        self.assertEqual(box[0]+crop.width/2, 10)
        self.assertLess(box[0], 0)

    def test_bad_geometry_is_rejected(self):
        image, corners = map_image()
        for bad in (dict(corners, TL=(float("nan"), 0)), dict(corners, TL=(-1, 0)),
                    {"TL": (10, 10)}, dict(corners, TR=corners["BL"], BL=corners["TR"] )):
            with self.subTest(bad=bad), self.assertRaises(FrameValidationError):
                validate_geometry(bad, image.size)

    def test_public_detection_uses_square_overview_and_all_four_local_checks(self):
        image, expected = map_image()
        data, seen = labels(), []

        def vision(crop, prompt, tokens):
            seen.append(crop.size)
            if len(seen) == 1:
                self.assertEqual(crop.size, (1600, 1600))
                return {"corners": {k: [v*1000/1200 for v in xy] for k, xy in expected.items()}}
            name = ("TL", "TR", "BR", "BL")[len(seen)-2]
            self.assertEqual(crop.width, crop.height)
            return data[name]["raw"]

        with tempfile.TemporaryDirectory() as folder:
            actual, evidence, report = detect_coordinate_frame(image, vision, lambda x: x, folder)
        self.assertEqual(len(seen), 5)
        self.assertEqual(len(evidence), 4)
        self.assertEqual(report["bounds"]["west"], 54)
        self.assertLess(actual["TL"][1], 105)


if __name__ == "__main__":
    unittest.main()
