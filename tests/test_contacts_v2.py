import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from shapely import Point, coverage_is_valid, get_parts

from autogeoref.contact_regions import absorb_print_specks, region_units, vector_faces
from run_v2 import calibrate_printed_fills, deliver, measure_legend_textures


class ContactTests(unittest.TestCase):
    def test_printed_green_and_true_yellow(self):
        image = np.full((100, 300, 3), [227, 253, 138], np.uint8)
        image[:, 200:] = [255, 255, 146]
        entries = [dict(unit_id=1, unit_key='green', code_raw='G', color_rgb=[209, 244, 161]),
                   dict(unit_id=2, unit_key='yellow', code_raw='Y', color_rgb=[255, 255, 150])]
        readings = [dict(code='G', bbox=[15, 20, 33, 32]), dict(code='G', bbox=[145, 62, 165, 76])]
        calibrate_printed_fills(Image.fromarray(image), entries, readings[:1])
        self.assertNotIn('print_variants', entries[0])
        calibrate_printed_fills(Image.fromarray(image), entries, readings)
        labels, _, _ = region_units(image, entries)
        self.assertTrue(np.all(labels[:, :190] == 1))
        self.assertTrue(np.all(labels[:, 210:] == 2))

    def test_directional_ink_and_spurious_island(self):
        image = np.full((100, 140, 3), [255, 230, 250], np.uint8)
        image[1::5, :58] = [230, 95, 160]
        entries = [dict(unit_id=1, color_rgb=[255, 245, 255], sample_bbox=[0, 0, 55, 96]),
                   dict(unit_id=2, color_rgb=[255, 234, 254], sample_bbox=[80, 0, 135, 96])]
        measure_legend_textures(Image.fromarray(image), entries, 1)
        self.assertIn(2, dict(entries[0]['distinctive_texture']))
        self.assertNotIn('distinctive_texture', entries[1])
        labels = np.ones((70, 90), np.uint16)
        labels[10:15, 10:15] = labels[35:40, 35:40] = 2
        lab = np.full((70, 90, 3), 130, np.uint8)
        lab[35:40, 35:40, 1] = 80
        clean = absorb_print_specks(labels, lab, np.zeros(labels.shape, np.float32))
        self.assertEqual(clean[12, 12], 1)
        self.assertEqual(clean[37, 37], 2)

    def test_contact_follows_curves_past_crossing_ink_and_line_gaps(self):
        height, width = 190, 280
        x = np.arange(width)
        trace = (92 + 19*np.sin(x/22) + 10*np.sin(x/9)).round().astype(int)
        actual = np.indices((height, width))[0] >= trace
        colors = np.uint8([[224, 239, 146], [250, 213, 147]])
        rgb = colors[actual.astype(int)]
        for start, stop in [(0, 78), (112, 220), (235, width)]:
            cv2.polylines(rgb, [np.column_stack((x[start:stop], trace[start:stop])).astype(np.int32)],
                          False, (48, 48, 48), 2)
        cv2.line(rgb, (40, 155), (185, 48), (22, 38, 68), 2)
        entries = [dict(unit_id=i+1, color_rgb=v.tolist()) for i, v in enumerate(colors)]
        labels, _, _ = region_units(rgb, entries)
        frame = vector_faces(labels, Affine.identity(), 'EPSG:32639')
        self.assertEqual(len(frame), 2)
        shared = frame.geometry.iloc[0].boundary.intersection(frame.geometry.iloc[1].boundary)
        errors = [shared.distance(Point(int(i), int(trace[i]))) for i in x[5:-5]]
        self.assertLess(np.percentile(errors, 95), 3)
        self.assertLess(sum(len(p.exterior.coords) for p in frame.geometry), width)

    def test_round_trip_nested_units_overprint_and_small_enclosure(self):
        colors = [(230, 197, 118), (175, 107, 199), (70, 170, 135)]
        image = np.full((220, 320, 3), colors[0], np.uint8)
        center = (116, 105)
        for radius, color in zip([77, 42, 18], [colors[1], colors[0], colors[2]]):
            cv2.circle(image, center, radius, color, -1)
            cv2.circle(image, center, radius, (30, 30, 30), 1)
        cv2.circle(image, (260, 100), 5, colors[2], -1)
        cv2.putText(image, 'Bk', (216, 63), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
        cv2.line(image, (212, 150), (313, 210), (5, 65, 245), 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'sheet.png'
            Image.fromarray(image).save(path)
            frame = {'corners': {'TL': [0, 0], 'TR': [1, 0], 'BR': [1, 1], 'BL': [0, 1]},
                     'bounds': {'west': 100, 'east': 419, 'south': 100, 'north': 319}, 'crs': 'EPSG:32639'}
            samples = [{'code': code, 'box': [x/320, y/220, (x+5)/320, (y+5)/220]}
                       for code, (x, y) in zip(['A', 'B', 'C'], [(10, 10), (54, 100), (112, 100)])]
            output = root / 'result'
            archive = deliver(path, output, root=root, options={'frame': frame, 'samples': samples})
            with zipfile.ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                z.extractall(root / 'relocated')
            for name in ['geology.qgz', 'shapefiles/geology.qml', 'map_georeferenced.tif', 'contacts.jpg']:
                self.assertTrue((root / 'relocated' / name).is_file())
            for name in ['shapefiles/geology.shp', 'digital_map.gpkg']:
                layer = gpd.read_file(root / 'relocated' / name, layer='geology' if name.endswith('.gpkg') else None)
                self.assertEqual(len(layer), 5, 'Overprint must not generate extra formations')
                self.assertTrue(coverage_is_valid(get_parts(layer.geometry.array)))
                self.assertAlmostEqual(layer.area.sum(), 319 * 219)
                for x, y, expected in [(10, 90, 'A'), (54, 100, 'B'), (86, 100, 'A'), (116, 105, 'C'),
                                       (260, 100, 'C'), (244, 48, 'A'), (247, 171, 'A')]:
                    point = Point(x+100, 319-y)
                    self.assertEqual(layer.loc[layer.covers(point), 'FORMATION'].tolist(), [expected])
                self.assertEqual(sum(len(p.interiors) for p in get_parts(layer.geometry.array)), 4)
            self.assertEqual(json.loads((output / 'quality.json').read_text())['georeference'], 'user_supplied_corner_controls')

    def test_rotated_geotiff_preserves_mask_and_works_without_legend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.full((3, 100, 150), 160, np.uint8)
            rgb[:, 10:80, 65:135] = np.uint8([220, 120, 25])[:, None, None]
            valid = np.full((100, 150), 255, np.uint8)
            valid[25:50, 25:50] = 0
            transform = Affine.translation(340000, 3200000) * Affine.rotation(9) * Affine.scale(6, -6)
            path = root / 'input.tif'
            with rasterio.open(path, 'w', driver='GTiff', width=150, height=100, count=3,
                               dtype='uint8', crs='EPSG:32639', transform=transform) as dst:
                dst.write(rgb)
                dst.write_mask(valid)
            output = root / 'output'
            deliver(path, output, root=root)
            g = gpd.read_file(output / 'shapefiles/geology.shp')
            self.assertEqual(g.crs.to_epsg(), 32639)
            self.assertEqual(len(g), 2)
            self.assertTrue(g.FORMATION.str.startswith('U').all())
            self.assertAlmostEqual(g.area.sum(), valid.astype(bool).sum()*36, places=4)
            self.assertFalse(g.covers(Point(*transform*(31, 31))).any())
            self.assertEqual(json.loads((output / 'quality.json').read_text())['legend_method'], 'unnamed_color_groups')

    def test_single_fill_and_simplified_diagonal_contacts(self):
        rgb = np.full((60, 80, 3), 250, np.uint8)
        labels, entries, _ = region_units(rgb, [])
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(np.unique(labels)), 1)
        labels[np.indices(labels.shape)[0] > np.indices(labels.shape)[1]] = 2
        layer = vector_faces(labels, Affine.identity(), 'EPSG:32639')
        self.assertEqual(len(layer), 2)
        self.assertTrue(coverage_is_valid(layer.geometry.array))
        self.assertLess(sum(len(p.exterior.coords) for p in layer.geometry), 25)
