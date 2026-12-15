import tempfile
import unittest
from pathlib import Path

from affine import Affine
import geopandas as gpd
import numpy as np
from shapely import coverage_is_valid
from shapely.geometry import Point

from autogeoref.geo_context import GeoContext
from autogeoref.map_digitization import polygonize_units
from autogeoref.region_cleanup import clean_regions


class RegionTopologyTests(unittest.TestCase):
    def test_noise_is_merged_but_contrasting_nested_units_survive_export(self):
        labels = np.ones((100, 100), dtype=np.int32)
        labels[20:80, 20:80] = 2
        labels[40:60, 40:60] = 3
        labels[10:12, 10:12] = 2  # Wrong label on the same underlying color.
        labels[85:88, 85:88] = 3  # Real, small contrasting island.
        rgb = np.full((100, 100, 3), (220, 200, 120), np.uint8)
        rgb[20:80, 20:80] = (90, 160, 210)
        rgb[40:60, 40:60] = (210, 80, 90)
        rgb[85:88, 85:88] = (210, 80, 90)
        mask = np.ones(labels.shape, bool)
        cleaned, report = clean_regions(labels, rgb, mask, min_area=64, contrast_limit=8)
        self.assertEqual(cleaned[10, 10], 1)
        self.assertEqual(cleaned[86, 86], 3)
        self.assertEqual(report['merged_regions'], 1)
        corners = {'TL': (0, 0), 'TR': (99, 0), 'BR': (99, 99), 'BL': (0, 99)}
        context = GeoContext.from_corners('synthetic', (100, 100), corners,
                   {'west': 10, 'east': 11, 'south': 20, 'north': 21})
        palette = {i: {'color_hex': '#000000'} for i in (1, 2, 3)}
        matches = {i: {'legend_id': str(i), 'match_status': 'test', 'similarity': None, 'candidates': []} for i in palette}
        geology = polygonize_units(cleaned, mask, Affine.identity(), context, palette, matches, simplify_pixels=1)
        self.assertTrue(coverage_is_valid(geology.geometry.to_numpy()))
        x, y = context.pixel_to_world(50, 50)
        p = Point(x, y)
        self.assertFalse(geology.loc[geology.cluster_id == 1].geometry.union_all().covers(p))
        self.assertFalse(geology.loc[geology.cluster_id == 2].geometry.union_all().covers(p))
        self.assertTrue(geology.loc[geology.cluster_id == 3].geometry.union_all().covers(p))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'units.gpkg'
            geology.to_file(path, layer='geology', driver='GPKG')
            loaded = gpd.read_file(path, layer='geology')
            self.assertFalse(loaded.loc[loaded.cluster_id == 2].geometry.union_all().covers(p))
            self.assertTrue(loaded.loc[loaded.cluster_id == 3].geometry.union_all().covers(p))


if __name__ == '__main__':
    unittest.main()
