"""Compare a delivered geology layer to independently drawn polygons in their shared CRS."""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio.features
from rasterio.transform import from_origin
from scipy.ndimage import binary_erosion, distance_transform_edt
from shapely import make_valid


def evaluate(reference, area, candidates, cell_m=15, tolerance_m=60):
    aoi = gpd.read_file(area)
    crs = aoi.estimate_utm_crs()
    aoi = aoi.to_crs(crs)
    manual = gpd.read_file(reference).to_crs(crs)
    extent = aoi.total_bounds
    transform = from_origin(extent[0], extent[3], cell_m, cell_m)
    dims = tuple(np.ceil((extent[2:] - extent[:2])[::-1] / cell_m).astype(int))
    def burn(geoms, value=1):
        return rasterio.features.rasterize(((g, value) for g in geoms), out_shape=dims, transform=transform, dtype='int32')
    inside = burn(aoi.geometry).astype(bool)
    observed = np.zeros(dims, np.int32)
    claims = np.zeros(dims, np.int32)
    # Compare an unambiguous case variant to its unique source legend spelling.
    codes = {code: i for i, code in enumerate(sorted(set(manual.FORMATION.dropna().str.strip().str.casefold())), 1)}
    for code, group in manual.dropna(subset=['FORMATION']).groupby(manual.FORMATION.str.strip().str.casefold()):
        pixels = burn(make_valid(group.geometry.array)).astype(bool)
        claims[pixels] += 1
        observed[pixels] = codes[code]
    scored = inside & (claims == 1)
    def edges(grid):
        border = np.zeros(dims, bool)
        border[1:] |= grid[1:] != grid[:-1]
        border[:, 1:] |= grid[:, 1:] != grid[:, :-1]
        return border
    core = binary_erosion(inside, iterations=max(1, int(np.ceil(tolerance_m / cell_m)))) & (claims <= 1)
    hand_edges = edges(observed) & core
    report = {'reference': Path(reference).name, 'reference_features': len(manual), 'invalid_reference_features_repaired_for_scoring': int((~manual.is_valid).sum()),
              'cell_m': cell_m, 'contact_tolerance_m': tolerance_m, 'metric_crs': crs.to_string(),
              'aoi_labeled_fraction': float(scored.sum() / inside.sum()), 'conflicting_reference_fraction': float((inside & (claims > 1)).sum() / inside.sum()),
              'method': 'Direct comparison in map coordinates. Class scores exclude undrawn and conflicting reference areas. Boundary recall includes edges against undrawn areas. Precision samples predicted contacts on labeled ground only. AOI border excluded. No shift fitted.', 'results': {}}
    for name, path in candidates.items():
        frame = gpd.read_file(path, layer='geology' if Path(path).suffix == '.gpkg' else None).to_crs(crs)
        code_field = 'FORMATION' if 'FORMATION' in frame else 'code_raw'
        frame = frame.loc[frame.intersects(aoi.geometry.union_all())]
        values = frame[code_field].fillna('').str.strip().str.casefold()
        full_codes = dict(codes)
        for code in sorted(set(values) - codes.keys()):
            full_codes[code] = len(full_codes) + 1
        predicted = rasterio.features.rasterize(zip(frame.geometry, values.map(full_codes)), out_shape=dims, transform=transform, dtype='int32')
        contacts = edges(predicted) & core
        tested = contacts & scored
        def near(target, source):
            return float((distance_transform_edt(~target)[source] * cell_m <= tolerance_m).mean()) if source.any() and target.any() else 0.
        by_code = {}
        for code, index in codes.items():
            actual = (observed == index) & scored
            candidate = (predicted == index) & scored
            by_code[code] = {'reference_cells': int(actual.sum()), 'iou': float((actual & candidate).sum() / max(1, (actual | candidate).sum()))}
        report['results'][name] = {'features_intersecting_aoi': len(frame), 'agreement_labeled_area': float((observed == predicted)[scored].mean()),
                                   'mean_iou_labeled_area': float(np.mean([v['iou'] for v in by_code.values() if v['reference_cells']])),
                                   'contact_recall': near(contacts, hand_edges), 'contact_precision_labeled_ground': near(hand_edges, tested), 'by_code': by_code}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--area', required=True)
    parser.add_argument('--geology', required=True)
    parser.add_argument('--baseline')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    candidates = {'v2': args.geology}
    if args.baseline:
        candidates['baseline'] = args.baseline
    args.output.write_text(json.dumps(evaluate(args.reference, args.area, candidates), ensure_ascii=False, indent=2), encoding='utf-8')
