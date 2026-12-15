"""Local map segmentation, source-backed legend matching and feature candidates.

No semantic class is invented for an unmatched region. Algorithmic scores are
similarities, not measured accuracy. Thin lines and symbols remain reviewable
candidates until checked against independent reference annotations.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import math

import cv2
import geopandas as gpd
import numpy as np
from PIL import Image
from affine import Affine
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
from sklearn.cluster import MiniBatchKMeans
from skimage.segmentation import slic
from skimage.morphology import skeletonize
from rasterio.features import shapes
from shapely.geometry import shape, Polygon, LineString, Point
from shapely.ops import unary_union, polygonize
from shapely import transform as geometry_transform, set_precision, coverage_is_valid, coverage_simplify
from pyproj import CRS
from threadpoolctl import threadpool_limits


@dataclass
class DigitizationConfig:
    work_side: int = 2400
    cluster_count: int | None = None
    min_clusters: int = 6
    max_clusters: int = 40
    superpixel_area: int = 300
    color_distance_limit: float = 14.0
    color_margin: float = 3.0
    line_min_length_px: float = 35.0
    point_match_threshold: float = .86
    max_points_per_template: int = 500
    random_seed: int = 42


def rgb_lab(rgb):
    return cv2.cvtColor(np.asarray(rgb, dtype=np.float32)/255, cv2.COLOR_RGB2LAB)


def frame_polygon(context):
    q = np.array([context.corners[k] for k in ("TL", "TR", "BR", "BL")])+0.5
    x, y = context.pixel_to_world(q[:, 0], q[:, 1])
    return Polygon(np.column_stack([x, y]))


def prepare_work_image(image, context, max_side):
    if tuple(image.size) != tuple(context.image_size):
        raise ValueError("Image dimensions differ from georeferencing context")
    q = np.array(list(context.corners.values()))
    l, t = np.maximum(np.floor(q.min(axis=0)).astype(int), 0)
    r, b = np.minimum(np.ceil(q.max(axis=0)+1).astype(int), image.size)
    crop = image.crop((int(l), int(t), int(r), int(b))).convert("RGB")
    width, height = crop.size
    crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    transform = Affine.translation(l, t)*Affine.scale(width/crop.width, height/crop.height)
    inverse = ~transform
    local = np.array([inverse*(x+.5, y+.5) for x, y in [context.corners[k] for k in ("TL", "TR", "BR", "BL")]])-.5
    mask = np.zeros((crop.height, crop.width), np.uint8)
    cv2.fillPoly(mask, [np.round(local).astype(np.int32)], 1)
    return np.asarray(crop), mask.astype(bool), transform


def segment_units(rgb, mask, config=None):
    config = config or DigitizationConfig()
    if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("RGB image and nonempty map mask are required")
    # Remove narrow dark ink only in the color-analysis image; original texture
    # and the original raster remain available for line/symbol extraction.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
    ink = ((blackhat > 28) & mask).astype(np.uint8)*255
    cleaned = cv2.inpaint(rgb, ink, 2, cv2.INPAINT_TELEA)
    cleaned = cv2.medianBlur(cleaned, 3)
    cleaned[~mask] = 255
    n_segments = int(np.clip(mask.sum()/config.superpixel_area, 100, 18000))
    with threadpool_limits(limits=2):
        regions = slic(cleaned, n_segments=n_segments, compactness=6, sigma=.6,
                       start_label=1, enforce_connectivity=True, channel_axis=-1,
                       max_num_iter=8)
    # The map crop is rectangular. Regular-grid seeding avoids mask-SLIC's
    # quadratic centroid initialization on high-resolution sheets. Apply the
    # exact neatline mask BEFORE computing training statistics or class labels.
    regions[~mask] = 0
    labs = rgb_lab(cleaned)
    values = gray.astype(np.float32)
    texture = np.sqrt(np.maximum(0, ndi.uniform_filter(values**2, 7)-ndi.uniform_filter(values, 7)**2))
    ids = np.unique(regions[mask])
    features = np.column_stack([ndi.mean(labs[..., j], regions, ids) for j in range(3)]
                              + [ndi.mean(texture, regions, ids)*.20]).astype(np.float32)
    rng = np.random.default_rng(config.random_seed)
    training = features[rng.choice(len(features), min(10000, len(features)), replace=False)]
    unique = len(np.unique(np.round(training, 1), axis=0))
    bic_scores = []
    if config.cluster_count is not None:
        if config.cluster_count < 1:
            raise ValueError("cluster_count must be positive")
        count = min(config.cluster_count, unique, len(training))
    else:
        counts = sorted(set(min(k, max(1, unique), max(1, len(training)//5)) for k in
                            (config.min_clusters, 8, 12, 16, 24, 32, config.max_clusters)
                            if config.min_clusters <= k <= config.max_clusters))
        with threadpool_limits(limits=2):
            for k in counts:
                model = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=.25,
                                        max_iter=90, random_state=config.random_seed)
                model.fit(training)
                bic_scores.append({"k": k, "bic": float(model.bic(training))})
        count = min(bic_scores, key=lambda v: v["bic"])["k"]
    with threadpool_limits(limits=2):
        model = MiniBatchKMeans(n_clusters=max(1, count), random_state=config.random_seed,
                                n_init=3, batch_size=4096, max_iter=150)
        predicted = model.fit_predict(features)+1
    lookup = np.zeros(int(regions.max())+1, np.int32)
    lookup[ids] = predicted
    labels = lookup[regions]; labels[~mask] = 0
    palette = {}
    for class_id in np.unique(labels[mask]):
        pixels = rgb[labels == class_id]
        analysis = cleaned[labels == class_id]
        color = np.median(analysis, axis=0).astype(int).tolist()
        palette[int(class_id)] = {"cluster_id": int(class_id), "color_rgb": color,
                                  "color_hex": "#"+"".join(f"{v:02x}" for v in color),
                                  "lab": np.median(rgb_lab(analysis[None]), axis=(0, 1)).tolist(),
                                  "texture": float(np.median(texture[labels == class_id])),
                                  "pixel_count": int(len(pixels))}
    return labels, palette, {"method": "SLIC + unsupervised color/texture clustering",
                              "cluster_count": len(palette), "bic_scores": bic_scores,
                              "superpixel_count": len(ids), "accuracy_measured": False}


def legend_matches(palette, legend_entries, *, max_distance=14, min_margin=3):
    prototypes = []
    for entry in legend_entries:
        if entry.get("geometry_type") != "Polygon" or not entry.get("sample_bbox") or not (
                entry.get("code_latex") or entry.get("code_raw") or entry.get("region_kind") == "units"):
            continue
        colors = [v["rgb"] for v in entry.get("color_candidates", []) if v.get("fraction", 0) >= .05]
        if not colors and entry.get("color_rgb"):
            colors = [entry["color_rgb"]]
        if colors:
            prototypes.append((entry, rgb_lab(np.array(colors, dtype=np.uint8)[None])[0]))
    result = {}
    for class_id, cluster in palette.items():
        ranked = sorted([(float(np.linalg.norm(colors-np.array(cluster["lab"]), axis=1).min()), entry)
                         for entry, colors in prototypes], key=lambda v: v[0])
        match = {"cluster_id": int(class_id), "legend_id": None, "match_status": "unmatched",
                 "color_distance": None, "similarity": None, "candidates": []}
        if ranked:
            distance, entry = ranked[0]
            margin = ranked[1][0]-distance if len(ranked) > 1 else math.inf
            match.update(color_distance=distance, similarity=float(np.exp(-distance/10)),
                         candidates=[v[1]["legend_id"] for v in ranked if v[0] <= distance+min_margin][:8])
            if distance <= max_distance and margin >= min_margin:
                match.update(legend_id=entry["legend_id"], match_status="color_candidate")
            elif distance <= max_distance:
                match["match_status"] = "ambiguous"
        result[int(class_id)] = match
    return result


def polygonize_units(labels, mask, pixel_transform, context, palette, matches, *, simplify_pixels=.15):
    precision = 1e-10 if CRS(context.crs).is_geographic else 1e-5
    frame = set_precision(frame_polygon(context), precision)
    records = []
    # Node shared boundaries in the INTEGER working-pixel grid first. Separate
    # per-class polygonization can otherwise leave T-junctions without matching
    # vertices, even when the polygons have no area overlaps.
    pixel_regions = [shape(g) for g, value in shapes(labels.astype(np.int32), mask=mask,
                                                   transform=Affine.identity(), connectivity=4) if value]
    faces = polygonize(unary_union([g.boundary for g in pixel_regions]))
    def to_world(x, y):
        ox = pixel_transform.a*x+pixel_transform.b*y+pixel_transform.c
        oy = pixel_transform.d*x+pixel_transform.e*y+pixel_transform.f
        return context.pixel_to_world(ox, oy)
    for pixel_geometry in faces:
        point = pixel_geometry.representative_point()
        row, col = int(point.y), int(point.x)
        if not (0 <= row < labels.shape[0] and 0 <= col < labels.shape[1] and mask[row, col]):
            continue
        cluster_id = int(labels[row, col])
        world = set_precision(geometry_transform(pixel_geometry, to_world, interleaved=False), precision).intersection(frame)
        if world.is_empty:
            continue
        for part in (list(world.geoms) if world.geom_type == "MultiPolygon" else [world]):
            if part.geom_type != "Polygon" or part.area <= 0:
                continue
            match = matches[cluster_id]
            records.append({"feature_id": f"unit_{len(records)+1:07d}", "cluster_id": cluster_id,
                            "legend_id": match["legend_id"], "match_status": match["match_status"],
                            "similarity": match["similarity"], "candidate_ids": json.dumps(match["candidates"]),
                            "color_hex": palette[cluster_id]["color_hex"], "review_status": "needs_review",
                            "geometry": part})
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=context.crs) if records else gpd.GeoDataFrame(
        {"feature_id": [], "cluster_id": [], "legend_id": [], "match_status": [], "geometry": []}, geometry="geometry", crs=context.crs)
    if len(result) and coverage_is_valid(result.geometry.to_numpy()):
        point = np.mean(np.array(list(context.corners.values())), axis=0)
        x0, y0 = context.pixel_to_world(*point)
        x1, y1 = context.pixel_to_world(point[0]+pixel_transform.a, point[1]+pixel_transform.e)
        tolerance = max(abs(float(x1-x0)), abs(float(y1-y0)))*simplify_pixels
        result.geometry = coverage_simplify(result.geometry.to_numpy(), tolerance, simplify_boundary=False)
    return result


def trace_skeleton(mask, min_length=10):
    """Trace graph edges, including closed loops; never join disconnected dashes."""
    skeleton = skeletonize(mask)
    pixels = set(zip(*np.nonzero(skeleton)))
    def neighbors(p):
        y, x = p
        result = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dx or dy) or (y+dy, x+dx) not in pixels:
                    continue
                # Avoid diagonal shortcuts across an existing orthogonal joint.
                if dx and dy and ((y+dy, x) in pixels or (y, x+dx) in pixels):
                    continue
                result.append((y+dy, x+dx))
        return result
    adjacent = {p: neighbors(p) for p in pixels}
    visited, paths = set(), []
    starts = sorted(p for p in pixels if len(adjacent[p]) != 2)
    for start in starts+sorted(pixels):
        for nxt in adjacent[start]:
            edge = tuple(sorted((start, nxt)))
            if edge in visited:
                continue
            visited.add(edge); path = [start, nxt]; previous, current = start, nxt
            while len(adjacent[current]) == 2 and current != start:
                following = next(v for v in adjacent[current] if v != previous)
                key = tuple(sorted((current, following)))
                if key in visited:
                    break
                visited.add(key); path.append(following); previous, current = current, following
            coordinates = np.array([(x+.5, y+.5) for y, x in path])
            if len(coordinates) > 1 and np.linalg.norm(np.diff(coordinates, axis=0), axis=1).sum() >= min_length:
                paths.append(coordinates)
    return paths


def extract_lines(rgb, mask, pixel_transform, context, legend_entries, config=None):
    config = config or DigitizationConfig()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    groups = {}
    for entry in legend_entries:
        if entry.get("geometry_type") != "LineString" or not entry.get("sample_bbox"):
            continue
        color = entry.get("color_rgb")
        if color is None:
            continue
        sample_hsv = cv2.cvtColor(np.array([[color]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0]
        # Black symbol ink cannot be distinguished from map text/roads by color.
        # It is never promoted to a fault using a black-pixel mask.
        if sample_hsv[1] < 45:
            continue
        key = int(sample_hsv[0])//8
        groups.setdefault(key, []).append((entry, sample_hsv))
    frame, records = frame_polygon(context), []
    native_scale = math.sqrt(abs(pixel_transform.a*pixel_transform.e))
    for entries in groups.values():
        hue = float(np.median([v[1][0] for v in entries]))
        delta = np.abs(hsv[..., 0].astype(float)-hue); delta = np.minimum(delta, 180-delta)
        selected = (delta <= 8) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 55) & mask
        # Large filled areas of the same color are not thin line candidates.
        thickness = ndi.distance_transform_edt(selected)
        component, count = ndi.label(selected)
        maxima = np.asarray(ndi.maximum(thickness, component, np.arange(count+1)))
        # Reject an entire thick component; keeping only its thin rim would
        # turn a red rock-unit boundary into a spurious fault line.
        allowed = maxima <= max(2.5, 6/native_scale)
        allowed[0] = False
        selected &= allowed[component]
        for coordinates in trace_skeleton(selected, min_length=max(8, config.line_min_length_px/native_scale)):
            original = np.array([pixel_transform*(x, y) for x, y in coordinates])
            x, y = context.pixel_to_world(original[:, 0], original[:, 1])
            line = LineString(np.column_stack([x, y])).intersection(frame)
            candidates = [e[0]["legend_id"] for e in entries]
            if not line.is_empty:
                records.append({"feature_id": f"line_{len(records)+1:07d}",
                    "legend_id": candidates[0] if len(candidates) == 1 else None,
                    "match_status": "symbol_color_candidate" if len(candidates) == 1 else "ambiguous_line_type",
                    "candidate_ids": json.dumps(candidates), "color_hex": entries[0][0].get("color_hex", "#d95b65"),
                    "review_status": "needs_review", "geometry": line})
    return gpd.GeoDataFrame(records, geometry="geometry", crs=context.crs) if records else gpd.GeoDataFrame(
        {"feature_id": [], "legend_id": [], "match_status": [], "geometry": []}, geometry="geometry", crs=context.crs)


def extract_points(image, rgb, mask, pixel_transform, context, legend_entries, config=None):
    config = config or DigitizationConfig()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    native_scale = math.sqrt(abs(pixel_transform.a*pixel_transform.e))
    records = []
    for entry in legend_entries:
        box = entry.get("sample_bbox")
        if entry.get("geometry_type") != "Point" or not box:
            continue
        sample = np.array(image.crop(tuple(box)).convert("L"))
        foreground = sample < 200
        yy, xx = np.nonzero(foreground)
        if len(xx) < 8:
            continue
        sample = sample[max(0, yy.min()-2):yy.max()+3, max(0, xx.min()-2):xx.max()+3]
        found = []
        for factor in (.8, 1.0, 1.2):
            width, height = max(3, round(sample.shape[1]*factor/native_scale)), max(3, round(sample.shape[0]*factor/native_scale))
            if min(width, height) < 4 or width >= gray.shape[1] or height >= gray.shape[0]:
                continue
            template = cv2.resize(sample, (width, height), interpolation=cv2.INTER_AREA)
            if template.std() < 8:
                continue
            correlation = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            peaks = correlation == ndi.maximum_filter(correlation, size=max(3, min(width, height)))
            ys, xs = np.nonzero(peaks & (correlation >= config.point_match_threshold))
            for y, x in zip(ys, xs):
                cx, cy = x+width/2, y+height/2
                if mask[min(mask.shape[0]-1, int(cy)), min(mask.shape[1]-1, int(cx))]:
                    found.append((float(correlation[y, x]), cx, cy, max(width, height)/2))
        accepted = []
        for score, x, y, radius in sorted(found, reverse=True):
            if any(math.hypot(x-a[1], y-a[2]) < max(radius, a[3]) for a in accepted):
                continue
            accepted.append((score, x, y, radius))
            if len(accepted) >= config.max_points_per_template:
                break
        for score, x, y, _ in accepted:
            ox, oy = pixel_transform*(x, y)
            wx, wy = context.pixel_to_world(ox, oy)
            records.append({"feature_id": f"point_{len(records)+1:07d}", "legend_id": entry["legend_id"],
                            "match_status": "template_candidate", "similarity": score,
                            "review_status": "needs_review", "geometry": Point(float(wx), float(wy))})
    return gpd.GeoDataFrame(records, geometry="geometry", crs=context.crs) if records else gpd.GeoDataFrame(
        {"feature_id": [], "legend_id": [], "match_status": [], "geometry": []}, geometry="geometry", crs=context.crs)


def join_attributes(frame, legend_entries):
    frame = frame.copy()
    lookup = {e["legend_id"]: e for e in legend_entries}
    if len(lookup) != len(legend_entries):
        raise ValueError("Legend IDs must be unique")
    for column in ("code_raw", "code_latex", "description_en", "description_fa", "group_en", "group_fa", "pattern_description"):
        frame[column] = [lookup.get(value, {}).get(column) for value in frame["legend_id"]]
    return frame
