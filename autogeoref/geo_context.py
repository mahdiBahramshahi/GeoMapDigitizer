"""A four-control-point transform shared by vector extraction and raster export.

The projective model fits all four observed neatline intersections exactly.
It does not claim to correct unknown internal scan distortion or a wrong datum.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyproj import CRS
from affine import Affine
import rasterio

from .georef_frame import (validate_geometry, detect_coordinate_frame, FrameValidationError,
                         snap_neatline, read_corner_labels, validate_coordinate_labels, check_anchor_alignment)
from .legend_extraction import image_identity

ORDER = ("TL", "TR", "BR", "BL")


@dataclass
class GeoContext:
    image_path: str
    image_size: tuple
    corners: dict
    bounds: dict
    crs: str
    matrix: np.ndarray
    image_sha256: str = ""
    validation: str = "four_corner_coordinate_consistency"
    coordinate_evidence: dict | None = None

    @classmethod
    def from_corners(cls, image_path, image_size, corners, bounds, crs="EPSG:4326", image_sha256=""):
        corners = validate_geometry(corners, image_size)
        west, east, south, north = (float(bounds[k]) for k in ("west", "east", "south", "north"))
        if not np.isfinite([west, east, south, north]).all() or not (west < east and south < north):
            raise ValueError("Invalid coordinate bounds")
        coordinate_system = CRS.from_user_input(crs)
        if coordinate_system.is_geographic and not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError("Geographic coordinate bounds out of range")
        # Original corner indices refer to pixel centers, hence +0.5.
        scale = max(image_size)
        points = (np.array([corners[k] for k in ORDER])+0.5)/scale
        targets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        a, b = [], []
        for (x, y), (u, v) in zip(points, targets):
            a.extend([[x, y, 1, 0, 0, 0, -u*x, -u*y], [0, 0, 0, x, y, 1, -v*x, -v*y]])
            b.extend([u, v])
        unit = np.append(np.linalg.solve(np.array(a), np.array(b)), 1).reshape(3, 3)
        world = np.array([[east-west, 0, west], [0, south-north, north], [0, 0, 1]])
        matrix = world @ unit @ np.diag([1/scale, 1/scale, 1])
        return cls(str(image_path), tuple(image_size), corners, dict(bounds), coordinate_system.to_string(), matrix, image_sha256)

    def pixel_to_world(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        m = self.matrix
        denominator = m[2, 0]*x+m[2, 1]*y+m[2, 2]
        # Identical vertices need bit-identical results irrespective of BLAS
        # batch sizes, otherwise adjacent polygons can develop numerical cracks.
        return ((m[0, 0]*x+m[0, 1]*y+m[0, 2])/denominator,
                (m[1, 0]*x+m[1, 1]*y+m[1, 2])/denominator)

    def world_to_pixel(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        shape = x.shape
        p = np.linalg.inv(self.matrix) @ np.vstack([x.ravel(), y.ravel(), np.ones(x.size)])
        return (p[0]/p[2]).reshape(shape), (p[1]/p[2]).reshape(shape)

    def to_dict(self):
        return {"schema": "geocontext-1", "image_path": self.image_path, "image_size": list(self.image_size),
                "image_sha256": self.image_sha256, "corners": self.corners, "bounds": self.bounds,
                "crs": self.crs, "matrix": self.matrix.tolist(), "validation": self.validation,
                "coordinate_evidence": self.coordinate_evidence,
                "method": "projective_four_corners", "pixel_convention": "corner indices + 0.5 = pixel centers"}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def validate_evidence(self):
        if self.coordinate_evidence is None:
            return False
        labels = self.coordinate_evidence["labels"]
        check_anchor_alignment(self.corners, labels, self.image_size)
        observed = validate_coordinate_labels(labels)
        for key in ("west", "east", "south", "north"):
            if abs(float(observed[key])-float(self.bounds[key])) > 1e-7:
                raise ValueError("Stored geographic bounds conflict with observed corner labels")
        return True

    @classmethod
    def load(cls, path, image_path=None):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if image_path is not None and image_identity(image_path)["image_sha256"] != raw["image_sha256"]:
            raise ValueError("Georeferencing cache belongs to another scan revision")
        context = cls.from_corners(raw["image_path"], tuple(raw["image_size"]), raw["corners"], raw["bounds"], raw["crs"], raw["image_sha256"])
        context.coordinate_evidence = raw.get("coordinate_evidence")
        context.validate_evidence()
        if not np.allclose(context.matrix, raw["matrix"], rtol=1e-10, atol=1e-12):
            raise ValueError("Stored transformation is inconsistent with control points")
        return context


def prepare_georeference(image_path, output_dir, ask, extract_json, *, datum="WGS84", utm_zone=None):
    image_path, output_dir = Path(image_path).resolve(), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/"geocontext.json"
    if path.is_file():
        context = GeoContext.load(path, image_path)
        if CRS(context.crs).is_geographic and CRS(context.crs).to_epsg() != (4326 if datum == "WGS84" else 4230):
            raise ValueError("Cached datum differs; choose a new run folder")
        return context
    image = Image.open(image_path).convert("RGB")
    evidence_dir = output_dir/"coordinate_evidence"
    try:
        corners, labels, evidence = detect_coordinate_frame(image, ask, extract_json, evidence_dir)
    except FrameValidationError:
        evidence_path = evidence_dir/"step1_coordinate_evidence.json"
        if not evidence_path.is_file():
            raise
        previous = json.loads(evidence_path.read_text(encoding="utf-8"))
        if set(previous) != set(ORDER):
            raise
        seeds = {k: tuple(previous[k]["corner"]) for k in ORDER}
        try:
            from .local_georef import recover_local_frame
            corners, labels, evidence = recover_local_frame(image, seeds, output_dir/"local_coordinate_recovery", cached_labels=previous)
        except (FrameValidationError, FileNotFoundError):
            for name in ORDER:
                raw = previous[name]["raw"]
                if raw.get("corner_near_center") is True and raw.get("labels_adjacent") is True and all(raw.get(k) for k in ("label_1", "label_2")):
                    continue
                cx, cy = seeds[name]; half = int(.065*max(image.size))
                left, top = round(cx)-half, round(cy)-half
                crop = image.crop((left, top, left+2*half, top+2*half)).resize((1200, 1200))
                prompt = (f"Locate the actual {name} neatline corner of the MAIN geological map in this SQUARE crop. "
                          "Use the TWO printed geographic coordinate labels to identify the correct intersection. "
                          "The outer black page/title border is NOT the map frame. Include white regions INSIDE the map. "
                          "The intersection may be away from the center. Return its position normalized 0..1000 on THIS ENTIRE SQUARE crop. "
                          'JSON only: {"corner":[x,y],"coordinate_labels_visible":true}. If no such corner is visible use null.')
                print(f"Correcting frame near coordinate labels: {name}", flush=True)
                answer = extract_json(ask(crop, prompt, 250))
                point = np.array(answer.get("corner"), dtype=float)
                if answer.get("coordinate_labels_visible") is not True or point.shape != (2,) or not np.isfinite(point).all() or (point < 0).any() or (point > 1000).any():
                    raise FrameValidationError(f"{name}: cannot locate a coordinate-backed corner")
                seeds[name] = (left+point[0]*2*half/1000, top+point[1]*2*half/1000)
            corners, lines = snap_neatline(image, seeds, outer_envelope=False, search_radius_frac=.025)
            labels = read_corner_labels(image, corners, ask, extract_json, evidence_dir)
            evidence = {"bounds": validate_coordinate_labels(labels), "lines": lines, "seed": seeds,
                        "correction": "coordinate_label_guided_local_recovery"}
    bounds = evidence["bounds"]
    if bounds["kind"] == "deg":
        crs = "EPSG:4326" if datum == "WGS84" else "EPSG:4230"
    elif utm_zone is not None:
        crs = f"EPSG:{(32600 if datum == 'WGS84' else 23000)+int(utm_zone)}"
    else:
        raise ValueError("Printed grid needs an explicit UTM zone; none was guessed")
    context = GeoContext.from_corners(image_path, image.size, corners, bounds, crs, image_identity(image_path)["image_sha256"])
    context.coordinate_evidence = {"labels": labels, "evidence": evidence}
    context.save(path)
    (output_dir/"coordinate_evidence.json").write_text(json.dumps({"labels": labels, "evidence": evidence}, ensure_ascii=False, indent=2), encoding="utf-8")
    return context


def regular_grid(context, max_side=0):
    q = np.array([context.corners[k] for k in ORDER])
    width = int(round((np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2))
    height = int(round((np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2))
    if max_side and max(width, height) > max_side:
        ratio = max_side/max(width, height); width, height = max(1, round(width*ratio)), max(1, round(height*ratio))
    b = context.bounds
    transform = Affine((b["east"]-b["west"])/width, 0, b["west"], 0, (b["south"]-b["north"])/height, b["north"])
    return width, height, transform


def rectify_raster(array, pixel_transform, context, path, *, nearest=False, max_side=0, nodata=None):
    width, height, target = regular_grid(context, max_side)
    def matrix(a):
        return np.array([[a.a, a.b, a.c], [a.d, a.e, a.f], [0, 0, 1]])
    # OpenCV integer coordinates refer to pixel centers; Affine uses boundaries.
    mapping = matrix(Affine.translation(-.5, -.5)) @ np.linalg.inv(matrix(target)) @ context.matrix @ matrix(pixel_transform*Affine.translation(.5, .5))
    result = cv2.warpPerspective(array, mapping, (width, height), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    channels = result.shape[2] if result.ndim == 3 else 1
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=channels,
                       dtype=result.dtype, crs=context.crs, transform=target, nodata=nodata,
                       compress="deflate", tiled=True, BIGTIFF="IF_SAFER") as dst:
        dst.write(result.transpose(2, 0, 1) if channels > 1 else result[None])
        dst.update_tags(GEOREF_METHOD="projective_four_corners", SOURCE_SHA256=context.image_sha256)
    return str(path)
