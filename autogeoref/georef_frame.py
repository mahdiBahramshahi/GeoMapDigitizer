"""Coordinate-backed neatline detection for the georeferencing notebook.

Vision proposes the complete frame and reads nearby labels. Grayscale line
consensus supplies image geometry; saturation never defines the map extent.
"""

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ORDER = ("TL", "TR", "BR", "BL")
SIDES = {"top": ("TL", "TR"), "right": ("TR", "BR"),
         "bottom": ("BL", "BR"), "left": ("TL", "BL")}

LOCATE_PROMPT = """Locate the COMPLETE main cartographic map frame in this
SQUARE image of a scanned geological sheet (unused space is white padding).
Include ALL pale, white, water and uncolored areas INSIDE its neatline. Ignore
the extent of colored geology. Exclude the legend, text, title, cross sections,
inset/index maps and outer page border. Locate the four frame intersections
beside the printed longitude/latitude pairs. Do not guess coordinate values
at this resolution. Positions must be normalized to 0..1000 on the WHOLE
SQUARE image, including padding. Return JSON only:
{"corners":{"TL":[x,y],"TR":[x,y],"BR":[x,y],"BL":[x,y]}}"""

READ_PROMPT = """This is a square zoom around the {name} corner of the MAIN
map frame. The red cross marks the proposed frame intersection; map content
extends toward the {inside}. The map may be white or pale here.
Check that the actual horizontal and vertical NEATLINE edges meet at or very
near the red cross (within 5% of crop width). Read the TWO coordinate labels
printed immediately OUTSIDE those edges at THIS intersection: one longitude/
easting and one latitude/northing. Ignore rock-unit codes, elevation numbers,
legend, outer page border, and cross-section axes. Never infer a missing value
from other corners. Copy degree/minute/second symbols. If a label is missing
or unreadable use null. If the cross is on a color boundary rather than the
actual frame intersection, set corner_near_center=false.
Return JSON only: {{"label_1":"...","label_2":"...",
"corner_near_center":true,"labels_adjacent":true}}"""


class FrameValidationError(ValueError):
    """Insufficient or contradictory evidence; exporting must stop."""


def parse_coord(value):
    """Parse a complete DMS or grid label; reject malformed minutes/seconds."""
    if value is None:
        return None
    s = str(value).strip().translate(str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    s = s.replace("º", "°").replace("˚", "°").replace("−", "-")
    match = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*°\s*"
        r"(?:(\d+(?:\.\d+)?)\s*['′’`])?\s*"
        r"(?:(\d+(?:\.\d+)?)\s*(?:\"|″|''|”))?\s*([NSEW])?",
        s, re.I)
    if match:
        d, m, sec = (float(match.group(i) or 0) for i in (1, 2, 3))
        if m >= 60 or sec >= 60 or (sec and match.group(2) is None):
            return None
        result = abs(d) + m / 60 + sec / 3600
        if result > 180:
            return None
        if d < 0 or (match.group(4) or "").upper() in ("S", "W"):
            result = -result
        return "deg", result
    numeric = re.sub(r"[,٬\s]", "", s)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", numeric):
        result = float(numeric)
        if math.isfinite(result):
            return "grid", result
    return None


def validate_geometry(corners, size):
    w, h = size
    if not isinstance(corners, dict) or set(corners) != set(ORDER):
        raise FrameValidationError("هر چهار گوشه TL/TR/BR/BL لازم است.")
    try:
        q = np.array([corners[k] for k in ORDER], dtype=float)
    except (TypeError, ValueError) as exc:
        raise FrameValidationError("ساختار گوشه‌ها نامعتبر است.") from exc
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise FrameValidationError("مختصات گوشه‌ها باید عدد متناهی باشد.")
    if (q < 0).any() or (q[:, 0] >= w).any() or (q[:, 1] >= h).any():
        raise FrameValidationError("گوشهٔ پیشنهادی بیرون تصویر است.")
    contour = q.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < .01 * w * h:
        raise FrameValidationError("قاب پیشنهادی چهارضلعی معتبر و کافی نیست.")
    tl, tr, br, bl = q
    if not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
        raise FrameValidationError("ترتیب گوشه‌های قاب نادرست است.")
    return {k: tuple(map(float, p)) for k, p in zip(ORDER, q)}


def snap_neatline(image, seed, work_side=2400, *, outer_envelope=True, search_radius_frac=.055):
    """Fit four grayscale lines near the overview seed, including white areas.

    Score collinear LSD segments by coverage along each complete side. Long
    outer page lines and cross sections are excluded by the seed search band.
    No line evidence means failure, never a return to a color-only rectangle.
    """
    seed = validate_geometry(seed, image.size)
    small = image.convert("RGB").copy()
    small.thumbnail((work_side, work_side), Image.Resampling.LANCZOS)
    scale = np.array(small.size) / np.array(image.size)
    gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2, tileGridSize=(12, 12)).apply(gray)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        raise FrameValidationError("خطوط قاب پیدا نشدند؛ گوشه‌ها را دستی بررسی کنید.")
    segments = detected.reshape(-1, 2, 2).astype(float)
    lines, diagnostics = {}, {}
    radius = search_radius_frac * max(small.size)
    for name, (ka, kb) in SIDES.items():
        a, b = np.array(seed[ka]) * scale, np.array(seed[kb]) * scale
        tangent = b - a
        length = np.linalg.norm(tangent)
        tangent /= length
        normal = np.array([-tangent[1], tangent[0]])
        delta = segments[:, 1] - segments[:, 0]
        lengths = np.linalg.norm(delta, axis=1)
        directions = delta / np.maximum(lengths[:, None], 1e-9)
        mid = segments.mean(axis=1)
        along = (mid - a) @ tangent
        keep = ((lengths > max(12, .018 * length))
                & (np.abs(directions @ tangent) > np.cos(np.deg2rad(8)))
                & (np.abs((mid - a) @ normal) < radius)
                & (along > -.04 * length) & (along < 1.04 * length))
        seg = segments[keep]
        lens = lengths[keep]
        if not len(seg):
            raise FrameValidationError(f"خط قاب برای ضلع {name} پیدا نشد.")
        seg = seg[np.argsort(-lens)[:180]]
        candidates = []
        for hypothesis in seg:
            direction = hypothesis[1] - hypothesis[0]
            direction /= np.linalg.norm(direction)
            n = np.array([-direction[1], direction[0]])
            dist = np.abs((seg - hypothesis[0]) @ n)
            inliers = seg[dist.max(axis=1) < 3.5]
            points = inliers.reshape(-1, 2).astype(np.float32)
            fit = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).ravel()
            d, p = fit[:2].astype(float), fit[2:].astype(float)
            bins = np.zeros(80, bool)
            for s in inliers:
                ends = np.sort((s - a) @ tangent / length)
                lo, hi = np.clip(np.array([np.floor(ends[0]*80),
                                          np.ceil(ends[1]*80)]), 0, 80).astype(int)
                bins[lo:hi] = True
            coverage = bins.mean()
            proximity = np.exp(-abs((p-a) @ normal) / radius)
            score = .92 * coverage + .08 * proximity
            candidates.append((score, p, d, coverage))
        best = max(candidates, key=lambda c: c[0])
        # An internal fill boundary can run parallel just inside the neatline.
        # Among equally well supported nearby lines, keep the outer envelope,
        # including the light strip between the colored fill and the frame.
        center = np.mean([np.array(seed[k])*scale for k in ORDER], axis=0)
        outward = normal if ((a+b)/2-center) @ normal > 0 else -normal
        peers = [c for c in candidates
                 if c[3] >= max(.85, best[3]-.02)
                 and abs((c[1]-best[1]) @ normal) <= .03*length
                 and abs(c[2] @ best[2]) > np.cos(np.deg2rad(2))]
        if peers and outer_envelope:
            best = max(peers, key=lambda c: (c[1]-a) @ outward)
        score, p, d, coverage = best
        if coverage < .25:
            raise FrameValidationError(f"پوشش خط قاب برای ضلع {name} کافی نیست.")
        lines[name] = (p / scale, d / scale)
        diagnostics[name] = {"coverage": float(coverage), "score": float(score)}

    def intersect(first, second):
        p, d = lines[first]
        q, e = lines[second]
        matrix = np.column_stack((d, -e))
        if abs(np.linalg.det(matrix)) < 1e-8:
            raise FrameValidationError("دو ضلع قاب موازی هستند.")
        return tuple(p + np.linalg.solve(matrix, q-p)[0] * d)

    corners = {"TL": intersect("top", "left"), "TR": intersect("top", "right"),
               "BR": intersect("bottom", "right"), "BL": intersect("bottom", "left")}
    return validate_geometry(corners, image.size), diagnostics


def coordinate_crop(image, point, half_fraction=.023):
    """Square crop with the proposed intersection exactly at its center.

    PIL pads outside-image portions rather than clipping and changing scale.
    """
    half = max(50, int(half_fraction * max(image.size)))
    cx, cy = map(lambda v: int(round(v)), point)
    box = (cx-half, cy-half, cx+half, cy+half)
    crop = image.crop(box).convert("RGB")
    # Mark the target without obscuring the neatline or small coordinate text.
    draw = ImageDraw.Draw(crop)
    for delta in (-1, 1):
        draw.line((half+delta*8, half, half+delta*20, half), fill="red", width=2)
        draw.line((half, half+delta*8, half, half+delta*20), fill="red", width=2)
    return crop, box


def validate_coordinate_labels(labels, lon_range=(44, 64), lat_range=(24, 40)):
    """Require two readable labels at EVERY corner and matching opposite ends.

    Geographic ranges identify lon/lat for these Iranian sheets, independent
    of response order. No majority vote, pooled extrema or 0.5 degree guess.
    """
    pairs, kinds = {}, set()
    for name in ORDER:
        record = labels.get(name, {})
        raw = record.get("raw", {})
        if raw.get("corner_near_center") is not True or raw.get("labels_adjacent") is not True:
            raise FrameValidationError(f"{name}: اتصال قاب و برچسب‌های کنار آن تأیید نشد.")
        parsed = [parse_coord(raw.get(k)) for k in ("label_1", "label_2")]
        if any(v is None for v in parsed) or parsed[0][0] != parsed[1][0]:
            raise FrameValidationError(f"{name}: هر دو برچسب طول و عرض باید خوانا و هم‌نوع باشند.")
        kind = parsed[0][0]
        kinds.add(kind)
        if kind == "deg":
            xs = [v for _, v in parsed if lon_range[0] <= v <= lon_range[1]]
            ys = [v for _, v in parsed if lat_range[0] <= v <= lat_range[1]]
        else:
            xs = [v for _, v in parsed if 100_000 <= v < 1_000_000]
            ys = [v for _, v in parsed if 1_000_000 <= v <= 10_000_000]
        if len(xs) != 1 or len(ys) != 1:
            raise FrameValidationError(f"{name}: طول/عرض یا easting/northing قابل تفکیک نیست.")
        pairs[name] = (xs[0], ys[0])
    if len(kinds) != 1:
        raise FrameValidationError("نوع مختصات چهار گوشه یکسان نیست.")
    kind = kinds.pop()
    tolerance = 1e-5 if kind == "deg" else 1.0
    checks = (("west", "TL", "BL", 0), ("east", "TR", "BR", 0),
              ("north", "TL", "TR", 1), ("south", "BL", "BR", 1))
    bounds = {}
    for side, a, b, axis in checks:
        if abs(pairs[a][axis] - pairs[b][axis]) > tolerance:
            raise FrameValidationError(f"مختصات ضلع {side} در {a} و {b} سازگار نیست.")
        bounds[side] = (pairs[a][axis] + pairs[b][axis]) / 2
    if not (bounds["west"] < bounds["east"] and bounds["south"] < bounds["north"]):
        raise FrameValidationError("ترتیب طول/عرض چهار گوشه نادرست است.")
    return {"kind": kind, **bounds, "pairs": pairs}


def read_corner_labels(image, corners, ask, extract_json, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = {}
    inside = {"TL": "bottom-right", "TR": "bottom-left",
              "BR": "top-left", "BL": "top-right"}
    for name in ORDER:
        print(f"Reading coordinate evidence: {name}", flush=True)
        crop, box = coordinate_crop(image, corners[name])
        path = out_dir / f"step2_crop_{name}.jpg"
        crop.save(path)
        raw = extract_json(ask(crop, READ_PROMPT.format(name=name, inside=inside[name]), 350))
        labels[name] = {"raw": raw, "corner": list(corners[name]),
                        "crop_box": list(box), "crop_path": str(path)}
        # Keep incomplete evidence for diagnosis even if the next call fails.
        (out_dir / "step1_coordinate_evidence.json").write_text(
            json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    return labels


def check_anchor_alignment(corners, labels, size):
    """Keep line refinement in the same locally verified intersections."""
    corners = validate_geometry(corners, size)
    limit = max(4, .001 * max(size))
    for name in ORDER:
        anchor = np.asarray(labels.get(name, {}).get("corner", []), dtype=float)
        if anchor.shape != (2,) or not np.isfinite(anchor).all():
            raise FrameValidationError(f"{name}: شاهد مختصاتی برای این گوشه موجود نیست.")
        if np.linalg.norm(np.asarray(corners[name])-anchor) > limit:
            raise FrameValidationError(f"{name}: گوشهٔ دقیق‌شده از محل تأییدشدهٔ برچسب‌ها دور شده است.")


def detect_coordinate_frame(image, ask, extract_json, out_dir, manual_corners=None,
                            lon_range=(44, 64), lat_range=(24, 40)):
    """Locate, fit and verify the complete map; return no unverified fallback."""
    if manual_corners is None:
        square = Image.new("RGB", (1600, 1600), "white")
        thumb = image.convert("RGB").copy()
        thumb.thumbnail(square.size, Image.Resampling.LANCZOS)
        square.paste(thumb, (0, 0))
        response = extract_json(ask(square, LOCATE_PROMPT, 350))
        points = response.get("corners", {})
        # Both axes share one scale because the input is a square.
        if not isinstance(points, dict):
            raise FrameValidationError("پاسخ مکان‌یابی قاب نامعتبر است.")
        try:
            seed = {k: tuple(np.asarray(v, dtype=float)*max(image.size)/1000)
                    for k, v in points.items()}
        except (TypeError, ValueError) as exc:
            raise FrameValidationError("پاسخ مکان‌یابی قاب نامعتبر است.") from exc
        corners, lines = snap_neatline(image, seed)
    else:
        seed = corners = validate_geometry(manual_corners, image.size)
        lines = {"source": "manual_corners"}
    labels = read_corner_labels(image, corners, ask, extract_json, out_dir)
    bounds = validate_coordinate_labels(labels, lon_range, lat_range)
    return corners, labels, {"seed": seed, "lines": lines, "bounds": bounds}


def validation_state(image_path, run_id, corners, bounds):
    """Bind evidence to image revision, run, geometry AND geographic bounds."""
    path = Path(image_path).resolve()
    stat = path.stat()
    return {"image": str(path), "image_bytes": stat.st_size,
            "image_mtime_ns": stat.st_mtime_ns, "run_id": str(run_id),
            "corners": {k: list(map(float, corners[k])) for k in ORDER},
            "bounds": {k: bounds[k] for k in ("kind", "west", "east", "south", "north")}}
