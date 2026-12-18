"""Recover neatline corners from local OCR of printed DMS label pairs.

Only readable, geometrically adjacent, mutually consistent coordinate pairs
are accepted. This helper never fills in a coordinate from a sheet name.
"""
import csv
import io
from pathlib import Path
import re
import subprocess
import itertools
import json

import cv2
import numpy as np
from PIL import Image

from .georef_frame import FrameValidationError, snap_neatline, validate_coordinate_labels, parse_coord


def parse_ocr_dms(text):
    text = str(text).replace("O", "0").replace("o", "0").replace("º", "°").replace("$", "5")
    text = re.sub(r"^[S$](?=\d)", "5", text.strip())
    # OCR sometimes drops the tiny degree glyph, but a two-digit minute pair
    # is still required; an isolated 54 is never assumed to mean 54°00'.
    match = re.fullmatch(r"\s*(\d{2})\s*[°*’'.\-]?\s*(\d{2})\s*[′'’`\"°»)!“”,.NEne]*\s*", text)
    if not match:
        return None
    degree, minute = int(match.group(1)), int(match.group(2))
    if minute >= 60:
        return None
    kind = "lon" if 44 <= degree <= 64 else "lat" if 24 <= degree <= 40 else None
    return (kind, degree+minute/60) if kind else None


def read_local_labels(image, point, output_dir, name, *, search_fraction=.07):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    half = max(80, round(search_fraction*max(image.size)))
    x, y = map(round, point); left, top = x-half, y-half
    crop = Image.new("RGB", (2*half, 2*half), "white")
    clipped = (max(0, left), max(0, top), min(image.width, left+2*half), min(image.height, top+2*half))
    crop.paste(image.crop(clipped).convert("RGB"), (clipped[0]-left, clipped[1]-top))
    factor = 3
    crop = crop.resize((crop.width*factor, crop.height*factor), Image.Resampling.LANCZOS)
    side = crop.width
    candidates, upright_words = [], []

    def recognize(rendered, tag, rotation=0, offset=(0, 0), psm=11, render_scale=None):
        path = (output_dir/(name+"_"+tag+".png")).resolve(); rendered.save(path)
        command = ["tesseract", str(path), "stdout", "-l", "eng", "--psm", str(psm),
                   "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"]
        if psm == 6:
            command += ["-c", "tessedit_char_whitelist=0123456789°'\"NE"]
        result = subprocess.run(command, capture_output=True, timeout=120)
        if result.returncode or not result.stdout.startswith(b"level\t"):
            raise FrameValidationError("Local coordinate OCR failed")
        (output_dir/(name+"_"+tag+".tsv")).write_bytes(result.stdout)
        words = [v for v in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)
                 if v["level"] == "5" and v["text"].strip()]
        if tag == "0":
            upright_words.extend(words)
        lines = {}
        for word in words:
            lines.setdefault((word["block_num"], word["par_num"], word["line_num"]), []).append(word)
        for degree in words:
            if not re.fullmatch(r"[23456S$]\d[°º'’]?", degree["text"]):
                continue
            dx, dy, dw, dh = (int(degree[k]) for k in ("left", "top", "width", "height"))
            for minute in words:
                if minute is degree or not re.fullmatch(r"[0-5]\d[′'’`\"°)!“”NE]*", minute["text"]):
                    continue
                mx, my, mw, mh = (int(minute[k]) for k in ("left", "top", "width", "height"))
                if -8 <= mx-(dx+dw) <= max(dw*2, 30) and abs((my+mh/2)-(dy+dh/2)) <= max(dh, mh):
                    lines[("pair", len(lines), 0)] = [degree, minute]
        for line in lines.values():
            for start in range(len(line)):
                for length in (1, 2, 3):
                    group = line[start:start+length]
                    if len(group) != length:
                        continue
                    text = "".join(v["text"] for v in group)
                    parsed = parse_ocr_dms(text)
                    if parsed is None:
                        continue
                    l = min(int(v["left"]) for v in group)+offset[0]
                    t = min(int(v["top"]) for v in group)+offset[1]
                    r = max(int(v["left"])+int(v["width"]) for v in group)+offset[0]
                    b = max(int(v["top"])+int(v["height"]) for v in group)+offset[1]
                    if rotation == 90:
                        l, t, r, b = side-b, l, side-t, r
                    elif rotation == 270:
                        l, t, r, b = t, side-r, b, side-l
                    divisor = render_scale or factor
                    bbox = [left+l/divisor, top+t/divisor, left+r/divisor, top+b/divisor]
                    candidates.append({"kind": parsed[0], "value": parsed[1], "text": text, "bbox": bbox,
                                       "ocr_score": min(float(v["conf"]) for v in group), "rotation": rotation})

    recognize(crop, "0")
    clean = crop
    if {v["kind"] for v in candidates} != {"lon", "lat"}:
        gray = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2GRAY)
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12)
        horizontal = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, 110), np.uint8))
        vertical = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((110, 1), np.uint8))
        bw[cv2.dilate(horizontal|vertical, np.ones((3, 3), np.uint8)) > 0] = 0
        clean = Image.fromarray(255-bw).convert("RGB")
        recognize(clean, "no_lines")
    # Rotated longitude labels occur on the vertical borders of some sheets.
    if {v["kind"] for v in candidates} != {"lon", "lat"}:
        recognize(clean.transpose(Image.Transpose.ROTATE_90), "90", rotation=90)
        recognize(clean.transpose(Image.Transpose.ROTATE_270), "270", rotation=270)
    if {v["kind"] for v in candidates} != {"lon", "lat"}:
        recognize(crop.resize((4*half, 4*half)), "scale2", render_scale=2)
    if {v["kind"] for v in candidates} != {"lon", "lat"}:
        numeric = [v for v in upright_words if re.match(r"^[23456S$]\d", v["text"])]
        for index, word in enumerate(numeric[:6]):
            x, y, w, h = (int(word[k]) for k in ("left", "top", "width", "height"))
            l, t, r, b = max(0, x-50), max(0, y-h), min(side, x+w+max(250, 3*w)), min(side, y+max(170, 3*h))
            recognize(crop.crop((l, t, r, b)), "focus"+str(index), offset=(l, t), psm=6)
    return candidates


def recover_local_frame(image, seeds, output_dir, *, cached_labels=None):
    alternatives, labels, improved, all_pairs = {}, {}, {}, {}
    for name, point in seeds.items():
        print("Local coordinate recovery:", name, flush=True)
        # A seven-percent crop on a very large sheet includes neighbouring
        # paragraphs and can exceed 25 megapixels after OCR upsampling.
        # Try a local window first and retain the full search as fallback.
        large_sheet = max(image.size) > 7200
        if large_sheet:
            candidates = read_local_labels(image, point, output_dir, name, search_fraction=.027)
        else:
            candidates = read_local_labels(image, point, output_dir, name)
        pairs = []
        for lon in [v for v in candidates if v["kind"] == "lon"]:
            for lat in [v for v in candidates if v["kind"] == "lat"]:
                lb, ab = lon["bbox"], lat["bbox"]
                # Longitude is above/below its horizontal edge; latitude lies
                # to the left/right of the vertical edge at the same corner.
                swapped = lb[3]-lb[1] > 1.3*(lb[2]-lb[0])
                horizontal, vertical = (ab, lb) if swapped else (lb, ab)
                cx, cy = (horizontal[0]+horizontal[2])/2, (vertical[1]+vertical[3])/2
                distance = np.linalg.norm(np.array([cx, cy])-point)
                adjacent = np.linalg.norm(np.array([(lb[0]+lb[2])/2, (lb[1]+lb[3])/2])-np.array([(ab[0]+ab[2])/2, (ab[1]+ab[3])/2]))
                font = max(min(lb[3]-lb[1], lb[2]-lb[0]), min(ab[3]-ab[1], ab[2]-ab[0]), 8)
                if adjacent > font*8:
                    continue
                pairs.append((distance+.4*adjacent-.1*(lon["ocr_score"]+lat["ocr_score"]), lon, lat, (cx, cy)))
        cached = (cached_labels or {}).get(name, {})
        raw = cached.get("raw", {})
        if raw.get("corner_near_center") is True and raw.get("labels_adjacent") is True:
            values = [parse_coord(raw.get(key)) for key in ("label_1", "label_2")]
            lons = [v[1] for v in values if v and v[0] == "deg" and 44 <= v[1] <= 64]
            lats = [v[1] for v in values if v and v[0] == "deg" and 24 <= v[1] <= 40]
            if len(lons) == len(lats) == 1:
                pairs.append((300., {"value": lons[0], "kind": "lon", "bbox": None, "provenance": "vision_pair_from_current_crop"},
                              {"value": lats[0], "kind": "lat", "bbox": None, "provenance": "vision_pair_from_current_crop"}, tuple(seeds[name])))
                # Vision can read a tiny rotated digit correctly while its
                # coarse corner is misplaced. OCR still supplies the measured
                # source label boxes. Preserve the disagreement as evidence;
                # accept only when the other independently read axis agrees.
                for score, lon, lat, center in list(pairs):
                    if lon.get("bbox") is None:
                        continue
                    font_size = max(min(lon["bbox"][2]-lon["bbox"][0], lon["bbox"][3]-lon["bbox"][1]),
                                    min(lat["bbox"][2]-lat["bbox"][0], lat["bbox"][3]-lat["bbox"][1]), 8)
                    if np.linalg.norm(np.array(center)-seeds[name]) > 6*font_size:
                        continue
                    if ((abs(lon["value"]-lons[0]) < 1e-5 and abs(lat["value"]-lats[0]) <= 10)
                            or (abs(lat["value"]-lats[0]) < 1e-5 and abs(lon["value"]-lons[0]) <= 10)):
                        merged_lon = dict(lon, value=lons[0], ocr_read_value=lon["value"], provenance="current_crop_vision_value_local_ocr_box")
                        merged_lat = dict(lat, value=lats[0], ocr_read_value=lat["value"], provenance="current_crop_vision_value_local_ocr_box")
                        pairs.append((min(250., score+100), merged_lon, merged_lat, center))
        if not pairs:
            # A close-up avoids the index map/paragraphs confusing sparse OCR
            # when tiny, rotated labels are printed immediately at the corner.
            tight = read_local_labels(image, point, Path(output_dir)/"tight", name,
                                      search_fraction=.07 if large_sheet else .03)
            for lon in [v for v in tight if v["kind"] == "lon"]:
                for lat in [v for v in tight if v["kind"] == "lat"]:
                    lb, ab = lon["bbox"], lat["bbox"]
                    horizontal, vertical = (ab, lb) if lb[3]-lb[1] > 1.3*(lb[2]-lb[0]) else (lb, ab)
                    center = ((horizontal[0]+horizontal[2])/2, (vertical[1]+vertical[3])/2)
                    pairs.append((np.linalg.norm(np.array(center)-point)+50, lon, lat, center))
        if not pairs:
            raise FrameValidationError(f"{name}: no readable adjacent longitude/latitude pair in local OCR or current-image Vision evidence")
        unique = {}
        for pair in sorted(pairs, key=lambda v: v[0]):
            key = (round(pair[1]["value"], 6), round(pair[2]["value"], 6))
            unique.setdefault(key, pair)
        all_pairs[name] = list(unique.values())[:12]
    # Select among independently READ alternatives, keeping corner association.
    # No coordinate is synthesized or copied into an unreadable corner.
    combinations = []
    for tl, tr, br, bl in itertools.product(*(all_pairs[k] for k in ("TL", "TR", "BR", "BL"))):
        if (abs(tl[1]["value"]-bl[1]["value"]) < 1e-5 and abs(tr[1]["value"]-br[1]["value"]) < 1e-5
                and abs(tl[2]["value"]-tr[2]["value"]) < 1e-5 and abs(bl[2]["value"]-br[2]["value"]) < 1e-5
                and tl[1]["value"] < tr[1]["value"] and bl[2]["value"] < tl[2]["value"]):
            combinations.append((sum(v[0] for v in (tl, tr, br, bl)), (tl, tr, br, bl)))
    if not combinations:
        Path(output_dir, "local_pair_candidates.json").write_text(json.dumps(all_pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        raise FrameValidationError("Local OCR alternatives do not agree independently at all four corners")
    selected = min(combinations, key=lambda v: v[0])[1]
    for name, (_, lon, lat, point) in zip(("TL", "TR", "BR", "BL"), selected):
        alternatives[name] = {"longitude": lon, "latitude": lat, "swapped_edges": bool(lon["bbox"] and lon["bbox"][3]-lon["bbox"][1] > 1.3*(lon["bbox"][2]-lon["bbox"][0]))}
        improved[name] = point
    corners, lines = snap_neatline(image, improved, outer_envelope=False, search_radius_frac=.012)
    Path(output_dir, "local_pair_candidates.json").write_text(json.dumps({"alternatives": all_pairs, "selected": alternatives,
        "seeds": improved, "corners": corners}, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, point in corners.items():
        info = alternatives[name]; lon, lat = info["longitude"], info["latitude"]
        lb, ab = lon["bbox"], lat["bbox"]
        if lb is None:
            if np.linalg.norm(np.array(point)-improved[name]) > max(10, .003*max(image.size)):
                raise FrameValidationError(f"{name}: refined corner moved away from its current-image Vision evidence")
            labels[name] = dict(cached_labels[name], corner=list(point), local_ocr=info)
            continue
        font = max(min(lb[3]-lb[1], lb[2]-lb[0]), min(ab[3]-ab[1], ab[2]-ab[0]), 8)
        tolerance = font*.5
        top = name in ("TL", "TR"); left = name in ("TL", "BL")
        horizontal, vertical = (ab, lb) if info["swapped_edges"] else (lb, ab)
        outside_y = (horizontal[1]+horizontal[3])/2 <= point[1]+tolerance if top else (horizontal[1]+horizontal[3])/2 >= point[1]-tolerance
        outside_x = (vertical[0]+vertical[2])/2 <= point[0]+tolerance if left else (vertical[0]+vertical[2])/2 >= point[0]-tolerance
        close = np.linalg.norm(np.array(point)-improved[name]) <= font*4
        if not (outside_x and outside_y and close):
            raise FrameValidationError(f"{name}: OCR labels do not lie outside the recovered map edges")
        def dms(value):
            degree = int(value); return f"{degree}°{round((value-degree)*60):02d}′"
        labels[name] = {"raw": {"label_1": dms(lon["value"]), "label_2": dms(lat["value"]),
                                "corner_near_center": True, "labels_adjacent": True},
                        "corner": list(point), "local_ocr": info}
    bounds = validate_coordinate_labels(labels)
    return corners, labels, {"bounds": bounds, "lines": lines, "seed": improved,
                              "correction": "local_OCR_pairs_plus_grayscale_neatline"}
