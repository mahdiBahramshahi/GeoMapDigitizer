#!/usr/bin/env python3
"""Local region-based geological digitizer. Each run publishes a separate GIS ZIP."""
import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.features import rasterize
import shapely
from skimage.color import deltaE_ciede2000

from autogeoref.contact_project import write_project
from autogeoref.contact_regions import (basin_colors, hollow_template, match_hollow_patterns,
                                        print_texture, repair_overprint, trace_units, texture_evidence, vector_faces)
from autogeoref.geo_context import GeoContext, rectify_raster
from autogeoref.georef_frame import FrameValidationError
from autogeoref.gis_export import export_gis
from autogeoref.legend_extraction import image_identity
from autogeoref.local_georef import recover_local_frame
from autogeoref.map_runner import checked_profile, read_json
from autogeoref.scan_adaptive import source_palette

ROOT = Path(__file__).resolve().parent


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def matching_file(paths, digest, key):
    for path in paths:
        try:
            record = read_json(path)
            if key(record) == digest:
                return path
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return None


def local_corners(image):
    """Use ink/colour density only to locate search windows for actual corner OCR."""
    overview = image.copy()
    overview.thumbnail((900, 900))
    rgb = np.asarray(overview)
    colored = (cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1] > 28).astype(np.uint8)
    # Too much closing joins the cross sections and scale bar to the map.
    # Too little misses a pale formation. Rank the largest component at
    # each scale by rectangularity, retaining a small preference for area.
    candidates = []
    for size in (3, 7, 11, 15, 21):
        mask = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        score = area/(w*h) + .2*area/(overview.width*overview.height)
        if not x or not y or x+w == overview.width or y+h == overview.height:
            score -= .08
        candidates.append((score, (x, y, w, h)))
    if not candidates:
        raise FrameValidationError('قاب نقشه پیدا نشد.')
    score, (x, y, w, h) = max(candidates)
    if score < .95:
        # A low-saturation salt flat or floodplain may extend beyond the
        # colored component. Accept a faint outer box only if it encloses
        # the same component, without jumping across the layout.
        ink = (rgb.min(axis=2) < 246).astype(np.uint8)
        contours = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            l, t, a, b = cv2.boundingRect(contour)
            if (l <= x and t <= y and l+a >= x+w-2 and t+b >= y+h-2
                    and a < 1.3*w and b < 1.4*h and cv2.contourArea(contour) > .89*a*b):
                x, y, w, h = l, t, a, b
                break
    sx, sy = image.width / overview.width, image.height / overview.height
    return {key: (int(a * sx), int(b * sy)) for key, (a, b) in zip(('TL', 'TR', 'BR', 'BL'),
            [(x, y), (x+w-1, y), (x+w-1, y+h-1), (x, y+h-1)])}


def prepare_reference(path, image, digest, options, georef, root, folder):
    target = folder / 'map_georeferenced.tif'
    frame = options.get('frame')
    if frame and georef:
        raise ValueError('یکی از دو روش تعیین قاب یا فایل ژئورفرنس را انتخاب کنید.')
    if frame:
        corners = {k: (x * (image.width-1), y * (image.height-1)) for k, (x, y) in frame['corners'].items()}
        context = GeoContext.from_corners(path, image.size, corners, frame['bounds'], frame['crs'], digest)
        context.validation = 'user_supplied_corner_controls'
    else:
        if georef:
            context = GeoContext.load(georef, path)
            context.validation = read_json(georef).get('validation', 'supplied_corner_controls')
        elif path.suffix.lower() in ('.tif', '.tiff'):
            with rasterio.open(path) as src:
                if src.crs and abs(src.transform.determinant) > 0 and not src.transform.is_identity:
                    from rasterio.shutil import copy as copy_raster
                    copy_raster(src, target, driver='GTiff', compress='deflate', tiled=True)
                    write_json(folder / 'georeference.json', {'method': 'embedded_geotiff', 'source_sha256': digest, 'crs': src.crs.to_string(), 'affine': list(src.transform)[:6]})
                    return None
            context = None
        else:
            context = None
        if context is None:
            candidates = sorted((root / 'outputs').glob('*/*/geocontext.json'))
            candidates.extend(sorted((root / 'profiles/georeference').glob('*.json')))
            cache = matching_file(candidates, digest, lambda d: d['image_sha256'] if d.get('coordinate_evidence') else None)
            if cache:
                context = GeoContext.load(cache, path)
            else:
                try:
                    corners, labels, evidence = recover_local_frame(image, local_corners(image), folder / 'ocr')
                except (FrameValidationError, FileNotFoundError) as exc:
                    raise ValueError('خواندن چهار گوشه ممکن نشد. در بخش «قاب و مختصات» گوشه‌ها را روی همین اسکن مشخص کنید.') from exc
                context = GeoContext.from_corners(path, image.size, corners, evidence['bounds'], options.get('crs', 'EPSG:4326'), digest)
                context.coordinate_evidence = {'labels': labels, 'evidence': evidence}
                context.validate_evidence()
    context.image_path = str(path)
    context.save(folder / 'georeference.json')
    corners = np.array(list(context.corners.values()))
    left, top = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - 2)
    right, bottom = np.minimum(image.size, np.ceil(corners.max(axis=0)).astype(int) + 3)
    source = np.asarray(image.crop((left, top, right, bottom)))
    rectify_raster(source, Affine.translation(left, top), context, target)
    return context


def paper_lab(rgb):
    return cv2.cvtColor(np.float32([[rgb]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]


def calibrate_printed_fills(image, entries, readings):
    """Measure paper around legible codes. Use replicated shades for color matching."""
    by_code = {}
    for entry in entries:
        by_code.setdefault(entry.get('code_raw'), []).append(entry)
    samples = {}
    controls = []
    deferred = []
    for reading in readings:
        matches = by_code.get(reading['code'], [])
        l, t, r, b = reading['bbox']
        if len(matches) != 1 or not (0 <= l < r <= image.width and 0 <= t < b <= image.height):
            continue
        entry = matches[0]
        pad = max(2, round((b-t) / 3))
        left, top = max(0, l-pad), max(0, t-pad)
        patch = np.asarray(image.crop((left, top, min(image.width, r+pad), min(image.height, b+pad))))
        rgb = np.median(patch.reshape(-1, 3), axis=0).round().astype(int).tolist()
        color = paper_lab(rgb)
        reference = paper_lab(entry['color_rgb'])
        center = [(l+r)/2, (t+b)/2]
        delta_center = deltaE_ciede2000(color, reference)
        if delta_center <= 13 or (delta_center <= 22 and (np.linalg.norm(reference[1:]) >= 8 or np.linalg.norm(color[1:]) <= 6)):
            samples.setdefault(entry['unit_id'], []).append((rgb, color, np.array(center)))
        if delta_center > 13:
            # When the dominant paper and swatch differ, only use the
            # centroid locally if two independent readings corroborate it.
            if delta_center <= 22:
                deferred.append((entry, rgb, color, center, reading['bbox']))

            # A caption can straddle a contact. Look for a contiguous patch
            # of the expected paper close to it, never expand the global palette
            # using a shade selected this way.
            clean = cv2.medianBlur(patch, 5)
            labs = cv2.cvtColor(clean.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
            delta = deltaE_ciede2000(labs, reference[None, None, :])
            compatible = cv2.erode((delta < 13).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if compatible.sum() < max(12, patch.shape[0]*patch.shape[1]*.03):
                continue
            y, x = np.indices(delta.shape)
            offset = np.hypot(x+left-center[0], y+top-center[1])
            row, col = np.unravel_index(np.argmin(np.where(compatible, delta + .45 * offset, np.inf)), delta.shape)
            # A swatch search around a displaced caption cannot distinguish
            # two identical legend colors. It must not cast a class vote.
            if any(other is not entry and np.linalg.norm(reference-paper_lab(other['color_rgb'])) < 5
                   for other in entries):
                continue
            rgb = clean[row, col].tolist()
            center = [int(col+left), int(row+top)]
        controls.append({'unit_key': entry['unit_key'], 'source_bbox': reading['bbox'],
                         'source_point': center, 'paper_rgb': rgb})
    for entry in entries:
        entry.pop('print_variants', None)
        group = samples.get(entry['unit_id'], [])
        variants = [rgb for rgb, color, pos in group if any(
            np.linalg.norm(pos-other_pos) > 60 and deltaE_ciede2000(color, other_color) <= 6.5
            for _, other_color, other_pos in group)]
        if variants:
            entry['print_variants'] = variants
    for entry, rgb, color, center, box in deferred:
        if rgb in entry.get('print_variants', []):
            controls = [c for c in controls if c['source_bbox'] != box]
            controls.append({'unit_key': entry['unit_key'], 'source_bbox': box,
                             'source_point': center, 'paper_rgb': rgb})
    return controls


def measure_legend_textures(image, entries, scale):
    signatures = []
    swatches = []
    for entry in entries:
        entry.pop('distinctive_texture', None)
        entry.pop('texture_peers', None)
        entry.pop('hollow_pattern', None)
        patch = image.crop(entry['sample_bbox'])
        size = tuple(max(3, round(n*scale)) for n in patch.size)
        swatch = np.asarray(patch.resize(size, Image.Resampling.LANCZOS))
        signatures.append([float(c.mean()) for c in print_texture(swatch)])
        swatches.append(swatch)
    lab = np.array([paper_lab(e['color_rgb']) for e in entries])
    for i, entry in enumerate(entries):
        peers = np.flatnonzero((np.arange(len(entries)) != i) & (np.linalg.norm(lab-lab[i], axis=1) < 17))
        if not len(peers):
            continue
        limits = []
        for k, floor in enumerate([.0035, .003, 2., 2.]):
            signal = signatures[i][k]
            if ('sample_median_rgb' in entry and k < 2 and
                    signal * np.prod(swatches[i].shape[:2]) < 3):
                # One counter in a printed code is not a recurring motif.
                continue
            if signal > floor and signal > 3 * max(signatures[j][k] for j in peers):
                limits.append([k, max(floor*.65, signal*(.25 if k >= 2 else .5))])
        if limits:
            entry['distinctive_texture'] = limits
            entry['texture_peers'] = [entries[j]['unit_id'] for j in peers]
            if 1 in dict(limits):
                pattern = hollow_template(swatches[i])
                if pattern:
                    entry['hollow_pattern'] = pattern


def prepare_legend(path, image, identity, options, profile_path, root, *, detect=None):
    samples = options.get('samples')
    if samples and profile_path:
        raise ValueError('یک راهنما انتخاب کنید؛ نمونه‌های روی تصویر یا فایل JSON.')
    if samples:
        entries = []
        for i, sample in enumerate(samples, 1):
            l, t, r, b = sample['box']
            entries.append({'unit_id': i, 'code_raw': sample['code'], 'description_fa': sample.get('name') or sample['code'],
                            'sample_bbox': [l * image.width, t * image.height, r * image.width, b * image.height]})
        profile = {'source': identity, 'entries': entries}
        method = 'user_swatch_selections'
    else:
        if profile_path:
            method = 'supplied_legend_profile'
        else:
            profiles = sorted((root / 'profiles').glob('*.json'))
            if detect:
                profiles.extend(sorted((root / 'profiles/v3').glob('*.json')))
            profile_path = matching_file(profiles, identity['image_sha256'], lambda d: d['source']['image_sha256'] if d.get('entries') else None)
            method = 'exact_scan_legend_profile'
        if profile_path:
            profile = read_json(profile_path)
        elif detect:
            profile = {'entries': detect(), 'source': identity, 'detected_swatches': True}
            method = 'detected_legend_swatches'
        else:
            return {'entries': [], 'source': identity}, 'unnamed_color_groups'
    profile = checked_profile(profile, path)
    colors, _ = source_palette(image, profile['entries'])
    for e, c in zip(profile['entries'], colors):
        # Derived from the current scan. Discard values copied from a
        # previous legend.json, including ones from an edited class list.
        e.pop('sample_median_rgb', None)
        e['color_rgb'] = c.tolist()
    profile['print_controls'] = calibrate_printed_fills(image, profile['entries'], profile.get('printed_codes', []))
    return profile, method


def measure_faces(ids, lab):
    medians, counts = basin_colors(ids, lab)
    if not counts[1:].all():
        raise ValueError('A traced face has no source pixels')
    medians[:, 1:] -= 128
    return medians[1:]


def assign_attributes(geology, entries, profile, context, method, face_colors=None, motifs=None,
                      plain=None, *, audit=None):
    by_id = {e['unit_id']: e for e in entries}
    by_key = {e['unit_key']: e for e in entries}
    observations = {}
    for control in profile.get('map_code_controls', []) + profile.get('print_controls', []):
        target = by_key.get(control['unit_key'])
        if context is None or not target:
            continue
        l, t, r, b = control['source_bbox']
        center = control.get('source_point', [(l+r)/2, (t+b)/2])
        point = shapely.Point(*context.pixel_to_world(*center))
        for i in geology.sindex.query(point, predicate='within'):
            if face_colors is not None and 'paper_rgb' in control:
                if deltaE_ciede2000(paper_lab(control['paper_rgb']), face_colors[i]) > 12:
                    continue
            observations.setdefault(i, set()).add(target['unit_id'])

    lab = np.array([paper_lab(e['color_rgb']) for e in entries])
    families = {e['unit_id']: {a['unit_id'] for a, distance in zip(entries, np.linalg.norm(lab - color, axis=1))
                if distance < 5 and not a.get('spectral_parent')} for e, color in zip(entries, lab)}
    distances = {}
    if face_colors is not None and method != 'unnamed_color_groups':
        for entry, reference in zip(entries, lab):
            distance = deltaE_ciede2000(face_colors, reference[None, :])
            for rgb in entry.get('print_variants', []):
                distance = np.minimum(distance, 1 + deltaE_ciede2000(face_colors, paper_lab(rgb)[None, :]))
            distances[entry['unit_id']] = distance

    # A printed caption can sit just outside a narrow patterned outcrop.
    # Associate it only with a face carrying that legend motif inside the
    # caption window. Proximity on its own is insufficient.
    if motifs and context is not None and distances:
        by_code = {entry['code_raw']: entry for entry in entries if entry.get('distinctive_texture')}
        for reading in profile.get('printed_codes', []):
            entry = by_code.get(reading['code'])
            if not entry or entry['unit_id'] not in motifs:
                continue
            k = entry['unit_id']
            l, t, r, b = reading['bbox']
            pad = (b-t) / 2
            bounds = [context.pixel_to_world(x, y) for x, y in
                      [(l-pad, t-pad), (r+pad, t-pad), (r+pad, b+pad), (l-pad, b+pad)]]
            window = shapely.Polygon(bounds)
            center = shapely.Point(*context.pixel_to_world((l+r)/2, (t+b)/2))
            ref = paper_lab(entry['color_rgb'])
            ranked = []
            for i in geology.sindex.query(window, predicate='intersects'):
                if i+1 >= len(motifs[k]) or not motifs[k][i+1]:
                    continue
                color = face_colors[i]
                # Dense black dots darken a nominally white unit. Its paper
                # retains neutral chroma, unlike adjacent colored formations.
                neutral = ref[0] > 90 and np.linalg.norm(ref[1:]) < 5
                fit = distances[k][i]
                if neutral:
                    if color[0] < 60 or np.linalg.norm(color[1:]) > 7:
                        continue
                elif not fit <= 18:
                    continue
                rank = geology.geometry.iloc[i].distance(center) / max(window.length, 1e-12)
                ranked.append((rank, fit, i))
            if ranked:
                observations.setdefault(min(ranked)[2], set()).add(k)

    best_units = None
    if distances:
        keys = np.array([k for k in distances if not by_id[k].get('spectral_parent')])
        best_units = keys[np.argmin(np.stack([distances[k] for k in keys]), axis=0)]
    records = []
    review = dict(unit_id=next(i for i in range(1, 65536) if i not in by_id),
                  unit_key='contact_review', code_raw='REVIEW',
                  description_fa='نیازمند بازبینی', color_hex='#b0aca5', color_rgb=[176, 172, 165])
    needs_review = False
    if audit:
        (predictions, strength, margin, consistent), report = audit
        report.update(strong_disagreements=0, tie_breaks=0, texture_confirmations=0)
    calibrated = audit and report.get('calibrated_classes')
    for i, uid in enumerate(geology.unit_id):
        votes = observations.get(i, set())
        best = best_units[i] if best_units is not None else uid
        if not calibrated and distances and distances[best][i] <= 5 and distances[best][i] + 3 < distances[uid][i]:
            uid = best
        patterned = set()
        for k, matches in (motifs or {}).items():
            if i+1 >= len(matches) or not matches[i+1] or k not in distances:
                continue
            peer = best == k or best in by_id[k].get('texture_peers', [])
            # Stippling can darken bright paper enough to move its nearest
            # color outside the legend family. Require neutral ink and fill.
            if not peer and 0 in dict(by_id[k].get('distinctive_texture', [])):
                ref, color = paper_lab(by_id[k]['color_rgb']), face_colors[i]
                peer = (ref[0] > 90 and np.linalg.norm(ref[1:]) < 5
                        and color[0] >= 85 and np.linalg.norm(color[1:]) < 4)
            if peer and distances[k][i] <= min(18, distances[best][i]+6):
                patterned.add(k)
        if len(votes) > 1 and len(votes & patterned) == 1:
            votes = votes & patterned
        family = set(families[uid])
        entry = by_id[uid]
        status = 'legend_match'
        if len(votes) == 1:
            entry = by_id[next(iter(votes))]
            status = 'source_code'
        elif len(votes) > 1:
            family.update(votes)
            status = 'conflicting_codes'
        elif len(patterned) == 1:
            entry = by_id[next(iter(patterned))]
            status = 'source_pattern'
        elif method == 'unnamed_color_groups':
            status = 'unnamed_color_group'
        else:
            if distances:
                primary = distances[uid][i]
                limit = min(15, 9 + entry.get('tolerance_de00', 6)) if audit else 15
                if not np.isfinite(primary) or primary > limit:
                    status = 'poor_color_match'
                    family.add(best)
                elif primary > 2:
                    # Restrict near ties to plausible fills, including repeated
                    # shades measured on this sheet.
                    family.update(k for k, d in distances.items() if d[i] <= min(primary+1.4, 9) and not by_id[k].get('spectral_parent'))
            if status == 'legend_match' and len(family) > 1:
                status = 'similar_swatches'
                if len(family) == 2 and plain:
                    patterned_units = family.intersection(plain)
                    if len(patterned_units) == 1:
                        k = next(iter(patterned_units))
                        other = next(iter(family - {k}))
                        if (other in families[k] and plain[k][i+1] and distances[other][i] <= 5
                                and not by_id[other].get('distinctive_texture')):
                            entry = by_id[other]
                            status = 'plain_fill'
        candidates = None
        if audit:
            proposed = int(predictions[i])
            if (calibrated and status == 'legend_match' and not entry.get('calibration_boxes')
                    and (proposed != uid or strength[i] < .55)):
                status = 'unconfirmed_swatch'
                family.add(best)
                if strength[i] > 0:
                    family.add(proposed)
            if ((calibrated or report.get('print_alignment')) and status == 'similar_swatches' and proposed == uid
                    and consistent[i] and margin[i] >= .2):
                status = 'texture_consensus'
                report['texture_confirmations'] += 1
            if strength[i] >= .60 and margin[i] >= .30 and proposed != entry['unit_id']:
                report['strong_disagreements'] += 1
                # Preserve observed labels and distinctive motifs. Only choose
                # between close candidates backed by the measured face color.
                if (status == 'similar_swatches' and proposed in family
                        and distances[proposed][i] <= min(8, distances[uid][i]+1.5)):
                    entry = by_id[proposed]
                    report['tie_breaks'] += 1
                elif status == 'legend_match':
                    status = 'model_disagreement'
                family.add(proposed)
        if status in ('conflicting_codes', 'poor_color_match', 'similar_swatches', 'model_disagreement', 'unconfirmed_swatch'):
            if audit:
                family.add(entry['unit_id'])
            else:
                entry = review
                needs_review = True
            candidates = ' / '.join(by_id[k].get('code_raw') or by_id[k]['unit_key'] for k in sorted(family))
        records.append({'unit_id': entry['unit_id'], 'FORMATION': entry.get('code_raw') or entry['unit_key'],
                        'description_en': entry.get('description_en'), 'description_fa': entry.get('description_fa'),
                        'color_hex': entry['color_hex'], 'review_status': status, 'candidates': candidates})
    profile['review_categories'] = [review] if needs_review else []
    return gpd.GeoDataFrame(records, geometry=geology.geometry, crs=geology.crs)


def join_matching_faces(frame):
    """Drop artificial seams left after adjoining faces resolve to one code."""
    groups = frame.groupby(['unit_id', 'candidates'], dropna=False, sort=False)
    records = []
    for _, group in groups:
        if len(group) == 1:
            records.extend(group.to_dict('records'))
            continue
        parts = shapely.get_parts(shapely.coverage_union_all(group.geometry.array))
        points = shapely.point_on_surface(group.geometry.array)
        part_ids, members = shapely.STRtree(points).query(parts, predicate='contains')
        evidence = {}
        for part, member in zip(part_ids, members):
            evidence.setdefault(part, set()).add(group.review_status.iloc[member])
        base = group.iloc[0].to_dict()
        for index, polygon in enumerate(parts):
            statuses = evidence[index]
            records.append(dict(base, geometry=polygon,
                                review_status=next(iter(statuses)) if len(statuses) == 1 else 'mixed_evidence'))
    return gpd.GeoDataFrame(records, crs=frame.crs)


def read_work_grid(path, side):
    with rasterio.open(path) as src:
        scale = min(1., side / max(src.width, src.height))
        w, h = max(1, round(src.width*scale)), max(1, round(src.height*scale))
        transform = src.transform * Affine.scale(src.width/w, src.height/h)
        valid = src.dataset_mask(out_shape=(h, w)) > 0
        crs = src.crs
    if not valid.any():
        raise ValueError('رستر هیچ پیکسل معتبری ندارد.')
    # PIL expands palette and grayscale TIFFs just as it does their legend.
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB').resize((w, h), Image.Resampling.LANCZOS)).copy()
    if not valid.all():
        _, nearest = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        rgb[~valid] = rgb[valid][nearest[~valid]-1]
    return rgb, valid, transform, crs


def remove_annotation_ink(rgb, profile, context, transform, *, audit=None):
    """Replace narrow strokes inside recognized word boxes with adjacent paper."""
    mask = np.zeros(rgb.shape[:2], np.uint8)
    if context is not None and profile.get('annotation_boxes'):
        inverse = ~transform
        for l, t, r, b in profile['annotation_boxes']:
            points = [inverse * context.pixel_to_world(x, y) for x, y in [(l,t), (r,t), (r,b), (l,b)]]
            cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 1)
    if audit is not None:
        from autogeoref.legend_audit import glyph_mask
        glyphs, contrast = glyph_mask(rgb)
    if (audit is not None or not mask.any()) and min(mask.shape) >= 300 and shutil.which('tesseract'):
        # Tesseract reads a local image stream and returns work-grid coordinates.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        data = cv2.imencode('.png', gray)[1]
        try:
            proc = subprocess.run(['tesseract', 'stdin', 'stdout', '-l', 'eng', '--psm', '11', 'tsv'],
                                  input=data.tobytes(), capture_output=True, timeout=90)
            data = proc.stdout.decode(errors='replace')
        except (OSError, subprocess.TimeoutExpired):
            data = ''
        for row in csv.DictReader(io.StringIO(data), delimiter='\t', quoting=csv.QUOTE_NONE):
            if row['level'] == '5' and float(row['conf']) >= 70 and sum(ch.isalnum() for ch in row['text']) >= 2:
                x, y, w, h = (int(row[k]) for k in ('left', 'top', 'width', 'height'))
                if audit is None or (h <= 72 and w <= 24*h):
                    mask[y:y+h, x:x+w] = 1
    if audit is None and not mask.any():
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, brush) > 24
    ink = stroke & (mask > 0)
    if audit is not None:
        ink |= glyphs
        ink |= (contrast > 28) & (cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0)
        audit['masked_stroke_pixels'] = int(ink.sum())
    return repair_overprint(rgb, ink, known_palette=bool(profile.get('entries')))


def color_fidelity(frame, rgb, valid, transform, entries):
    """Compare rendered polygon colors to independent source block medians."""
    rows, cols = (n // 9 for n in valid.shape)
    if not rows or not cols:
        return None
    # Each complete 9x9 source block contributes one sample at its center.
    # Measure after polygon simplification, without preview outlines or JPEG.
    values = rasterize(zip(frame.geometry, frame.unit_id), out_shape=(rows, cols),
                       transform=transform * Affine.scale(9), dtype='uint16')
    lookup = np.zeros((65536, 3), np.uint8)
    used = np.zeros(65536, bool)
    for entry in entries:
        lookup[entry['unit_id']] = entry['color_rgb']
        used[entry['unit_id']] = True
    inside = valid[:rows*9, :cols*9].reshape(rows, 9, cols, 9).all(axis=(1, 3))
    sample = inside & used[values]
    if not sample.any():
        return None
    source = cv2.medianBlur(rgb, 9)[4:rows*9:9, 4:cols*9:9]
    def lab(image):
        return cv2.cvtColor(image.astype(np.float32)/255, cv2.COLOR_RGB2LAB)
    error = deltaE_ciede2000(lab(source)[sample], lab(lookup[values])[sample])
    return {'method': 'CIEDE2000 vs 9x9 median scan RGB. Excludes REVIEW and incomplete blocks. Not geological accuracy.',
            'samples': int(sample.sum()), 'valid_blocks': int(inside.sum()),
            'median_delta_e00': float(np.median(error)),
            'p95_delta_e00': float(np.percentile(error, 95)),
            'fraction_above_10': float(np.mean(error > 10))}


def previews(folder, frame, rgb, transform, entries):
    scan = Image.fromarray(rgb)
    scan.thumbnail((1500, 1500))
    scan.save(folder / 'source.jpg', quality=91)
    size = (scan.height, scan.width)
    preview_grid = transform * Affine.scale(rgb.shape[1]/scan.width, rgb.shape[0]/scan.height)
    values = rasterize(zip(frame.geometry, frame.unit_id), out_shape=size, transform=preview_grid, dtype='uint16')
    colors = np.full((max(e['unit_id'] for e in entries)+1, 3), 255, np.uint8)
    for e in entries:
        colors[e['unit_id']] = e['color_rgb']
    fill = colors[values]
    lines = rasterize(((g.boundary, 1) for g in frame.geometry), out_shape=size, transform=preview_grid, dtype='uint8').astype(bool)
    fill[lines] = [61, 55, 48]
    Image.fromarray(fill).save(folder / 'formations.png')
    overlay = np.asarray(scan).copy()
    overlay[lines] = [160, 10, 106]
    Image.fromarray(overlay).save(folder / 'contacts.jpg', quality=92)
    inverse = ~transform
    faces = []
    for row in frame.itertuples():
        rings = []
        for ring in [row.geometry.exterior, *row.geometry.interiors]:
            xy = np.asarray(ring.coords)
            x, y = inverse * (xy[:, 0], xy[:, 1])
            rings.append(np.column_stack((x, y)).round(2).tolist())
        faces.append({'unit': row.unit_id, 'status': row.review_status,
                      'candidates': row.candidates if isinstance(row.candidates, str) else None, 'rings': rings})
    used = set(frame.unit_id)
    units = [{'id': e['unit_id'], 'code': e.get('code_raw') or e['unit_key'], 'color': e['color_hex'],
              'tolerance': e.get('tolerance_de00'),
              'name': e.get('description_fa') or e.get('description_en') or ''}
             for e in entries if e['unit_id'] in used]
    with (folder / 'review.json').open('w', encoding='utf-8') as stream:
        json.dump({'width': rgb.shape[1], 'height': rgb.shape[0], 'units': units, 'faces': faces},
                  stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def deliver(path, output, *, root=ROOT, options=None, profile=None, georef=None, work_side=3400, version=2):
    path, output = Path(path).resolve(), Path(output).resolve()
    options = options or {}
    if not 128 <= work_side <= 4096:
        raise ValueError('اندازهٔ تحلیل باید بین ۱۲۸ و ۴۰۹۶ پیکسل باشد.')
    if output.exists():
        raise FileExistsError('برای هر اجرا یک پوشهٔ خروجی جدید انتخاب کنید.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.contact-') as tmp:
        folder = Path(tmp) / 'delivery'
        folder.mkdir()
        identity = image_identity(path)
        print('آماده‌سازی قاب و زمین‌مرجع روی همین دستگاه', flush=True)
        with Image.open(path) as im:
            image = im.convert('RGB')
        context = prepare_reference(path, image, identity['image_sha256'], options, georef, root, folder)
        detect = None
        report = None
        if version == 3:
            from autogeoref.legend_audit import (adapt_fills, calibrate_legend, clear_fragments,
                                                 learn_legend, reconcile_narrow_contacts, score_interiors)
            from autogeoref.swatch_detection import detect_legend, legend_preview
            cv2.setNumThreads(2)
            print('بررسی نمونه‌های رنگی راهنما', flush=True)
            detect = lambda: detect_legend(image, context)
        profile, method = prepare_legend(path, image, identity, options, profile, root, detect=detect)
        rgb, valid, transform, crs = read_work_grid(folder / 'map_georeferenced.tif', work_side)
        detected = version == 3 and profile.get('detected_swatches') is True
        calibrated_classes = 0
        if profile['entries']:
            if context is not None:
                corners = np.array([context.corners[k] for k in ('TL', 'TR', 'BR', 'BL')])
                scale = rgb.shape[1] / np.linalg.norm(corners[1]-corners[0])
            else:
                scale = rgb.shape[1] / image.width
            alignment = None
            calibrated = 0
            if detected:
                from autogeoref.print_alignment import align_print
                alignment = align_print(image, rgb, valid, profile['entries'])
                if alignment:
                    adapt_fills(rgb, valid, profile['entries'], residual=True)
                    calibrated = sum(e['color_rgb'] != e['swatch_rgb'] for e in profile['entries'])
                else:
                    calibrated = adapt_fills(rgb, valid, profile['entries'])
            if version == 3:
                calibrated_classes = calibrate_legend(image, profile['entries'])
            if not calibrated_classes:
                measure_legend_textures(image, profile['entries'], scale)
            if version == 3:
                print(f'آموزش مدل محلی با {len(profile["entries"])} نمونهٔ راهنما', flush=True)
                legend_preview(image, profile['entries'], folder / 'swatches.png')
                model, report = learn_legend(image, profile['entries'], scale)
                report['adjusted_fills'] = calibrated
                report['print_alignment'] = alignment
                report['calibrated_classes'] = calibrated_classes
        paper = remove_annotation_ink(rgb, profile, context, transform, audit=report)
        textures = print_texture(paper) if any(e.get('distinctive_texture') for e in profile['entries']) else None
        del image
        print('ردیابی تماس‌ها و تطبیق رنگ داخل ناحیه‌ها', flush=True)
        # Existing caption-calibrated profiles compare replicated ink in
        # uncompressed Lab. Preserve their distance scale and motif rules.
        has_captions = bool(profile.get('printed_codes') or profile.get('map_code_controls'))
        adaptive = version == 3 and (not has_captions or bool(calibrated_classes))
        labels, entries, segmentation, lab = trace_units(
            paper, profile['entries'], None if valid.all() else valid, textures, detected=detected,
            learner=(model, rgb) if adaptive else None, adaptive=adaptive)
        if version == 3:
            segmentation['contact_fragments_removed'] = clear_fragments(labels, lab, entries if alignment else None)
            if calibrated_classes:
                segmentation['narrow_contacts_reconciled'] = reconcile_narrow_contacts(labels, lab, rgb, model)
        for e in entries:
            e['color_hex'] = '#%02x%02x%02x' % tuple(e['color_rgb'])
        frame, face_ids = vector_faces(labels, transform, crs, return_ids=True)
        face_colors = measure_faces(face_ids, lab)
        del lab
        motifs = texture_evidence(face_ids, textures, entries, faces=True) if textures is not None else {}
        plain = match_hollow_patterns(rgb, face_ids, entries, motifs)
        audit = None
        if version == 3:
            print('ارزیابی رنگ و بافت با شبکهٔ عصبی و مدل راهنمای همین نقشه', flush=True)
            audit = score_interiors(model, rgb if calibrated_classes or alignment else paper, face_ids, report), report
        frame = assign_attributes(frame, entries, profile, context, method, face_colors, motifs, plain, audit=audit)
        frame = join_matching_faces(frame)
        del textures, face_ids, labels, paper
        display_entries = entries + profile['review_categories']
        expected_area = int(valid.sum()) * abs(transform.determinant)
        pending = frame.unit_id.isin([entry['unit_id'] for entry in profile['review_categories']])
        if version == 3:
            if not set(frame.unit_id).issubset(e['unit_id'] for e in entries):
                raise ValueError('یک کلاس خارج از راهنما پیدا شد.')
            pending = frame.candidates.notna()
        review_area = float(shapely.area(frame.geometry.array[pending]).sum())
        qa = {'source_sha256': identity['image_sha256'], 'legend_method': method, 'georeference': read_json(folder/'georeference.json').get('validation', 'embedded_geotiff'),
              'work_size': [rgb.shape[1], rgb.shape[0]], 'segmentation': segmentation, 'polygons': len(frame),
              'review_polygons': int(pending.sum()), 'review_fraction_grid_area': review_area / expected_area,
              'color_fidelity': color_fidelity(frame, rgb, valid, transform, entries),
              'interior_rings': int(shapely.get_num_interior_rings(frame.geometry.array).sum()), 'unit_status': frame.review_status.value_counts().to_dict(),
              'accuracy_scope': 'Topology checked after GIS readback. Geological accuracy requires independent reference data.'}
        if version == 3:
            qa.update(legend_classes=len(entries), used_classes=int(frame.unit_id.nunique()),
                      detected_swatches=detected, local_model=report)
        print('ذخیرهٔ شیپ‌فایل و بررسی دوبارهٔ هندسه‌ها', flush=True)
        result = export_gis({'geology': frame}, display_entries, [{'unit_id': e['unit_id'], 'color_hex': e['color_hex']} for e in display_entries], folder, qa)
        for key, file in [('gpkg', result['geopackage']), ('shapefile', result['shapefiles']['geology'])]:
            restored = gpd.read_file(file, layer='geology' if key == 'gpkg' else None)
            pieces = shapely.get_parts(restored.geometry.array)
            area = float(shapely.area(pieces).sum())
            if (not restored.geometry.is_valid.all() or not shapely.coverage_is_valid(pieces) or not np.isclose(area, expected_area, rtol=1e-8, atol=0)
                    or int(shapely.get_num_interior_rings(pieces).sum()) != qa['interior_rings'] or not np.array_equal(restored.unit_id, frame.unit_id)):
                raise ValueError('بررسی سطح پوشش یا حفره‌های خروجی ناموفق بود: ' + key)
            # Area and ring counts alone cannot detect a displaced hole.
            footprint = rasterize(restored.geometry, out_shape=valid.shape, transform=transform, dtype='uint8')
            if not np.array_equal(footprint, valid):
                raise ValueError('محدودهٔ خروجی با پیکسل‌های معتبر نقشه یکسان نیست: ' + key)
            qa[key + '_footprint_matches_grid'] = True
            qa[key + '_coverage_valid'] = True
        write_json(folder / 'quality.json', qa)
        profile['entries'] = entries
        write_json(folder / 'legend.json', profile)
        write_project(folder, frame, display_entries)
        rgb[~valid] = 255
        previews(folder, frame, rgb, transform, display_entries)
        if (folder / 'ocr').exists():
            # Keep the actual corner evidence in georeference.json; scratch OCR
            # crops may include hundreds of intermediate files.
            shutil.rmtree(folder / 'ocr')
        with zipfile.ZipFile(folder / 'map.zip', 'x', zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for file in sorted(folder.rglob('*')):
                if file.is_file() and file.name != 'map.zip':
                    archive.write(file, file.relative_to(folder))
        with zipfile.ZipFile(folder / 'map.zip') as archive:
            if archive.testzip():
                raise ValueError('ZIP checksum failure')
        folder.rename(output)
    return output / 'map.zip'


def main(version=2):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--options', type=Path)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--georef', type=Path)
    parser.add_argument('--work-side', type=int, default=3400)
    args = parser.parse_args()
    try:
        print(deliver(args.map, args.output, root=args.root, profile=args.profile, georef=args.georef,
                      options=read_json(args.options) if args.options else {}, work_side=args.work_side, version=version), flush=True)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
