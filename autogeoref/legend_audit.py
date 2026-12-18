"""Per-sheet trees and a reusable neural model for matching legend patches."""
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.ensemble import ExtraTreesClassifier

from .patch_matcher import WEIGHTS, PatchMatcher, descriptor


@dataclass
class SheetModel:
    trees: ExtraTreesClassifier
    network: PatchMatcher
    references: np.ndarray

    def votes(self, features):
        tree = self.trees.predict_proba(features)
        neural = self.network.predict(descriptor(features), self.references)
        # Keep the sheet-specific vote primary, particularly when a rare
        # texture was absent from the external training sheet.
        return .65*tree + .35*neural, tree


def _features(pixels):
    # A patch can contain text. Percentiles preserve paper shades without
    # letting one dark stroke control the vote. Gradients capture hatching.
    lab = cv2.cvtColor(pixels.reshape(-1, 9, 3).astype(np.float32)/255,
                       cv2.COLOR_RGB2LAB).reshape(-1, 9, 9, 3)
    tones = np.percentile(lab, [25, 50, 75], axis=(1, 2))
    texture = [np.abs(np.diff(lab, axis=axis)).mean(axis=(1, 2)) for axis in (1, 2)]
    return np.column_stack([*tones, *texture]).astype(np.float32)


def _windows(rgb):
    padded = np.pad(rgb, ((4, 4), (4, 4), (0, 0)), mode='edge')
    return np.lib.stride_tricks.sliding_window_view(padded, (9, 9), axis=(0, 1)).transpose(0, 1, 3, 4, 2)


def learn_legend(image, entries, scale):
    features, targets, signatures = [], [], {}
    for e in entries:
        if e.get('spectral_parent'):
            continue
        crop = image.crop(e['sample_bbox'])
        size = tuple(max(9, min(512, round(d*scale))) for d in crop.size)
        grid = _windows(np.asarray(crop.resize(size, Image.Resampling.LANCZOS)))
        # Sample at most 32x32 reference locations even for user-drawn boxes.
        sx, sy = (np.unique(np.linspace(4, n-5, min(32, n-8), dtype=int)) for n in size)
        reference = grid[np.ix_(sy, sx)].reshape(-1, 9, 9, 3)
        signatures[e['unit_id']] = np.median(descriptor(_features(reference)), axis=0)
        xs, ys = (np.unique(np.linspace(4, n-5, 9, dtype=int)) for n in size)
        patches = grid[np.ix_(ys, xs)].reshape(-1, 9, 9, 3)
        for gain in (.965, 1., 1.035):
            features.append(_features(np.clip(patches*gain, 0, 255)))
            targets.extend([e['unit_id']] * len(patches))
    model = ExtraTreesClassifier(n_estimators=64, max_depth=16, min_samples_leaf=2,
                                 class_weight='balanced', random_state=42, n_jobs=1)
    model.fit(np.concatenate(features), targets)
    sheet = SheetModel(model, PatchMatcher(), np.stack([signatures[k] for k in model.classes_]))
    return sheet, dict(model='ExtraTreesClassifier + MLP', trees=model.n_estimators,
                       network=WEIGHTS.stem, network_weight=.35,
                       weights_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                       training_patches=len(targets), trained_classes=len(model.classes_),
                       scope='Combined interior votes before dissolving. Not calibrated accuracy.')


def score_interiors(model, rgb, ids, report):
    # Evaluate a bounded sample of interior patches. Do not vote across
    # contacts on very narrow beds, or from NoData pixels.
    n = int(ids.max())
    brush = np.ones((3, 3), np.uint8)
    values = ids.astype(np.float32)
    core = (cv2.dilate(values, brush) == cv2.erode(values, brush)) & (ids != 0)
    depth = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_C, 3)
    peaks = np.array(ndimage.maximum_position(depth, labels=ids, index=np.arange(1, n+1)))
    peaks = peaks[depth[tuple(peaks.T)] >= 4]
    y, x = np.where(depth[5::11, 5::11] >= 4)
    points = np.vstack((peaks, np.column_stack((y, x))*11+5))
    totals = np.zeros((n, len(model.trees.classes_)), dtype=np.float32)
    trees_only = np.zeros_like(totals)
    windows = _windows(rgb)
    for start in range(0, len(points), 2048):
        xy = tuple(points[start:start+2048].T)
        votes, tree = model.votes(_features(windows[xy]))
        np.add.at(trees_only, ids[xy]-1, tree)
        np.add.at(totals, ids[xy]-1, votes)
    counts = totals.sum(axis=1)
    totals /= np.maximum(counts[:, None], 1)
    first = totals.max(axis=1)
    second = np.partition(totals, -2, axis=1)[:, -2] if totals.shape[1] > 1 else np.zeros(n)
    report.update(faces=n, evaluated_faces=int((counts > 0).sum()), interior_patches=len(points))
    winners = totals.argmax(axis=1)
    report['changed_face_votes'] = int(np.count_nonzero(winners != trees_only.argmax(axis=1)))
    return model.trees.classes_[winners], first, first-second


def glyph_mask(rgb):
    """Find groups of small aligned strokes, including non-Latin captions."""
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    # A colored label can have the same luminance as the background.
    # Measure narrow bright and dark strokes in all three channels.
    contrast = np.zeros(rgb.shape[:2], np.uint8)
    mask = np.zeros_like(contrast)
    for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
        signal = cv2.morphologyEx(rgb, op, brush).max(axis=2)
        contrast = np.maximum(contrast, signal)
        strokes = (signal > 45).astype(np.uint8)
        mask |= _glyph_rows(strokes, signal)
    return mask.astype(bool), contrast


def _glyph_rows(strokes, signal=None):
    mask = np.zeros_like(strokes)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strokes)
    x, y, w, h, area = stats.T
    selected = ((h >= 5) & (h <= 46) & (w >= 2) & (w <= 2.4*h)
                & (area >= .10*w*h) & (area <= .85*w*h))
    selected[0] = False
    # Similar-sized glyphs must share a baseline and have short gaps.
    for low, high in ((5, 11), (8, 18), (14, 30), (23, 46)):
        eligible = selected & (h >= low) & (h <= high)
        components = eligible[labels].astype(np.uint8)
        lines = cv2.dilate(components, np.ones((3, low+5), np.uint8))
        _, groups, boxes, _ = cv2.connectedComponentsWithStats(lines)
        ids = np.flatnonzero(eligible)
        if not len(ids):
            continue
        group = groups[y[ids]+h[ids]//2, x[ids]+w[ids]//2]
        count = np.bincount(group, minlength=len(boxes))
        _, _, width, height, _ = boxes.T
        words = (count >= (3 if low <= 8 else 2)) & (width >= 1.45*height) & (height <= 1.6*high) & (width <= high*18)
        words[0] = False
        # Include punctuation and disconnected dots only next to a
        # detected word. Restrict the extension to small components.
        hits = components & words[groups]
        near = cv2.dilate(hits, np.ones((5, 2*low+1), np.uint8))
        extra = (h <= high) & (w < high*1.6) & (area < high*high)
        extra[0] = False
        touched = np.bincount(labels[near > 0], minlength=len(extra)) > 0
        mask |= hits | (extra & touched)[labels]
    if signal is not None:
        # Antialiasing can bridge glyphs. Recheck joined character-sized
        # components at higher contrast, without masking nearby symbols.
        joined = (h >= 15) & (h <= 46) & (w >= 1.4*h) & (w <= 3.5*h)
        joined &= (area > .15*w*h) & (area < .8*w*h)
        joined[0] = False
        for i in np.flatnonzero(joined):
            region = np.s_[y[i]:y[i]+h[i], x[i]:x[i]+w[i]]
            inside = labels[region] == i
            if not mask[region][inside].any() and _glyph_rows(((signal[region] > 55) & inside).astype(np.uint8)).any():
                mask[region] |= inside
    return mask


def adapt_fills(rgb, valid, entries):
    """Estimate scan drift from flat map interiors, anchored to each swatch."""
    from skimage.color import deltaE_ciede2000

    # Ignore high-contrast contacts and invalid margins. A bounded sample
    # keeps fitting independent of page resolution.
    step = max(5, max(valid.shape)//180)
    grid = np.s_[step//2::step, step//2::step]
    cells = cv2.medianBlur(rgb, 7)
    gray = cv2.cvtColor(cells, cv2.COLOR_RGB2GRAY)
    window = np.ones((7, 7), np.uint8)
    quiet = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, window)[grid] < 14
    usable = cv2.erode(valid.astype(np.uint8), window)[grid] > 0
    data = cells[grid][quiet & usable]
    if not len(data):
        return 0
    samples = cv2.cvtColor(data[None].astype(np.float32)/255, cv2.COLOR_RGB2LAB)[0]
    anchors = np.float32([e['color_rgb'] for e in entries])
    colors = anchors.copy()
    reference = cv2.cvtColor(anchors[None]/255, cv2.COLOR_RGB2LAB)[0]
    for _ in range(3):
        current = cv2.cvtColor(colors[None]/255, cv2.COLOR_RGB2LAB)[0]
        distances = np.stack([deltaE_ciede2000(samples, c[None]) for c in current])
        labels = distances.argmin(axis=0)
        for k in range(len(reference)):
            selected = (labels == k) & (distances[k] < 18)
            if selected.sum() < 24:
                continue
            median = np.median(data[selected], axis=0).astype(np.float32)
            lab = cv2.cvtColor(median[None, None]/255, cv2.COLOR_RGB2LAB)[0, 0]
            drift = deltaE_ciede2000(reference, lab[None])
            if drift.argmin() == k and drift[k] <= 15:
                colors[k] = .15*anchors[k] + .85*median
    for e, value in zip(entries, colors):
        e['swatch_rgb'] = e['color_rgb']
        e['color_rgb'] = value.round().astype(int).tolist()
    return sum(e['swatch_rgb'] != e['color_rgb'] for e in entries)


def clear_fragments(labels, lab):
    """Remove sub-stroke slivers along contacts, keeping isolated outcrops."""
    from skimage.measure import label

    components = label(labels, connectivity=1)
    sizes = np.bincount(components.ravel())
    windows = ndimage.find_objects(components)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    removed = 0
    for i in np.flatnonzero((sizes > 0) & (sizes <= 9)):
        if not i:
            continue
        rows, cols = windows[i-1]
        if (not rows.start or not cols.start or rows.stop == len(labels) or cols.stop == labels.shape[1]):
            continue
        window = np.s_[rows.start-1:rows.stop+1, cols.start-1:cols.stop+1]
        inside = components[window] == i
        rim = cv2.dilate(inside.astype(np.uint8), cross).astype(bool) & ~inside
        others = components[window][rim]
        if not others.all():
            continue
        # A detached pixel is often a diagonal continuation of a real
        # boundary. Only merge into larger, directly adjacent regions.
        candidates = others[sizes[others] > 9]
        if not len(candidates):
            continue
        paper = lab[window]
        colors = np.median(paper[inside], axis=0)
        options = []
        for j in np.unique(candidates):
            border = rim & (components[window] == j)
            difference = (np.median(paper[border], axis=0)-colors)*[100/255, 1, 1]
            options.append((np.linalg.norm(difference), -border.sum(), labels[window][border][0]))
        distance, _, unit = min(options)
        if distance <= 12 or (sizes[i] <= 3 and len(options) >= 2):
            labels[window][inside] = unit
            removed += 1
    return removed
