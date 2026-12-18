"""Per-sheet trees and a reusable neural model for matching legend patches."""
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.ensemble import ExtraTreesClassifier
from skimage.color import deltaE_ciede2000

from .patch_matcher import LAYERS, WEIGHTS, PatchMatcher, descriptor


@dataclass
class SheetModel:
    trees: ExtraTreesClassifier
    network: PatchMatcher
    references: np.ndarray
    calibrated: bool
    screen: np.ndarray | None = None

    @property
    def window(self):
        return 17 if self.calibrated else 9

    def votes(self, features):
        tree = self.trees.predict_proba(features)
        neural = self.network.predict(descriptor(features[:, :LAYERS[0]]), self.references)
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
    # Relative contrast at several lags distinguishes dots from stripes
    # even when both were printed on the same paper with the same ink.
    light = lab[..., 0]
    norm = np.maximum(2., tones[2, :, 0]-tones[0, :, 0])
    for lag in (1, 2, 3, 5):
        for plane in (light, light.transpose(0, 2, 1)):
            texture.append(np.abs(plane[:, lag:]-plane[:, :-lag]).mean(axis=(1, 2))/norm)
    for plane in (light, light[:, :, ::-1]):
        texture.append(np.abs(plane[:, 2:, 2:]-plane[:, :-2, :-2]).mean(axis=(1, 2))/norm)
    return np.column_stack([*tones, *texture]).astype(np.float32)


def _windows(rgb, size=9):
    pad = size//2
    padded = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1)).transpose(0, 1, 3, 4, 2)


def _sheet_features(patches):
    if patches.shape[1] == 9:
        return _features(patches)
    # Compare repeated ink at larger offsets, independently of base tone.
    # Remove low frequency shading and clip contrast so a road crossing
    # the patch cannot dominate the finer periodic screen.
    core = _features(patches[:, 4:-4, 4:-4])
    gray = cv2.cvtColor(patches.reshape(-1, 17, 3).astype(np.uint8),
                        cv2.COLOR_RGB2GRAY).reshape(-1, 17, 17).astype(np.float32)
    signal = gray - ndimage.uniform_filter(gray, (1, 5, 5))
    spread = np.maximum(3, np.mean(np.abs(signal), axis=(1, 2), keepdims=True))
    signal = np.clip(signal/spread, -2, 2)
    texture = [spread.ravel()]
    for plane in (signal, signal.transpose(0, 2, 1)):
        for lag in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            texture.append((plane[:, lag:]*plane[:, :-lag]).mean(axis=(1, 2)))
    for plane in (signal, signal[:, :, ::-1]):
        for dy, dx in ((1, 1), (2, 2), (3, 3), (3, 5), (5, 3), (4, 4), (5, 5)):
            texture.append((plane[:, dy:, dx:]*plane[:, :-dy, :-dx]).mean(axis=(1, 2)))
    return np.column_stack([core, *texture])


def calibrate_legend(image, entries):
    """Measure print variation in original scan pixels, never in output polygons."""
    for e in entries:
        boxes = e.get('calibration_boxes', [])
        if not isinstance(boxes, list) or len(boxes) > 32:
            raise ValueError('نمونه‌های کالیبراسیون راهنما معتبر نیستند.')
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box)
                    or not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height)
                    or max(box[2]-box[0], box[3]-box[1]) > 512):
                raise ValueError('مختصات نمونهٔ کالیبراسیون معتبر نیست.')
        if boxes:
            fills = [np.median(np.asarray(image.crop(box)), axis=(0, 1)) for box in boxes]
            e['swatch_rgb'] = e['color_rgb']
            e['color_rgb'] = np.median(fills, axis=0).round().astype(int).tolist()
            e['print_variants'] = np.rint(fills).astype(int).tolist()

    palette = cv2.cvtColor(np.float32([[e['color_rgb'] for e in entries]])/255, cv2.COLOR_RGB2LAB)[0]
    gaps = deltaE_ciede2000(palette[:, None], palette[None])
    np.fill_diagonal(gaps, np.inf)
    for e, anchor, row in zip(entries, palette, gaps):
        samples = []
        for patches in reference_patches(image, e, 1., 12):
            samples.append(_features(patches)[:, 3:6])
        noise = np.percentile(deltaE_ciede2000(np.concatenate(samples), anchor[None]), 80)
        # A dead band for small ink/scan variations. Keep disjoint bands for
        # close colors. At coincident colors the texture must break the tie.
        radius = min(np.clip(noise+1., 2., 8.), .42*row.min())
        e['tolerance_de00'] = round(float(radius), 3)
    return sum(bool(e.get('calibration_boxes')) for e in entries)


def reference_patches(image, entry, scale, limit, window=9):
    """Sample interiors of verified prints without using location as a feature."""
    for box in entry.get('calibration_boxes') or [entry['sample_bbox']]:
        crop = image.crop(box)
        size = tuple(max(9, min(512, round(d*scale))) for d in crop.size)
        patch = np.asarray(crop.resize(size, Image.Resampling.LANCZOS))
        if 'sample_median_rgb' in entry and not entry.get('calibration_boxes'):
            from .print_alignment import sample_paper
            shift = np.asarray(entry['color_rgb']) - entry['sample_median_rgb']
            patch = np.clip(sample_paper(patch) + shift, 0, 255).astype(np.uint8)
        grid = _windows(patch, window)
        xs, ys = (np.linspace(4, n-5, min(limit, n-8), dtype=int) for n in size)
        yield grid[np.ix_(ys, xs)].reshape(-1, window, window, 3)


def learn_legend(image, entries, scale):
    features, targets, signatures = [], [], {}
    screens = {}
    calibrated = any(e.get('calibration_boxes') for e in entries)
    window = 17 if calibrated else 9
    for e in entries:
        if e.get('spectral_parent'):
            continue
        references = [np.median(descriptor(_features(p)), axis=0)
                      for p in reference_patches(image, e, scale, 24)]
        signatures[e['unit_id']] = np.median(references, axis=0)
        patches = np.concatenate(list(reference_patches(image, e, scale, 10, window)))
        if window == 9 and 'sample_median_rgb' in e:
            from .print_alignment import ink_signature
            screens[e['unit_id']] = np.median(ink_signature(patches), axis=0)
        for gain in (.965, 1., 1.035):
            features.append(_sheet_features(np.clip(patches*gain, 0, 255)))
            targets.extend([e['unit_id']] * len(patches))
        if calibrated:
            # Rectification resamples the scan at fractional pixel offsets.
            for dx, dy in ((.5, 0), (0, .5), (.5, .5), (.25, .25)):
                blend = patches.astype(np.float32)
                blend = (1-dx)*blend + dx*np.roll(blend, 1, axis=2)
                blend = (1-dy)*blend + dy*np.roll(blend, 1, axis=1)
                # Replicate the first valid line instead of wrapping a seam.
                blend[:, 0] = blend[:, 1]
                blend[:, :, 0] = blend[:, :, 1]
                features.append(_sheet_features(blend))
                targets.extend([e['unit_id']] * len(blend))
    model = ExtraTreesClassifier(n_estimators=96, max_depth=20, min_samples_leaf=2,
                                 class_weight='balanced', random_state=42, n_jobs=1)
    model.fit(np.concatenate(features), targets)
    sheet = SheetModel(model, PatchMatcher(), np.stack([signatures[k] for k in model.classes_]), calibrated)
    if len(screens) == len(model.classes_):
        sheet.screen = np.float32([screens[k] for k in model.classes_])
    return sheet, dict(model='ExtraTreesClassifier + MLP', trees=model.n_estimators,
                       network=WEIGHTS.stem, network_weight=.35,
                       weights_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                       training_patches=len(targets), trained_classes=len(model.classes_), tree_window=window,
                       scope='Combined interior votes before dissolving. Not calibrated accuracy.')


def score_basins(model, rgb, basins, edge, entries, costs):
    """Use local texture before the boundary optimizer can erase similar units."""
    windows = _windows(rgb, model.window)
    # Keep one quiet location per basin plus a sparse uniform sample.
    # Only use information inside this sheet, irrespective of class order.
    calibrated = model.calibrated
    step = max(5 if calibrated else 9, max(basins.shape)//500)
    peaks = np.array(ndimage.minimum_position(edge, basins, np.arange(1, len(costs))))
    y, x = np.where(edge[::step, ::step] < 13)
    points = np.vstack((peaks, np.column_stack((y, x))*step))
    totals = np.zeros_like(costs)
    if model.screen is not None:
        from .print_alignment import ink_signature, screen_cost
        signature = np.zeros((len(costs), model.screen.shape[1]), np.float32)
    order = model.trees.classes_.searchsorted([e['unit_id'] for e in entries])
    for start in range(0, len(points), 2048):
        xy = tuple(points[start:start+2048].T)
        patches = windows[xy]
        features = _sheet_features(patches)
        if model.screen is not None:
            np.add.at(signature, basins[xy], ink_signature(patches))
        tree = model.trees.predict_proba(features)
        np.add.at(totals, basins[xy], tree[:, order])
    counts = np.maximum(1, totals.sum(axis=1, keepdims=True))
    totals /= counts
    if model.screen is not None:
        # A single patch may hit a road or a caption. Require a repeated
        # texture before it can affect the decision for an entire region.
        for start in range(0, len(costs), 2048):
            batch = slice(start, start+2048)
            activity = screen_cost(signature[batch]/counts[batch], model.screen[order])
            costs[batch] += activity * np.clip((counts[batch]-1)/4, 0, 1)
    # A distant unit cannot win on texture alone. Weak votes matter less
    # than a stable contact shared with a well-supported neighbor.
    best = costs.min(axis=1, keepdims=True)
    allowed = (costs <= best+(9 if calibrated else 3)) & (costs <= 16)
    totals[~allowed] = 0
    if calibrated:
        # A unit on the printed key is not necessarily exposed on this
        # sheet. When a measured print is also plausible, require local
        # texture support before choosing a swatch-only interpretation.
        measured = np.array([bool(e.get('calibration_boxes')) for e in entries])
        supported = np.any(allowed[:, measured], axis=1)
        for i in np.flatnonzero(~measured):
            weak = supported & (totals[:, i] < .4)
            costs[weak, i] += 6
    costs -= (28 if calibrated else 5)*totals
    return len(points)


def score_interiors(model, rgb, ids, report):
    # Evaluate a bounded sample of interior patches. Do not vote across
    # contacts on very narrow beds, or from NoData pixels.
    n = int(ids.max())
    brush = np.ones((3, 3), np.uint8)
    values = ids.astype(np.float32)
    core = (cv2.dilate(values, brush) == cv2.erode(values, brush)) & (ids != 0)
    depth = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_C, 3)
    peaks = np.array(ndimage.maximum_position(depth, labels=ids, index=np.arange(1, n+1)))
    radius = model.window//2
    stride = max(11, model.window)
    peaks = peaks[depth[tuple(peaks.T)] >= radius]
    y, x = np.where(depth[stride//2::stride, stride//2::stride] >= radius)
    grid = np.column_stack((y, x))*stride+stride//2
    if model.calibrated or model.screen is not None:
        # Count independent patches. Do not double-count the deepest point
        # when this face already has a representative in the regular grid.
        peaks = peaks[~np.isin(ids[tuple(peaks.T)], ids[tuple(grid.T)])]
    points = np.vstack((peaks, grid))
    totals = np.zeros((n, len(model.trees.classes_)), dtype=np.float32)
    trees_only = np.zeros_like(totals)
    agreement = np.zeros_like(totals)
    windows = _windows(rgb, model.window)
    for start in range(0, len(points), 2048):
        xy = tuple(points[start:start+2048].T)
        votes, tree = model.votes(_sheet_features(windows[xy]))
        np.add.at(trees_only, ids[xy]-1, tree)
        np.add.at(totals, ids[xy]-1, votes)
        winner = votes.argmax(axis=1)
        np.add.at(agreement, (ids[xy]-1, winner), winner == tree.argmax(axis=1))
    counts = np.bincount(ids[tuple(points.T)], minlength=n+1)[1:]
    totals /= np.maximum(counts[:, None], 1)
    first = totals.max(axis=1)
    second = np.partition(totals, -2, axis=1)[:, -2] if totals.shape[1] > 1 else np.zeros(n)
    report.update(faces=n, evaluated_faces=int((counts > 0).sum()), interior_patches=len(points))
    winners = totals.argmax(axis=1)
    report['changed_face_votes'] = int(np.count_nonzero(winners != trees_only.argmax(axis=1)))
    consistent = (counts >= 8) & (agreement[np.arange(n), winners] >= .8*counts)
    return model.trees.classes_[winners], first, first-second, consistent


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


def adapt_fills(rgb, valid, entries, *, residual=False):
    """Estimate scan drift from flat map interiors, anchored to each swatch."""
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
    gaps = deltaE_ciede2000(reference[:, None], reference[None])
    np.fill_diagonal(gaps, np.inf)
    for _ in range(3):
        current = cv2.cvtColor(colors[None]/255, cv2.COLOR_RGB2LAB)[0]
        distances = np.stack([deltaE_ciede2000(samples, c[None]) for c in current])
        labels = distances.argmin(axis=0)
        for k in range(len(reference)):
            selected = (labels == k) & (distances[k] < (10 if residual else 18))
            if selected.sum() < 24:
                continue
            median = np.median(data[selected], axis=0).astype(np.float32)
            if residual and np.linalg.norm(median-anchors[k]) > 24:
                continue
            lab = cv2.cvtColor(median[None, None]/255, cv2.COLOR_RGB2LAB)[0, 0]
            drift = deltaE_ciede2000(reference, lab[None])
            # A common print cast can move both swatches farther than their
            # separation. Permit drift away from peers, never into a peer.
            separation = deltaE_ciede2000(current, lab[None])
            separation[k] = np.inf
            if (drift.argmin() == k and drift[k] <= (8 if residual else 15) and gaps[k].min() > 0
                    and np.all(separation >= np.minimum(.58*gaps[k], 15))):
                colors[k] = .15*anchors[k] + .85*median
    if residual:
        from .print_alignment import preserve_separation
        colors = preserve_separation(anchors, colors)
    for e, value in zip(entries, colors):
        if not residual:
            e['swatch_rgb'] = e['color_rgb']
        e['color_rgb'] = value.round().astype(int).tolist()
    return sum(e['swatch_rgb'] != e['color_rgb'] for e in entries)


def reconcile_narrow_contacts(labels, lab, rgb, model):
    """Recheck strips too narrow for the full texture window with the 9px MLP."""
    from skimage.measure import label

    components = label(labels, connectivity=1)
    sizes = np.bincount(components.ravel())
    windows = ndimage.find_objects(components)
    patches = _windows(rgb)
    brush = np.ones((3, 3), np.uint8)
    changes = []
    for i, (rows, cols) in enumerate(windows, 1):
        if sizes[i] < 81 or min(rows.stop-rows.start, cols.stop-cols.start) < 9:
            continue
        region = np.s_[max(0, rows.start-1):rows.stop+1, max(0, cols.start-1):cols.stop+1]
        inside = (components[region] == i).astype(np.uint8)
        depth = cv2.distanceTransform(inside, cv2.DIST_C, 3)
        if depth.max() > model.window//2:
            continue
        y, x = np.where(depth >= 5)
        if len(y) < 16:
            continue
        rim = cv2.dilate(inside, brush) > inside
        adjacent = components[region][rim]
        if not len(adjacent):
            continue
        neighbor = np.bincount(adjacent).argmax()
        if (not neighbor or sizes[neighbor] < 3*sizes[i]
                or np.count_nonzero(adjacent == neighbor) < .5*len(adjacent)):
            continue
        bank = components[region] == neighbor
        unit = labels[region][bank][0]
        original = labels[region][y[0], x[0]]
        if unit == original:
            continue
        sample = np.linspace(0, len(y)-1, min(len(y), 96), dtype=int)
        features = _features(patches[region][y[sample], x[sample]])
        votes = model.network.predict(descriptor(features), model.references)
        winner = model.trees.classes_.searchsorted(unit)
        if (votes[:, winner].mean() < .4 or (votes.argmax(axis=1) == winner).mean() < .65):
            continue
        # Compare actual paper on both banks. Preserve a thin bed when the
        # source supports a color step, even if its texture vote is weak.
        local = cv2.dilate(inside, np.ones((11, 11), np.uint8)).astype(bool) & bank
        tones = lab[region]
        pair = np.array([np.median(tones[local], axis=0), np.median(tones[inside > 0], axis=0)])
        pair = pair * [100/255, 1, 1] - [0, 128, 128]
        if np.linalg.norm(pair[0]-pair[1]) > 6:
            continue
        refs = model.references[model.trees.classes_.searchsorted([unit, original]), :3]
        error = deltaE_ciede2000(pair[:, None], refs[None])
        if (error.diagonal()+.5 < error[::-1].diagonal()).all():
            continue
        changes.append((i, unit))
    for i, unit in changes:
        region = windows[i-1]
        labels[region][components[region] == i] = unit
    return len(changes)


def clear_fragments(labels, lab, entries=None):
    """Remove sub-stroke slivers along contacts, keeping isolated outcrops."""
    from skimage.measure import label

    components = label(labels, connectivity=1)
    sizes = np.bincount(components.ravel())
    windows = ndimage.find_objects(components)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    if entries:
        palette = np.zeros((max(e['unit_id'] for e in entries)+1, 3), np.float32)
        colors = np.float32([[e['color_rgb'] for e in entries]])
        palette[[e['unit_id'] for e in entries]] = cv2.cvtColor(colors/255, cv2.COLOR_RGB2LAB)[0]
    removed = 0
    limit = 81 if entries else 9
    for i in np.flatnonzero((sizes > 0) & (sizes <= limit)):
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
        candidates = others[sizes[others] > max(9, sizes[i])]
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
        if sizes[i] > 9:
            # At a junction, ink blending can form a narrow third color.
            # Preserve a bed with coherent interior support, even if tiny.
            if distance > 10 or np.max(sizes[candidates]) < 4*sizes[i]:
                continue
            pixels = paper[inside].astype(np.float32)
            pixels[:, 0] *= 100/255
            pixels[:, 1:] -= 128
            current = labels[window][inside][0]
            own = np.linalg.norm(pixels - palette[current], axis=1)
            other = np.linalg.norm(pixels - palette[unit], axis=1)
            if np.count_nonzero(own+.5 < other) >= max(3, .2*sizes[i]):
                continue
            if np.median(other) > 10 or np.median(other)+1 >= np.median(own):
                continue
        if distance <= 12 or (sizes[i] <= 3 and len(options) >= 2):
            labels[window][inside] = unit
            removed += 1
    return removed
