"""Estimate a shared print shift between the marginal key and the map.

Use only representative colors, without file names, map coordinates or a
learned list of geological units. A missing unit need not have a match.
"""
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import uniform_filter
from scipy.spatial.distance import cdist


def sample_paper(crop):
    """Suppress very dark caption outliers, preserving recurrent print ink."""
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    mid, bright = np.percentile(gray, [50, 85])
    letters = gray < min(95, mid - max(32., 2.2*(bright-mid)))
    if not letters.any() or letters.mean() > .28:
        return crop
    result = crop.copy()
    result[letters] = np.median(crop[~letters], axis=0)
    return result


def ink_signature(patches):
    """Typical fine ink in each direction. Sparse ink has little influence."""
    gray = cv2.cvtColor(patches.reshape(-1, 9, 3).astype(np.uint8),
                        cv2.COLOR_RGB2GRAY).reshape(-1, 9, 9).astype(np.int16)
    gradients = np.column_stack([np.median(np.abs(np.diff(gray, axis=axis)), axis=(1, 2))
                                 for axis in (2, 1)]).astype(np.float32)
    # Periodic stripes retain contrast across one axis and repeat along it.
    # A single rotated road has little support across a whole basin.
    texture = gray.astype(np.float32)
    texture -= uniform_filter(texture, (1, 5, 5))
    normalized = np.clip(texture / np.maximum(5, np.mean(np.abs(texture), axis=(1, 2), keepdims=True)), -2, 2)
    periodic = []
    for plane in (normalized, normalized.transpose(0, 2, 1)):
        periodic.append(np.mean(plane[:, 3:]*plane[:, :-3], axis=(1, 2)))
    return np.column_stack([gradients, *periodic])


def screen_cost(observed, references):
    """Discount small energy differences and allow for raster interpolation."""
    diff = np.abs(np.log1p(observed[:, None, :2]/3)-np.log1p(references[None, :, :2]/3))
    direction = np.abs(observed[:, None, 2:]-references[None, :, 2:])
    return np.clip(diff.mean(axis=2)-.25, 0, 1.25)*7 + np.clip(direction.max(axis=2)-.30, 0, 1)*7


def _paper_modes(rgb, valid):
    """Typical interiors in each color bin, with bounded area influence."""
    smooth = cv2.medianBlur(rgb, 9)
    brush = np.ones((9, 9), np.uint8)
    gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
    quiet = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, brush) < 14
    quiet &= cv2.erode(valid.astype(np.uint8), brush).astype(bool)
    step = max(3, max(valid.shape)//360)
    y, x = np.where(quiet[::step, ::step])
    if len(y) < 200:
        return None
    pixels = smooth[step*y, step*x]
    # Reserve entire spatial tiles, not adjacent pixels from a training
    # patch. This check is for print transfer only, never class accuracy.
    held = (y//10 + 3*(x//10)) % 4 == 0
    if held.sum() < 50 or (~held).sum() < 100:
        return None
    return _modes(pixels[~held]), _modes(pixels[held])


def _modes(pixels):
    _, groups, counts = np.unique(pixels//6, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)[:384]
    order = order[counts[order] >= 5]
    centers = np.column_stack([np.bincount(groups.ravel(), weights=c) for c in pixels.T])
    return centers[order]/counts[order, None], np.sqrt(counts[order])


def preserve_separation(anchors, proposed):
    """Keep distinct swatches apart when only one of a pair has support.

    The projection on the initial color difference must retain at least
    half its length. Shorten both displacements together, never drop an ID.
    """
    a, b = np.triu_indices(len(anchors), k=1)
    original = anchors[a]-anchors[b]
    required = .5*np.sum(original**2, axis=1)
    result = proposed.copy()
    for _ in range(10):
        separation = np.sum((result[a]-result[b])*original, axis=1)
        bad = separation < required
        if not bad.any():
            break
        indices = np.unique(np.concatenate([a[bad], b[bad]]))
        result[indices] = (result[indices]+anchors[indices])*.5
    return result


def _fit(inks, modes, weights, validation):
    """Symmetric, truncated matching of two unordered palettes.

    Model each channel as an attenuation of the ink on white paper. Keep
    measurements from small units via the reverse term. The robust loss
    saturates so an absent swatch cannot drag a whole family towards it.
    """
    def loss(scale, centers=modes, mass=weights):
        predicted = np.clip(255 - inks*scale, 0, 255)
        residual = cdist(centers, predicted, metric='sqeuclidean')
        forward = 1 - np.exp(-residual.min(axis=1)/350)
        reverse = 1 - np.exp(-residual.min(axis=0)/350)
        return np.average(forward, weights=mass) + reverse.mean() + .18*((scale-1)**2).sum()

    identity = np.ones(3)
    base = loss(identity)
    if base < .08 or len(validation[0]) < 4:
        return None
    fits = [minimize(loss, identity*s, method='L-BFGS-B', bounds=[(.6, 1.25)]*3,
                     options={'maxiter': 30}) for s in (1., .75)]
    best = min(fits, key=lambda fit: fit.fun)
    if not best.success or best.fun >= base*.9:
        return None
    before, after = loss(identity, *validation), loss(best.x, *validation)
    if after >= before*.95:
        return None
    return best.x, before, after


def align_print(image, rgb, valid, entries):
    """Fit related inks together. Preserve small or unsupported palettes."""
    if len(entries) < 6:
        return None
    sample = _paper_modes(rgb, valid)
    if sample is None:
        return None
    (modes, weights), (validation, mass) = sample
    if len(modes) < 5 or len(validation) < 4:
        return None
    # Match the same spatial statistic on the swatch and in the map.
    anchors = []
    for entry in entries:
        crop = np.asarray(image.crop(entry['sample_bbox']))
        med = np.median(cv2.medianBlur(sample_paper(crop), 7), axis=(0, 1))
        anchors.append(med)
    anchors = np.asarray(anchors)
    output = anchors.copy()
    changes = []
    for channel in (None, 0, 1, 2):
        # Split by strongest subtractive ink. Low-chroma paper carries
        # insufficient evidence to estimate a color cast.
        def group(colors):
            if channel is None:
                return np.ones(len(colors), bool)
            return (colors.argmin(1) == channel) & (np.ptp(colors, axis=1) >= 10)
        key, grid, check = map(group, (anchors, modes, validation))
        if key.sum() < 4 or grid.sum() < 5:
            continue
        inks = 255 - anchors[key]
        fit = _fit(inks, modes[grid], weights[grid], (validation[check], mass[check]))
        if fit is None:
            continue
        scale, before, after = fit
        proposed = 255-inks*scale
        # A shared transfer is preferable when nearly the entire palette
        # agrees. Otherwise validate the individual ink families separately.
        if channel is None and (after > .28 or after > .5*before):
            continue
        # A rare color absent from the dominant modes gives no evidence
        # for moving that part of the key, even within a supported family.
        distance = cdist(proposed, modes[grid]).min(axis=1)
        original = cdist(anchors[key], modes[grid]).min(axis=1)
        supported = (distance < 24) & (distance <= original + 4)
        if supported.sum() < 3:
            continue
        output[np.flatnonzero(key)[supported]] = proposed[supported]
        changes.append(dict(channel=channel, scale=scale.round(4).tolist(), units=int(supported.sum()),
                            validation_loss_before=round(float(before), 5),
                            validation_loss_after=round(float(after), 5)))
        if channel is None:
            break
    if not changes:
        return None
    output = preserve_separation(anchors, output)
    for entry, anchor, color in zip(entries, anchors, output):
        entry['swatch_rgb'] = entry['color_rgb']
        entry['sample_median_rgb'] = anchor.round().astype(int).tolist()
        entry['color_rgb'] = color.clip(0, 255).round().astype(int).tolist()
    return changes
