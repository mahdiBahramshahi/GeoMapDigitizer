"""Trace shared contacts on a rectified sheet before assigning legend units."""
import cv2
import geopandas as gpd
import numpy as np
import shapely
from affine import Affine
from rasterio.features import rasterize, shapes
from scipy.ndimage import find_objects
from shapely.geometry import shape
from shapely.ops import polygonize, unary_union
from skimage.color import deltaE_ciede2000
from skimage.measure import label
from skimage.segmentation import watershed
from .scan_adaptive import motif_maps


def print_texture(rgb):
    """Local density of dots and hollow symbols, plus directional colored ink."""
    motifs = motif_maps(rgb, smooth=False)
    chroma = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
    strength = []
    for dx, dy in [(1, 0), (0, 1)]:
        gradient = cv2.Sobel(chroma, -1, dx, dy, ksize=3, scale=1/8)
        amplitude = np.max(np.minimum(np.abs(gradient), 22), axis=2)
        strength.append(cv2.blur(amplitude, (29, 29)))
    gx, gy = strength
    return [motifs[:, :, 0].copy(), motifs[:, :, 2].copy(), np.maximum(0, gy-2*gx), np.maximum(0, gx-2*gy)]


def hollow_template(swatch):
    """Learn a repeated hollow motif, excluding solitary counters in letters."""
    gray = cv2.cvtColor(swatch, cv2.COLOR_RGB2GRAY)
    _, _, stats, centers = cv2.connectedComponentsWithStats((gray < 138).astype(np.uint8))
    samples = []
    for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
        if not (3 <= w <= 9 and 3 <= h <= 9 and 6 <= area <= .8*w*h):
            continue
        x, y = round(x), round(y)
        if 4 <= x < gray.shape[1]-4 and 4 <= y < gray.shape[0]-4 and gray[y, x] > 145:
            samples.append(gray[y-4:y+5, x-4:x+5])
    if len(samples) < 3:
        return None
    template = np.median(samples, axis=0).astype(np.uint8)
    if np.ptp(template) < 70:
        return None
    hits = motif_centers(gray, template)
    if hits.sum() < 3:
        return None
    return {'template': template.tolist(), 'density': float(hits.mean())}


def motif_centers(gray, template):
    score = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    peaks = score == cv2.dilate(score, np.ones((5, 5), np.uint8))
    hits = np.zeros_like(gray, dtype=bool)
    hits[4:-4, 4:-4] = peaks & (score >= .68)
    return hits


def match_hollow_patterns(rgb, ids, entries, motifs):
    """Count pattern centers *inside* each face, without borrowing nearby ink."""
    if min(ids.shape) < 9:
        return {}
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sizes = np.bincount(ids.ravel())
    plain = {}
    for entry in entries:
        pattern = entry.get('hollow_pattern')
        if not pattern:
            continue
        hits = motif_centers(gray, np.uint8(pattern['template']))
        counts = np.bincount(ids[hits], minlength=len(sizes))
        expected = pattern['density'] * sizes
        repeated = (counts >= 3) & (counts >= expected * .3)
        repeated[0] = False
        key = entry['unit_id']
        motifs[key] = repeated
        # Absence is weak evidence. Require ample paper and corroboration
        # that this particular print is actually detectable on this scan.
        if repeated.any():
            plain[key] = (counts == 0) & (expected >= 10)
    return plain


def texture_evidence(ids, textures, entries, *, faces=False):
    """Require a repeated motif that distinguishes similar legend swatches."""
    counts = np.maximum(1, np.bincount(ids.ravel()))
    measurements = []
    for k, channel in enumerate(textures):
        # A small watershed basin needs context. Once faces exist, count
        # dots directly to prevent a patterned neighbor contaminating them.
        if not faces and k < 2:
            channel = cv2.blur(channel, (41, 41))
        measurements.append(np.bincount(ids.ravel(), weights=channel.ravel()) / counts)
    result = {}
    for entry in entries:
        matches = np.zeros(len(counts), bool)
        for channel, threshold in entry.get('distinctive_texture', []):
            present = measurements[channel] >= threshold
            if faces and channel < 2:
                present &= measurements[channel] * counts >= 3
            matches |= present
        if matches.any():
            result[entry['unit_id']] = matches
    return result


def palette_evidence(rgb, entries):
    """Bound color comparisons to a 32³ lookup table, even on large sheets."""
    levels = np.arange(4, 256, 8, dtype=np.uint8)
    cube = np.stack(np.meshgrid(levels, levels, levels, indexing='ij'), axis=-1)
    colors = cv2.cvtColor(cube.reshape(32, -1, 3).astype(np.float32)/255, cv2.COLOR_RGB2LAB)
    best = np.full(colors.shape[:2], np.inf, np.float32)
    second = best.copy()
    units = np.zeros(best.shape, np.uint16)
    for entry in entries:
        palette = np.float32([[entry['color_rgb'], *entry.get('print_variants', [])]]) / 255
        refs = cv2.cvtColor(palette, cv2.COLOR_RGB2LAB)[0]
        distance = np.linalg.norm(colors - refs[0], axis=2)
        direct = distance <= 6
        for ref in refs[1:]:
            distance = np.minimum(distance, np.linalg.norm(colors - ref, axis=2))
        second = np.minimum(second, np.maximum(best, distance))
        # Replicated shades help reject ink, but only a direct, unambiguous
        # legend match may restore a narrow bed lost during filtering.
        closer = distance < best
        units[closer] = 0
        if not entry.get('spectral_parent'):
            units[closer & direct] = entry['unit_id']
        best = np.minimum(best, distance)
    units[second - best < 10] = 0
    r, g, b = cv2.split(rgb // 8)
    return best.reshape(32, 32, 32)[r, g, b], units.reshape(32, 32, 32)[r, g, b]


def paper_fill(rgb, delta):
    # Median suppresses fine overprint. Closing only at the width of a printed
    # stroke repairs dark lettering without treating an entire dark unit as ink.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    dark_stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, brush) > 25
    ink = dark_stroke
    if delta is not None:
        foreign = (delta > 17).astype(np.uint8)
        wide = cv2.morphologyEx(foreign, cv2.MORPH_OPEN, brush)
        ink = ((foreign > wide) | (dark_stroke & (delta > 10)))
    return cv2.medianBlur(repair_overprint(rgb, ink, known_palette=delta is not None), 5)


def repair_overprint(rgb, strokes, *, known_palette=False):
    """Use nearby paper for isolated strokes and local color for dense hatch."""
    ink = cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8))
    if not ink.any():
        return rgb
    result = rgb.copy()
    if not ink.all():
        distance, nearest = cv2.distanceTransformWithLabels(
            ink, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        mask = ink != 0
        result[mask] = rgb[~mask][nearest[mask]-1]
        # A known palette already protects matching paper from ink removal.
        # Never replace the swatch-matched paper with an average of hatch ink.
        if known_palette:
            return result
        # A single letter also has a dense center. Protect clusters extending
        # beyond a glyph, and pixels without any nearby paper sample.
        dense = cv2.boxFilter(ink, cv2.CV_32F, (13, 13)) >= .62
        _, groups, stats, _ = cv2.connectedComponentsWithStats(dense.astype(np.uint8))
        keep = stats[:, cv2.CC_STAT_AREA] >= 1000
        keep[0] = False
        dense = keep[groups] | (distance > 9)
    else:
        dense = ink != 0
    if dense.any():
        smooth = cv2.GaussianBlur(cv2.medianBlur(rgb, 7), (5, 5), 1.1)
        result[dense] = smooth[dense]
    return result


def close_color_edges(fill, entries):
    """Protect subtle steps supported by two different, stable legend fills."""
    from scipy.spatial import cKDTree

    palette = np.float32([[e['color_rgb'] for e in entries if not e.get('spectral_parent')]])
    if palette.shape[1] < 2:
        return None
    lab = cv2.cvtColor(palette/255, cv2.COLOR_RGB2LAB)[0]
    gap = np.linalg.norm(lab[:, None]-lab[None], axis=-1)
    eligible = (gap >= .8) & (gap < 10)
    if not eligible.any():
        return None
    # A two-sided jump over a few pixels is evidence for a contact.
    # A gradual tint change, or a single noisy pixel, is not.
    sample = cv2.boxFilter(fill, cv2.CV_32F, (7, 7))[1::3, 1::3]
    if not sample.size:
        return None
    colors = cv2.cvtColor(sample/255, cv2.COLOR_RGB2LAB)
    distances, index = cKDTree(lab).query(colors)
    ridge = np.zeros(index.shape, np.uint8)
    for ids, error, out in ((index, distances, ridge), (index.T, distances.T, ridge.T)):
        left, right = ids[:-4], ids[4:]
        near = eligible[left, right] & (np.maximum(error[:-4], error[4:]) < .46*gap[left, right])
        out[2:-2] |= near
    if not ridge.any():
        return None
    # Eliminate isolated hits, then close one-sample gaps along a line.
    ridge[cv2.boxFilter(ridge, -1, (3, 3), normalize=False) < 3] = 0
    ridge = cv2.morphologyEx(ridge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.resize(ridge, fill.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def contact_basins(rgb, delta, *, guide=None, return_fill=False):
    fill = paper_fill(rgb, delta)
    lab = cv2.cvtColor(fill, cv2.COLOR_RGB2LAB)
    elevation = np.zeros(lab.shape[:2], np.float32)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for channel, scale in zip(cv2.split(lab), (100 / 255, 1, 1)):
        smooth = cv2.GaussianBlur(channel, (5, 5), 1)
        span = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, brush)
        elevation += (span.astype(np.float32) * scale) ** 2
    np.sqrt(elevation, out=elevation)
    if guide:
        steps = close_color_edges(fill, guide)
        if steps is not None:
            elevation[steps] = np.maximum(elevation[steps], 8)
    # A stable interior on either side of a contact supplies its own marker,
    # including the interior of a closed ring and long narrow outcrops.
    cores = (elevation < 4.5).astype(np.uint8)
    cores = cv2.morphologyEx(cores, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, markers, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= 9
    keep[0] = False
    markers = np.where(keep[markers], np.cumsum(keep, dtype=np.int32)[markers], 0)
    # A thin bed can have two clear contact ridges but too little flat paper
    # to meet the large-core criterion. Seed the valley between those ridges.
    # Nearby variation on the open side of a contact has no enclosing ridge.
    ridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    depth = cv2.morphologyEx(elevation, cv2.MORPH_BLACKHAT, ridge)
    near_core = cv2.dilate((markers > 0).astype(np.uint8), brush)
    valleys = ((depth >= 10) & (near_core == 0)).astype(np.uint8)
    _, groups, stats, _ = cv2.connectedComponentsWithStats(valleys, connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= 4
    keep[0] = False
    selected = keep[groups]
    markers[selected] = int(markers.max()) + np.cumsum(keep, dtype=np.int32)[groups[selected]]
    # Densely printed areas sometimes have no flat core. Seed each uncovered
    # tile at its quietest location so a distant basin cannot swallow it.
    distance = cv2.distanceTransform((markers == 0).astype(np.uint8), cv2.DIST_L2, 3)
    next_id = int(markers.max())
    for y in range(0, len(markers), 18):
        for x in range(0, markers.shape[1], 18):
            patch = elevation[y:y + 18, x:x + 18]
            far = distance[y:y + 18, x:x + 18] > 9
            if far.any():
                iy, ix = np.unravel_index(np.argmin(np.where(far, patch, np.inf)), patch.shape)
                next_id += 1
                markers[y + iy, x + ix] = next_id
    basins = watershed(elevation, markers, connectivity=1)
    if return_fill:
        return basins, lab, elevation, fill
    return basins, lab, elevation


def refine_contacts(labels, lab, edge, rgb):
    """Follow persistent color transitions and retain the axis of thin beds."""
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    band = cv2.dilate(labels, brush) != cv2.erode(labels, brush)
    if not band.any():
        return labels
    # Ink attracts the trace only where the paper on the two sides changes.
    # A crossing road or a letter otherwise pulls the line sideways.
    broad = np.zeros(edge.shape, np.float32)
    for channel, scale in zip(cv2.split(lab), (100 / 255, 1, 1)):
        blurred = cv2.GaussianBlur(channel, (0, 0), 2)
        gradient = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, brush)
        broad += (gradient.astype(np.float32) * scale) ** 2
    broad = np.sqrt(broad)
    support = np.minimum(broad / 12, 1)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, brush)
    surface = .45 * edge + .55 * broad + .25 * support * cv2.GaussianBlur(stroke.astype(np.float32), (3, 3), .7)
    # Fix local crests of the interior-distance field. Even a narrow arm
    # attached to a large polygon needs seeds along its length.
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    rim = cv2.dilate(labels, cross) != cv2.erode(labels, cross)
    distance = cv2.distanceTransform((~rim).astype(np.uint8), cv2.DIST_L2, 5)
    axis = (distance > 0) & (distance >= cv2.dilate(distance, cross))
    seeds = labels.copy()
    seeds[band & ~axis] = 0
    components = label(labels, connectivity=1)
    seeded = np.bincount(components[seeds != 0], minlength=int(components.max()) + 1) > 0
    missing = ~seeded[components]
    # Beds too thin to have an interior pixel already coincide with the
    # original contact. Keep their trace through the refinement.
    seeds[missing] = labels[missing]
    strip = cv2.dilate(band.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    refined = watershed(surface, seeds, connectivity=1, mask=strip)
    labels[band] = refined[band]
    return labels


def snap_contacts(labels, lab, entries):
    """Move a boundary toward clean paper without introducing a third class."""
    lut = np.zeros((max(e['unit_id'] for e in entries)+1, 3), np.float32)
    ids = [e['unit_id'] for e in entries]
    lut[ids] = cv2.cvtColor(np.float32([[e['color_rgb'] for e in entries]])/255, cv2.COLOR_RGB2LAB)[0]
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(2):
        y, x = np.where(cv2.erode(labels, cross) != cv2.dilate(labels, cross))
        if not len(y):
            break
        neighbors = np.pad(labels, 1, mode='edge')
        bank = np.stack([neighbors[y+dy, x+dx] for dy, dx in ((1, 0), (1, 2), (0, 1), (2, 1))])
        center = labels[y, x]
        # A printed stroke can be intermediate between the two fills.
        # Require a clear, persistent majority from one of the two banks.
        paper = lab[y, x].astype(np.float32)
        paper[:, 0] *= 100/255
        paper[:, 1:] -= 128
        before = deltaE_ciede2000(paper, lut[center])
        for candidate in (bank.min(axis=0), bank.max(axis=0)):
            eligible = (candidate != center) & (before > 10) & ((bank == candidate).sum(axis=0) >= 2)
            if not eligible.any():
                continue
            after = deltaE_ciede2000(paper[eligible], lut[candidate[eligible]])
            eligible[eligible] = (after < 8) & (after+6 < before[eligible])
            labels[y[eligible], x[eligible]] = candidate[eligible]
            before[eligible] = 0
    return labels


def absorb_print_specks(labels, lab, edge):
    """Absorb enclosed flecks only when the adjacent paper has the same fill."""
    components = label(labels, connectivity=1)
    sizes = np.bincount(components.ravel())
    boxes = find_objects(components)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for index in np.flatnonzero((sizes > 0) & (sizes <= 100)):
        if index == 0:
            continue
        rows, cols = boxes[index-1]
        if (rows.start == 0 or cols.start == 0 or rows.stop == len(labels) or cols.stop == labels.shape[1]
                or max(rows.stop-rows.start, cols.stop-cols.start) > 24):
            continue
        window = np.s_[rows.start-1:rows.stop+1, cols.start-1:cols.stop+1]
        inside = components[window] == index
        ring = cv2.dilate(inside.astype(np.uint8), cross).astype(bool) & ~inside
        neighbours = np.unique(labels[window][ring])
        if len(neighbours) != 1:
            continue
        paper = lab[window]
        difference = (np.median(paper[inside], axis=0) - np.median(paper[ring], axis=0)) * [100/255, 1, 1]
        if np.linalg.norm(difference) < 7 and np.median(edge[window][ring]) < 12:
            labels[window][inside] = neighbours[0]
    return labels


def basin_colors(basins, lab, *, rgb=False):
    """The median fill of an entire basin is robust to residual print ink."""
    count = int(basins.max()) + 1
    sizes = np.bincount(basins.ravel(), minlength=count)
    colors = np.empty((count, 3), np.float32)
    # Work in stripes so the number of source pixels does not multiply the
    # memory required for a histogram. Each basin has 256 bins per channel.
    for channel in range(3):
        hist = np.zeros((count, 256), np.int32)
        for y in range(0, len(lab), 256):
            ids = basins[y:y + 256] * 256 + lab[y:y + 256, :, channel]
            hist += np.bincount(ids.ravel(), minlength=count * 256).reshape(count, 256).astype(np.int32)
        colors[:, channel] = (hist.cumsum(axis=1, dtype=np.int32) >= ((sizes + 1) // 2)[:, None]).argmax(axis=1)
    if rgb:
        # Convert once per median RGB, preserving sub-unit Lab differences.
        colors = cv2.cvtColor(colors[None]/255, cv2.COLOR_RGB2LAB)[0]
        colors[:, 1:] += 128
    else:
        colors[:, 0] *= 100 / 255
    return colors, sizes


def color_groups(colors, sizes):
    """Describe recurring fills when the scan has no transcribed legend."""
    # Prioritize the area *and* residual color error. A small, saturated
    # formation should get a slot before another shade of a common fill.
    centers = []
    error = np.full(len(colors), np.inf, np.float32)
    separation = 7 + 7 / (1 + sizes / 700)
    for _ in range(64):
        scores = sizes * np.minimum(error, 40)**2
        scores[error <= separation] = 0
        index = int(np.argmax(scores))
        if not scores[index]:
            break
        # Pool consistent print variations, without averaging across a
        # different nearby color mode.
        delta = np.linalg.norm(colors - colors[index], axis=1)
        support = (delta < 5) & (sizes > 0)
        center = np.average(colors[support], axis=0, weights=sizes[support])
        centers.append(center)
        error = np.minimum(error, np.linalg.norm(colors - center, axis=1))
    packed = np.asarray(centers, dtype=np.float32)
    packed[:, 0] *= 255 / 100
    palette = cv2.cvtColor(packed.round().astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
    return [dict(unit_id=i, unit_key=f'U{i:02}', code_raw=f'U{i:02}', color_rgb=c.tolist(),
                 description_fa='واحد رنگی؛ نام سازند نیازمند تطبیق با راهنما')
            for i, c in enumerate(palette, 1)]


def recover_thin_beds(labels, rgb, candidate, valid, lab):
    """Recover a missing band of distinct legend paper between two other units.

    Check the original pixels, before ink dilation and median filtering. Require
    two-pixel support, a sustained run and different units on opposite banks.
    A pen stroke across one uniform unit cannot introduce a new formation.
    """
    if valid is not None:
        candidate[~valid] = 0
    kernel = np.ones((2, 2), np.uint8)
    solid = (cv2.erode(candidate, kernel, borderValue=0) == cv2.dilate(candidate, kernel)) & (candidate != 0)
    supported = cv2.dilate(solid.astype(np.uint8), kernel, anchor=(0, 0)).astype(bool)
    between = np.zeros(labels.shape, bool)
    for axis in (0, 1):
        grid = labels if axis == 0 else labels.T
        mask = between if axis == 0 else between.T
        ids = candidate if axis == 0 else candidate.T
        left, right, center = grid[:-10], grid[10:], ids[5:-5]
        banks = (left != right) & (left != center) & (right != center)
        if valid is not None:
            inside = valid if axis == 0 else valid.T
            banks &= inside[:-10] & inside[10:]
        mask[5:-5] |= banks
    groups = label(np.where(supported & between, candidate, 0), connectivity=1)
    sizes = np.bincount(groups.ravel())
    keep = sizes >= 32
    keep[0] = False
    for i, box in enumerate(find_objects(groups), 1):
        if keep[i] and max(s.stop - s.start for s in box) < 16:
            keep[i] = False
    # Include the last matching edge pixel of a retained strip at a bend.
    seeds = np.where(keep[groups], candidate, 0)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    restore = between & (candidate != 0) & (candidate != labels) & (cv2.dilate(seeds, cross) == candidate)
    labels[restore] = candidate[restore]
    if restore.any():
        # A displaced contact can leave a one-pixel fringe on the wrong side.
        # Snap only to a supported color already touching this edge.
        edge = cv2.dilate(restore.astype(np.uint8), cross).astype(bool) & ~restore
        y, x = np.where(edge & (candidate != 0) & (candidate != labels))
        padded = np.pad(labels, 1)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            touches = padded[y+1+dy, x+1+dx] == candidate[y, x]
            restore[y[touches], x[touches]] = True
        labels[restore] = candidate[restore]
        lab[restore] = cv2.cvtColor(rgb[restore][None], cv2.COLOR_RGB2LAB)[0]
    return int(restore.sum())


def region_units(rgb, entries, valid=None, textures=None):
    return trace_units(rgb, entries, valid, textures)[:3]


def trace_units(rgb, entries, valid=None, textures=None, *, detected=False, adaptive=False, learner=None):
    """Return labels and the same ink-cleaned Lab grid for face measurements."""
    delta, candidate = palette_evidence(rgb, entries) if entries else (None, None)
    # A detected guide can miss a fill. Retain the underlying paper when
    # ink detection would otherwise discard an unrepresented shade.
    calibrated = learner is not None and learner[0].calibrated
    basins, lab, edge, fill = contact_basins(rgb, None if detected or calibrated else delta,
                                            guide=entries if adaptive else None, return_fill=True)
    del delta
    aligned = learner is not None and learner[0].screen is not None
    if calibrated or aligned:
        # Compare like with like. Stroke removal is useful for watershed
        # markers but changes the median tone of densely hatched swatches.
        fill = cv2.medianBlur(learner[1], 5)
        lab = cv2.cvtColor(fill, cv2.COLOR_RGB2LAB)
    precise = adaptive and not calibrated
    colors, sizes = basin_colors(basins, fill if precise else lab, rgb=precise)
    del fill
    if valid is not None:
        sizes = np.bincount(basins[valid], minlength=len(sizes))
    inferred = not entries
    entries = entries or color_groups(colors, sizes)
    active = [e for e in entries if not e.get('spectral_parent')]
    palette = np.uint8([[e['color_rgb'] for e in active]])
    if precise:
        reference = cv2.cvtColor(palette.astype(np.float32)/255, cv2.COLOR_RGB2LAB)[0]
        reference[:, 1:] += 128
    else:
        reference = cv2.cvtColor(palette, cv2.COLOR_RGB2LAB)[0].astype(np.float32)
        reference[:, 0] *= 100 / 255
    costs = np.linalg.norm(colors[:, None, :] - reference, axis=2)
    if inferred or detected or adaptive or learner:
        # Center OpenCV's unsigned a/b channels before perceptual comparison.
        # Retain part of the uncompressed chroma distance on saturated paper.
        offset = np.float32([0, 128, 128])
        centered = colors - offset
        for i, ref in enumerate(reference - offset):
            perceptual = deltaE_ciede2000(centered, ref[None])
            costs[:, i] = perceptual if adaptive else .35 * costs[:, i] + .65 * perceptual
        if aligned:
            # The transfer is estimated in scanner RGB. Retain a smaller
            # channel residual too, especially where perceptual distance
            # compresses saturation differences between intense hues.
            from scipy.spatial.distance import cdist
            observed = 255*cv2.cvtColor(centered[None], cv2.COLOR_LAB2RGB)[0]
            costs *= .75
            costs += .25*cdist(observed, palette[0])/3
    for i, entry in enumerate(active):
        variants = entry.get('print_variants', [])
        if variants:
            measured = cv2.cvtColor(np.uint8([variants]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
            measured[:, 0] *= 100 / 255
            for sample in measured:
                # Prefer the legend when another formation directly matches
                # its swatch. A replicated print shade is secondary evidence.
                distance = (deltaE_ciede2000(centered, (sample-offset)[None]) + 1 if calibrated
                            else np.linalg.norm(colors - sample, axis=1) + 2.5)
                costs[:, i] = np.minimum(costs[:, i], distance)
    if adaptive:
        radii = np.array([e['tolerance_de00'] for e in active])
        # Do not reward a broad tolerance when all colors are a poor fit.
        if precise:
            costs -= np.clip(2*radii-costs, 0, costs) * .75
        else:
            costs -= np.minimum(costs, radii) * .75
    if learner:
        from .legend_audit import score_basins
        samples = score_basins(*learner, basins, edge, active, costs)
    if textures is not None:
        observed = texture_evidence(basins, textures, active)
        best = costs.min(axis=1)
        nearest = np.array([e['unit_id'] for e in active])[costs.argmin(axis=1)]
        for i, entry in enumerate(active):
            match = observed.get(entry['unit_id'])
            if match is not None:
                # Texture can break an appearance tie; a distant color must
                # never win solely because of an orientation or some dots.
                eligible = match & (costs[:, i] < best + 12) & (costs[:, i] < 30)
                eligible &= np.isin(nearest, [entry['unit_id'], *entry.get('texture_peers', [])])
                costs[eligible, i] = np.minimum(costs[eligible, i], best[eligible]-4)
    assignment = costs.argmin(axis=1)
    # Area-weighted fit versus the cost of a new contact. A tiny basin with
    # no persistent edge tends to take the class across its longest border.
    # Strong edges and a distinctly better interior fill both resist a merge.
    pairs, penalties = adjacency(basins, edge)
    if calibrated or aligned:
        # A tiny hatch fragment inside a larger unit needs stronger
        # support than a distinct new fill on the opposite bank.
        a, b = pairs.T
        close = np.linalg.norm(colors[a]-colors[b], axis=1) < 12
        penalties[close] *= 2.5 if calibrated else 1.5
    neighbours = [[] for _ in sizes]
    for (a, b), weight in zip(pairs, penalties):
        neighbours[a].append((b, weight))
        neighbours[b].append((a, weight))
    for _ in range(5):
        changed = 0
        for i in np.argsort(sizes):
            if not neighbours[i]:
                continue
            score = costs[i] * sizes[i]
            for neighbour, weight in neighbours[i]:
                score[assignment[neighbour]] -= weight
            best = int(score.argmin())
            changed += best != assignment[i]
            assignment[i] = best
        if not changed:
            break
    ids = np.asarray([e['unit_id'] for e in active], dtype=np.uint16)
    labels = ids[assignment[basins]]
    labels = refine_contacts(labels, lab, edge, rgb)
    if calibrated:
        labels = snap_contacts(labels, lab, active)
    labels = absorb_print_specks(labels, lab, edge)
    recovered = 0
    if candidate is not None and len(active) >= 3:
        recovered = recover_thin_beds(labels, rgb, candidate, valid, lab)
    if valid is not None:
        labels[~valid] = 0
    report = {'method': 'contact gradient, connected interior markers, watershed, region median and adjacency',
              'basins': len(sizes) - 1, 'basin_adjacencies': len(pairs),
              'thin_bed_pixels_recovered': recovered}
    if learner:
        report['texture_patches'] = samples
    return labels, entries, report, lab


def adjacency(basins, elevation):
    n = int(basins.max()) + 1
    keys, contrasts = [], []
    for a, b, ea, eb in [(basins[1:], basins[:-1], elevation[1:], elevation[:-1]),
                          (basins[:, 1:], basins[:, :-1], elevation[:, 1:], elevation[:, :-1])]:
        border = a != b
        left, right = a[border], b[border]
        keys.append(np.minimum(left, right).astype(np.int64) * n + np.maximum(left, right))
        contrasts.append(np.maximum(ea[border], eb[border]))
    keys, indices = np.unique(np.concatenate(keys), return_inverse=True)
    resistance = np.bincount(indices, weights=32 / (1 + (np.concatenate(contrasts) / 12) ** 2))
    return np.column_stack((keys // n, keys % n)), resistance


def vector_faces(labels, transform, crs, tolerance=1.6, *, return_ids=False):
    """Node contacts once, simplify the shared arcs in scan pixels, then map to CRS."""
    rings = [shape(g).boundary for g, _ in shapes(labels.astype(np.int32), mask=labels != 0, transform=Affine.identity())]
    faces = []
    unit_ids = []
    for face in polygonize(unary_union(rings)):
        point = face.representative_point()
        value = int(labels[int(point.y), int(point.x)])
        if value:
            faces.append(face)
            unit_ids.append(value)
    geometries = np.asarray(faces, dtype=object)
    if not shapely.coverage_is_valid(geometries):
        raise ValueError('Contact tracing produced mismatched shared edges')
    if return_ids:
        # Measure original cells. A simplified sliver may cover no pixel
        # centers or borrow samples from the wrong side of a contact.
        face_ids = rasterize(zip(faces, range(1, len(faces)+1)), out_shape=labels.shape, dtype='int32')
        if not np.array_equal(np.asarray([0, *unit_ids])[face_ids], labels):
            raise ValueError('Contact tracing changed raster units or the valid footprint')
    # Keep narrow contacts fixed while simplifying the rest of the coverage.
    # Excluding thin faces makes both sides of their shared arcs boundaries.
    area, length = shapely.area(geometries), shapely.length(geometries)
    fixed = (2 * area < 3 * length) & (length >= 32)
    if not fixed.all():
        geometries[~fixed] = shapely.coverage_simplify(geometries[~fixed], tolerance, simplify_boundary=False)
    def world(x, y):
        return transform * (x, y)
    mapped = shapely.transform(geometries, world, interleaved=False)
    frame = gpd.GeoDataFrame({'unit_id': unit_ids}, geometry=mapped, crs=crs)
    return (frame, face_ids) if return_ids else frame
