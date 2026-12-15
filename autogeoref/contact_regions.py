"""Trace shared contacts on a rectified sheet before assigning legend units."""
import cv2
import geopandas as gpd
import numpy as np
import shapely
from affine import Affine
from rasterio.features import shapes
from scipy.ndimage import find_objects
from shapely.geometry import shape
from shapely.ops import polygonize, unary_union
from skimage.measure import label
from skimage.segmentation import watershed
from .scan_adaptive import motif_maps


def print_texture(rgb):
    """Local density of dots and hollow symbols, plus directional colored ink."""
    motifs = motif_maps(rgb)
    chroma = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
    strength = []
    for dx, dy in [(1, 0), (0, 1)]:
        gradient = cv2.Sobel(chroma, -1, dx, dy, ksize=3, scale=1/8)
        amplitude = np.max(np.minimum(np.abs(gradient), 22), axis=2)
        strength.append(cv2.blur(amplitude, (29, 29)))
    gx, gy = strength
    return [motifs[:, :, 0], motifs[:, :, 2], np.maximum(0, gy-2*gx), np.maximum(0, gx-2*gy)]


def texture_evidence(ids, textures, entries):
    """Require a repeated motif that distinguishes similar legend swatches."""
    counts = np.maximum(1, np.bincount(ids.ravel()))
    measured = np.stack([np.bincount(ids.ravel(), weights=channel.ravel()) / counts for channel in textures], axis=1)
    result = {}
    for entry in entries:
        matches = np.zeros(len(counts), bool)
        for channel, threshold in entry.get('distinctive_texture', []):
            matches |= measured[:, channel] >= threshold
        if matches.any():
            result[entry['unit_id']] = matches
    return result


def paper_fill(rgb, entries):
    # Median suppresses fine overprint. Closing only at the width of a printed
    # stroke repairs dark lettering without treating an entire dark unit as ink.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    dark_stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, brush) > 25
    ink = dark_stroke
    if entries:
        # A lookup cube makes rejection of off-palette overprint independent
        # of sheet size. Broad unknown fills are kept for region assessment.
        levels = np.arange(4, 256, 8, dtype=np.uint8)
        cube = np.stack(np.meshgrid(levels, levels, levels, indexing='ij'), axis=-1)
        cube_lab = cv2.cvtColor(cube.reshape(32, -1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        colors = [c for e in entries for c in [e['color_rgb'], *e.get('print_variants', [])]]
        palette = np.float32([colors]) / 255
        refs = cv2.cvtColor(palette, cv2.COLOR_RGB2LAB)[0]
        nearest = np.full(cube_lab.shape[:2], np.inf, np.float32)
        for ref in refs:
            nearest = np.minimum(nearest, np.linalg.norm(cube_lab - ref, axis=2))
        r, g, b = cv2.split(rgb // 8)
        delta = nearest.reshape(32, 32, 32)[r, g, b]
        foreign = (delta > 17).astype(np.uint8)
        wide = cv2.morphologyEx(foreign, cv2.MORPH_OPEN, brush)
        ink = ((foreign > wide) | (dark_stroke & (delta > 10)))
    # Copy real nearby paper into ink strokes. Interpolating across contacts
    # can manufacture intermediate colors that resemble a third legend unit.
    ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    if ink.any() and not ink.all():
        _, closest = cv2.distanceTransformWithLabels(ink, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        samples = np.empty((int(closest.max()) + 1, 3), np.uint8)
        samples[closest[ink == 0]] = rgb[ink == 0]
        rgb = samples[closest]
    return cv2.medianBlur(rgb, 5)


def contact_basins(rgb, entries):
    fill = paper_fill(rgb, entries)
    lab = cv2.cvtColor(fill, cv2.COLOR_RGB2LAB)
    elevation = np.zeros(lab.shape[:2], np.float32)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for channel, scale in zip(cv2.split(lab), (100 / 255, 1, 1)):
        smooth = cv2.GaussianBlur(channel, (5, 5), 1)
        span = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, brush)
        elevation += (span.astype(np.float32) * scale) ** 2
    np.sqrt(elevation, out=elevation)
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


def basin_colors(basins, lab):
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
    colors[:, 0] *= 100 / 255
    return colors, sizes


def color_groups(colors, sizes):
    """Describe recurring fills when the scan has no transcribed legend."""
    centers = []
    for index in np.argsort(-sizes):
        if not sizes[index]:
            continue
        if not centers or np.linalg.norm(np.asarray(centers) - colors[index], axis=1).min() > 13:
            centers.append(colors[index])
        if len(centers) == 64:
            break
    packed = np.asarray(centers).copy()
    packed[:, 0] *= 255 / 100
    palette = cv2.cvtColor(packed.round().astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
    return [dict(unit_id=i, unit_key=f'U{i:02}', code_raw=f'U{i:02}', color_rgb=c.tolist(),
                 description_fa='واحد رنگی؛ نام سازند نیازمند تطبیق با راهنما')
            for i, c in enumerate(palette, 1)]


def region_units(rgb, entries, valid=None, textures=None):
    basins, lab, edge = contact_basins(rgb, entries)
    colors, sizes = basin_colors(basins, lab)
    if valid is not None:
        sizes = np.bincount(basins[valid], minlength=len(sizes))
    entries = entries or color_groups(colors, sizes)
    active = [e for e in entries if not e.get('spectral_parent')]
    palette = np.uint8([[e['color_rgb'] for e in active]])
    reference = cv2.cvtColor(palette, cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    reference[:, 0] *= 100 / 255
    costs = np.linalg.norm(colors[:, None, :] - reference, axis=2)
    for i, entry in enumerate(active):
        variants = entry.get('print_variants', [])
        if variants:
            measured = cv2.cvtColor(np.uint8([variants]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
            measured[:, 0] *= 100 / 255
            for sample in measured:
                # Prefer the legend when another formation directly matches
                # its swatch. A replicated print shade is secondary evidence.
                costs[:, i] = np.minimum(costs[:, i], np.linalg.norm(colors - sample, axis=1) + 2.5)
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
    labels = absorb_print_specks(refine_contacts(labels, lab, edge, rgb), lab, edge)
    if valid is not None:
        labels[~valid] = 0
    report = {'method': 'contact gradient, connected interior markers, watershed, region median and adjacency',
              'basins': len(sizes) - 1, 'basin_adjacencies': len(pairs)}
    return labels, entries, report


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


def vector_faces(labels, transform, crs, tolerance=1.6):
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
    geometries = shapely.coverage_simplify(geometries, tolerance, simplify_boundary=False)
    def world(x, y):
        return transform * (x, y)
    mapped = shapely.transform(geometries, world, interleaved=False)
    return gpd.GeoDataFrame({'unit_id': unit_ids}, geometry=mapped, crs=crs)
