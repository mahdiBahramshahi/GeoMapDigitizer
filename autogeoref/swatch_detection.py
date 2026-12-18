"""Find repeated print swatches outside the georeferenced map frame."""
import cv2
import numpy as np
from PIL import Image, ImageDraw


def _columns(rgb, frame):
    h, w = rgb.shape[:2]
    side = max(h, w)
    # Separate the print from the paper even on a slightly yellow scan.
    white = np.percentile(rgb[::6, ::6], 95, axis=(0, 1)).astype(np.int16)
    ink = (np.max(white - rgb, axis=2) > 22).astype(np.uint8)
    cv2.fillConvexPoly(ink, frame, 0)
    # Do not let a narrow strip at the edge of the frame become a swatch.
    cv2.polylines(ink, [frame], True, 0, max(2, side // 300))
    size = max(3, (side // 400) | 1)
    solid = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    stats = cv2.connectedComponentsWithStats(solid)[2][1:]
    boxes = [(x, y, a, b) for x, y, a, b, n in stats.tolist()
             if .008*side < a < .14*side and .004*side < b < .32*side
             and n > .58*a*b and .2*a <= b <= 7*a]
    # Require a stack of comparable, aligned boxes. Inset maps, logos,
    # section traces and isolated line symbols do not establish a palette.
    columns = []
    for x, y, a, b in sorted(boxes):
        for group in columns:
            l, _, width, _ = group[0]
            if abs(x-l) < width*.22 and .45*width < a < 2.2*width:
                group.append((x, y, a, b))
                break
        else:
            columns.append([(x, y, a, b)])
    selected = []
    for group in columns:
        if len(group) < 2:
            continue
        width = np.median([a for x, y, a, b in group])
        if width >= .085*side:
            # A large key on a cropped page needs a repeated row layout.
            rows = [b for _, _, a, b in group if abs(a-width) < .1*width and .22*a < b < .85*a]
            if len(rows) < 3 or np.std(rows) > .15*width:
                continue
        if len(group) == 2:
            # With only two samples require equal dimensions, proximity
            # and rectangular coverage to avoid logos and index-map labels.
            (x, y, a, b), (xx, yy, aa, bb) = group
            if (abs(y-yy) > 2.5*width or abs(a-aa) > .08*width or abs(b-bb) > .15*b
                    or any(solid[t:t+h0, l:l+w0].mean() < .9 for l, t, w0, h0 in group)):
                continue
        if sum(b for x, y, a, b in group) < .30*min(len(group), 3)*width:
            continue
        if sum(.65*width < a < 1.42*width for x, y, a, b in group) < min(3, len(group)):
            continue
        # Closing can turn the first word of a heading into a small block
        # aligned with the key. Retain compact samples with actual ink fill
        # or a full-width frame, checking the ink before closing.
        def heading(box):
            x, y, a, b = box
            if a >= .65*width or b >= .24*width:
                return False
            patch = ink[y:y+b, x:x+a]
            return patch.mean() < .75 and patch.mean(axis=1).max() < .9

        group = [box for box in group if not heading(box)]
        # A nearly white swatch can have only the outline of its neighbours.
        left = round(np.median([x for x, y, a, b in group]))
        lo, hi = max(0, left-round(width*.25)), min(w, left+round(width*1.25))
        outlines = cv2.findContours(ink[:, lo:hi], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in outlines:
            x, y, a, b = cv2.boundingRect(contour)
            x += lo
            if (abs(x-left) < .1*width and .85*width < a < 1.12*width and .27*a < b < .8*a
                    and cv2.contourArea(contour) > .84*a*b
                    and any(abs(y-yy) < width*1.5 for _, yy, _, _ in group)
                    and all(y+b <= yy+3 or y >= yy+hh-3 for _, yy, _, hh in group)):
                group.append((x, y, a, b))
        # A diagonal inside a pale box can break its closed contour.
        stripe = ink[:, left:left+int(width)]
        lines = np.where(stripe.mean(axis=1) > .84)[0]
        for top, bottom in zip(lines, lines[1:]):
            if not .26*width < bottom-top < .75*width:
                continue
            if (not any(abs(top-yy) < width*1.5 for _, yy, _, _ in group)
                    or any(top < yy+hh-3 and bottom > yy+3 for _, yy, _, hh in group)):
                continue
            edge = ink[top:bottom, max(0, left-6):left+int(width)+6]
            if min(edge[:, :12].mean(axis=0).max(), edge[:, -12:].mean(axis=0).max()) > .7:
                group.append((left, int(top), int(width), int(bottom-top)))
        selected.append((width, sorted(group, key=lambda box: box[1])))
    # Tiny two-row keys next to an inset are not part of a larger
    # stratigraphic legend elsewhere on the page.
    primary = max(selected, key=lambda col: len(col[1]), default=None)
    if primary and len(primary[1]) >= 3:
        selected = [(width, group) for width, group in selected
                    if len(group) >= 3 or .8*primary[0] <= width <= 1.2*primary[0]]
        for _, group in selected:
            _extend_pale_top(ink, group)
        _extend_rows(ink, selected)
    return selected


def _extend_pale_top(ink, group):
    """Track aligned outlines above a printed key, even if widths vary below."""
    x, y, w, h = group[0]
    if not .25*w < h < .65*w:
        return
    # A skewed legend can drift sideways. Track both sides of each box,
    # using the previous row rather than the median x of the full column.
    found = []
    pad = max(2, round(.07*w))
    while y > h and x >= pad and x+w+pad <= ink.shape[1]:
        start = max(0, y-round(1.6*h))
        patch = ink[start:y, x-pad:x+w+pad]
        lines = np.flatnonzero(patch[:, 2*pad:-2*pad].mean(1) > .72)
        candidates = []
        for a, b in zip(lines, lines[1:]):
            if not (.73*h < b-a < 1.2*h and 2 <= len(patch)-b <= .55*h):
                continue
            sides = patch[a:b+1].mean(0)
            left = int(sides[:2*pad].argmax())
            right = len(sides)-2*pad+int(sides[-2*pad:].argmax())
            if min(sides[left], sides[right]) > .72 and abs(right-left-w) < .09*w:
                candidates.append((x-pad+left, start+int(a), right-left+1, int(b-a)+1))
        if len(candidates) != 1:
            break
        x, y, _, _ = candidates[0]
        found.append(candidates[0])
    if len(found) >= 2:
        group[:0] = reversed(found)


def _extend_rows(ink, columns):
    """Follow rows with at least three mutually supporting rectangles."""
    boxes = [box for _, group in columns for box in group]
    for _, group in columns:
        for x, y, w, h in list(group):
            if not .25*w < h < .7*w:
                continue
            top, bottom = max(0, y-h//3), y+h+h//3
            contours = cv2.findContours(ink[top:bottom], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
            for direction in (-1, 1):
                adjacent = any(.9*w < direction*(x-xx) < 1.5*w and abs(y-yy) < .15*h
                               and abs(ww-w) < .12*w and abs(hh-h) < .16*h
                               for xx, yy, ww, hh in boxes)
                # Require a full rectangular contour of the same dimensions.
                # This also recovers pale, patterned samples with white paper.
                last, level = x, y
                row = []
                for contour in sorted(contours, key=lambda c: direction*cv2.boundingRect(c)[0]):
                    xx, yy, ww, hh = cv2.boundingRect(contour)
                    yy += top
                    if (not .98*w < direction*(xx-last) < 1.5*w or abs(yy-level) > .18*h
                            or abs(w-ww) > .1*w or abs(h-hh) > .15*h
                            or cv2.contourArea(contour) < .84*ww*hh):
                        continue
                    row.append((xx, yy, ww, hh))
                    last, level = xx, yy
                # If the next box already anchors another column, let that
                # column extend the row, preserving its scale and ordering.
                if not adjacent and (len(row) < 2 or any(
                        abs(row[0][0]-a) < w*.5 and abs(row[0][1]-b) < h*.5
                        for a, b, _, _ in boxes)):
                    continue
                for xx, yy, ww, hh in row:
                    if not any(abs(xx-a) < w*.5 and abs(yy-b) < h*.5 for a, b, _, _ in boxes):
                        group.append((xx, yy, ww, hh))
                        boxes.append(group[-1])
        group.sort(key=lambda box: (box[1], box[0]))


def _inset_triangles(gray, width):
    """Find repeated left-pointing wedges by their two printed borders.

    An inset can share the enclosing unit's paper color. A color clustering
    pass alone would miss it. Reject isolated line crossings and stippling.
    """
    if width < 40 or len(gray) < 1.45*width or not .9*width <= gray.shape[1] <= 1.18*width:
        return []
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    ink = np.pad(np.minimum(ink.astype(np.float32)/50, 1), ((4, 4), (0, 0)))
    scores = []
    inset = max(2, int(.05*width))
    for length in range(int(.38*width), int(.77*width), max(3, round(width*.04))):
        x = np.arange(inset, length)
        for dy in range(int(.165*width), int(.31*width), max(2, round(width*.025))):
            line = np.zeros((2*dy+1, length), np.float32)
            line[np.rint(dy*x/length).astype(int), length-1-x] = 1/len(x)
            a = cv2.matchTemplate(ink, line, cv2.TM_CCORR)
            b = cv2.matchTemplate(ink, line[::-1], cv2.TM_CCORR)
            match = .55*np.minimum(a, b) + .225*(a+b)
            match[:, :max(0, match.shape[1]-int(width*.18))] = 0
            for row in np.flatnonzero(match.max(1) > .82):
                col = int(match[row].argmax())
                scores.append((match[row, col], int(row)+dy-4, col, length, dy))
    peaks = []
    for _, y, x, length, dy in sorted(scores, reverse=True):
        if all(abs(y-other) > .29*width for other, *_ in peaks):
            peaks.append((y, x, length, dy))
    if len(peaks) < 2:
        return []
    return sorted(peaks)


def _samples(patch, width):
    """Split joined columns only where a distinct fill has spatial support."""
    h, w = patch.shape[:2]
    pad = max(2, round(.045*width))
    if min(h, w)-2*pad < 4:
        return []
    # A full-width printed separator is stronger evidence than a small
    # difference in color. Compare with paper on BOTH sides of the line
    # to handle dark swatches without splitting a repeated hatch.
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    wedges = _inset_triangles(gray, width)
    if wedges:
        # Sample the uninterrupted parent strip, then each inset separately.
        right = min(x for _, x, _, _ in wedges) - pad
        if right-pad >= 9:
            samples = [(pad, pad, right, min(h-pad, round(width)))]
            for y, x, length, dy in wedges:
                radius = max(4, round(.40*dy))
                samples.append((x+round(.45*length), max(0, y-radius),
                                w-pad, min(h, y+radius+1)))
            # Keep non-triangular insets in the gaps between wedge groups.
            for a, b, c, d in _samples_plain(patch, width, gray):
                if (a > w//2 and wedges[0][0] < b < wedges[-1][0]
                        and all(abs((b+d)/2-y) > dy+pad for y, _, _, dy in wedges)):
                    samples.append((a, b, c, d))
            return sorted(samples, key=lambda b: b[1])
    return _samples_plain(patch, width, gray)


def _samples_plain(patch, width, gray):
    h, w = patch.shape[:2]
    pad = max(2, round(.045*width))
    size = min(h-2*pad, w-2*pad, max(6, round(.23*width)))
    if w < 1.3*width and h > .50*width:
        strip = gray[:, pad:w-pad].astype(np.int16)
        offset = max(3, round(.07*width))
        contrast = np.minimum(strip[:-2*offset], strip[2*offset:])-strip[offset:-offset]
        if np.median(gray) > 180:
            rows = np.flatnonzero((gray < 175).mean(axis=1) > .8)
        else:
            rows = np.flatnonzero((contrast > 32).mean(axis=1) > .78) + offset
        lines = [int(group[0]) for group in np.split(rows, np.flatnonzero(np.diff(rows) > offset)+1)
                 if len(group)]
        cuts = [0]
        for i, row in enumerate(lines):
            prev = lines[i-1] if i else 0
            following = lines[i+1] if i+1 < len(lines) else h
            if min(row-prev, following-row) >= .24*width:
                cuts.append(row)
        if len(cuts) > 1:
            return [(a, b+top, c, d+top) for top, bottom in zip(cuts, cuts[1:]+[h])
                    for a, b, c, d in _samples(patch[top:bottom], width)]
    if h <= .62*width and w < 1.25*width:
        return [(pad, pad, w-pad, h-pad)]
    lab = cv2.cvtColor(cv2.medianBlur(patch, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] *= 100/255
    # Look for coherent interiors rather than clustering individual ink pixels.
    windows = []
    step = max(2, size//3)
    for y in range(pad, h-size-pad+1, step):
        for x in range(pad, w-size-pad+1, step):
            pixels = lab[y:y+size, x:x+size].reshape(-1, 3)
            center = np.median(pixels, axis=0)
            if center[0] > 97 and np.linalg.norm(center[1:]-128) < 5:
                continue
            noise = np.linalg.norm(pixels-center, axis=1)
            if (noise < 9).mean() > .70:
                windows.append((float(np.mean(np.minimum(noise, 20))), center, (x, y, x+size, y+size)))
    if not windows:
        return []
    centers = np.array([v[1] for v in windows])
    result = []
    for noise, color, box in sorted(windows, key=lambda v: v[0]):
        if any(np.linalg.norm(color-ref) < 12 for ref, _ in result):
            continue
        if np.count_nonzero(np.linalg.norm(centers-color, axis=1) < 6) >= 3:
            result.append((color, box))
    return sorted([box for _, box in result], key=lambda b: b[1])


def detect_legend(image, context):
    if context is None:
        raise ValueError('برای GeoTIFF بدون حاشیه، نمونه‌های راهنما یا پروفایل همین تصویر را وارد کنید.')
    scale = min(1., 4500/max(image.size))
    small = image.resize(tuple(round(d*scale) for d in image.size), Image.Resampling.LANCZOS)
    rgb = np.asarray(small)
    frame = np.array([context.corners[k] for k in ('TL', 'TR', 'BR', 'BL')])
    columns = _columns(rgb, np.rint(frame*scale).astype(np.int32))
    entries = []
    for width, group in columns:
        for x, y, w, h in group:
            for a, b, c, d in _samples(rgb[y:y+h, x:x+w], width):
                if x+c > rgb.shape[1] or y+d > rgb.shape[0]:
                    continue
                box = [round(v/scale) for v in (x+a, y+b, x+c, y+d)]
                uid = len(entries)+1
                entries.append(dict(unit_id=uid, sample_bbox=box, code_raw=f'L{uid:02d}',
                                    description_fa=f'نمونهٔ {uid} از راهنمای اسکن'))
    if len(entries) < 2 or len(entries) > 200:
        raise ValueError('ستون‌های راهنمای رنگی با اطمینان پیدا نشدند. نمونه‌های راهنما یا پروفایل همین اسکن را وارد کنید.')
    return entries


def legend_preview(image, entries, path):
    """Numbered, source-backed sample sheet for comparison with the scan."""
    cols = min(len(entries), 6)
    sheet = Image.new('RGB', (cols*154, 104*((len(entries)+cols-1)//cols)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, entry in enumerate(entries):
        x, y = (i % cols)*154, (i // cols)*104
        crop = image.crop(entry['sample_bbox'])
        crop = crop.resize(tuple(max(1, round(d*min(136/crop.width, 64/crop.height))) for d in crop.size))
        sheet.paste(crop, (x+8, y+6))
        draw.rectangle((x+8, y+73, x+43, y+92), tuple(entry['color_rgb']), '#999999')
        draw.text((x+50, y+74), entry.get('code_raw') or str(entry['unit_id']), fill='black', font_size=14)
    sheet.save(path)
