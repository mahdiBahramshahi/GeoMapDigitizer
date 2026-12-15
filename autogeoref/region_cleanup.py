"""Conservative, image-supported cleanup of connected classification regions."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .map_digitization import rgb_lab


def clean_regions(labels, rgb, mask, *, min_area=64, contrast_limit=8.0):
    """Merge small low-contrast regions into their dominant touching neighbour.

    Strongly contrasting islands are retained, even below min_area: a small
    enclosed formation is not automatically noise. Areas are working pixels.
    """
    if min_area < 0 or contrast_limit < 0:
        raise ValueError('Region cleanup settings must be non-negative')
    result = labels.copy()
    lab = rgb_lab(np.asarray(rgb, dtype=np.uint8))
    removed = pixels = preserved = 0
    structure = ndi.generate_binary_structure(2, 1)
    for unit in np.unique(labels[mask]):
        components, count = ndi.label((labels == unit) & mask, structure)
        sizes = np.bincount(components.ravel())
        boxes = ndi.find_objects(components)
        for component in range(1, count + 1):
            if sizes[component] >= min_area:
                continue
            box = boxes[component - 1]
            if box is None:
                continue
            expanded = tuple(slice(max(0, s.start - 2), min(n, s.stop + 2)) for s, n in zip(box, labels.shape))
            region = components[expanded] == component
            neighbours = ndi.binary_dilation(region, structure=structure, iterations=2) & ~region & mask[expanded]
            nearby = result[expanded][neighbours]
            nearby = nearby[(nearby != unit) & (nearby != 0)]
            if not len(nearby):
                continue
            ids, counts = np.unique(nearby, return_counts=True)
            replacement = ids[np.argmax(counts)]
            border = neighbours & (result[expanded] == replacement)
            difference = float(np.linalg.norm(np.median(lab[expanded][region], axis=0) - np.median(lab[expanded][border], axis=0)))
            if difference >= contrast_limit:
                preserved += 1
                continue
            view = result[expanded]
            view[region] = replacement
            removed += 1
            pixels += int(sizes[component])
    return result, {'method': 'connected regions with source-color boundary evidence',
                    'min_area_work_pixels': min_area, 'contrast_limit_lab': contrast_limit,
                    'merged_regions': removed, 'merged_pixels': pixels,
                    'small_contrasting_regions_retained': preserved}
