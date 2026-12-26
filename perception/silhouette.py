"""Recover a grid layout from complete colored silhouettes in calibrated RGB."""
import numpy as np
from scipy.spatial import ConvexHull

from perception.layout import GRID, GRID_POINTS
from planning.structure import Target

STRIDE = 4


def bits(mask):
    return int.from_bytes(np.packbits(mask), "little")


def projected_masks(camera):
    """Encode low-resolution convex projected brick envelopes as bit sets."""
    shape = tuple((n+STRIDE-1)//STRIDE for n in (camera.height, camera.width))
    for points in camera.project(GRID_POINTS)/STRIDE:
        left, top = np.clip(np.floor(points.min(axis=0)).astype(int), 0, shape[::-1])
        right, bottom = np.clip(np.ceil(points.max(axis=0)).astype(int)+1, 0, shape[::-1])
        y, x = np.ogrid[top:bottom, left:right]
        interior = np.ones((bottom-top, right-left), dtype=bool)
        for a, b, c in ConvexHull(points).equations:
            interior &= a*x + b*y + c <= 0
        raster = np.zeros(shape, dtype=bool)
        raster[top:bottom, left:right] = interior
        yield bits(raster)


def recover_silhouette(cameras, images):
    """Require a unique supported layout that explains every RGB foreground."""
    cameras, images = tuple(cameras), tuple(images)
    if (len(cameras) not in (2, 3) or len(images) != len(cameras)
            or len({camera.name for camera in cameras}) != len(cameras)):
        raise ValueError("Silhouette matching requires two or three distinct calibrated views")
    for camera, rgb in zip(cameras, images, strict=True):
        if rgb.shape != (camera.height, camera.width, 3):
            raise ValueError("RGB resolution differs from camera calibration")
    reduced = [rgb[::STRIDE, ::STRIDE] for rgb in images]
    projected = tuple(tuple(projected_masks(camera)) for camera in cameras)
    foreground = [bits(np.ptp(image, axis=2) > 60) for image in reduced]
    try:
        return search_layout(foreground, projected)
    except ValueError as original:
        try:
            contrasting = [background_contrast(image, masks)
                           for image, masks in zip(reduced, projected, strict=True)]
        except ValueError:
            raise original from None
        return search_layout(contrasting, projected)


def background_contrast(image, projections):
    """Learn background chromaticity from pixels beyond all legal brick poses."""
    union = 0
    for mask in projections:
        union |= mask
    shape = image.shape[:2]
    packed = np.frombuffer(union.to_bytes((shape[0]*shape[1]+7)//8, "little"), dtype=np.uint8)
    plate_region = np.unpackbits(packed)[:shape[0]*shape[1]].reshape(shape).astype(bool)
    bright = image.max(axis=2) > 25
    reference = bright & ~plate_region
    if np.count_nonzero(reference) < 30:
        raise ValueError("Too little visible background to estimate its color")
    chromaticity = image / np.maximum(1, image.sum(axis=2, keepdims=True))
    background = np.median(chromaticity[reference], axis=0)
    difference = np.linalg.norm(chromaticity-background, axis=2)
    cutoff = max(.13, 4*np.median(difference[reference]))
    return bits(bright & plate_region & (difference > cutoff))


def search_layout(foreground, projected):
    counts = [mask.bit_count() for mask in foreground]
    if min(counts) < 30:
        raise ValueError("Too little foreground evidence for silhouette matching")

    candidates = {}
    for index, masks in enumerate(zip(*projected, strict=True)):
        if all(mask and (mask & ~seen).bit_count() <= .07*mask.bit_count()+2
               for mask, seen in zip(masks, foreground, strict=True)):
            candidates[index] = masks
    footprints = {index: GRID[index].footprint for index in candidates}
    visited = set()
    matches = []

    def search(indices, union):
        if indices in visited:
            return
        visited.add(indices)
        if len(visited) > 10000:
            raise ValueError("Silhouette search found too many plausible layouts")
        if indices:
            differences = [(candidate ^ seen).bit_count()/count
                           for candidate, seen, count in zip(union, foreground, counts, strict=True)]
            if max(differences) < .18:
                matches.append((2*sum(differences)/len(differences), max(differences), indices))
        if len(indices) == 5:
            return

        for index, masks in candidates.items():
            if index in indices:
                continue
            layer = GRID[index].layer
            footprint = footprints[index]
            if any(GRID[other].layer == layer and footprint & footprints[other]
                   for other in indices):
                continue
            if layer and not any(GRID[other].layer == layer-1 and footprint & footprints[other]
                                 for other in indices):
                continue
            search(indices | {index}, tuple(covered | mask for covered, mask in zip(union, masks, strict=True)))

    search(frozenset(), (0,)*len(foreground))
    matches.sort(key=lambda match: match[0])
    if (not matches or matches[0][1] > .12
            or (len(matches) > 1 and matches[1][0]-matches[0][0] < .025)):
        raise ValueError("No unique layout explains the colored silhouettes")
    return Target(tuple(GRID[index] for index in matches[0][2]))
