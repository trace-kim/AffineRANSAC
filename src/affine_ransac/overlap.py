"""Match the contacts that two neighbouring SEM tiles both see in their overlap strip.

Points are in mask coordinates using the NOMINAL tile placement (tile-local + tile centre).
The same physical contact seen by both tiles should land at almost the same position; the
small difference between the two measurements is what stitching corrects later.
"""

import numpy as np

from affine_ransac.matching import match_points


def overlap_box(center_a, fov_a, center_b, fov_b):
    """Overlap rectangle of two tiles, as (x_min, x_max, y_min, y_max) in nm, or None.

    center_*: (x, y) tile centre in nm; fov_*: (width, height) of the tile in nm.
    """
    x_min = max(center_a[0] - fov_a[0] / 2, center_b[0] - fov_b[0] / 2)
    x_max = min(center_a[0] + fov_a[0] / 2, center_b[0] + fov_b[0] / 2)
    y_min = max(center_a[1] - fov_a[1] / 2, center_b[1] - fov_b[1] / 2)
    y_max = min(center_a[1] + fov_a[1] / 2, center_b[1] + fov_b[1] / 2)
    if x_min >= x_max or y_min >= y_max:
        return None
    return x_min, x_max, y_min, y_max


def overlapping_pairs(centers: np.ndarray, fovs: np.ndarray):
    """All tile pairs (i, j, box) with i < j whose fields of view overlap (including corner-only
    overlaps, which usually hold few contacts).

    centers, fovs: (N, 2) tile centres and (width, height), nm.
    Every tile is compared with all the later ones at once (overlap_box's arithmetic on whole arrays: the same
    boxes in the same order), a block of tiles at a time, so that thousands of tiles take seconds less.
    """
    centers, fovs = np.asarray(centers, dtype=float), np.asarray(fovs, dtype=float)
    n = len(centers)
    if not (np.isfinite(centers).all() and np.isfinite(fovs).all()):  # as overlap_box compares them, one by one
        return [(i, j, box) for i in range(n) for j in range(i + 1, n)
                if (box := overlap_box(centers[i], fovs[i], centers[j], fovs[j])) is not None]
    low, high = centers - fovs / 2, centers + fovs / 2
    pairs = []
    block = max(1, 2_000_000 // max(n, 1))  # tiles compared at once: about 2 million pairs of tiles in memory
    for start in range(0, n, block):
        first = np.arange(start, min(start + block, n))
        box_low = np.maximum(low[first, None, :], low[None, :, :])     # (block, n, 2): x_min, y_min
        box_high = np.minimum(high[first, None, :], high[None, :, :])  # x_max, y_max
        overlap = (box_low < box_high).all(axis=2) & (np.arange(n)[None, :] > first[:, None])
        rows, others = np.nonzero(overlap)  # row by row, the other tile ascending
        boxes = np.column_stack([box_low[rows, others, 0], box_high[rows, others, 0],
                                 box_low[rows, others, 1], box_high[rows, others, 1]])
        pairs.extend((i, j, tuple(box)) for i, j, box in zip(first[rows].tolist(), others.tolist(), boxes))
    return pairs


def points_in_box(points: np.ndarray, box, margin: float = 0.0) -> np.ndarray:
    """Indices of the points inside box, grown by margin on every side."""
    x_min, x_max, y_min, y_max = box
    x, y = points[:, 0], points[:, 1]
    inside = (x >= x_min - margin) & (x <= x_max + margin) & (y >= y_min - margin) & (y <= y_max + margin)
    return np.flatnonzero(inside)


def match_overlap(points_a: np.ndarray, points_b: np.ndarray, box, max_distance: float):
    """Pair the contacts of tile A and tile B that lie in their overlap box.

    The box is grown by max_distance, so a contact right at the box edge is still
    found even if one tile's nominal placement is slightly off.

    Returns:
        (ia, ib): indices into points_a and points_b; points_a[ia[k]] and points_b[ib[k]]
        are the same physical contact.
    """
    in_a = points_in_box(points_a, box, margin=max_distance)
    in_b = points_in_box(points_b, box, margin=max_distance)
    ja, jb = match_points(points_a[in_a], points_b[in_b], max_distance)
    return in_a[ja], in_b[jb]
