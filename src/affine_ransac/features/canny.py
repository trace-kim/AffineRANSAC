"""The contours of a pattern known by its edges, without a threshold (D206): Canny's edge pixels, followed along each
line and moved between the pixels to the peak of the gradient (Devernay's correction). Ported from DRAC_Delta
(detect.canny_edges, edge_chains, walk_chains, edge_contours, gradient_peaks, sampled), unchanged but the region
numbers: here every line is a region of its own.

- canny_edges(): the mask of the edge pixels, lines one pixel wide along the steepest brightness changes.
- edge_contours(): each line of the mask as a contour, closed or open, its points at the gradient's peak, each with
  the direction its edge faces: towards the brighter side. The contours bound no region and have no grey level.

Pixel frame: (x, y) = (column, row), y pointing down, pixel centres at whole numbers (docs/SPEC.md §3).
"""

import cv2
import numpy as np
from skimage.morphology import thin

from affine_ransac.features.contours import Contours, right_of_tangent

CANNY = "canny"  # the detection that finds edges, not regions (analysis.CHOICES)
CANNY_TOP_SHARE = 0.3  # canny_edges, high 0: this share of the steepest gradient in the image


def canny_edges(image: np.ndarray, blur_sigma: float = 2.0, high: float = 0.0,
                low_ratio: float = 0.5) -> tuple[np.ndarray, float]:
    """Canny's edges of a grayscale uint8 image: (mask, high). The mask (uint8) is 1 on the edge pixels, which form
    lines one pixel wide along the steepest brightness changes; high is the threshold used.

    The image is blurred (Gaussian, blur_sigma) and its gradient taken (Sobel), in grey levels per pixel. An edge
    pixel is a local maximum of the gradient's size across the edge that is above `high`, or above low_ratio x high
    and joined to one above `high` (hysteresis; cv2.Canny, with the gradient's Euclidean size).
    high 0: CANNY_TOP_SHARE of the steepest gradient in the image, so that it follows the image's contrast: fit for a
    pattern whose edges are about equally strong; an image without pattern gives edges of noise.
    """
    smooth = image.astype(np.float32)
    if blur_sigma > 0:
        smooth = cv2.GaussianBlur(smooth, (0, 0), blur_sigma)
    dx, dy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(smooth, cv2.CV_32F, 0, 1) / 8  # grey levels per pixel
    if high <= 0:
        high = CANNY_TOP_SHARE * float(np.hypot(dx, dy).max())
    # cv2.Canny takes the gradient as 16-bit integers: 128 steps per grey level per pixel (at most 127.5 of them)
    edges = cv2.Canny(np.round(dx * 128).astype(np.int16), np.round(dy * 128).astype(np.int16),
                      low_ratio * high * 128, high * 128, L2gradient=True)
    return (edges > 0).astype(np.uint8), float(high)


def edge_chains(edges: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """The pixels of thin lines (a mask, 1 = line; canny_edges) in order along each line: [(pixels (M, 2) as (x, y),
    closed)]. A line that closes on itself is closed; the others are open, each from one end to the other, a line
    that branches as several (walk_chains).

    The mask is thinned first, to lines no pixel of which can go without breaking them (skimage's thin): Canny's
    slanted edges are staircases whose steps overlap by a pixel, and round such a line the walk comes to other pixels
    on its way back than on its way out. (A mask of wider regions is thinned to their middle lines.)
    """
    walks, hierarchy = cv2.findContours(thin(edges).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:  # no line
        return []
    # the walk round the outside of every group of joined pixels (those round the holes in it walk the same pixels)
    return [chain for walk, (_, _, _, parent) in zip(walks, hierarchy[0]) if parent < 0
            for chain in walk_chains(walk.reshape(-1, 2))]


def walk_chains(walk: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """The lines in one walk (N, 2) of cv2.findContours round a group of joined line pixels: [(pixels, closed)].

    The walk goes once round a closed line, and comes to each of its pixels once. Along an open line it goes out and
    back, and comes to each pixel twice. So the walk is followed, keeping the path of the pixels it comes to for the
    first time; where it is on pixels it has been on before, either it has closed a loop (it comes back to the path
    far behind: the path from there is a closed line), or it has turned round and walks back (what it walks back over
    is taken off the path, as an open line: a spur of a closed line, a branch, or the line itself). The path left at
    the end is a closed line, or the pixel the walk began at, part-way along an open line: the two parts of that line
    are joined there.
    """
    n = len(walk)
    key = walk[:, 0].astype(np.int64) + (walk[:, 1].astype(np.int64) << 32)
    _, index, inverse = np.unique(key, return_index=True, return_inverse=True)
    first = index[inverse]  # for each step of the walk, the step that first came to its pixel
    new = first == np.arange(n)
    if new.all():
        return [(walk, n >= 3)]
    new &= np.roll(new, 1) | np.roll(new, -1)  # one new pixel between old ones: a corner cut short on the way out
    pieces = np.split(np.arange(n), np.flatnonzero(np.diff(new)) + 1)  # in turn new, old, new, ... steps
    path = np.empty(0, int)  # steps of the walk, rising
    closed, hanging = [], []  # hanging: (steps walked back over, the step of the path they hang from)
    for number, piece in enumerate(pieces):
        if new[piece[0]]:
            path = np.concatenate([path, piece])
            continue
        at = np.searchsorted(path, first[piece[0]])
        if at < len(path) - 3 and path[at] == first[piece[0]]:  # back on the path, and not by turning round: a loop
            closed.append(path[at:])
            path = path[:at + 1]
        back_to = 0 if number == len(pieces) - 1 else first[piece[-1]]  # the walk ends where it began
        at = np.searchsorted(path, back_to)
        if at < len(path) - 1 and path[at] == back_to:
            hanging.append((path[at + 1:], back_to))
            path = path[:at + 1]
    if len(path) >= 3:  # never walked back over: a closed line
        closed.append(path)
        opened = [steps for steps, _ in hanging]
    else:  # one open line through what is left: a line that hangs from its start, backwards, and one from its end
        at_start = [k for k, (_, back_to) in enumerate(hanging) if back_to == path[0]][:1]
        at_end = [k for k, (_, back_to) in enumerate(hanging) if back_to == path[-1] and k not in at_start][-1:]
        before = hanging[at_start[0]][0][::-1] if at_start else path[:0]
        after = hanging[at_end[0]][0] if at_end else path[:0]
        opened = [np.concatenate([before, path, after])]
        opened += [steps for k, (steps, _) in enumerate(hanging) if k not in at_start + at_end]  # the branches
    return [(walk[steps], True) for steps in closed] + [(walk[steps], False) for steps in opened]


def edge_contours(edges: np.ndarray, image: np.ndarray, min_points: int = 20, normal_span: int = 3,
                  blur_sigma: float = 2.0) -> Contours:
    """The lines of an edge mask (canny_edges) as contours: each line of min_points pixels or more (edge_chains; the
    shorter ones are counted in left_out["short"]), closed or open.

    Each pixel of a line is moved across the line to where the gradient of the image (blurred with blur_sigma, as
    canny_edges blurs it) is steepest between the pixels (gradient_peaks): Canny's edges with Devernay's correction.
    At each point the direction its edge faces: across the line (right_of_tangent, +-normal_span points), towards the
    brighter side (one side for the whole line: the one most of its points have). Each line is a region of its own
    (numbered from 1; DRAC_Delta numbers them all 0), so that a region's edge noise is a line's (D202); no threshold
    (NaN).
    """
    smooth = image.astype(np.float32)
    if blur_sigma > 0:
        smooth = cv2.GaussianBlur(smooth, (0, 0), blur_sigma)
    gradient = np.dstack([cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)])
    size = np.hypot(gradient[..., 0], gradient[..., 1])
    points, normals, closed = [], [], []
    left_out = {"short": 0}
    for chain, whole in edge_chains(edges):
        if len(chain) < min_points:
            left_out["short"] += 1
            continue
        uphill = gradient[chain[:, 1], chain[:, 0]].astype(float)  # at each pixel: towards the brighter side
        placed = gradient_peaks(size, chain.astype(float), uphill)
        normal = right_of_tangent(placed, normal_span, whole)
        points.append(placed)
        normals.append(normal if np.sign((normal * uphill).sum(axis=1)).sum() >= 0 else -normal)
        closed.append(whole)
    return Contours(points, normals, np.array(closed, bool), np.arange(1, len(points) + 1), np.nan, left_out)


def gradient_peaks(size: np.ndarray, pixels: np.ndarray, uphill: np.ndarray) -> np.ndarray:
    """Edge pixels (M, 2) moved to the peak of the gradient's size across their edge, between the pixels (Devernay's
    correction of Canny's edges): (M, 2).

    size: the size of the image's gradient at every pixel; uphill (M, 2): the gradient at each edge pixel, which
    points across the edge. A parabola through the size at the pixel and one pixel before and after it across the
    edge (sampled between the pixels) has its top where the edge is: at most one pixel away; a pixel that is no peak
    (no top, no gradient) stays. Taking the gradient at the pixels first, and its peak after, keeps what sampling the
    image along a line and differentiating that loses: there the gradient is flat within a pixel.
    """
    length = np.linalg.norm(uphill, axis=1, keepdims=True)
    across = np.divide(uphill, length, out=np.zeros_like(uphill), where=length > 0)
    behind, at, ahead = (sampled(size, pixels + k * across) for k in (-1, 0, 1))
    bend = behind - 2 * at + ahead
    shift = np.where(bend < 0, 0.5 * (behind - ahead) / np.where(bend < 0, bend, 1.0), 0.0)
    return pixels + np.clip(shift, -1, 1)[:, None] * across


def sampled(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(M,) the image between its pixels at points (M, 2) (x, y), bilinear; beyond the image: at its border."""
    rows, cols = image.shape
    x, y = np.clip(points[:, 0], 0, cols - 1), np.clip(points[:, 1], 0, rows - 1)
    left, top = np.minimum(x.astype(int), cols - 2), np.minimum(y.astype(int), rows - 2)
    fx, fy = x - left, y - top
    return (image[top, left] * (1 - fx) * (1 - fy) + image[top, left + 1] * fx * (1 - fy)
            + image[top + 1, left] * (1 - fx) * fy + image[top + 1, left + 1] * fx * fy)
