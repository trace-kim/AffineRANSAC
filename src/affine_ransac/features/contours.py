"""Find the contours of any pattern in an SEM image (docs/SPEC.md S2, D155).

Nothing is assumed about the pattern: no shape, size or direction, and a region need not lie inside the image
(contacts: features.contact; horizontal lines: features.lines). A contour is a run of edge points in order, each with
the direction its edge faces: out of its region.

- detect_contours(): the same threshold as for contacts (features.contact.contact_mask). Every region of the mask
  (area limits as for contacts) gives its whole boundary: its outer one and that of each hole in it. The points on
  the image's outermost rows and columns are not edges (the region runs out of the image there) and are taken out:
  a boundary that never gets there is one closed contour, the others fall into open contours, each ending at the
  image border. inner_only (D200; any detection, D201): only the inner contour of every band. The outer contour of
  a band is the boundary of a hole in the region around it, so a region with another region in a hole of it is the
  background and gives no contour, and every other region gives its outer boundary only.
- refine_contours(): each point moves along its direction to the edge by the rule used for contacts
  (features.edges: mid-level, steepest gradient, threshold). Mid-level: each region has its own two levels, as each
  contact.
- in_image_contours(): contours found in an upscaled image (features.contact.upscaled_image) in the image's own
  pixels.
- without_noisy_edges() (D202): the regions whose refined edge scatters across itself by more than a limit
  (edge_noise) left out, all their contours.
- smoothed_contours() (D204, DRAC_Delta's Smooth contours): the scatter of the points smoothed out along each
  contour, by a cubic fitted around each point (Savitzky-Golay).

Pixel frame: (x, y) = (column, row), y pointing down, pixel centres at whole numbers (docs/SPEC.md §3).
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.signal import savgol_filter

from affine_ransac.features.contact import contact_mask
from affine_ransac.features.edges import RULES, crossings, edge_offsets, sample_profiles, without_isolated
from affine_ransac.step_log import StepLog, timed

if TYPE_CHECKING:
    from affine_ransac.features.design_side import DesignSide

LEFT_OUT = ("small", "large")  # why a region gives no contour (and "background": features.design_side, D199;
#                                  "around others": inner_only, D200; "noisy edge": without_noisy_edges, D202)
NOISE_SIGMA = 1.4826  # robust sigma = this × the median absolute deviation (that of a normal distribution)


@dataclass
class Contours:
    """The contours found in one image."""
    points: list[np.ndarray]   # N arrays (M, 2): the points of each contour, in order, (x, y) px
    normals: list[np.ndarray]  # N arrays (M, 2): at each point the unit direction its edge faces, out of its region
    closed: np.ndarray         # (N,) bool: the last point joins the first; False: both ends at the image border
    region: np.ndarray         # (N,) number of the region each contour bounds (with a hole, or cut: several of one)
    threshold: float           # the detection's threshold (grey level)
    left_out: dict[str, int] = field(default_factory=dict)  # regions without a contour, per reason (LEFT_OUT)
    side: "DesignSide | None" = None  # the inner side chosen from the design (D199); None: both sides kept
    edge_noise: np.ndarray | None = None  # (N,) its region's edge noise, px (D202); None: not measured
    noisy: "Contours | None" = None       # the contours left out for their noisy edges (D202), as refined


def detect_contours(image: np.ndarray, dark: bool = True, blur_sigma: float = 1.5, min_area_px: int = 20,
                    max_area_px: int | None = None, method: str = "otsu",
                    normal_span: int = 3, log: StepLog | None = None, equalize: str = "none",
                    clahe_clip: float = 2.0, clahe_tiles: int = 8,
                    inner_only: bool = False) -> tuple[Contours, np.ndarray]:
    """The contours of a grayscale uint8 image at the pixels of the threshold mask (module docstring), and the region
    number of every pixel (0: none), which refine_contours needs. dark: the regions are the darker side.
    log: if given, gets the time of each step and the counts they depend on: the regions of the mask and those kept,
    the pixels in the kept regions' bounding boxes (each region is traced in its own), the boundaries around holes.
    equalize, clahe_clip, clahe_tiles: as for contact_mask (D167); the threshold mask only. inner_only: the inner
    contour of every band only (module docstring); the regions left out as the background are counted in
    left_out["around others"]."""
    with timed(log, "threshold mask"):
        mask, threshold = contact_mask(image, dark, blur_sigma, method, equalize, clahe_clip, clahe_tiles)
    with timed(log, "regions of the mask"):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4 if method == "band" else 8)
    points, normals, closed, region = [], [], [], []
    left_out = dict.fromkeys(LEFT_OUT + (("around others",) if inner_only else ()), 0)
    loop_start = time.perf_counter()
    tracing = cutting = 0.0          # seconds in the two steps of the kept regions
    kept = box_pixels = holes = 0    # kept regions, pixels in their bounding boxes, their boundaries around holes
    for label in range(1, count):  # label 0 is not mask
        left, top, width, height, area = stats[label]
        if area < min_area_px:
            left_out["small"] += 1
            continue
        if max_area_px is not None and area > max_area_px:
            left_out["large"] += 1
            continue
        start = time.perf_counter()
        pixels = (labels[top:top + height, left:left + width] == label).astype(np.uint8)
        boundaries, hierarchy = cv2.findContours(pixels, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        traced = time.perf_counter()
        parents = hierarchy[0][:, 3]
        if inner_only and (parents >= 0).any():
            outer = boundaries[int(np.flatnonzero(parents < 0)[0])].reshape(-1, 2) + [left, top]
            if encloses_region(outer, label, labels, stats, min_area_px):
                left_out["around others"] += 1
                tracing += traced - start
                continue
        kept, box_pixels = kept + 1, box_pixels + int(width) * int(height)
        holes += int((parents >= 0).sum())
        for boundary, parent in zip(boundaries, parents):
            if inner_only and parent >= 0:
                continue  # around a hole: the outer side of a band inside this region
            boundary = boundary.reshape(-1, 2).astype(float) + [left, top]  # crop -> image coordinates
            side = out_of_polygon(boundary) * (-1.0 if parent >= 0 else 1.0)  # a hole: out of the region is into it
            for piece, whole in inside_image(boundary, mask.shape):
                points.append(piece)
                normals.append(side * right_of_tangent(piece, normal_span, whole))
                closed.append(whole)
                region.append(label)
        tracing, cutting = tracing + traced - start, cutting + time.perf_counter() - traced
    if log is not None:
        log.add("go through the regions, leave out by size", time.perf_counter() - loop_start - tracing - cutting)
        log.add("trace every kept region in its bounding box", tracing)
        log.add("cut the boundaries at the image border, direction of every point", cutting)
        log.counts.update(regions=count - 1, kept=kept, box_pixels=box_pixels, holes=holes)
    return Contours(points, normals, np.array(closed, bool), np.array(region, int), float(threshold), left_out), labels


def encloses_region(outer: np.ndarray, label: int, labels: np.ndarray, stats: np.ndarray, min_area_px: int) -> bool:
    """Whether region `label` has another region of at least min_area_px pixels in a hole of it: inside its outer
    boundary (outer: (M, 2) int, image px), which a region not its own can only be in a hole of it. labels, stats: as
    cv2.connectedComponentsWithStats gives them. One pixel of each region whose bounding box lies in this one's is
    tested, until one lies inside."""
    left, top, width, height = stats[label, :4]
    x0, y0, w, h, area = stats.T
    candidates = (x0 >= left) & (y0 >= top) & (x0 + w <= left + width) & (y0 + h <= top + height) & (area >= min_area_px)
    candidates[[0, label]] = False  # 0: the band
    polygon = outer.reshape(-1, 1, 2).astype(np.int32)
    for other in np.flatnonzero(candidates):
        x = x0[other] + int(np.argmax(labels[y0[other], x0[other]:x0[other] + w[other]] == other))  # in its top row
        if cv2.pointPolygonTest(polygon, (float(x), float(y0[other])), False) > 0:
            return True
    return False


def out_of_polygon(boundary: np.ndarray) -> float:
    """+1 if right_of_tangent's vectors point out of a closed boundary (M, 2), -1 if into it: by the sign of its
    area, as features.edges.outward_normals."""
    x, y = boundary[:, 0], boundary[:, 1]
    signed_area = (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2
    return 1.0 if signed_area > 0 else -1.0


def inside_image(boundary: np.ndarray, shape: tuple[int, int]) -> list[tuple[np.ndarray, bool]]:
    """A closed boundary (M, 2) without its points on the outermost rows and columns of an image of this shape:
    [(points, closed)]. None there: the boundary itself, closed. Otherwise the runs of points between them, each
    open (runs of fewer than 2 points are dropped: no direction)."""
    rows, cols = shape
    x, y = boundary[:, 0], boundary[:, 1]
    on_border = (x == 0) | (y == 0) | (x == cols - 1) | (y == rows - 1)
    if not on_border.any():
        return [(boundary, True)]
    start = np.flatnonzero(on_border)[0]  # begin on the border, so that no run goes on from the last point to the first
    boundary, on_border = np.roll(boundary, -start, axis=0), np.roll(on_border, -start)
    runs = np.split(boundary, np.flatnonzero(np.diff(on_border)) + 1)  # in turn on the border, off it, on it, ...
    return [(run, False) for run in runs[1::2] if len(run) >= 2]


def right_of_tangent(points: np.ndarray, span: int, closed: bool) -> np.ndarray:
    """(M, 2) unit vectors at right angles to a contour (M, 2): (ty, -tx) of its unit tangent (tx, ty), all on the
    same side of it. The tangent at point k runs from point k - span to point k + span, which smooths the pixel
    staircase; an open contour's stops at its ends. Where the two coincide (the tip of a 1 px wide spur) there is no
    tangent: (0, 0), so the point is not moved."""
    k = np.arange(len(points))
    if closed:
        ahead, behind = points[(k + span) % len(points)], points[(k - span) % len(points)]
    else:
        ahead, behind = points[np.minimum(k + span, len(points) - 1)], points[np.maximum(k - span, 0)]
    tangent = ahead - behind
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.divide(tangent, length, out=np.zeros_like(tangent), where=length > 0)
    return np.column_stack([tangent[:, 1], -tangent[:, 0]])


def refine_contours(image: np.ndarray, contours: Contours, labels: np.ndarray, dark: bool = True,
                    search_px: float = 5.0, step_px: float = 0.25, blur_sigma: float = 1.0,
                    rule: str = "mid-level", log: StepLog | None = None) -> Contours:
    """The contours with each point moved along its direction (searched from -search_px to +search_px in steps of
    step_px) to its edge by `rule`, on the image lightly smoothed (Gaussian, sigma blur_sigma), as
    features.edges.refine_edges moves a contact's. labels: detect_contours' region numbers. log: if given, gets the
    time of each step."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    if not contours.points:
        return contours
    sign = 1.0 if dark else -1.0  # bright regions: the rules on the negative image, as for contacts
    with timed(log, "smooth the image for the edges"):
        signed = image.astype(np.float32)
        if blur_sigma > 0:
            cv2.GaussianBlur(signed, (0, 0), blur_sigma, dst=signed)
        if sign < 0:
            np.negative(signed, out=signed)
    offsets = np.arange(-search_px, search_px + step_px / 2, step_px)
    all_points, all_normals = np.concatenate(contours.points), np.concatenate(contours.normals)
    with timed(log, "sample the image across the edge at every point"):
        profiles = sample_profiles(signed, all_points, all_normals, offsets)  # each rises going out of its region
    starts = np.cumsum([len(p) for p in contours.points])[:-1]
    parts = np.split(profiles, starts)
    if rule == "steepest gradient":
        with timed(log, "edge position of every point"):
            shifts = np.split(edge_offsets(profiles, offsets), starts)
    else:
        levels = [sign * contours.threshold] * len(parts) if rule == "threshold" else \
            mid_levels(signed, labels, contours.region, parts, offsets, log)
        with timed(log, "edge position of every point, contour by contour"):
            shifts = [without_isolated(crossings(part, offsets, level), closed=whole)
                      for part, level, whole in zip(parts, levels, contours.closed)]
    with timed(log, "move the points to their edges"):
        moved = [p + shift[:, None] * n for p, shift, n in zip(contours.points, shifts, contours.normals)]
    return replace(contours, points=moved)


def mid_levels(signed: np.ndarray, labels: np.ndarray, region: np.ndarray, parts: list[np.ndarray],
               offsets: np.ndarray, log: StepLog | None = None) -> list[float]:
    """Per contour, the edge level of its region: half-way between the region's interior (the median of `signed`
    over its pixels) and its band (the median over the profiles of all its contours of their brightest value from
    the start outward), as features.edges.level_offsets for one contact. parts: the profiles (M, T) of each contour."""
    numbers = np.unique(region)
    with timed(log, "interior level of every region (group pixels and select medians)"):
        from affine_ransac.features.region_medians import region_medians
        interior = dict(zip(numbers, region_medians(signed, labels, numbers)))
    with timed(log, "band level of every contour (from all edge points of its region)"):
        brightest = defaultdict(list)
        for number, part in zip(region, parts):
            brightest[number].append(part[:, offsets >= 0].max(axis=1))
        levels = {number: (interior[number] + np.median(np.concatenate(values))) / 2
                  for number, values in brightest.items()}
        return [levels[number] for number in region]


def in_image_contours(contours: Contours, factor: int) -> Contours:
    """Contours found in an image upscaled by `factor` (upscaled_image), in the pixel frame of the image itself; the
    contours its design side left out too (that side's shift and outlines are in the image's pixels already)."""
    if factor == 1:
        return contours
    points = [(p + 0.5) / factor - 0.5 for p in contours.points]
    side = contours.side if contours.side is None else \
        replace(contours.side, left_out=in_image_contours(contours.side.left_out, factor))
    return replace(contours, points=points, side=side)


def across_edge(points: np.ndarray, normals: np.ndarray, closed: bool, span: int) -> np.ndarray:
    """How far each point of a contour (M, 2) lies from the mean of the points `span` before and after it (itself
    included), along its direction (normals (M, 2)). An open contour's points without span points on both sides,
    and every point of a contour of fewer than 2 span + 1 points, have none: they are not in the result."""
    span = max(int(span), 1)
    width = 2 * span + 1
    if len(points) < width:
        return np.empty(0)
    padded = np.concatenate([points[-span:], points, points[:span]]) if closed else points
    sums = np.cumsum(np.vstack([np.zeros((1, 2)), padded]), axis=0)
    mean = (sums[width:] - sums[:-width]) / width  # the mean of each run of `width` points, centred on its point
    middle = slice(None) if closed else slice(span, len(points) - span)
    return ((points[middle] - mean) * normals[middle]).sum(axis=1)


def edge_noise(contours: Contours, span: int) -> np.ndarray:
    """(N,) per contour, the edge noise of its region (D202): how far the region's edge points scatter across their
    edge, as the robust sigma (NOISE_SIGMA × the median absolute value) of every point's distance from the mean of
    its neighbours (across_edge, `span` points on each side), less the median distance on its contour (the steady
    offset where the edge bends). In the units of the points. NaN: a region without a point that has span neighbours
    on both sides (not measured)."""
    distances = defaultdict(list)
    for points, normals, closed, region in zip(contours.points, contours.normals, contours.closed, contours.region):
        across = across_edge(points, normals, closed, span)
        if len(across):
            distances[region].append(across - np.median(across))
    noise = {region: NOISE_SIGMA * float(np.median(np.abs(np.concatenate(values))))
             for region, values in distances.items()}
    return np.array([noise.get(region, np.nan) for region in contours.region], float)


def without_noisy_edges(detected: Contours, refined: Contours, max_noise_px: float,
                        span: int) -> tuple[Contours, Contours]:
    """detected and refined (the same contours before and after refinement) without the regions whose refined edge
    noise (edge_noise, span points on each side) is above max_noise_px, all their contours; how many regions in
    left_out["noisy edge"]. Both carry the noise of the contours kept (edge_noise) and the contours left out, as
    refined (noisy, with their noise). A region whose noise cannot be measured (too few points) is kept."""
    noise = edge_noise(refined, span)
    noisy = noise > max_noise_px  # NaN: False
    left_out = dict(refined.left_out, **{"noisy edge": len(np.unique(refined.region[noisy]))})

    def part(contours: Contours, which: np.ndarray) -> Contours:
        return replace(contours, points=[p for p, keep in zip(contours.points, which) if keep],
                       normals=[n for n, keep in zip(contours.normals, which) if keep], closed=contours.closed[which],
                       region=contours.region[which], left_out=left_out, edge_noise=noise[which], noisy=None)

    dropped = part(refined, noisy)
    return replace(part(detected, ~noisy), noisy=dropped), replace(part(refined, ~noisy), noisy=dropped)


def smoothed_contours(contours: Contours, window: int) -> Contours:
    """The contours with the scatter of their points smoothed out along each contour (D204): every point's x and y
    are those of a cubic fitted to the `window` points around it (Savitzky-Golay; an even window is taken one more,
    one under 5 as 5), round a closed contour, and at the ends of an open one fitted to the points there are.

    A cubic follows a curved edge, where a moving average cuts the curve short and so shrinks a closed contour (a
    circle of radius R, averaged with a Gaussian of sigma s points, by about s^2 / 2R). Contours of fewer points than
    the window stay as they are; the normals are not changed. DRAC_Delta's refine.smoothed_contours."""
    window = max(int(window), 5) | 1
    points = [savgol_filter(p, window, 3, axis=0, mode="wrap" if whole else "interp") if len(p) >= window else p
              for p, whole in zip(contours.points, contours.closed)]
    return replace(contours, points=points)
