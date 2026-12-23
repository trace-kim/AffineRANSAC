"""Contours compared with the design (docs/SPEC.md S6, *Contours against the design*, D207): for pattern contours.

An image's .oas clip is ideal, so its outline, sampled into edge points that face out of the drawn shapes, is compared
with the image's contours as two images are compared by the stitching by contours (contour_stitching): by how far their
edges lie apart across the edges, edges facing the same way only. Two things differ from comparing two images:
- the gate is the design tolerance, not GATE_PX pixels: a contour lies on one side of the white band, and the mask
  has its own size error, so every edge of a pattern can lie some nm off its design edge;
- a clip may draw the area around the patterns: its edges then face the other way (clip_tone).

- design_edges(): a clip's drawn shapes as edge points, the clip's own frame left out.
- best_offset(), clip_tone(): one image's contours against its clip at the nominal placement, searched over a window;
  which way the clip draws.
- placed_clips(), around_rows(): the clips where the design stitching put them, end to end; the design around an
  image (its clip, and beyond its field its neighbours'), as far as its edge points can reach.
- design_offsets(): every image's offset SEM − design where the stitchings put it, each image following its placed
  neighbours (as registration.design_errors_after_stitching does for contacts, D143): one image after the other, or
  all that can go at the same time (D223), which is what a run with a GPU does. OnDesign lines them up either way.
The patterns are then measured against the design by contour_units (D215, D216).
"""

from dataclasses import dataclass, field

import numba
import numpy as np

from affine_ransac.contour_compute import current
from affine_ransac.contour_pairs import nearest_points
from affine_ransac.contour_places import Around, OverlapEdges, edge_pairs, overlap_edges
from affine_ransac.contour_stitching import (GATE_PX, MIN_POINTS, SHARED_NOISE_PX, WELL_MEASURED, EdgePoints,
                                             across_distances, as_good, capped_rms, coarse_fit, exact_fits,
                                             facing_tree, grid_shifts, mismatch, separate_groups, thinned, tile_box)
from affine_ransac.overlap import points_in_box
from affine_ransac.registration import MIN_FOLLOWED
from affine_ransac.step_log import StepLog, timed

FRAME_PX = GATE_PX  # design edge points closer than this many pixels to the field's border are left out (the clip's frame)
CORNER_DEG = 45.0   # a design outline has a corner where it turns by at least this much (corner_margin_nm)
REACH_GATES = 8     # an image is lined up with the design it can reach by moving this many gates from where it starts


@dataclass
class DesignEdges:
    """A clip's outlines as edge points (design_edges): every closed outline, a drawn shape's or one of its holes'."""
    points: EdgePoints     # tile-local nm, each facing out of its drawn shape (into a hole on a hole's outline)
    to_corner: np.ndarray  # (M,) nm from each point along its side to the nearest corner (CORNER_DEG) at its ends
    # (M,) the stretch of outline each point is on, numbered in the clip: the kept points of one outline that follow
    # each other with no point left out between them (a whole outline is one stretch; one the frame cuts, one per run)
    stretch: np.ndarray
    end: np.ndarray        # (M,) bool: the point ends its stretch, the point before or after it along its outline
                           # being left out (the clip's frame cuts the outline there)

    def reversed(self) -> "DesignEdges":
        """The same edges facing the other way: those of a clip that draws the area around the patterns."""
        return DesignEdges(EdgePoints(self.points.xy, -self.points.normals, self.points.step_nm), self.to_corner,
                           self.stretch, self.end)

    def moved(self, shift) -> EdgePoints:
        return self.points.moved(shift)


def signed_area(ring: np.ndarray) -> float:
    """The area of a ring (N, 2), positive if it runs anticlockwise (x right, y up)."""
    x, y = ring[:, 0], ring[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


@dataclass
class Sides:
    """Every side of a clip's outlines in the same arrays, one outline after the other (outline_sides)."""
    start: np.ndarray    # (S, 2) where the side starts, tile-local nm
    vector: np.ndarray   # (S, 2) from there to where it ends
    length: np.ndarray   # (S,) nm, above 0
    out: np.ndarray      # (S, 2) the way it faces: out of its drawn shape (into a hole on a hole's outline)
    outline: np.ndarray  # (S,) the outline it is on, counted over the clip
    before: np.ndarray   # (S,) the side before it along its outline (before an outline's first side: its last)
    after: np.ndarray    # (S,) and the side after it


def ring_ways(points: np.ndarray, first: np.ndarray, sizes: np.ndarray, following: np.ndarray,
              has_length: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per ring of `points` (the rings end to end: ring r is points[first[r]:first[r] + sizes[r]]; following: for
    each corner the next one along its ring), whether it has an area (a ring without one gives no edge) and which way
    it runs: +1 anticlockwise, -1 clockwise, the sign of signed_area of the ring without its sides of no length
    (has_length). The areas of all rings are summed in one go here, in another order than signed_area sums a ring's:
    where the rounding of the sum could change the answer, signed_area itself gives it."""
    x, y = points[:, 0], points[:, 1]
    there, back = x * y[following], x[following] * y
    area = np.add.reduceat(there - back, first) / 2
    rounding = 4 * sizes * np.finfo(float).eps * np.add.reduceat(np.abs(there) + np.abs(back), first)
    has_area, way = np.ones(len(first), bool), np.sign(area)
    for r in np.flatnonzero(np.abs(area) <= rounding):
        ring, kept = points[first[r]:first[r] + sizes[r]], has_length[first[r]:first[r] + sizes[r]]
        has_area[r], way[r] = signed_area(ring) != 0, np.sign(signed_area(ring[kept]))
    return has_area, way


def outline_sides(shapes: list[list[np.ndarray]]) -> Sides | None:
    """The sides of every outline of a clip's drawn shapes (per shape its outline, then the outline of each hole);
    None: no outline has an area. An outline of fewer than 3 corners or without area gives none, nor does a side of no
    length (a corner given twice)."""
    rings = [np.asarray(ring, dtype=float) for rings in shapes for ring in rings]
    is_hole = np.array([r > 0 for rings in shapes for r in range(len(rings))], dtype=bool)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    usable = sizes >= 3
    if not usable.any():
        return None
    points = np.concatenate([ring for ring, ok in zip(rings, usable) if ok])
    is_hole, sizes = is_hole[usable], sizes[usable]
    first = np.cumsum(sizes) - sizes
    following = np.arange(len(points)) + 1
    following[first + sizes - 1] = first  # after a ring's last corner comes its first
    vector = points[following] - points
    length = np.hypot(vector[:, 0], vector[:, 1])
    has_area, way = ring_ways(points, first, sizes, following, length > 0)
    ring = np.repeat(np.arange(len(sizes)), sizes)
    taken = (length > 0) & has_area[ring]
    if not taken.any():
        return None
    start, vector, length, ring = points[taken], vector[taken], length[taken], ring[taken]
    out = np.column_stack([vector[:, 1], -vector[:, 0]]) / length[:, None] * way[ring][:, None]
    out[is_hole[ring]] = -out[is_hole[ring]]  # out of the drawn shape is into its hole
    begins = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]])  # each outline's first side
    ends = np.r_[begins[1:], len(ring)] - 1
    before, after = np.arange(len(ring)) - 1, np.arange(len(ring)) + 1
    before[begins], after[ends] = ends, begins
    return Sides(start, vector, length, out, ring, before, after)


def point_runs(sides: Sides, count: np.ndarray, low, high, spare: float) -> tuple[np.ndarray, np.ndarray]:
    """Per side, the first and the last of its `count` points (point i lies (i + 0.5) / count of the way along it)
    that can lie within low <= (x, y) <= high; last = first - 1: none can. Told with `spare` nm around the limits and
    rounded outwards, so that the rounding here never leaves out a point that lies within them."""
    first, last = np.zeros(len(count), np.int64), count - 1
    for axis in (0, 1):
        start, vector = sides.start[:, axis], sides.vector[:, axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (low[axis] - spare - start) / vector, (high[axis] + spare - start) / vector
        level = vector == 0  # the side runs along this axis' limits: all of it within them, or none
        within = (start >= low[axis] - spare) & (start <= high[axis] + spare)
        # how far along the side (0: its start, 1: its end) it comes within the limits, and leaves them again
        enters = np.where(level, np.where(within, 0.0, 2.0), np.minimum(a, b))
        leaves = np.where(level, np.where(within, 1.0, -1.0), np.maximum(a, b))
        first = np.maximum(first, np.floor(np.clip(enters, -1.0, 2.0) * count - 0.5).astype(np.int64))
        last = np.minimum(last, np.ceil(np.clip(leaves, -1.0, 2.0) * count - 0.5).astype(np.int64))
    return first, np.maximum(last, first - 1)


def corner_distances(sides: Sides, which: np.ndarray, along: np.ndarray) -> np.ndarray:
    """For points on the sides (which: each point's side; along: how far along it, 0 to 1), the distance along the side
    to the nearer of its two ends that is a corner (the outline turns there by CORNER_DEG or more); inf if neither
    is."""
    before = sides.vector[sides.before]  # the side ending where each side starts
    turn = np.arctan2(before[:, 0] * sides.vector[:, 1] - before[:, 1] * sides.vector[:, 0],
                      (before * sides.vector).sum(axis=1))
    corner = np.abs(turn) >= np.radians(CORNER_DEG) - 1e-9  # at the start of each side
    to_start = np.where(corner[which], along * sides.length[which], np.inf)
    to_end = np.where(corner[sides.after][which], (1 - along) * sides.length[which], np.inf)
    return np.minimum(to_start, to_end)


def design_edges(shapes: list[list[np.ndarray]], fov_nm, pixel_nm: float, log: StepLog | None = None
                 ) -> DesignEdges:
    """A clip's drawn shapes (io.design.drawn_shapes: per shape its outline, then the outline of each hole; tile-local
    nm) as edge points at most a pixel apart along each side, each facing out of its shape. A point sits inside its side,
    never on a corner, so the way it faces is that of its side. The points closer than FRAME_PX pixels to the field's
    border, or outside the field, are left out: a shape cut by the clip's frame ends there, which is no edge on the mask
    (as an image's contours leave out its outermost pixels).

    The points of all outlines are made together, and only those that can lie inside the field (point_runs): a clip
    may draw far beyond it. log optionally counts the outlines, their corners, the edge points along them, and those
    made and kept."""
    sides = outline_sides(shapes)
    if sides is None:
        return DesignEdges(EdgePoints(np.empty((0, 2)), np.empty((0, 2)), pixel_nm), np.empty(0), np.empty(0, int),
                           np.empty(0, bool))
    count = np.ceil(sides.length / pixel_nm).astype(int)  # the points of each side
    box, frame = tile_box((0.0, 0.0), fov_nm), FRAME_PX * pixel_nm
    first, last = point_runs(sides, count, (box[0] + frame, box[2] + frame), (box[1] - frame, box[3] - frame),
                             pixel_nm / 1000)
    made = last - first + 1
    # The points of a side before and after its run are not made. One row stands for those before it and one for those
    # after it, both left out, so that the stretches end there as if every point had been made.
    lead, trail = (first > 0) | (made == 0), (made > 0) & (last < count - 1)
    rows = lead + made + trail
    side = np.repeat(np.arange(len(count)), rows)
    place = np.arange(rows.sum()) - np.repeat(np.cumsum(rows) - rows, rows) - lead[side]  # among its side's points made
    is_point = (place >= 0) & (place < made[side])
    which = side[is_point]
    along = (first[which] + place[is_point] + 0.5) / count[which]
    xy = sides.start[which] + along[:, None] * sides.vector[which]
    inside = np.zeros(len(xy), bool)
    inside[points_in_box(xy, box, -frame)] = True
    keep = np.zeros(len(side), bool)
    keep[is_point] = inside
    if log is not None:
        log.count("outlines", sum(len(rings) for rings in shapes))
        log.count("corners", sum(len(ring) for rings in shapes for ring in rings))
        log.count("edge points along the outlines", int(count.sum()))
        log.count("edge points made", len(xy))
        log.count("edge points kept", int(inside.sum()))
    stretch, end = stretches(sides.outline[side], keep)
    which, along = which[inside], along[inside]
    return DesignEdges(EdgePoints(xy[inside], sides.out[which], pixel_nm), corner_distances(sides, which, along),
                       stretch[keep], end[keep])


def stretches(owner: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The stretches of the closed outlines' points (owner: each point's outline, the points of one outline following
    each other along it; keep: the points kept): per point its stretch, numbered from 0 over all outlines (meaningful
    for kept points only), and whether it ends its stretch. A stretch starts at a kept point whose previous point
    along its outline is left out; a whole outline is one stretch; the kept points before an outline's first start
    are on its last stretch, which runs through the outline's first point (the outline is closed). A stretch's ends:
    its first and last point, next to a point left out."""
    n = len(owner)
    first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])  # each outline's first point
    last = np.r_[first[1:], n] - 1
    of_point = np.repeat(np.arange(len(first)), np.diff(np.r_[first, n]))  # each point's outline, 0 1 2 ...
    previous, following = np.arange(n) - 1, np.arange(n) + 1
    previous[first], following[last] = last, first
    start = keep & ~keep[previous]
    whole = np.bincount(of_point, weights=keep, minlength=len(first)) == np.diff(np.r_[first, n])
    start[first[whole]] = True  # a whole outline: one stretch from its first point
    count = np.cumsum(start)
    before = np.r_[0, count[last[:-1]]][of_point]  # the starts of the outlines before
    label = np.where(count == before, count[last][of_point], count) - 1  # before the first start: on the last
    return label, keep & ~(keep[previous] & keep[following])


def shift_and_growth(apart: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, float, int]:
    """The move (2,) and the growth that bring paired edges onto each other in the least squares sense: apart, their
    distances across the edges; normals, the way each faces. The growth is one distance shared by every edge (all
    lying further out, or in, along the way they face: the side of the white band the contour takes, a size error);
    the move is measured only where the edges face both ways along it (the normals less their mean), and only the
    directions those measure at least WELL_MEASURED as well as the best one (contour_stitching.across_step).
    Returns (move, growth, directions moved)."""
    mean_normal, mean_apart = normals.mean(axis=0), apart.mean()
    centred = normals - mean_normal
    values, vectors = np.linalg.eigh(centred.T @ centred)
    well = values >= max(WELL_MEASURED * values.max(), 1e-12)
    move = vectors[:, well] @ ((vectors[:, well].T @ (centred.T @ (apart - mean_apart))) / values[well])
    return move, float(mean_apart - mean_normal @ move), int(well.sum())


def lining_up(shift, steps: int = 10, reach: float = np.inf):
    """`shift` of an image's edge points made exact, as contour_stitching.lined_up does but with a growth shared by
    every edge (shift_and_growth): moved until its edges lie on the design's but for the growth (distances beyond three
    robust spreads left out; again until it moves less than 0.01 nm).

    A generator, as the pairs may come from a search tree (lined_up_grown) or, for many images at once, from a GPU
    (OnDesign.together): it yields each shift at which it needs the edges paired, and is sent what across_distances
    gives there. It returns (shift, pairs, the rms distance left across the edges after the move and the growth, each
    pair counted at most at three spreads, directions measured); None if it moves further than reach along x or y,
    where the design it is given may lack edges."""
    shift, measured, growth = np.asarray(shift, dtype=float), 0, 0.0
    start = shift
    for _ in range(steps):
        apart, normals = yield shift
        if len(apart) < 3:
            return shift, len(apart), np.nan, 0
        centred = np.abs(apart - np.median(apart))
        keep = centred <= 3 * 1.4826 * np.median(centred) + 1e-9
        step, growth, measured = shift_and_growth(apart[keep], normals[keep])
        shift = shift + step
        if np.abs(shift - start).max() > reach:
            return None
        if np.linalg.norm(step) < 0.01:
            break
    apart, normals = yield shift
    return shift, len(apart), capped_rms(apart - growth), measured


def lined_up_grown(theirs: EdgePoints, mine: EdgePoints, shift, gate: float, tree, reach: float = np.inf
                   ) -> tuple[np.ndarray, int, float, int] | None:
    """lining_up of my edge points from this shift, paired with theirs by their tree (facing_tree)."""
    moves = lining_up(shift, reach=reach)
    shift = next(moves)
    while True:
        try:
            shift = moves.send(across_distances(tree, theirs, mine, shift, gate))
        except StopIteration as done:
            return done.value


@numba.njit(cache=True, nogil=True)
def across_partners(partners, mine, shift, xy, normals):
    """contour_stitching.across_distances where the pairs are known: partners, per edge point of mine ((M, 2) nm) its
    row in the design's points (xy, normals), -1: none. The same bits; compiled, as in numpy its large temporary arrays
    would take most of the time of a step."""
    paired = np.sum(partners >= 0)
    apart, facing, i = np.empty(paired), np.empty((paired, 2)), 0
    for p in range(len(partners)):
        row = partners[p]
        if row >= 0:
            facing[i] = normals[row]
            apart[i] = ((xy[row, 0] - mine[p, 0] - shift[0]) * normals[row, 0]
                        + (xy[row, 1] - mine[p, 1] - shift[1]) * normals[row, 1])
            i += 1
    return apart, facing


@dataclass
class Fit:
    """One image's contours against its clip at the nominal placement (best_offset)."""
    offset: np.ndarray    # (2,) SEM − design, nm (tile-local: both at the image's nominal place)
    pairs: int            # its edge points paired with the clip's, within the gate
    rms_nm: float         # the distance left across the edges (contour_stitching.capped_rms)
    directions: int       # the ways the edges fixed the offset: 2, or 1 (across straight edges only)
    positions: int        # separate groups of offsets that fit as well as the best; > 1: a repeating pattern, the
                          # smallest offset was taken


def best_offset(design: EdgePoints, sem: EdgePoints, fov_nm, search_nm: float, bin_nm: float,
                gate_nm: float, log: StepLog | None = None) -> Fit | None:
    """Where an image's contours (sem) lie on its clip's edges (design), both tile-local nm at the image's nominal
    place: the search of the stitching by contours for one neighbour (contour_stitching.placed_by_contours), with the
    gate gate_nm. Every offset on the pixel grid up to search_nm each way (mismatch, coarse_fit), those that fit as well
    as the best compared exactly (exact_fits, as_good), the smallest of them made exact (lined_up_grown). None if no
    offset compares enough edge points. An edge landing within two gates of the clip's border is not compared on the
    grid either (as in exact_fits): its partner may be cut off there, and with this wide a gate a few such edges
    outweigh all others, so that an offset that moves them out of the clip would look better than the right one.
    log optionally records the time of each part and the work: searches, offsets on the grid, candidate offsets
    compared exactly, grid cells (mismatch)."""
    box, compared = tile_box((0.0, 0.0), fov_nm), tile_box((0.0, 0.0), np.asarray(fov_nm) - 4 * gate_nm)
    reach = int(np.ceil(search_nm / bin_nm))
    if log is not None:
        for name, value in (("searches", 1), ("search_shifts", (2 * reach + 1) ** 2)):
            log.counts[name] = log.counts.get(name, 0) + value
    with timed(log, "image on its own clip: grid search"):
        total, count = mismatch(design, compared, sem, box, reach, bin_nm, log=log, gate_px=gate_nm / bin_nm)
        coarse = coarse_fit(total, count, bin_nm, sem.step_nm)
    if not coarse.any():
        return None
    with timed(log, "image on its own clip: compare candidate shifts exactly"):
        tree = facing_tree(design, gate_nm)
        fits = exact_fits(tree, design, thinned(sem, bin_nm), [box], grid_shifts(coarse, bin_nm), gate_nm)
        if log is not None:
            log.counts["candidate_shifts"] = log.counts.get("candidate_shifts", 0) + len(fits)
        exact = np.zeros_like(coarse)
        exact[coarse] = as_good(fits[:, 0], np.maximum(fits[:, 1], 1))
        shifts = grid_shifts(exact, bin_nm)
        nearest = shifts[np.argmin(np.linalg.norm(shifts, axis=1))]
    with timed(log, "image on its own clip: line up"):
        shift, pairs, rms, directions = lined_up_grown(design, sem, nearest, gate_nm, tree)  # moves sem onto design
    return Fit(-shift, pairs, rms, directions, separate_groups(exact))


def clip_tone(design: DesignEdges, sem: EdgePoints, fov_nm, search_nm: float, bin_nm: float,
              gate_nm: float, log: StepLog | None = None) -> tuple[int, Fit | None]:
    """Which way a clip draws, from its image's contours (best_offset with the clip's edges facing either way): 1, the
    patterns (its edges face as the contours'); -1, the area around them; 0, not told. The way that pairs clearly more
    of the image's edge points at its best offset is taken (the wrong way pairs one side of a shape at most): the
    difference above three times its spread, counting one point per SHARED_NOISE_PX pixels of edge, as points closer
    along an edge share their noise. Not told: no clear difference (a pattern whose two sides look alike, as equal
    lines and spaces), or neither fits. Returns the way and the fit of the way taken (that of 1 if not told; None if
    neither fits). log: as best_offset's, for both searches."""
    drawn = best_offset(design.points, sem, fov_nm, search_nm, bin_nm, gate_nm, log)
    around = best_offset(design.reversed().points, sem, fov_nm, search_nm, bin_nm, gate_nm, log)
    if drawn is None or around is None:
        return (0, None) if drawn is around else (1, drawn) if around is None else (-1, around)
    a, b = (fit.pairs * sem.step_nm / (SHARED_NOISE_PX * bin_nm) for fit in (drawn, around))
    if abs(a - b) <= 3 * np.sqrt(a + b):
        return 0, drawn
    return (1, drawn) if a > b else (-1, around)


@dataclass
class PlacedClips:
    """The clips with a design stitching, where it put them, their edge points end to end (placed_clips)."""
    points: EdgePoints     # mask nm, facing as in the clips
    start: np.ndarray      # (n + 1,) clip k's points are rows start[k]:start[k + 1] (none: no clip, or not stitched)
    stretch: np.ndarray    # (P,) the stretch each point is on (DesignEdges.stretch), numbered over all clips
    end: np.ndarray        # (P,) bool: the point ends its stretch at its clip's frame (DesignEdges.end)
    to_corner: np.ndarray  # (P,) nm to the nearest corner along its side (DesignEdges.to_corner)
    boxes: dict            # clip -> its field where it was placed (tile_box)

    def rows(self, k: int) -> np.ndarray:
        return np.arange(self.start[k], self.start[k + 1])


def placed_clips(design: list[DesignEdges | None], design_corrections: np.ndarray, centers: np.ndarray,
                 fovs: np.ndarray) -> PlacedClips:
    """Every clip (design: per image, None if none) with a design stitching (design_corrections: (n, 2), NaN: not
    stitched) moved to where it put it (centers + design_corrections), their points end to end."""
    n, parts, boxes, first_stretch = len(design), [], {}, 0
    start = np.zeros(n + 1, dtype=np.int64)
    for k in range(n):
        if design[k] is not None and not np.isnan(design_corrections[k]).any():
            origin = centers[k] + design_corrections[k]
            parts.append((design[k].moved(origin), design[k].stretch + first_stretch, design[k].end,
                          design[k].to_corner))
            boxes[k] = tile_box(origin, fovs[k])
            first_stretch += int(design[k].stretch.max()) + 1 if len(design[k].stretch) else 0
        start[k + 1] = start[k] + (len(parts[-1][0].xy) if k in boxes else 0)
    if not parts:
        empty = np.empty(0)
        return PlacedClips(EdgePoints(np.empty((0, 2)), np.empty((0, 2)), 1.0), start, empty.astype(int),
                           empty.astype(bool), empty, boxes)
    points = EdgePoints(np.concatenate([p[0].xy for p in parts]), np.concatenate([p[0].normals for p in parts]),
                        parts[0][0].step_nm)
    return PlacedClips(points, start, *(np.concatenate([p[c] for p in parts]) for c in (1, 2, 3)), boxes)


def adjacent_images(n: int, neighbours: list[tuple[int, int]]) -> list[list[int]]:
    """Per image, its neighbours (neighbours: (i, j) of overlapping images), in the order of the pairs."""
    adjacent = [[] for _ in range(n)]
    for i, j in neighbours:
        adjacent[i].append(j)
        adjacent[j].append(i)
    return adjacent


def around_rows(k: int, clips: PlacedClips, adjacent: list[list[int]], margin: float, xy: np.ndarray,
                reach: float) -> np.ndarray:
    """The rows of clips.points that draw the design around image k: its own clip's and, beyond its field less
    margin (its clip's frame, FRAME_PX), its neighbours' (adjacent: per image its neighbours), in that order. Only
    those within reach nm of the box around the image's edge points (xy, where they lie on the design): a neighbour's
    clip is as large as the image's own, and hardly any of it is near enough to be paired."""
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    rows = []
    for j in [k] + [j for j in adjacent[k] if j in clips.boxes]:
        clip = clips.points.xy[clips.start[j]:clips.start[j + 1]]
        near = np.zeros(len(clip), bool)
        near[points_in_box(clip, (x0, x1, y0, y1), reach)] = True
        if j != k:
            near[points_in_box(clip, clips.boxes[k], -margin)] = False
        rows.append(clips.start[j] + np.flatnonzero(near))
    return np.concatenate(rows)


@dataclass
class LinedUp:
    """An image lined up with the design around it (OnDesign)."""
    shift: np.ndarray   # (2,) nm: moves its edge points from where the stitching put them onto the design
    pairs: int          # this and the next four: as in DesignPlacement
    rms_nm: float
    directions: int
    compared: int
    paired: int
    partners: np.ndarray | None = None  # DesignPlacement.partners (together only)


class OnDesign:
    """The images' contours where the stitching put them and the stitched design around them, to be lined up with each
    other: one image, its edges paired by a search tree (alone), or many at the same time, paired on the GPUs
    (together, D223). The moves are computed by the same code (lining_up); the pairs are the same but where two design
    points lie equally near, or one a gate away, to the rounding of float32."""

    def __init__(self, sem: list[EdgePoints], sem_corrections: np.ndarray, clips: PlacedClips,
                 adjacent: list[list[int]], gate_nm: float, bin_nm: float):
        self.sem, self.corrections, self.clips, self.adjacent = sem, sem_corrections, clips, adjacent
        self.gate, self.bin = gate_nm, bin_nm

    def around(self, k: int, xy: np.ndarray, reach: float) -> tuple[np.ndarray, EdgePoints]:
        """The design image k's edge points, now at xy, can meet by moving up to reach nm each way: (its rows in the
        clips' points, these points)."""
        rows = around_rows(k, self.clips, self.adjacent, FRAME_PX * self.bin, xy, reach + 2 * self.gate)
        return rows, EdgePoints(self.clips.points.xy[rows], self.clips.points.normals[rows], self.bin)

    def compared(self, k: int, mine: EdgePoints, shift) -> np.ndarray:
        """Which of image k's edge points lie, so moved, where its design is complete."""
        return points_in_box(mine.xy + shift, self.clips.boxes[k], -2 * self.gate)

    def alone(self, k: int, start: np.ndarray) -> LinedUp:
        """Image k lined up from the shift `start` with the design it can reach by moving REACH_GATES gates, or with
        all of it if it moves further."""
        mine = self.sem[k].moved(self.corrections[k])
        for reach in (REACH_GATES * self.gate, np.inf):
            _, theirs = self.around(k, mine.xy + start, reach)
            tree = facing_tree(theirs, self.gate)
            found = lined_up_grown(theirs, mine, start, self.gate, tree, reach)
            if found is not None:
                break
        shift = found[0]
        inside = self.compared(k, mine, shift)
        paired = across_distances(tree, theirs, EdgePoints(mine.xy[inside], mine.normals[inside], self.bin), shift,
                                  self.gate)[0]
        return LinedUp(*found, len(inside), len(paired))

    def together(self, images: list[int], starts: np.ndarray) -> list[LinedUp]:
        """These images, each lined up from its own shift (starts: (m, 2)), in batches on the GPUs, or without one an
        image to each CPU thread (Compute.batches: the same numbers). One that moves further than REACH_GATES gates:
        alone()."""
        points = np.cumsum([len(self.sem[k].xy) for k in images])
        full = np.diff(points // max(current().cells_at_once(), 1))  # as many edge points as a batch may hold cells
        batches = np.split(np.arange(len(images)), np.flatnonzero(full) + 1)
        found = [one for batch in current().batches(
            lambda batch, xp: self.batch(xp, [images[q] for q in batch], starts[batch]), batches) for one in batch]
        return [self.alone(k, start) if one is None else one for k, start, one in zip(images, starts, found)]

    def batch(self, xp, images: list[int], starts: np.ndarray) -> list[LinedUp | None]:
        """These images lined up at the same time (None: one moved too far). xp (NumPy, or CuPy: on its current device)
        finds every edge point's design point (contour_pairs.nearest_points); the CPU threads compute the moves."""
        mine, reach = [self.sem[k].moved(self.corrections[k]) for k in images], REACH_GATES * self.gate

        def gathered(q) -> tuple[OverlapEdges, np.ndarray]:
            """Image q's edge points at its start and the design they can meet; the rows of that in the clips."""
            at = mine[q].moved(starts[q])
            rows, theirs = self.around(images[q], at.xy, reach)
            (x0, y0), (x1, y1) = at.xy.min(axis=0), at.xy.max(axis=0)
            box, reached = (x0, x1, y0, y1), (x0 - reach, x1 + reach, y0 - reach, y1 + reach)
            edges = overlap_edges(Around(theirs, at, reached, box, reach), self.bin, gate_nm=self.gate)
            return edges, rows[edges.order]

        edges, rows = zip(*current().map(gathered, range(len(images))))
        pairs = edge_pairs(edges)
        pairs = pairs if xp is np else pairs.on(xp)
        moves = [lining_up(start, reach=reach) for start in starts]
        shift, found = np.array([next(one) for one in moves]), [None] * len(images)

        def go_on(q, point) -> bool:
            """Image q's next shift from its pairs at the last one (point: per edge point its row in the design it can
            meet, -1: none); False: done, its result in found."""
            partners = np.where(point >= 0, rows[q].take(point, mode="clip"), -1) if len(rows[q]) else point
            try:
                shift[q] = moves[q].send(across_partners(partners, mine[q].xy, shift[q], self.clips.points.xy,
                                                         self.clips.points.normals))
                return True
            except StopIteration as done:
                if done.value is not None:
                    inside = self.compared(images[q], mine[q], shift[q])
                    found[q] = LinedUp(*done.value, len(inside), int((partners[inside] >= 0).sum()),
                                       partners.astype(np.int32))
                return False

        moving = np.arange(len(images))
        while len(moving):
            points = nearest_points(xp, pairs, moving, (shift - starts)[moving] / self.gate)
            ends = np.cumsum([len(mine[q].xy) for q in moving])[:-1]
            moving = moving[current().map(lambda job: go_on(*job), zip(moving, np.split(points, ends)))]
        return found


@dataclass
class DesignPlacement:
    """Every image's design placed on its contours where the stitchings put them (design_offsets)."""
    offsets: np.ndarray     # (n, 2) SEM − design per image, both stitched, nm; NaN: not placed
    pairs: np.ndarray       # (n,) its edge points paired with the design within the gate
    compared: np.ndarray    # (n,) its edge points where the design is complete (two gates inside its clip's field)
    paired: np.ndarray      # (n,) of those, the ones paired
    rms_nm: np.ndarray      # (n,) the distance left across the edges, nm (capped_rms)
    directions: np.ndarray  # (n,) ways its edges fixed the offset: 2; 1 across straight edges (along: its neighbours'
                            # or its own search's)
    own: np.ndarray         # (n,) bool: matched on its own at the nominal placement (best_offset), not following
    positions: np.ndarray   # (n,) of those, separate offsets that fit as well (> 1: a repeating pattern, the smallest)
    skipped: dict           # image -> why it has no offset
    # image -> per edge point the row of the clips' points it is paired with there, -1: none; only of the images placed
    # all at once: the measurement takes them instead of pairing again (contour_units.image_pairs)
    partners: dict = field(default_factory=dict)


def design_offsets(sem: list[EdgePoints], design: list[DesignEdges | None], sem_corrections: np.ndarray,
                   design_corrections: np.ndarray, centers: np.ndarray, fovs: np.ndarray,
                   neighbours: list[tuple[int, int]], search_nm: float, gate_nm: float, bin_nm: float,
                   known: dict | None = None, progress=lambda done, total: None,
                   log: StepLog | None = None, placed: PlacedClips | None = None, at_once: bool = False
                   ) -> DesignPlacement:
    """Every image's offset SEM − design where the stitchings put them (D207).

    sem: per image its edge points, mask nm at its stage position (as placed_by_contours takes them); design: per image
    its clip's edges facing as the contours' (tile-local nm; None: no clip); sem_corrections, design_corrections:
    (n, 2), the two stitchings'; centers, fovs:
    (n, 2) nm; neighbours: (i, j) of overlapping images; search_nm: how far an image matched on its own may lie from
    its clip; gate_nm: edges further apart are not the same edge; bin_nm: the pixel size; known: image -> its Fit
    (best_offset) already found, used instead of searching again; placed: placed_clips(design, design_corrections,
    centers, fovs) if already made.
    As for contacts (registration.design_errors_after_stitching, D143), the images are placed on the design one at a
    time where the stitchings put them, against their own clip and, beyond its field, their neighbours' clips:
    1. An image with placed neighbours starts from the median of their offsets and is lined up (lined_up_grown: with
       a growth shared by its edges, moved only the ways its edges measure facing both ways: across straight lines;
       along them it keeps its neighbours'). The waiting image with the most placed neighbours goes first.
    2. Where no waiting image has a placed neighbour (the first of every group of neighbours), the one with the most
       edge points is matched on its own at the nominal placement (best_offset, up to search_nm; of offsets that fit as
       well, the smallest), then lined up where the stitchings put it, as in 1.
    An image following its neighbours that pairs fewer than MIN_FOLLOWED of its edge points where its design is
    complete waits for other neighbours, and is matched on its own as in 2 if none come. So on a repeating pattern
    every image of a group lies on the same copy of the pattern (any copy will do against the design, D105; neighbours
    a copy apart would not). An image placed with fewer than MIN_POINTS edge points paired is not placed.
    at_once (D223): in 1, every waiting image with a placed neighbour goes in the same round, lined up together
    (OnDesign.together), instead of the one with the most. The same rules, many times faster; an image may start from
    fewer neighbours, so the numbers differ a little.
    progress(done, total) after every image tried, or round: the images no longer waiting, of all. log optionally
    records the time and work of each part: the searches on its own (best_offset's), the lining up with the stitched
    design, and the rounds that took."""
    n, known = len(sem), dict(known or {})
    found = DesignPlacement(np.full((n, 2), np.nan), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int),
                            np.full(n, np.nan), np.zeros(n, int), np.zeros(n, bool), np.ones(n, int), {})
    clips = placed_clips(design, design_corrections, centers, fovs) if placed is None else placed
    for k in range(n):
        reason = ("no design clip" if design[k] is None else "its image not stitched" if np.isnan(sem_corrections[k]).any()
                  else "its design clip not stitched" if k not in clips.boxes else "no contour" if len(sem[k].xy) == 0
                  else "no edge in its design clip" if len(design[k].points.xy) == 0 else "")
        if reason:
            found.skipped[k] = reason
    adjacent = adjacent_images(n, neighbours)
    on_design = OnDesign(sem, sem_corrections, clips, adjacent, gate_nm, bin_nm)

    waiting = np.zeros(n, bool)
    waiting[[k for k in range(n) if k not in found.skipped]] = True
    support = np.zeros(n)  # placed neighbours of each waiting image
    points = np.array([len(e.xy) for e in sem])
    while waiting.any():
        progress(int(n - waiting.sum()), n)
        ready = np.flatnonzero(waiting & (support > 0)).tolist()
        first = not ready  # no waiting image has a placed neighbour: a new group starts
        if first or not at_once:
            ready = [int(np.argmax(np.where(waiting, points if first else support, -1)))]
        waiting[ready] = False
        if first:  # matched on its own, at the nominal placement
            k = ready[0]
            fit = known.pop(k) if k in known else best_offset(design[k].points, sem[k].moved(-centers[k]), fovs[k],
                                                              search_nm, bin_nm, gate_nm, log)
            if fit is None:
                found.skipped[k] = f"its contours lie on its design clip nowhere within {search_nm:g} nm"
                continue
            starts = np.array([fit.offset + sem_corrections[k] - design_corrections[k]])
        else:
            starts = np.array([np.median([found.offsets[j] for j in adjacent[k] if not np.isnan(found.offsets[j, 0])],
                                         axis=0) for k in ready])
        with timed(log, "line up with the stitched design"):  # the contours are moved onto the design: −offset
            lined_up = on_design.together(ready, -starts) if at_once else [on_design.alone(ready[0], -starts[0])]
        if log is not None:
            log.count("lined_up", len(ready))
            if at_once:
                log.count("rounds")
        placed_now = []
        for k, one in zip(ready, lined_up):
            if not first and one.paired < MIN_FOLLOWED * one.compared:  # stitched off the neighbours it followed (or
                support[k], waiting[k] = 0, True                        # they off it): again with others, or on its own
            elif one.pairs < MIN_POINTS:
                found.skipped[k] = f"fewer than {MIN_POINTS} of its edge points lie on its design"
            else:
                placed_now.append(k)
                found.offsets[k], found.pairs[k], found.rms_nm[k] = -one.shift, one.pairs, one.rms_nm
                found.directions[k], found.compared[k], found.paired[k] = one.directions, one.compared, one.paired
                found.own[k], found.positions[k] = first, fit.positions if first else 1
                if one.partners is not None:
                    found.partners[k] = one.partners
        for k in placed_now:
            for u in adjacent[k]:
                support[u] += waiting[u]
    found.skipped = dict(sorted(found.skipped.items()))
    return found
