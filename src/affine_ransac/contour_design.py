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
- design_offsets(): every image's offset SEM − design where the stitchings put it, each image following its placed
  neighbours (as registration.design_errors_after_stitching does for contacts, D143).
"""

from dataclasses import dataclass

import numpy as np

from affine_ransac.contour_stitching import (GATE_PX, MIN_POINTS, SHARED_NOISE_PX, WELL_MEASURED, EdgePoints,
                                             across_distances, as_good, capped_rms, coarse_fit, exact_fits,
                                             facing_tree, grid_shifts, mismatch, separate_groups, thinned, tile_box)
from affine_ransac.geometry.polygon import polygon_centroid
from affine_ransac.overlap import points_in_box
from affine_ransac.registration import MIN_FOLLOWED

FRAME_PX = GATE_PX  # design edge points closer than this many pixels to the field's border are left out (the clip's frame)


@dataclass
class DesignEdges:
    """A clip's outline as edge points (design_edges)."""
    points: EdgePoints     # tile-local nm, each facing out of its drawn shape (into a hole on a hole's outline)
    shape: np.ndarray      # (M,) the drawn shape of each point: its row in centroids
    centroids: np.ndarray  # (S, 2) area centroid of each drawn shape, its holes left out, tile-local nm

    def reversed(self) -> "DesignEdges":
        """The same edges facing the other way: those of a clip that draws the area around the patterns."""
        return DesignEdges(EdgePoints(self.points.xy, -self.points.normals, self.points.step_nm), self.shape,
                           self.centroids)

    def moved(self, shift) -> EdgePoints:
        return self.points.moved(shift)


def signed_area(ring: np.ndarray) -> float:
    """The area of a ring (N, 2), positive if it runs anticlockwise (x right, y up)."""
    x, y = ring[:, 0], ring[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def design_edges(shapes: list[list[np.ndarray]], fov_nm, pixel_nm: float) -> DesignEdges:
    """A clip's drawn shapes (io.design.drawn_shapes: per shape its outline, then the outline of each hole; tile-local
    nm) as edge points at most a pixel apart along each side, each facing out of its shape. A point sits inside its side,
    never on a corner, so the way it faces is that of its side. The points closer than FRAME_PX pixels to the field's
    border, or outside the field, are left out: a shape cut by the clip's frame ends there, which is no edge on the mask
    (as an image's contours leave out its outermost pixels)."""
    xy, normals, owner, centroids = [], [], [], []
    for s, rings in enumerate(shapes):
        weighted, total = np.zeros(2), 0.0
        for r, ring in enumerate(rings):
            ring = np.asarray(ring, dtype=float)
            area = signed_area(ring)
            if len(ring) < 3 or area == 0:
                continue
            part = abs(area) if r == 0 else -abs(area)  # a hole takes its area off the shape
            weighted, total = weighted + part * polygon_centroid(ring), total + part
            side = np.roll(ring, -1, axis=0) - ring
            length = np.hypot(side[:, 0], side[:, 1])
            ring, side, length = ring[length > 0], side[length > 0], length[length > 0]
            out = np.column_stack([side[:, 1], -side[:, 0]]) / length[:, None] * np.sign(area)  # out of the ring
            if r > 0:
                out = -out  # out of the drawn shape is into its hole
            count = np.ceil(length / pixel_nm).astype(int)
            which = np.repeat(np.arange(len(side)), count)
            within = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
            xy.append(ring[which] + ((within + 0.5) / count[which])[:, None] * side[which])
            normals.append(out[which])
            owner.append(np.full(len(which), s))
        centroids.append(weighted / total if total > 0 else np.full(2, np.nan))
    if not xy:
        return DesignEdges(EdgePoints(np.empty((0, 2)), np.empty((0, 2)), pixel_nm), np.empty(0, int),
                           np.array(centroids).reshape(-1, 2))
    xy, normals, owner = np.concatenate(xy), np.concatenate(normals), np.concatenate(owner)
    keep = points_in_box(xy, tile_box((0.0, 0.0), fov_nm), -FRAME_PX * pixel_nm)
    return DesignEdges(EdgePoints(xy[keep], normals[keep], pixel_nm), owner[keep], np.array(centroids).reshape(-1, 2))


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


def lined_up_grown(theirs: EdgePoints, mine: EdgePoints, shift, gate: float, tree, steps: int = 10
                   ) -> tuple[np.ndarray, int, float, int]:
    """contour_stitching.lined_up with a growth shared by every edge (shift_and_growth): `shift` of my edge points made
    exact, moved until my edges lie on theirs but for the growth (distances beyond three robust spreads left out; again
    until it moves less than 0.01 nm). Returns (shift, pairs, the rms distance left across the edges after the move
    and the growth, each pair counted at most at three spreads, directions measured)."""
    shift, measured, growth = np.asarray(shift, dtype=float), 0, 0.0
    for _ in range(steps):
        apart, normals = across_distances(tree, theirs, mine, shift, gate)
        if len(apart) < 3:
            return shift, len(apart), np.nan, 0
        centred = np.abs(apart - np.median(apart))
        keep = centred <= 3 * 1.4826 * np.median(centred) + 1e-9
        step, growth, measured = shift_and_growth(apart[keep], normals[keep])
        shift = shift + step
        if np.linalg.norm(step) < 0.01:
            break
    apart, normals = across_distances(tree, theirs, mine, shift, gate)
    return shift, len(apart), capped_rms(apart - growth), measured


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
                gate_nm: float) -> Fit | None:
    """Where an image's contours (sem) lie on its clip's edges (design), both tile-local nm at the image's nominal
    place: the search of the stitching by contours for one neighbour (contour_stitching.placed_by_contours), with the
    gate gate_nm. Every offset on the pixel grid up to search_nm each way (mismatch, coarse_fit), those that fit as well
    as the best compared exactly (exact_fits, as_good), the smallest of them made exact (lined_up_grown). None if no
    offset compares enough edge points."""
    box = tile_box((0.0, 0.0), fov_nm)
    total, count = mismatch(design, box, sem, box, int(np.ceil(search_nm / bin_nm)), bin_nm, gate_px=gate_nm / bin_nm)
    coarse = coarse_fit(total, count, bin_nm, sem.step_nm)
    if not coarse.any():
        return None
    tree = facing_tree(design, gate_nm)
    fits = exact_fits(tree, design, thinned(sem, bin_nm), [box], grid_shifts(coarse, bin_nm), gate_nm)
    exact = np.zeros_like(coarse)
    exact[coarse] = as_good(fits[:, 0], np.maximum(fits[:, 1], 1))
    shifts = grid_shifts(exact, bin_nm)
    nearest = shifts[np.argmin(np.linalg.norm(shifts, axis=1))]
    shift, pairs, rms, directions = lined_up_grown(design, sem, nearest, gate_nm, tree)  # moves sem onto design
    return Fit(-shift, pairs, rms, directions, separate_groups(exact))


def clip_tone(design: DesignEdges, sem: EdgePoints, fov_nm, search_nm: float, bin_nm: float,
              gate_nm: float) -> tuple[int, Fit | None]:
    """Which way a clip draws, from its image's contours (best_offset with the clip's edges facing either way): 1, the
    patterns (its edges face as the contours'); -1, the area around them; 0, not told. The way that pairs clearly more
    of the image's edge points at its best offset is taken (the wrong way pairs one side of a shape at most): the
    difference above three times its spread, counting one point per SHARED_NOISE_PX pixels of edge, as points closer
    along an edge share their noise. Not told: no clear difference (a pattern whose two sides look alike, as equal
    lines and spaces), or neither fits. Returns the way and the fit of the way taken (that of 1 if not told; None if
    neither fits)."""
    drawn = best_offset(design.points, sem, fov_nm, search_nm, bin_nm, gate_nm)
    around = best_offset(design.reversed().points, sem, fov_nm, search_nm, bin_nm, gate_nm)
    if drawn is None or around is None:
        return (0, None) if drawn is around else (1, drawn) if around is None else (-1, around)
    a, b = (fit.pairs * sem.step_nm / (SHARED_NOISE_PX * bin_nm) for fit in (drawn, around))
    if abs(a - b) <= 3 * np.sqrt(a + b):
        return 0, drawn
    return (1, drawn) if a > b else (-1, around)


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


def design_offsets(sem: list[EdgePoints], design: list[DesignEdges | None], sem_corrections: np.ndarray,
                   design_corrections: np.ndarray, centers: np.ndarray, fovs: np.ndarray,
                   neighbours: list[tuple[int, int]], search_nm: float, gate_nm: float, bin_nm: float,
                   known: dict | None = None) -> DesignPlacement:
    """Every image's offset SEM − design where the stitchings put them (D207).

    sem: per image its edge points, mask nm at its stage position (as placed_by_contours takes them); design: per image
    its clip's edges facing as the contours' (tile-local nm; None: no clip); sem_corrections, design_corrections:
    (n, 2), the two stitchings'; centers, fovs:
    (n, 2) nm; neighbours: (i, j) of overlapping images; search_nm: how far an image matched on its own may lie from
    its clip; gate_nm: edges further apart are not the same edge; bin_nm: the pixel size; known: image -> its Fit
    (best_offset) already found, used instead of searching again.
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
    a copy apart would not). An image placed with fewer than MIN_POINTS edge points paired is not placed."""
    n, known = len(sem), dict(known or {})
    found = DesignPlacement(np.full((n, 2), np.nan), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int),
                            np.full(n, np.nan), np.zeros(n, int), np.zeros(n, bool), np.ones(n, int), {})
    margin = FRAME_PX * bin_nm
    clips = {k: design[k].moved(centers[k] + design_corrections[k]) for k in range(n)
             if design[k] is not None and not np.isnan(design_corrections[k]).any()}
    boxes = {k: tile_box(centers[k] + design_corrections[k], fovs[k]) for k in clips}
    for k in range(n):
        reason = ("no design clip" if design[k] is None else "its image not stitched" if np.isnan(sem_corrections[k]).any()
                  else "its design clip not stitched" if k not in clips else "no contour" if len(sem[k].xy) == 0
                  else "no edge in its design clip" if len(design[k].points.xy) == 0 else "")
        if reason:
            found.skipped[k] = reason
    adjacent = [[] for _ in range(n)]
    for i, j in neighbours:
        adjacent[i].append(j)
        adjacent[j].append(i)

    def around(k) -> EdgePoints:
        """Image k's clip and, beyond its field, its neighbours' clips, stitched."""
        parts = [clips[k]]
        for j in adjacent[k]:
            if j in clips:
                beyond = np.ones(len(clips[j].xy), bool)
                beyond[points_in_box(clips[j].xy, boxes[k], -margin)] = False
                parts.append(EdgePoints(clips[j].xy[beyond], clips[j].normals[beyond], bin_nm))
        return EdgePoints(np.concatenate([p.xy for p in parts]), np.concatenate([p.normals for p in parts]), bin_nm)

    waiting = np.zeros(n, bool)
    waiting[[k for k in range(n) if k not in found.skipped]] = True
    support = np.zeros(n)  # placed neighbours of each waiting image
    points = np.array([len(e.xy) for e in sem])
    while waiting.any():
        first = not (support[waiting] > 0).any()  # no waiting image has a placed neighbour: a new group starts
        k = int(np.argmax(np.where(waiting, points if first else support, -1)))
        waiting[k] = False
        if first:  # matched on its own, at the nominal placement
            fit = known.pop(k) if k in known else best_offset(design[k].points, sem[k].moved(-centers[k]), fovs[k],
                                                              search_nm, bin_nm, gate_nm)
            if fit is None:
                found.skipped[k] = f"its contours lie on its design clip nowhere within {search_nm:g} nm"
                continue
            start = fit.offset + sem_corrections[k] - design_corrections[k]
        else:
            start = np.median([found.offsets[j] for j in adjacent[k] if not np.isnan(found.offsets[j, 0])], axis=0)
        theirs, mine = around(k), sem[k].moved(sem_corrections[k])
        tree = facing_tree(theirs, gate_nm)
        shift, pairs, rms, directions = lined_up_grown(theirs, mine, -start, gate_nm, tree)  # moves mine onto theirs
        complete = points_in_box(mine.xy + shift, boxes[k], -2 * gate_nm)
        paired = len(across_distances(tree, theirs, EdgePoints(mine.xy[complete], mine.normals[complete], bin_nm),
                                      shift, gate_nm)[0])
        if not first and paired < MIN_FOLLOWED * len(complete):  # stitched off the neighbours it followed (or they
            support[k], waiting[k] = 0, True                     # off it): again with others, or on its own
            continue
        if pairs < MIN_POINTS:
            found.skipped[k] = f"fewer than {MIN_POINTS} of its edge points lie on its design"
            continue
        found.offsets[k], found.pairs[k], found.rms_nm[k], found.directions[k] = -shift, pairs, rms, directions
        found.compared[k], found.paired[k], found.own[k] = len(complete), paired, first
        found.positions[k] = fit.positions if first else 1
        for u in adjacent[k]:
            support[u] += waiting[u]
    found.skipped = dict(sorted(found.skipped.items()))
    return found
