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
  neighbours (as registration.design_errors_after_stitching does for contacts, D143).
The patterns are then measured against the design by contour_units (D215, D216).
"""

from dataclasses import dataclass

import numpy as np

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


def corner_distances(side: np.ndarray, length: np.ndarray, which: np.ndarray, along: np.ndarray) -> np.ndarray:
    """For points on a ring's sides (side, length: per side; which: each point's side; along: how far along it, 0 to 1),
    the distance along the side to the nearer of its two ends that is a corner (the ring turns there by CORNER_DEG
    or more); inf if neither is."""
    before = np.roll(side, 1, axis=0)  # the side ending where each side starts
    turn = np.arctan2(before[:, 0] * side[:, 1] - before[:, 1] * side[:, 0], (before * side).sum(axis=1))
    corner = np.abs(turn) >= np.radians(CORNER_DEG) - 1e-9  # at the start of each side
    to_start = np.where(corner[which], along * length[which], np.inf)
    to_end = np.where(np.roll(corner, -1)[which], (1 - along) * length[which], np.inf)
    return np.minimum(to_start, to_end)


def design_edges(shapes: list[list[np.ndarray]], fov_nm, pixel_nm: float) -> DesignEdges:
    """A clip's drawn shapes (io.design.drawn_shapes: per shape its outline, then the outline of each hole; tile-local
    nm) as edge points at most a pixel apart along each side, each facing out of its shape. A point sits inside its side,
    never on a corner, so the way it faces is that of its side. The points closer than FRAME_PX pixels to the field's
    border, or outside the field, are left out: a shape cut by the clip's frame ends there, which is no edge on the mask
    (as an image's contours leave out its outermost pixels)."""
    xy, normals, owner, corners = [], [], [], []
    for rings in shapes:
        for r, ring in enumerate(rings):
            ring = np.asarray(ring, dtype=float)
            if len(ring) < 3 or signed_area(ring) == 0:
                continue
            side = np.roll(ring, -1, axis=0) - ring
            length = np.hypot(side[:, 0], side[:, 1])
            ring, side, length = ring[length > 0], side[length > 0], length[length > 0]
            out = np.column_stack([side[:, 1], -side[:, 0]]) / length[:, None] * np.sign(signed_area(ring))
            if r > 0:
                out = -out  # out of the drawn shape is into its hole
            count = np.ceil(length / pixel_nm).astype(int)
            which = np.repeat(np.arange(len(side)), count)
            along = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[which]
            xy.append(ring[which] + along[:, None] * side[which])
            normals.append(out[which])
            owner.append(np.full(len(which), len(owner)))
            corners.append(corner_distances(side, length, which, along))
    if not xy:
        return DesignEdges(EdgePoints(np.empty((0, 2)), np.empty((0, 2)), pixel_nm), np.empty(0), np.empty(0, int),
                           np.empty(0, bool))
    xy, normals, owner, corners = (np.concatenate(part) for part in (xy, normals, owner, corners))
    keep = np.zeros(len(xy), bool)
    keep[points_in_box(xy, tile_box((0.0, 0.0), fov_nm), -FRAME_PX * pixel_nm)] = True
    stretch, end = stretches(owner, keep)
    return DesignEdges(EdgePoints(xy[keep], normals[keep], pixel_nm), corners[keep], stretch[keep], end[keep])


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


def lined_up_grown(theirs: EdgePoints, mine: EdgePoints, shift, gate: float, tree, steps: int = 10,
                   reach: float = np.inf) -> tuple[np.ndarray, int, float, int] | None:
    """contour_stitching.lined_up with a growth shared by every edge (shift_and_growth): `shift` of my edge points made
    exact, moved until my edges lie on theirs but for the growth (distances beyond three robust spreads left out; again
    until it moves less than 0.01 nm). Returns (shift, pairs, the rms distance left across the edges after the move
    and the growth, each pair counted at most at three spreads, directions measured); None if it moves further than
    reach along x or y, where theirs may lack edges."""
    shift, measured, growth = np.asarray(shift, dtype=float), 0, 0.0
    start = shift
    for _ in range(steps):
        apart, normals = across_distances(tree, theirs, mine, shift, gate)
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
                   known: dict | None = None, progress=lambda done, total: None,
                   log: StepLog | None = None, placed: PlacedClips | None = None) -> DesignPlacement:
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
    progress(done, total) after every image tried: the images no longer waiting, of all. log optionally records the
    time and work of each part: the searches on its own (best_offset's) and the lining up with the stitched design."""
    n, known = len(sem), dict(known or {})
    found = DesignPlacement(np.full((n, 2), np.nan), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int),
                            np.full(n, np.nan), np.zeros(n, int), np.zeros(n, bool), np.ones(n, int), {})
    margin = FRAME_PX * bin_nm
    clips = placed_clips(design, design_corrections, centers, fovs) if placed is None else placed
    boxes = clips.boxes
    for k in range(n):
        reason = ("no design clip" if design[k] is None else "its image not stitched" if np.isnan(sem_corrections[k]).any()
                  else "its design clip not stitched" if k not in boxes else "no contour" if len(sem[k].xy) == 0
                  else "no edge in its design clip" if len(design[k].points.xy) == 0 else "")
        if reason:
            found.skipped[k] = reason
    adjacent = adjacent_images(n, neighbours)

    def lined_up_around(k, mine, start) -> tuple:
        """Image k's edge points lined up with the design around it from this shift, with what lies near them there,
        or with all of it if they move further: (theirs, its tree, lined_up_grown's)."""
        for reach in (REACH_GATES * gate_nm, np.inf):
            rows = around_rows(k, clips, adjacent, margin, mine.xy + start, reach + 2 * gate_nm)
            theirs = EdgePoints(clips.points.xy[rows], clips.points.normals[rows], bin_nm)
            tree = facing_tree(theirs, gate_nm)
            lined_up = lined_up_grown(theirs, mine, start, gate_nm, tree, reach=reach)
            if lined_up is not None:
                return theirs, tree, lined_up

    waiting = np.zeros(n, bool)
    waiting[[k for k in range(n) if k not in found.skipped]] = True
    support = np.zeros(n)  # placed neighbours of each waiting image
    points = np.array([len(e.xy) for e in sem])
    while waiting.any():
        progress(int(n - waiting.sum()), n)
        first = not (support[waiting] > 0).any()  # no waiting image has a placed neighbour: a new group starts
        k = int(np.argmax(np.where(waiting, points if first else support, -1)))
        waiting[k] = False
        if first:  # matched on its own, at the nominal placement
            fit = known.pop(k) if k in known else best_offset(design[k].points, sem[k].moved(-centers[k]), fovs[k],
                                                              search_nm, bin_nm, gate_nm, log)
            if fit is None:
                found.skipped[k] = f"its contours lie on its design clip nowhere within {search_nm:g} nm"
                continue
            start = fit.offset + sem_corrections[k] - design_corrections[k]
        else:
            start = np.median([found.offsets[j] for j in adjacent[k] if not np.isnan(found.offsets[j, 0])], axis=0)
        with timed(log, "line up with the stitched design"):
            mine = sem[k].moved(sem_corrections[k])
            theirs, tree, (shift, pairs, rms, directions) = lined_up_around(k, mine, -start)  # mine onto theirs
            complete = points_in_box(mine.xy + shift, boxes[k], -2 * gate_nm)
            paired = len(across_distances(tree, theirs, EdgePoints(mine.xy[complete], mine.normals[complete], bin_nm),
                                          shift, gate_nm)[0])
        if log is not None:
            log.counts["lined_up"] = log.counts.get("lined_up", 0) + 1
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
