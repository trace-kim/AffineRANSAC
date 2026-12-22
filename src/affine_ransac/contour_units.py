"""Pattern contours against the design, patterns measured wherever the image frames fall (docs/SPEC.md S6, *Contours
against the design*; docs/notes/2026-12-17-patterns-across-images-plan.md).

- joined_outlines(): the clips' outlines joined across the clips: where two neighbouring clips draw the same edge, the
  stretches of outline it lies on are one outline of the stitched design, so a pattern the frame of one clip cuts goes
  on in the next. Per edge point, how many clips draw its edge, so that every edge of the design counts once (D215).
- design_units(): the units measured, from the design alone: a pattern no longer than one image whose edges face both
  ways along both its axes is one unit; any other outline is cut along itself into pieces (D216).
- measured_units(): every image's contour edge points paired with the design around it, and each unit fitted once,
  from the pairs of every image that sees it: a shift and a growth, the shift given only along the ways its edges
  face both ways (D216).
- unit_observations(): the units measured both ways as the calibration's points (D216).
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from affine_ransac.contour_compute import current
from affine_ransac.contour_design import PlacedClips, adjacent_images, around_rows
from affine_ransac.contour_stitching import WELL_MEASURED, EdgePoints, facing_tree
from affine_ransac.overlap import points_in_box
from affine_ransac.registration import DesignErrors, registration_error

MIN_OUTLINE_PAIRS = 6     # a unit is fitted from at least this many paired edge points: twice its three unknowns
WHOLE, PIECE, TOGETHER = 0, 1, 2  # how a unit was made: a whole pattern, a piece of an outline, pieces of several
FIT_CHUNK = 100_000       # the units are fitted in chunks of about this many pairs, several at the same time
IMAGES_AT_ONCE = 32       # images given to the CPU threads together to be paired: progress is told between them


@dataclass
class JoinedOutlines:
    """The clips' outlines joined across the clips (joined_outlines): the outlines of the stitched design."""
    clips: PlacedClips    # the clips' edge points end to end, where the design stitching put them
    outline: np.ndarray   # (P,) the outline of the stitched design each point is on
    held: np.ndarray      # (P,) the clips that draw its edge: 1, plus the neighbours where it found a partner
    stretches: int        # stretches of outline in the clips (DesignEdges.stretch)
    cut: int              # of those, the ones that end at their clip's frame
    going_on: int         # of the cut ones, those that go on in a neighbour's clip
    unjoined: int         # of the cut ones, those that end inside a neighbour's field though its clip has no such edge
    apart: np.ndarray     # where two clips draw the same edge: how far apart, across the edge, nm (one per pair)


def joined_outlines(clips: PlacedClips, neighbours: list[tuple[int, int]], radius_nm: float,
                    margin_nm: float) -> JoinedOutlines:
    """The outlines of the stitched design. For every pair of neighbouring clips, both ways, each point of one inside
    the other's field is paired with the other's nearest point within radius_nm that faces the same way (the tree and
    query of contour_stitching.across_distances); a pair joins the two points' stretches, and the outlines are the
    connected groups of stretches. Stretches, not whole outlines: a clip that draws the area around the patterns has
    one outline round every pattern its frame cuts, and joining whole outlines would join all those patterns.
    margin_nm: how far inside its field a clip's edges stop (contour_design.FRAME_PX)."""
    xy, normals = clips.points.xy, clips.points.normals
    held = np.ones(len(xy), dtype=np.int64)
    links, apart, trees = [], [], {}
    for i, j in neighbours:
        if i not in clips.boxes or j not in clips.boxes:
            continue
        for a, b in ((i, j), (j, i)):
            if clips.start[b + 1] == clips.start[b]:
                continue
            mine = clips.rows(a)[points_in_box(xy[clips.rows(a)], clips.boxes[b], radius_nm - margin_nm)]
            if b not in trees:  # one tree per clip
                theirs = clips.rows(b)
                trees[b] = facing_tree(EdgePoints(xy[theirs], normals[theirs], clips.points.step_nm), radius_nm)
            distance, index = trees[b].query(np.hstack([xy[mine], 2 * radius_nm * normals[mine]]),
                                             distance_upper_bound=radius_nm)
            found = np.isfinite(distance)
            mine, partner = mine[found], clips.start[b] + index[found]
            held[mine] += 1
            links.append(np.column_stack([clips.stretch[mine], clips.stretch[partner]]))
            if a == i:
                apart.append(((xy[partner] - xy[mine]) * normals[partner]).sum(axis=1))
    n_stretches = int(clips.stretch.max()) + 1 if len(clips.stretch) else 0
    pairs = np.concatenate(links) if links else np.empty((0, 2), dtype=np.int64)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_stretches, n_stretches))
    _, of_stretch = connected_components(graph, directed=False)
    cut = np.zeros(n_stretches, bool)
    cut[clips.stretch[clips.end]] = True
    going_on = np.zeros(n_stretches, bool)
    going_on[pairs.ravel()] = True
    return JoinedOutlines(clips, of_stretch[clips.stretch], held, n_stretches, int(cut.sum()),
                          int((cut & going_on).sum()),
                          int(unjoined_ends(clips, cut & ~going_on, neighbours, radius_nm + margin_nm).sum()),
                          np.concatenate(apart) if apart else np.empty(0))


def unjoined_ends(clips: PlacedClips, alone: np.ndarray, neighbours: list[tuple[int, int]],
                  inset_nm: float) -> np.ndarray:
    """(stretches,) bool: of the stretches `alone` (cut, joined to none), those with an end inside a neighbour's
    field by more than inset_nm, where the neighbour's clip should draw the edge on."""
    ends = np.flatnonzero(clips.end & alone[clips.stretch])
    found = np.zeros(len(alone), bool)
    for i, j in neighbours:
        for a, b in ((i, j), (j, i)):
            if a in clips.boxes and b in clips.boxes:
                mine = ends[(ends >= clips.start[a]) & (ends < clips.start[a + 1])]
                inside = points_in_box(clips.points.xy[mine], clips.boxes[b], -inset_nm)
                found[clips.stretch[mine[inside]]] = True
    return found


def facing_ways(normals: np.ndarray, weight: np.ndarray, group: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per group of edge points (group: each point's, 0 to n - 1; weight: each point's), the two ways its edges face
    most (axes, (n, 2, 2), as columns) and whether each is measured ((n, 2)): its edges face both ways along it, the
    lesser side's weight at least WELL_MEASURED of the larger axis's whole weight, so that a move along it is told from
    a size change. A straight edge alone, or an outline cut so that only one side of it is left, measures nothing
    along its normal; a line, only across itself."""
    nx, ny = normals[:, 0], normals[:, 1]
    xx, xy, yy = (np.bincount(group, weight * a * b, minlength=n) for a, b in ((nx, nx), (nx, ny), (ny, ny)))
    _, axes = np.linalg.eigh(np.stack([np.stack([xx, xy], -1), np.stack([xy, yy], -1)], 1))
    facing = np.einsum("pi,pij->pj", normals, axes[group])
    forth, back = (np.stack([np.bincount(group, weight * np.clip(sign * facing[:, c], 0, None) ** 2, minlength=n)
                             for c in (0, 1)], 1) for sign in (1, -1))
    return axes, np.minimum(forth, back) >= np.maximum(WELL_MEASURED * (forth + back).max(axis=1, keepdims=True),
                                                       1e-12)


def measurable(normals: np.ndarray, weight: np.ndarray) -> bool:
    """Edges facing both ways along some way, every edge counted once (weight: 1 / the clips that draw it), and at
    least MIN_OUTLINE_PAIRS of them."""
    return bool(weight.sum() >= MIN_OUTLINE_PAIRS
                and facing_ways(normals, weight, np.zeros(len(weight), dtype=np.int64), 1)[1].any())


def pieces(xy: np.ndarray, normals: np.ndarray, weight: np.ndarray, rows: np.ndarray, piece_nm: float,
           image_nm: np.ndarray) -> list[np.ndarray]:
    """The rows of one outline (or of several, put together) cut in two across its longer way, again and again: always
    while it is longer than one image (image_nm, per axis), so that nothing farther apart than one image is measured
    together; while longer than piece_nm only if both halves keep edges facing both ways along some way (measurable).
    So a line is cut along itself and never between its two sides. Returns the pieces' rows."""
    low, high = xy[rows].min(axis=0), xy[rows].max(axis=0)
    for axis in np.argsort(low - high):  # the longer way first
        if high[axis] - low[axis] <= piece_nm:
            break
        left = xy[rows, axis] < (low[axis] + high[axis]) / 2
        a, b = rows[left], rows[~left]
        if high[axis] - low[axis] > image_nm[axis] or (measurable(normals[a], weight[a])
                                                       and measurable(normals[b], weight[b])):
            return (pieces(xy, normals, weight, a, piece_nm, image_nm)
                    + pieces(xy, normals, weight, b, piece_nm, image_nm))
    return [rows]


@dataclass
class Units:
    """The units the patterns are measured in (design_units), from the design alone."""
    of_point: np.ndarray  # (P,) int32 the unit of each point of the joined clips (JoinedOutlines.clips); -1: none
    place: np.ndarray     # (U, 2) the middle of each unit's points' box, mask nm where the design was stitched
    kind: np.ndarray      # (U,) WHOLE, PIECE or TOGETHER
    long: int             # outlines of the stitched design cut in pieces (not whole patterns)
    one_way: int          # pieces that face one way only even put together: not measured
    piece_nm: float       # how long a piece is at most, unless its halves would not face both ways


def design_units(joined: JoinedOutlines, image_nm: np.ndarray, piece_nm: float) -> Units:
    """The units, from the outlines of the stitched design, every edge counted once (weight 1 / held):
    1. a whole pattern: an outline no longer than one image (image_nm, per axis) whose edges face both ways along both
       their axes (facing_ways), with at least MIN_OUTLINE_PAIRS points: one unit, as a hole;
    2. any other outline is cut in pieces (pieces); each piece whose edges face both ways along some way is a unit;
    3. the pieces that face one way only on their own (a line that never ends inside the measured area has its two
       sides as two outlines) are put together, whatever outline they are from, and cut the same way: by place;
    4. what then still faces one way only is not measured (counted)."""
    xy, normals = joined.clips.points.xy, joined.clips.points.normals
    weight, outline = 1.0 / joined.held, joined.outline
    n = int(outline.max()) + 1 if len(outline) else 0
    order = np.argsort(outline, kind="stable")
    starts = np.searchsorted(outline[order], np.arange(n + 1))  # every outline has points
    low, high = (np.column_stack([reduce.reduceat(xy[order, c], starts[:-1]) for c in (0, 1)]) if n
                 else np.empty((0, 2)) for reduce in (np.minimum, np.maximum))
    _, ways = facing_ways(normals, weight, outline, n)
    whole = (((high - low) <= image_nm).all(axis=1) & ways.all(axis=1)
             & (np.bincount(outline, weight, minlength=n) >= MIN_OUTLINE_PAIRS))
    made, alone = [], []  # the pieces that are units (their rows and kind); those facing one way only
    for o in np.flatnonzero(~whole):
        for rows in pieces(xy, normals, weight, order[starts[o]:starts[o + 1]], piece_nm, image_nm):
            if measurable(normals[rows], weight[rows]):
                made.append((rows, PIECE))
            else:
                alone.append(rows)
    one_way = 0
    if alone:
        for rows in pieces(xy, normals, weight, np.concatenate(alone), piece_nm, image_nm):
            if measurable(normals[rows], weight[rows]):
                made.append((rows, TOGETHER))
            else:
                one_way += 1
    of_point = np.full(len(xy), -1, dtype=np.int32)
    of_point[whole[outline]] = np.cumsum(whole)[outline[whole[outline]]] - 1
    for u, (rows, _) in enumerate(made, start=int(whole.sum())):
        of_point[rows] = u
    places = [(low[whole] + high[whole]) / 2] + [(xy[rows].min(axis=0) + xy[rows].max(axis=0))[None] / 2
                                                 for rows, _ in made]
    kinds = np.concatenate([np.full(int(whole.sum()), WHOLE), np.array([kind for _, kind in made], dtype=int)])
    return Units(of_point, np.concatenate(places), kinds, int((~whole).sum()), one_way, piece_nm)


def grouped_median(values: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    """(n,) the median of the values of each group (NaN for a group without values)."""
    if len(values) == 0:
        return np.full(n, np.nan)
    order = np.lexsort((values, group))
    counts = np.bincount(group, minlength=n)
    starts = np.cumsum(counts) - counts
    ranked = values[order]
    low = ranked[np.minimum(starts + np.maximum(counts - 1, 0) // 2, len(values) - 1)]
    high = ranked[np.minimum(starts + counts // 2, len(values) - 1)]
    return np.where(counts > 0, (low + high) / 2, np.nan)


def grouped_solve(rows: np.ndarray, values: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    """(n, k) per group the least squares solution of rows @ x = values (rows (Q, k)), of least norm where its rows do
    not fix x (the pseudo-inverse of the normal equations, directions measured under 1e-8 of the best left out)."""
    k = rows.shape[1]
    normal, right = np.zeros((n, k, k)), np.zeros((n, k))
    for i in range(k):
        right[:, i] = np.bincount(group, rows[:, i] * values, minlength=n)
        for j in range(i, k):
            normal[:, i, j] = normal[:, j, i] = np.bincount(group, rows[:, i] * rows[:, j], minlength=n)
    return (np.linalg.pinv(normal, rcond=1e-8, hermitian=True) @ right[:, :, None])[:, :, 0]


@dataclass
class GroupFit:
    """A shift and a growth fitted per group of paired edges (group_fit)."""
    solution: np.ndarray  # (n, 3): the shift x, y and the growth
    keep: np.ndarray      # (Q,) bool: the pairs the fit kept
    left: np.ndarray      # (Q,) the distance across the edge each pair leaves after the fit
    axes: np.ndarray      # (n, 2, 2) the two ways the kept edges face most (facing_ways)
    ways: np.ndarray      # (n, 2) bool: which of them are measured
    rms_nm: np.ndarray    # (n,) the distance left across its edges, each pair counted up to three robust spreads


def group_fit(normals: np.ndarray, beyond: np.ndarray, point: np.ndarray, held: np.ndarray, group: np.ndarray,
              n: int) -> GroupFit:
    """Per group, its pairs' distances beyond the design edges (beyond, along the design's normals) fitted with a shift
    and one growth shared by its edges, in the least squares sense; again without the pairs beyond three robust
    spreads of what the first fit leaves. The fit is unweighted (two images' points on one edge are two measurements);
    which ways it measures counts every design edge once: each kept pair weighs 1 / (the kept pairs on its design point
    × the clips that draw that edge, held), whichever images saw it (point: each pair's design point)."""
    rows = np.column_stack([normals, np.ones(len(beyond))])
    left = beyond - (rows * grouped_solve(rows, beyond, group, n)[group]).sum(axis=1)
    centred = np.abs(left - grouped_median(left, group, n)[group])
    keep = centred <= 3 * 1.4826 * grouped_median(centred, group, n)[group] + 1e-9
    solution = grouped_solve(rows[keep], beyond[keep], group[keep], n)
    left = beyond - (rows * solution[group]).sum(axis=1)
    _, on_point, pairs_on_point = np.unique(point[keep], return_inverse=True, return_counts=True)
    axes, ways = facing_ways(normals[keep], 1.0 / (pairs_on_point[on_point] * held[keep]), group[keep], n)
    spread = np.abs(left - grouped_median(left, group, n)[group])
    limit = 3 * 1.4826 * grouped_median(spread, group, n) + 1e-9  # as contour_stitching.capped_rms
    with np.errstate(invalid="ignore"):
        rms = np.sqrt(np.bincount(group, np.minimum(np.abs(left), limit[group]) ** 2, minlength=n)
                      / np.bincount(group, minlength=n))
    return GroupFit(solution, keep, left, axes, ways, rms)


@dataclass
class UnitFits:
    """Every unit measured against the contours of every image that sees it (measured_units). Rows: the units."""
    place: np.ndarray         # (U, 2) its design position (Units.place), mask nm where the design was stitched
    kind: np.ndarray          # (U,) WHOLE, PIECE or TOGETHER
    pairs: np.ndarray         # (U,) contour edge points paired with its design edges, from every image
    used: np.ndarray          # (U,) of those, the ones the fit kept
    images: np.ndarray        # (U,) the images its kept pairs came from
    directions: np.ndarray    # (U,) ways measured (its edges facing both ways along them): 2, 1 or 0
    shift: np.ndarray         # (U, 2) SEM − design, nm; NaN unless measured both ways
    across: np.ndarray        # (U, 2) the one way measured (unit vector, its larger component positive); NaN unless
                              # measured one way
    shift_across: np.ndarray  # (U,) the shift SEM − design along `across`, nm; NaN unless measured one way
    growth: np.ndarray        # (U,) how far its contour edges lie outside its design edges (the way they face), nm;
                              # NaN if nothing is measured
    rms_nm: np.ndarray        # (U,) the distance left across its edges after the fit, nm
    offset: np.ndarray        # (U, 2) the mean offset SEM − design (design_offsets) of the images it was measured in
    seen_unit: np.ndarray     # (V,) per unit and image that gave it kept pairs, in the order of the units: the unit,
    seen_image: np.ndarray    # (V,) the image,
    seen_left: np.ndarray     # (V,) and the mean distance the fit left across that image's kept pairs, nm
    edge_points: np.ndarray   # (n,) per image: its contour edge points
    on_design: np.ndarray     # (n,) of those, paired with a design edge
    near_corner: np.ndarray   # (n,) of those, paired near a corner and left out (corner_margin_nm)
    missing: np.ndarray       # (n,) whole patterns well inside its field with no contour edge on them
    pairs_bytes: int          # the memory the pairs took


def image_pairs(sem: list[EdgePoints], joined: JoinedOutlines, units: Units, sem_corrections: np.ndarray,
                offsets: np.ndarray, adjacent: list[list[int]], gate_nm: float, margin_nm: float,
                corner_margin_nm: float, progress, partners: dict) -> tuple:
    """Every edge point of every placed image (offsets not NaN) paired with the nearest design edge point within
    gate_nm that faces the same way, of its own clip and, beyond its field, its neighbours' (around_rows): moved onto
    the design by its image's offset to find its design edge (or as found when the images were placed all at once:
    partners, DesignPlacement.partners, each image's taken out once used), then measured where the two stitchings put
    them: how far the contour edge lies beyond its design edge, along the design's normal. With corner_margin_nm > 0
    the pairs whose design point lies closer than it to a corner are left out (the mask rounds corners). Only pairs on
    a unit are kept. IMAGES_AT_ONCE images after the other, those on the CPU threads.
    Returns (image, design point, beyond) per pair (int32, int32, float32) and per image its edge points, those paired,
    those left out near a corner."""
    clips, n = joined.clips, len(sem)
    edge_points, on_design, near_corner = (np.zeros(n, dtype=np.int64) for _ in range(3))
    placed = [k for k in np.flatnonzero(np.isfinite(offsets[:, 0])) if k in clips.boxes and len(sem[k].xy)]

    def design_points(k) -> tuple[np.ndarray, np.ndarray]:
        """Image k's edge points that have a design edge, and the design point of each."""
        if k in partners:
            partner = partners.pop(k)  # not needed after this: as many numbers as the image has edge points
            found = np.flatnonzero(partner >= 0)
            return found, partner[found]
        mine = sem[k].moved(sem_corrections[k] - offsets[k])  # on the design, only to find each point's design edge
        rows = around_rows(k, clips, adjacent, margin_nm, mine.xy, 2 * gate_nm)
        tree = facing_tree(EdgePoints(clips.points.xy[rows], clips.points.normals[rows], clips.points.step_nm), gate_nm)
        distance, index = tree.query(np.hstack([mine.xy, 2 * gate_nm * mine.normals]), distance_upper_bound=gate_nm,
                                     workers=current().workers(len(mine.xy)))
        found = np.flatnonzero(np.isfinite(distance))
        return found, rows[index[found]]

    def pairs_of(k) -> tuple[np.ndarray, np.ndarray]:
        """Image k's pairs kept: (design point, beyond) of each."""
        found, point = design_points(k)
        away = clips.to_corner[point] >= corner_margin_nm if corner_margin_nm > 0 else np.ones(len(point), bool)
        edge_points[k], on_design[k], near_corner[k] = len(sem[k].xy), len(point), int((~away).sum())
        keep = away & (units.of_point[point] >= 0)
        found, point = found[keep], point[keep]
        contour = sem[k].xy[found] + sem_corrections[k]  # where the SEM stitching put it
        beyond = ((contour - clips.points.xy[point]) * clips.points.normals[point]).sum(axis=1)
        return point.astype(np.int32), beyond.astype(np.float32)

    kept = [(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))]
    for done in range(0, len(placed), IMAGES_AT_ONCE):
        progress(done, len(placed))
        kept += current().map(pairs_of, placed[done:done + IMAGES_AT_ONCE])
    points, beyond = (np.concatenate(part) for part in zip(*kept))
    image = np.repeat(np.array(placed, dtype=np.int32), [len(point) for point, _ in kept[1:]])
    return image, points, beyond, edge_points, on_design, near_corner


def measured_units(sem: list[EdgePoints], joined: JoinedOutlines, units: Units, sem_corrections: np.ndarray,
                   offsets: np.ndarray, neighbours: list[tuple[int, int]], gate_nm: float, margin_nm: float,
                   corner_margin_nm: float = 0.0, progress=lambda done, total: None, partners: dict | None = None
                   ) -> UnitFits:
    """Every unit measured once, from the pairs of every image that sees it (image_pairs; sem: per image its contour
    edge points, mask nm at its stage position; sem_corrections: the images' stitching; offsets: per image SEM − design
    where the two stitchings put them, design_offsets; neighbours: (i, j) of overlapping images; margin_nm: how far
    inside its field a clip's edges stop; partners: the pairs already found, DesignPlacement.partners, emptied here). A
    unit with at least MIN_OUTLINE_PAIRS pairs is fitted (group_fit, in chunks of about FIT_CHUNK pairs on the CPU
    threads): its shift SEM − design both ways if its kept edges face both ways along both axes, else along the one way
    they do (`across`: along the line, NaN, never zero), else not measured; its growth if a way is. progress(done,
    total) before every IMAGES_AT_ONCE placed images are paired."""
    n, n_units = len(sem), len(units.place)
    image, point, beyond, edge_points, on_design, near_corner = image_pairs(
        sem, joined, units, sem_corrections, offsets, adjacent_images(n, neighbours), gate_nm, margin_nm,
        corner_margin_nm, progress, {} if partners is None else partners)
    pairs_bytes = image.nbytes + point.nbytes + beyond.nbytes
    unit = units.of_point[point]
    counts = np.bincount(unit, minlength=n_units)
    fitted = counts >= MIN_OUTLINE_PAIRS
    nan2 = np.full((n_units, 2), np.nan)
    out = dict(used=np.zeros(n_units, dtype=np.int64), directions=np.zeros(n_units, dtype=np.int64),
               solution=np.full((n_units, 3), np.nan), axes=np.full((n_units, 2, 2), np.nan),
               ways=np.zeros((n_units, 2), bool), rms=np.full(n_units, np.nan))
    order = np.argsort(unit, kind="stable")  # the pairs unit by unit
    order = order[fitted[unit[order]]]
    ends = np.r_[0, np.cumsum(np.where(fitted, counts, 0))]  # unit u's pairs are order[ends[u]:ends[u + 1]]

    def fit_units(first, last) -> tuple:
        """The units first to last - 1 fitted, written to out; per unit and image with kept pairs (unit, image, mean
        distance left)."""
        rows = order[ends[first]:ends[last]]
        group = unit[rows] - first
        normals = joined.clips.points.normals[point[rows]]
        fit = group_fit(normals, beyond[rows].astype(float), point[rows], joined.held[point[rows]], group,
                        last - first)
        mine = slice(first, last)
        out["used"][mine] = np.bincount(group[fit.keep], minlength=last - first)
        out["solution"][mine], out["axes"][mine], out["ways"][mine] = fit.solution, fit.axes, fit.ways
        out["rms"][mine] = fit.rms_nm
        key = group[fit.keep].astype(np.int64) * n + image[rows][fit.keep]
        keys, inverse = np.unique(key, return_inverse=True)
        return keys // n + first, keys % n, np.bincount(inverse, fit.left[fit.keep]) / np.bincount(inverse)

    breaks = np.unique(np.searchsorted(ends, np.r_[np.arange(0, ends[-1], FIT_CHUNK), ends[-1]]))  # each with pairs
    seen = current().map(lambda chunk: fit_units(*chunk), zip(breaks[:-1], breaks[1:]))
    out["directions"] = np.where(fitted & (out["used"] >= MIN_OUTLINE_PAIRS), out["ways"].sum(axis=1), 0)
    both, one = out["directions"] == 2, out["directions"] == 1
    shift = np.where(both[:, None], out["solution"][:, :2], np.nan)
    across = nan2.copy()
    if one.any():
        lone = out["axes"][one, :, np.argmax(out["ways"][one], axis=1)]  # (m, 2): the measured axis
        lone *= np.where(np.abs(lone[:, 0]) >= np.abs(lone[:, 1]), np.sign(lone[:, 0]), np.sign(lone[:, 1]))[:, None]
        across[one] = lone
    shift_across = np.where(one, (across * out["solution"][:, :2]).sum(axis=1), np.nan)
    growth = np.where(out["directions"] > 0, out["solution"][:, 2], np.nan)
    seen_unit, seen_image, seen_left = (np.concatenate([s[c] for s in seen]) if seen else np.empty(0)
                                        for c in range(3))
    seen_unit, seen_image = seen_unit.astype(np.int64), seen_image.astype(np.int64)
    images = np.bincount(seen_unit, minlength=n_units)
    with np.errstate(invalid="ignore"):
        offset = np.column_stack([np.bincount(seen_unit, offsets[seen_image, c], minlength=n_units)
                                  for c in (0, 1)]) / images[:, None]
    missing = missing_patterns(units, counts, joined.clips, offsets, 2 * gate_nm)
    return UnitFits(units.place, units.kind, counts, out["used"], images, out["directions"], shift, across,
                    shift_across, growth, out["rms"], offset, seen_unit, seen_image, seen_left, edge_points,
                    on_design, near_corner, missing, pairs_bytes)


def missing_patterns(units: Units, counts: np.ndarray, clips: PlacedClips, offsets: np.ndarray,
                     inset_nm: float) -> np.ndarray:
    """(n,) per placed image, the whole patterns lying inside its clip's field by more than inset_nm that no contour
    edge point of any image lies on (a pattern missing, or not found)."""
    missing = np.zeros(len(offsets), dtype=np.int64)
    alone = units.place[(units.kind == WHOLE) & (counts == 0)]
    for k in np.flatnonzero(np.isfinite(offsets[:, 0])):
        if k in clips.boxes and len(alone):
            missing[k] = len(points_in_box(alone, clips.boxes[k], -inset_nm))
    return missing


@dataclass
class UnitPoints:
    """The calibration's points (unit_observations): every unit measured, as a contact run's contacts."""
    observations: DesignErrors   # one per unit and image whose kept pairs it took (registration.DesignErrors)
    across: np.ndarray           # (N, 2) per observation the one way its unit is measured; NaN rows: both ways
    members: list[np.ndarray]    # per unit, its observations
    sem_nm: np.ndarray           # (M, 2) per unit its place moved by its shift (one way: along that way alone)
    design_nm: np.ndarray        # (M, 2) its place where the design was stitched
    unit_across: np.ndarray      # (M, 2) the one way it is measured; NaN rows: both ways
    sem_points: list[np.ndarray]     # per image its units' SEM positions at the nominal placement
    design_points: list[np.ndarray]  # and their design positions


def unit_observations(fits: UnitFits, sem_corrections: np.ndarray, design_corrections: np.ndarray,
                      skipped: dict) -> UnitPoints:
    """The units measured as the calibration's points, as a contact run's contacts (D216, D217): design, the unit's
    place; SEM, that moved by its shift, both ways, or along its one way (across) for a unit measured one way only,
    whose place along the other way is not known (D217: the fits read it along across alone). One observation per
    unit and image that gave it kept pairs, all of a unit alike, so that a calibration per stripe or per group of
    stripes corrects a unit by each stripe that saw it (D123). sem_corrections, design_corrections: (n, 2) the two
    stitchings'; skipped: image -> why it was not placed."""
    n, measured = len(sem_corrections), np.flatnonzero(fits.directions > 0)
    move = np.where((fits.directions == 2)[:, None], fits.shift, fits.across * fits.shift_across[:, None])
    rows = np.isin(fits.seen_unit, measured)
    unit, tile = fits.seen_unit[rows], fits.seen_image[rows]
    design = fits.place[unit]
    sem = design + move[unit]
    nominal = design - design_corrections[tile]
    observations = DesignErrors(tile, design, sem, registration_error(sem, design), nominal, dict(skipped))
    members = np.split(np.arange(len(unit)), np.flatnonzero(np.diff(unit)) + 1) if len(unit) else []
    by_tile = np.argsort(tile, kind="stable")
    cuts = np.searchsorted(tile[by_tile], np.arange(n + 1))
    sem_points = [sem[by_tile[cuts[k]:cuts[k + 1]]] - sem_corrections[k] for k in range(n)]
    design_points = [nominal[by_tile[cuts[k]:cuts[k + 1]]] for k in range(n)]
    return UnitPoints(observations, fits.across[unit], members, fits.place[measured] + move[measured],
                      fits.place[measured], fits.across[measured], sem_points, design_points)
