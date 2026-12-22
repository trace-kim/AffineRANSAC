"""Where every overlap fits, all overlaps at once (docs/SPEC.md S5, *All at once, in islands*, D220): the first half of
the stitching by contours that places all images together; contour_islands is the second.

An overlap is a pair of images whose fields overlap; its shift is how the second image must move, against the first,
from their stage positions. The placement one image after the other keeps one shift per image. Here every overlap, on
its own, hands in the list of all separate places where it fits, and by how much each is worse than its best one: which
of them is right is then settled together with its neighbours.

- around_overlap(), overlap_edges(): the edge points of the two images around their overlap, ready to be compared.
- fitting_shifts(): of every shift of the window (measured as contour_stitching.mismatch does), those worth an exact
  comparison.
- places(): these moved to where they fit exactly, those that meet taken once, and each compared with the best one,
  block by block of the overlap: how much worse it fits against how much that varies from block to block
  (spreads_worse). So the overlap's own scatter says how sure it is, distortion included; nothing is assumed about the
  noise.
- overlap_places(): all overlaps, in batches on the GPUs or one by one on the CPU threads (contour_compute).

What the GPU does are sums of whole numbers (contour_gpu.closeness_sums, contour_pairs.pair_sums) that come out the same
bit for bit on the CPU; everything decided from them is computed on the CPU. So the lists do not depend on the hardware.
Lengths are in gates (GATE_PX pixels) in here, in nm in what is returned.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numba
import numpy as np

from affine_ransac import contour_gpu
from affine_ransac.contour_compute import current
from affine_ransac.contour_grid import point_coverage
from affine_ransac.contour_pairs import BLOCKS, EdgePairs, pair_sums
from affine_ransac.contour_stitching import (GATE_PX, MIN_POINTS, MIN_SHARE, SHARED_NOISE_PX, WELL_MEASURED, EdgePoints,
                                             SearchGrid, capped_total, grid_shifts, search_grid, thinned)
from affine_ransac.step_log import StepLog, timed

SAMPLE = 2400       # edge points of an overlap compared exactly, at most, one per SHARED_NOISE_PX pixels of edge
BLOCKS_ALONG = 15   # an overlap is judged by blocks, so many along its images' longer side (blocks_of)
MOST_BLOCKS = 64
BLOCK_POINTS = 5    # a block with fewer points to compare has no say
LAGS = 3            # blocks up to this far apart may say the same thing twice (a smooth distortion)
ALIKE = 0.01        # a difference below this share of the misfit is no evidence
SAYS_NOTHING = 0.5  # an overlap where more than this share of the shifts fits has no say
VETO = 7.0          # the most one overlap can say against a shift, in spreads
ROUNDING = 1 / (12 * GATE_PX ** 2)  # what rounding positions to pixels adds to a mean square, gates²


class Around(NamedTuple):
    """The edge points of two images around their overlap, mask nm (around_overlap)."""
    theirs: EdgePoints  # the first image's
    mine: EdgePoints    # the second's
    compared: tuple     # compared_part's two boxes
    part: tuple
    reach_nm: float


@dataclass
class OverlapEdges:
    """The same as contour_pairs.EdgePairs takes them (one overlap)."""
    mine: np.ndarray    # (M, 4) float32: the second image's points, block by block
    block: np.ndarray   # (M,) the block each lies in
    layout: tuple[int, int]  # the blocks down and across
    theirs: np.ndarray  # (N, 4) float32: the first image's points, cell by cell
    order: np.ndarray   # (N,) the row each of them had in Around.theirs
    cells: np.ndarray
    wide: int
    inside: np.ndarray  # (4,): where a moved point is compared


@dataclass
class Places:
    """Where one overlap fits (places); none: its edges say nothing."""
    xy: np.ndarray        # (K, 2) nm: the separate shifts it fits at
    against: np.ndarray   # (K,) by how many spreads each fits worse than the best
    measures: np.ndarray  # (K, 3) the sums of n n^T (xx, xy, yy) of the edges paired there: the ways they fix it
    weight: float         # what its word counts for in a border: the root of the blocks it was judged by
    veto: float           # the most it says against a shift none of its places is near, in spreads


def compared_part(first_box, second_box, reach_nm: float, gate_nm: float) -> tuple[tuple, tuple]:
    """(where in the first image a point of the second is compared: two gates or more from its border, as the edge that
    belongs to one nearer to it may lie outside; the part of the second image that some shift of up to reach_nm each
    way brings there), both x0, x1, y0, y1 in mask nm."""
    x0, x1, y0, y1 = first_box
    compared = (x0 + 2 * gate_nm, x1 - 2 * gate_nm, y0 + 2 * gate_nm, y1 - 2 * gate_nm)
    part = (max(second_box[0], compared[0] - reach_nm), min(second_box[1], compared[1] + reach_nm),
            max(second_box[2], compared[2] - reach_nm), min(second_box[3], compared[3] + reach_nm))
    return compared, part


def around_overlap(first: EdgePoints, first_box, second: EdgePoints, second_box, reach: float, bin_nm: float,
                   shift=(0.0, 0.0)) -> Around:
    """The edge points of two images (mask nm at their stage positions) that some shift of up to `reach` pixels each way
    compares, the second image first moved by `shift` (nm)."""
    grown, gate, (x, y) = reach * bin_nm, GATE_PX * bin_nm, shift
    second_box = (second_box[0] + x, second_box[1] + x, second_box[2] + y, second_box[3] + y)
    compared, part = compared_part(first_box, second_box, grown, gate)
    mine = second.inside((part[0] - x, part[1] - x, part[2] - y, part[3] - y), 2 * bin_nm).moved(shift)
    return Around(first.inside(part, grown + 2 * gate), mine, compared, part, grown)


def overlap_edges(around: Around, bin_nm: float, block_nm: float | None = None, gate_nm: float | None = None
                  ) -> OverlapEdges:
    """These edge points ready for the exact comparison; of the second image's all, in one block, or with block_nm at
    most SAMPLE that do not share noise, in blocks so wide (blocks_of). gate_nm: another gate than GATE_PX pixels."""
    x0, x1, y0, y1 = around.part
    gate = GATE_PX * bin_nm if gate_nm is None else gate_nm
    size = np.maximum([x1 - x0, y1 - y0], 0.0)
    origin = np.array([x0, y0]) - around.reach_nm - 3 * gate
    wide, high = (np.ceil((size + 2 * around.reach_nm + 6 * gate) / (2 * gate)).astype(int) + 1).tolist()

    def framed(points: EdgePoints) -> np.ndarray:
        return np.column_stack([(points.xy - origin) / gate, points.normals]).astype(np.float32)

    mine, block, layout = around.mine, np.zeros(len(around.mine.xy), int), (1, 1)
    if block_nm is not None:
        mine = thinned(mine, bin_nm, SAMPLE)
        block, layout = blocks_of(mine.xy - [x0, y0], size, block_nm)
    by_block, theirs = np.argsort(block, kind="stable"), framed(around.theirs)
    column, row = (theirs[:, :2] * np.float32(0.5)).astype(int).T
    cell = row * wide + column
    order = np.argsort(cell, kind="stable")
    cells = np.r_[0, np.cumsum(np.bincount(cell, minlength=wide * high))]
    inside = (np.array(around.compared) - np.repeat(origin, 2)) / gate
    inside = np.clip(inside, 1.0, np.repeat([2.0 * wide - 2, 2.0 * high - 2], 2))  # the cells around it exist
    return OverlapEdges(framed(mine)[by_block], block[by_block], layout, theirs[order], order, cells, wide,
                        inside.astype(np.float32))


def blocks_of(xy: np.ndarray, size: np.ndarray, side: float) -> tuple[np.ndarray, tuple[int, int]]:
    """The block each point lies in, of an area of this size from (0, 0) in blocks `side` wide, row by row; and how many
    there are (down, across). Wider blocks where there would be more than MOST_BLOCKS, or on average fewer than twice
    BLOCK_POINTS points in one."""
    most = max(min(MOST_BLOCKS, len(xy) / (2 * BLOCK_POINTS)), 1)
    while np.prod(np.ceil(size / side)) > most:
        side *= 1.25
    across, down = np.ceil(size / side).astype(int).tolist()
    column, row = np.clip(xy // side, 0, [across - 1, down - 1]).astype(int).T
    return row * across + column, (down, across)


def edge_pairs(overlaps: list[OverlapEdges]) -> EdgePairs:
    """Several overlaps' edge points end to end."""
    def starts(parts):
        return np.cumsum([0] + [len(p) for p in parts])

    mine, first = [o.mine for o in overlaps], starts([o.theirs for o in overlaps])
    return EdgePairs(np.concatenate(mine), np.concatenate([o.block for o in overlaps]).astype(np.int32),
                     starts(mine).astype(np.int32), np.concatenate([o.theirs for o in overlaps]),
                     np.concatenate([o.cells + first[k] for k, o in enumerate(overlaps)]).astype(np.int32),
                     starts([o.cells for o in overlaps])[:-1].astype(np.int32),
                     np.array([o.wide for o in overlaps], np.int32), np.stack([o.inside for o in overlaps]))


@numba.njit(cache=True, nogil=True)
def fitting_shifts(total, count, bin_nm, step_nm):
    """Of the shifts of mismatch() (total, count) those worth an exact comparison, a bool array of their shape: the
    lowest of their 3 x 3 that fit better than half-way, in the logarithm, between the best and a typical shift; and of
    those that fit as well as the best up to their noise (contour_stitching.as_good, with bin²/2 allowed for: the grid
    rounds the right shift by up to half a pixel each way) one in five, so placed that every row, column and diagonal
    has one every 5 pixels: along straight lines all shifts fit. None where more than SAYS_NOTHING of all shifts tried
    fit. A shift is tried with MIN_POINTS points or more and MIN_SHARE of those a typical shift compares."""
    size, tried, typical, low, best = len(total), 0, 0.0, np.inf, 0.0
    least = max(MIN_POINTS, MIN_SHARE * count.mean())
    mean = np.full((size, size), np.inf)
    for r in range(size):
        for c in range(size):
            if count[r, c] >= least:
                mean[r, c] = total[r, c] / count[r, c] + bin_nm ** 2 / 12
                tried, typical = tried + 1, typical + mean[r, c]
                if mean[r, c] < low:
                    low, best = mean[r, c], count[r, c]
    chosen, fitting = np.zeros((size, size), np.bool_), 0
    if not tried:
        return chosen
    half_way = math.sqrt(low * typical / tried)
    independent = step_nm / (SHARED_NOISE_PX * bin_nm)  # points that do not share noise, per edge point
    for r in range(size):
        for c in range(size):
            if not np.isfinite(mean[r, c]):
                continue
            lower = max(mean[r, c] - bin_nm ** 2 / 2, 1e-3 * low)
            as_good = math.log(lower / low) < 3 * math.sqrt(2 / max(best * independent, 1)
                                                            + 2 / max(count[r, c] * independent, 1))
            if as_good or mean[r, c] < half_way:
                fitting += 1
                around = mean[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
                chosen[r, c] = mean[r, c] <= around.min() or (as_good and (r + 2 * c) % 5 == 0)
    if fitting > SAYS_NOTHING * tried:
        chosen[:] = False
    return chosen


@numba.njit(cache=True, nogil=True)
def across_step(xx, xy, yy, bx, by):
    """contour_stitching.across_step from its sums (n n^T and n times the distance across the edges): the move that
    brings paired edges onto each other, only the ways they measure."""
    middle, half = (xx + yy) / 2, math.hypot((xx - yy) / 2, xy)
    large, small = middle + half, middle - half
    if large <= 0:
        return 0.0, 0.0
    angle = 0.5 * math.atan2(xy, (xx - yy) / 2)
    ux, uy = math.cos(angle), math.sin(angle)
    along = (ux * bx + uy * by) / large
    aside = (ux * by - uy * bx) / small if small >= WELL_MEASURED * large else 0.0
    return ux * along - uy * aside, uy * along + ux * aside


@numba.njit(cache=True, nogil=True)
def after_step(sums):
    """Several groups of one overlap's pairs (sums: (groups, COLUMNS), pair_sums) moved together to where they fit best:
    (the move x, y; per group the sum of the squared distances left, a point without an edge counting the gate)."""
    whole = sums.sum(axis=0)
    x, y = across_step(whole[0], whole[1], whole[2], whole[3], whole[4]) if whole[6] >= 3 else (0.0, 0.0)
    left = np.zeros(len(sums))
    for g in range(len(sums)):
        xx, xy, yy, bx, by, squares, paired, compared = sums[g]
        square = squares - 2 * (x * bx + y * by) + xx * x * x + 2 * xy * x * y + yy * y * y
        left[g] = max(square, 0.0) + compared - paired
    return x, y, left


@numba.njit(cache=True, nogil=True)
def exact_moves(sums):
    """Per shift (sums: (K, 1, COLUMNS)): the move to where it fits exactly (K, 2) and its mean square there (inf with
    fewer than 10 points to compare)."""
    moves, mean_square = np.zeros((len(sums), 2)), np.full(len(sums), np.inf)
    for k in range(len(sums)):
        moves[k, 0], moves[k, 1], left = after_step(sums[k])
        if sums[k, 0, 7] >= 10:
            mean_square[k] = left[0] / sums[k, 0, 7]
    return moves, mean_square


@numba.njit(cache=True, nogil=True)
def spreads_worse(place, best, layout):
    """By how many spreads each place fits worse than the best one of its overlap, and the blocks that rests on.
    place, best: (K, blocks, COLUMNS), pair_sums by block of either, over the points both compare; layout: (K, 2) the
    overlap's blocks down and across. Both are first moved to where they fit best.

    The spread is that of the blocks' differences around their mean. Blocks up to LAGS apart may say the same thing
    twice, so their products count too, the less the further apart (Bartlett weights); never less than independent
    blocks give. The mean being taken from the same blocks makes such sums too small, by a known part, and they are
    worth fewer independent blocks than there are, a known number too (Satterthwaite's, for blocks that scatter with
    their points): Student's t with that many less one, as spreads of a normal distribution (Wallace's formula). The
    spread is at least ALIKE of the misfit: a place compared with itself would divide rounding by rounding."""
    against, used = np.zeros(len(place)), np.zeros(len(place))
    for k in range(len(place)):
        down, across = layout[k]
        worse, misfit = after_step(place[k])[2], after_step(best[k])[2]
        has = place[k, :, 7] >= BLOCK_POINTS
        used[k] = has.sum()
        if used[k] < 2:
            continue
        share = place[k, :, 7] * has  # of all points, those in each block
        points = share.sum()
        share /= points
        mean = ((worse - misfit) * has).sum() / points
        rest = (worse - misfit) * has / points - mean * share
        alone = together = near_shares = squares = 0.0
        for g in range(down * across):
            near_rest = near_share = near_square = 0.0
            for y in range(max(g // across - LAGS, 0), min(g // across + LAGS + 1, down)):
                for x in range(max(g % across - LAGS, 0), min(g % across + LAGS + 1, across)):
                    near = (1 - abs(y - g // across) / (LAGS + 1)) * (1 - abs(x - g % across) / (LAGS + 1))
                    near_rest += near * rest[y * across + x]
                    near_share += near * share[y * across + x]
                    near_square += near ** 2 * share[y * across + x]
            alone, together = alone + rest[g] ** 2, together + rest[g] * near_rest
            near_shares += share[g] * near_share
            squares += share[g] * (near_square - 2 * near_share ** 2)
        part = 1 - near_shares  # what is left of the sum of products by taking the mean away
        freedom = part ** 2 / (squares + near_shares ** 2)
        variance = max(together / part, alone / (1 - (share ** 2).sum()))
        least = ALIKE * ((misfit * has).sum() / points + ROUNDING)
        t = mean / math.sqrt(variance + least ** 2)
        normal = (8 * freedom + 1) / (8 * freedom + 3) * math.sqrt(freedom * math.log1p(t * t / freedom))
        against[k] = math.copysign(normal, t)
    return against, used


def lowest_of(values: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Per overlap, the row of its lowest value (its rows: start[e]:start[e + 1]); -1 without any."""
    return np.array([a + np.argmin(values[a:b]) if b > a else -1 for a, b in zip(start[:-1], start[1:])], int)


def lowest_in_cells(which: np.ndarray, cell: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Of the places of one overlap (which: of each) in one cell ((K, 2) whole numbers) the row of the one with the
    lowest value, overlap by overlap."""
    order = np.lexsort((value, cell[:, 0], cell[:, 1], which))
    same = np.diff(np.column_stack([which, cell])[order], axis=0, prepend=-1) == 0
    return order[~same.all(axis=1)]


def places(xp, overlaps: list[OverlapEdges], shifts: list[np.ndarray], reach: int) -> list[Places]:
    """The separate places where each overlap fits, from its shifts worth an exact comparison (shifts: (K, 2) pixels
    each). Each is moved to where it fits exactly (twice); of those that end in one square of 2 pixels the one that
    fits best is kept (along straight lines, where fitting_shifts chose one every 5 pixels at least, that leaves none
    further than two gates from the next: contour_islands takes them for one place), those moved out of the window (by
    more than 2 pixels) are left out. The best is the one no other beats by more than half a spread (looked for from
    the lowest mean square, up to three times)."""
    pairs = edge_pairs(overlaps)
    pairs = pairs if xp is np else pairs.on(xp)
    which = np.repeat(np.arange(len(overlaps)), [len(s) for s in shifts])
    shift = np.concatenate(shifts).reshape(-1, 2) / GATE_PX
    for _ in range(2):
        shift = shift + exact_moves(pair_sums(xp, pairs, which, shift, shift))[0]
    whole = pair_sums(xp, pairs, which, shift, shift)
    moves, mean_square = exact_moves(whole)
    mean_square[(np.abs(shift) * GATE_PX > reach + 2).any(axis=1)] = np.inf
    keep = lowest_in_cells(which, np.floor(shift * GATE_PX / 2 + 0.25).astype(int), mean_square)
    keep = keep[np.isfinite(mean_square[keep])]
    which, shift, mean_square, measures = which[keep], (shift + moves)[keep], mean_square[keep], whole[keep, 0, :3]

    layout = np.array([o.layout for o in overlaps])
    blocks = int(layout.prod(axis=1).max())
    start = np.searchsorted(which, np.arange(len(overlaps) + 1))
    against, used = np.zeros(len(which)), np.zeros(len(which))
    best, asked = lowest_of(mean_square, start), np.diff(start) > 0
    for _ in range(3):
        rows = np.flatnonzero(asked[which])
        for part in np.split(rows, np.arange(1024, len(rows), 1024)):  # bounds the memory of the sums by block
            e, other = which[part], shift[best[which[part]]]
            here = pair_sums(xp, pairs, e, shift[part], other, blocks, BLOCKS)
            there = pair_sums(xp, pairs, e, other, shift[part], blocks, BLOCKS)
            against[part], used[part] = spreads_worse(here, there, layout[e])
        lowest = lowest_of(against, start)
        asked = (lowest != best) & (against[lowest] < -0.5) if len(which) else np.zeros(0, bool)
        if not asked.any():
            break
        best[asked] = lowest[asked]
    found = []
    for a, b in zip(start[:-1], start[1:]):
        blocks_used = used[a:b].max() if b > a else 0.0
        found.append(Places(shift[a:b], against[a:b], measures[a:b], math.sqrt(blocks_used),
                            min(VETO, math.sqrt(2 * blocks_used))))
    return found


def batches_of(boxes: list, pairs: list, reach: int, bin_nm: float, cells: int) -> list[list[int]]:
    """The overlaps in batches whose search grids have like sizes, each batch of at most `cells` grid cells (an overlap
    with more is a batch of its own)."""
    size = np.empty((len(pairs), 2))
    for k, (i, j, _) in enumerate(pairs):
        x0, x1, y0, y1 = compared_part(boxes[i], boxes[j], reach * bin_nm, GATE_PX * bin_nm)[1]
        size[k] = np.ceil(np.maximum([y1 - y0, x1 - x0], 0) / bin_nm) + 1 + 2 * reach
    batches, largest = [], np.zeros(2)
    for k in np.lexsort((size[:, 1] // 64, size[:, 0] // 64)).tolist():
        grown = np.maximum(largest, size[k])
        if batches and (len(batches[-1]) + 1) * grown.prod() <= cells:
            batches[-1].append(k)
            largest = grown
        else:
            batches.append([k])
            largest = size[k]
    return batches


def overlap_places(edges: list[EdgePoints], boxes: list, pairs: list, reach: int, bin_nm: float,
                   progress=lambda done, total: None, *, log: StepLog | None = None) -> list[Places]:
    """The places of every overlap (pairs: overlap.overlapping_pairs). edges, boxes: per image its edge points and field
    (contour_stitching.tile_box), mask nm at its stage position; reach: the window, pixels of bin_nm each way.
    progress(overlaps done, all) after every batch."""
    size = 2 * reach + 1

    def points_of(k) -> tuple[OverlapEdges, SearchGrid] | None:
        i, j, _ = pairs[k]
        around = around_overlap(edges[i], boxes[i], edges[j], boxes[j], reach, bin_nm)
        grid = search_grid(around.theirs, around.compared, around.mine, boxes[j], reach, bin_nm)
        if grid is None or not len(grid.rows):  # nothing to compare
            return None
        x0, x1, y0, y1 = boxes[j]
        return overlap_edges(around, bin_nm, max(x1 - x0, y1 - y0) / BLOCKS_ALONG), grid

    def shifts_of(k, grid, close):
        count = point_coverage(grid.rows, grid.columns, grid.covered_x, grid.covered_y, size)
        total = capped_total(count, close, None, bin_nm, GATE_PX)
        return grid_shifts(fitting_shifts(total, count, bin_nm, edges[pairs[k][1]].step_nm), 1.0)

    def work(batch, xp):
        with timed(log, "gather the edge points of the overlaps"):
            gathered = [(k, *found) for k, found in zip(batch, current().map(points_of, batch)) if found is not None]
        if not gathered:
            return []
        numbers, overlaps, grids = zip(*gathered)
        with timed(log, "search every shift of every overlap"):
            if xp is np:
                close = [current().window_sums(grid, size, GATE_PX, False)[0] for grid in grids]
            else:
                close = contour_gpu.closeness_sums(xp, grids, size, GATE_PX)
        with timed(log, "list the places where each overlap fits"):
            shifts = current().map(lambda job: shifts_of(*job), zip(numbers, grids, close))
            found = places(xp, overlaps, shifts, reach)
        if log is not None:
            log.count("grid_cells", sum(int(np.prod(grid.grown)) for grid in grids))
            log.count("places", sum(len(p.xy) for p in found))
        for one in found:
            one.xy = one.xy * GATE_PX * bin_nm
        return list(zip(numbers, found))

    listed, done = [Places(np.zeros((0, 2)), np.zeros(0), np.zeros((0, 3)), 0.0, 0.0)] * len(pairs), 0
    batches = batches_of(boxes, pairs, reach, bin_nm, current().cells_at_once())
    for batch, found in zip(batches, current().batches(work, batches)):
        for k, fits in found:
            listed[k] = fits
        done += len(batch)
        progress(done, len(pairs))
    return listed
