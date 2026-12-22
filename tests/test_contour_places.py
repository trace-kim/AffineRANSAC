"""Where every overlap fits, all overlaps at once (contour_places, contour_pairs, contour_gpu.closeness_sums and
Compute.batches; D220): the sums against a plain computation, the lists against the known stage errors, and the same
bits on one CPU thread, on many and on a GPU."""

import threading
from dataclasses import replace

import numpy as np
import pytest

from affine_ransac import contour_gpu, contour_grid
from affine_ransac.contour_compute import Compute, computing
from affine_ransac.contour_pairs import BLOCKS, DISTANCES, WHOLE, nearest_points, pair_sums
from affine_ransac.contour_places import (MOST_BLOCKS, around_overlap, batches_of, blocks_of, edge_pairs, fitting_shifts,
                                          overlap_edges, overlap_places, spreads_worse)
from affine_ransac.contour_stitching import (GATE_PX, EdgePoints, across_distances, facing_tree, grid_shifts, mismatch,
                                             search_grid, tile_box)
from affine_ransac.overlap import overlapping_pairs
from test_contour_compute import HAS_GPU, needs_gpu
from test_contour_grid import search_grids
from test_contour_stitching import PIXEL, WINDOW, circles, column, holes, vertical_lines, wide_mosaic

REACH = int(WINDOW / PIXEL)


def boxes_of(centers, fovs):
    return [tile_box(c, f) for c, f in zip(centers, fovs)]


def some_overlaps(rng):
    """The overlaps of a column of three images of circles and of two images of holes, ready to be compared: (all their
    points, a sample of them block by block)."""
    around = []
    for edges, centers, fovs in (column(circles(rng), np.zeros((3, 2)), rng),
                                 wide_mosaic(holes(rng, 80.0, 15.0), np.zeros((2, 2)), rng, 2)):
        boxes = boxes_of(centers, fovs)
        around += [around_overlap(edges[i], boxes[i], edges[j], boxes[j], 20, PIXEL)
                   for i, j, _ in overlapping_pairs(centers, fovs)]
    return [overlap_edges(a, PIXEL) for a in around], [overlap_edges(a, PIXEL, 100.0) for a in around]


def some_shifts(rng, overlaps, each=6):
    """Every overlap at shifts of up to 5 pixels each way, and the ones to compare the same points with, in gates."""
    which = np.repeat(np.arange(len(overlaps)), each)
    return which, *(rng.uniform(-5, 5, (2, len(which), 2)) / GATE_PX)


def sums_of_the_tree(overlap, shift, other):
    """pair_sums of all the points of one overlap at one shift, from the pairs the placement one by one makes
    (across_distances, float64)."""
    theirs, (x0, x1, y0, y1) = EdgePoints(*np.split(overlap.theirs.astype(float), 2, axis=1), 1.0), overlap.inside
    mine = EdgePoints(*np.split(overlap.mine.astype(float), 2, axis=1), 1.0)
    for move in (shift, other):
        mine = mine.moved(move).inside((x0, x1, y0, y1)).moved(-move)
    off, normals = across_distances(facing_tree(theirs, 1.0), theirs, mine, shift, 1.0)
    x, y = normals.T
    return np.array([x @ x, x @ y, y @ y, x @ off, y @ off, off @ off, len(off), len(mine.xy)])


def points_of_the_tree(overlap, shift):
    """nearest_points of one overlap at one shift, from the tree of the placement one by one (facing_tree, float64)."""
    tree = facing_tree(EdgePoints(*np.split(overlap.theirs.astype(float), 2, axis=1), 1.0), 1.0)
    at = overlap.mine[:, :2] + shift.astype(np.float32)
    distance, row = tree.query(np.hstack([at, 2 * overlap.mine[:, 2:]]).astype(float), distance_upper_bound=1.0)
    x0, x1, y0, y1 = overlap.inside
    compared = (at[:, 0] >= x0) & (at[:, 0] <= x1) & (at[:, 1] >= y0) & (at[:, 1] <= y1)
    return np.where(compared & np.isfinite(distance), row, -1)


def test_the_pairs_are_those_of_the_placement_one_by_one_and_groups_add_up_to_the_whole():
    rng = np.random.default_rng(220)
    overlaps, sampled = some_overlaps(rng)
    pairs, (which, shift, other) = edge_pairs(overlaps), some_shifts(rng, overlaps)
    whole = pair_sums(np, pairs, which, shift, other)
    for q, e in enumerate(which):
        expected = sums_of_the_tree(overlaps[e], shift[q].astype(np.float32), other[q].astype(np.float32))
        assert expected[6] > 0 and np.array_equal(whole[q, 0, 6:], expected[6:])  # the pairs, the points compared
        np.testing.assert_allclose(whole[q, 0, :6], expected[:6], atol=0.01)
        points = nearest_points(np, pairs, [e], shift[q])  # the pairs themselves
        assert len(points) == len(overlaps[e].mine) and np.array_equal(points, points_of_the_tree(overlaps[e], shift[q]))

    sample = edge_pairs(sampled)
    by_block = pair_sums(np, sample, which, shift, other, MOST_BLOCKS, BLOCKS)
    np.testing.assert_array_equal(by_block.sum(axis=1), pair_sums(np, sample, which, shift, other)[:, 0])
    assert (np.count_nonzero(by_block[:, :, 7], axis=1) > 1).all()
    by_distance = pair_sums(np, pairs, which, shift, other, 32, DISTANCES)
    np.testing.assert_array_equal(by_distance.sum(axis=1)[:, :7], whole[:, 0, :7])  # the points without a pair left out
    middle = (np.arange(32) + 0.5) / 16 - 1  # a bin's distances lie within half a bin of its middle
    assert (np.abs(by_distance[:, :, 5] - middle ** 2 * by_distance[:, :, 6]) <= by_distance[:, :, 6] / 14).all()


@needs_gpu
def test_a_gpu_gives_the_bits_of_the_cpu():
    import cupy

    rng = np.random.default_rng(221)
    overlaps, sampled = some_overlaps(rng)
    which, shift, other = some_shifts(rng, overlaps, 40)
    for points, groups, by in ((overlaps, 1, WHOLE), (sampled, MOST_BLOCKS, BLOCKS), (overlaps, 256, DISTANCES)):
        pairs = edge_pairs(points)
        on_cpu = pair_sums(np, pairs, which, shift, other, groups, by)
        np.testing.assert_array_equal(pair_sums(cupy, pairs.on(cupy), which, shift, other, groups, by), on_cpu)
        points = nearest_points(np, pairs, which, shift)
        assert (points >= 0).any() and (points < 0).any()
        np.testing.assert_array_equal(nearest_points(cupy, pairs.on(cupy), which, shift), points)


@pytest.mark.parametrize("rounding", [contour_gpu.ROUNDING, -1.0])  # -1: never near enough, so again in float64
@pytest.mark.parametrize("on", ["numpy", pytest.param("cupy", marks=needs_gpu)])
def test_many_overlaps_searched_at_once_give_the_sums_of_each(on, rounding, monkeypatch):
    xp = np if on == "numpy" else pytest.importorskip("cupy")
    monkeypatch.setattr(contour_gpu, "ROUNDING", rounding)
    first, second = search_grids()
    points = EdgePoints(np.random.default_rng(3).uniform(-40, 40, (500, 2)), np.tile([0.6, -0.8], (500, 1)), 1.0)
    small = search_grid(points, tile_box([0, 0], [60, 90]), points, tile_box([10, 5], [70, 50]), 9, 1.0)
    none = np.empty(0, dtype=int)
    bare = replace(first, their_rows=none, their_columns=none, their_sectors=none, their_other=none)
    grids = [first, small, bare, second]  # of different sizes; one without an edge of theirs
    found = contour_gpu.closeness_sums(xp, grids, 19, GATE_PX)
    for sums, grid in zip(found, grids):
        np.testing.assert_array_equal(sums, contour_grid.window_sums(grid, 19, GATE_PX, False)[0])
    assert found[1].any() and not found[2].any()


def test_batches_come_in_their_order_and_those_not_begun_are_dropped():
    for threads in (1, 3):
        with computing(threads=threads) as compute:
            assert list(compute.batches(lambda batch, xp: (sum(batch), xp is np), [[3, 1], [2], [5, 5]])) == [
                (4, True), (2, True), (10, True)]
    begun, go_on = [], threading.Event()

    def work(batch, xp):
        begun.append(batch)
        if batch:
            go_on.wait(30)
        return batch

    with computing(threads=2) as compute:
        batches = compute.batches(work, range(10))
        assert next(batches) == 0
        batches.close()  # as a cancelled run does: the two threads hold 1 and 2 at most
        go_on.set()
    assert set(begun) <= {0, 1, 2}


@needs_gpu
def test_a_batch_that_fails_on_a_gpu_is_done_on_the_cpu_and_told_once():
    def work(batch, xp):
        if xp is not np and batch > 0:
            raise MemoryError("out of memory")
        return batch, xp is np

    said = []
    with computing(threads=2, gpus=1, log=said.append) as compute:
        assert 0 < compute.cells_at_once() <= 1 << 23
        assert list(compute.batches(work, [0, 1, 2])) == [(0, False), (1, True), (2, True)]
        assert compute.failed == 2 and len(said) == 1 and "MemoryError" in said[0]
    without = Compute(threads=1)
    assert without.cells_at_once() == 0  # one overlap at a time
    without.close()


def test_a_repeat_between_two_pixels_is_kept():
    # Holes 61 nm apart on pixels of 2 nm: every other repeat lies half a pixel off the grid, where rounding adds to
    # its misfit; it must be compared exactly all the same.
    rng = np.random.default_rng(5)
    edges, centers, fovs = wide_mosaic(holes(rng, 61.0, 0.0), [[0, 0], [0, 0]], rng, 2, noise=0.2)
    boxes = boxes_of(centers, fovs)
    total, count = mismatch(edges[0], boxes[0], edges[1], boxes[1], REACH, PIXEL)
    kept = grid_shifts(fitting_shifts(total, count, PIXEL, edges[1].step_nm), PIXEL)
    repeats = np.stack(np.meshgrid(*[np.arange(-2, 3) * 61.0] * 2), axis=-1).reshape(-1, 2)
    nearest = np.abs(kept[None] - repeats[:, None]).max(axis=2).min(axis=1)
    assert nearest.max() <= PIXEL and len(kept) < 0.05 * total.size


def test_an_overlap_where_everything_fits_has_no_say():
    count, rng = np.full((21, 21), 100.0), np.random.default_rng(6)
    assert not fitting_shifts(count * rng.uniform(5, 5.1, count.shape), count, 1.0, 1.0).any()
    assert not fitting_shifts(count, 0 * count, 1.0, 1.0).any()  # nothing to compare
    clear = count * 5
    clear[4, 7] = 40
    assert np.argwhere(fitting_shifts(clear, count, 1.0, 1.0)).tolist() == [[4, 7]]


def test_blocks_are_widened_where_there_would_be_too_many():
    xy = np.random.default_rng(7).uniform(0, 1, (2000, 2)) * [900, 50]
    for side in (100.0, 10.0):
        block, (down, across) = blocks_of(xy, np.array([900.0, 50.0]), side)
        assert down * across <= MOST_BLOCKS and block.max() < down * across and block.min() == 0
        assert (down, across) == (1, 9) if side == 100 else down * across > MOST_BLOCKS / 2
    _, (down, across) = blocks_of(xy[:60], np.array([900.0, 50.0]), 100.0)  # few points: ten or more to a block
    assert 3 <= down * across <= 6


def test_batches_hold_every_overlap_once_and_no_more_cells_than_allowed():
    centers = np.stack(np.meshgrid(np.arange(4), np.arange(3)), axis=-1).reshape(-1, 2) * 300.0
    fovs = np.full(centers.shape, 400.0)
    boxes, pairs = boxes_of(centers, fovs), overlapping_pairs(centers, fovs)
    cells = 4 * (130 + 100) * (230 + 100)
    batches = batches_of(boxes, pairs, 50, 2.0, cells)
    assert sorted(k for batch in batches for k in batch) == list(range(len(pairs)))
    assert 2 < len(batches) < len(pairs)
    assert batches_of(boxes, pairs, 50, 2.0, 0) == [[k] for batch in batches for k in batch]  # one at a time


@pytest.mark.parametrize("down,across", [(8, 8), (3, 16), (2, 8), (2, 3)])
@pytest.mark.parametrize("smooth", [False, True])
def test_noise_alone_is_worth_about_one_spread(down, across, smooth):
    # Two shifts that fit equally well, the misfits of their blocks differing by noise, independent or shared between
    # neighbouring blocks (a smooth distortion, which a test that takes the blocks as independent counts double). A
    # side that looked surer than it is would let a wrong repeat win over the stage.
    rng, runs, count = np.random.default_rng(8), 1500, down * across
    noise = rng.normal(size=(2, runs, down + 1, across + 1))
    if smooth:
        noise = (noise[..., 1:, 1:] + noise[..., 1:, :-1] + noise[..., :-1, 1:] + noise[..., :-1, :-1]) / 2
    sums = np.zeros((2, runs, 64, 8))
    sums[..., :count, 5] = 60 + 5 * noise[..., :down, :across].reshape(2, runs, count)  # squares; no edge, so no move
    sums[..., :count, 6:] = 100
    layout, apart = np.tile([down, across], (runs, 1)), (sums[0] - sums[1])[:, :count, 5]
    against, blocks = spreads_worse(sums[0], sums[1], layout)
    assert (blocks == count).all() and abs(against.mean()) < 0.1
    assert 0.7 < against.std() < 1.3 and (np.abs(against) > 3).mean() < 0.01
    as_independent = apart.mean(axis=1) / (apart.std(axis=1, ddof=1) / np.sqrt(count))
    assert as_independent.std() > 1.5 or not smooth
    assert (spreads_worse(sums[0], sums[0], layout)[0] == 0).all()
    worse = sums[0].copy()
    worse[..., :count, 5] += 10  # as much worse as the noise of two blocks, in every block
    assert np.median(spreads_worse(worse, sums[1], layout)[0]) > (3.5 if count > 40 else 2)


def listed(images, search_nm=WINDOW, **how):
    edges, centers, fovs = images
    pairs = overlapping_pairs(centers, fovs)
    with computing(**how):
        return pairs, overlap_places(edges, boxes_of(centers, fovs), pairs, int(search_nm / PIXEL), PIXEL)


def test_shapes_leave_the_true_shift_alone_on_the_list_and_repeats_all_of_them():
    rng = np.random.default_rng(9)
    errors = rng.uniform(-40, 40, (4, 2))
    for jitter in (15.0, 0.0):
        images = wide_mosaic(holes(rng, 100.0, jitter), errors, rng, 2)
        for (i, j, _), found in zip(*listed(images)):
            off = found.xy - (errors[j] - errors[i])
            true = np.argmin(np.hypot(*off.T))
            assert np.abs(off[true]).max() < 0.5
            others = np.delete(np.arange(len(off)), true)
            if jitter:  # no other shift is as good
                assert found.against[true] == 0 and (found.against[others] > 4).all()
                continue
            whole = np.rint(off / 100.0)  # every repeat inside the window, each as good as the true one
            assert np.abs(off - 100.0 * whole).max() < 0.5 and (np.abs(found.against) < 3).all()
            repeats = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 2), -1).reshape(-1, 2)
            inside = (np.abs(errors[j] - errors[i] + 100.0 * repeats) < WINDOW - PIXEL).all(axis=1)
            assert {tuple(r) for r in repeats[inside]} <= {tuple(w) for w in whole.astype(int)}


def test_lines_say_nothing_along_them_and_images_without_edges_nothing_at_all():
    rng = np.random.default_rng(10)
    images = column(vertical_lines(rng), [[0, 0], [4, 3]], rng)
    found = listed(images, 25.0)[1][0]
    off = found.xy[:, 0] - 4
    assert len(found.xy) > 3 and np.abs(off - 60 * np.rint(off / 60)).max() < 0.5
    assert (found.measures[:, 2] < 1e-6 * found.measures[:, 0]).all()  # n n^T: yy against xx
    empty = EdgePoints(np.empty((0, 2)), np.empty((0, 2)), PIXEL)
    _, places = listed(([images[0][0], empty], *images[1:]), 25.0)
    assert len(places) == 1 and len(places[0].xy) == 0 and places[0].weight == 0


def test_along_straight_lines_the_places_are_few_and_near_enough_to_be_one():
    # Every shift along the lines fits. Listed at most two gates apart they are one place each line (contour_islands),
    # and no more than every second pixel, as a whole border's are compared.
    rng = np.random.default_rng(12)
    for found in listed(wide_mosaic(vertical_lines(rng, extent=1800.0), rng.uniform(-10, 10, (4, 2)), rng, 2))[1]:
        line = np.rint((found.xy[:, 0] - found.xy[found.against.argmin(), 0]) / 60)
        assert len(np.unique(line)) >= 4
        for k in np.unique(line):
            y = np.sort(found.xy[line == k, 1])
            assert np.diff(y, prepend=-WINDOW, append=WINDOW).max() <= 2 * GATE_PX * PIXEL
            assert len(y) <= 2 * WINDOW / (2 * PIXEL) + 1


@pytest.mark.parametrize("pattern", ["shapes", "holes", "lines"])
def test_the_lists_are_the_same_bit_for_bit_whatever_computes_them(pattern):
    rng = np.random.default_rng(11)
    outline = {"shapes": lambda: holes(rng, 80.0, 15.0), "holes": lambda: holes(rng, 100.0, 0.0),
               "lines": lambda: vertical_lines(rng, 1.0, 1800.0)}[pattern]()
    images = wide_mosaic(outline, rng.uniform(-40, 40, (6, 2)), rng, 3)
    ways = [listed(images, threads=1), listed(images, threads=6)] + ([listed(images, gpus=1)] if HAS_GPU else [])
    assert sum(len(p.xy) for p in ways[0][1]) >= len(ways[0][0]) > 8
    for _, places in ways[1:]:
        for one, other in zip(ways[0][1], places):
            assert np.array_equal(one.xy, other.xy) and np.array_equal(one.against, other.against)
            assert np.array_equal(one.measures, other.measures)
            assert (one.weight, one.veto) == (other.weight, other.veto)
