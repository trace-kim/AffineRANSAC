"""Correctness of D165's exact sparse-grid operations and of their whole-number sums (D214); no timing benchmarks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from scipy import fft, ndimage, signal

from affine_ransac import contour_gpu, contour_grid
from affine_ransac.contour_grid import (closeness, closeness_top, compact_runs, correlate_runs, point_coverage,
                                        window_sums)
from affine_ransac.contour_stitching import EdgePoints, mismatch, tile_box
from affine_ransac.step_log import StepLog


def sectors(log: StepLog) -> dict:
    """The log's counts of facing sectors by the way they were correlated (it also counts grid cells, D210)."""
    return {name: count for name, count in log.counts.items() if name.endswith("_sectors")}


@pytest.mark.parametrize("gate_px", [1.0, 2.5, 3.0, 4.2])
@pytest.mark.parametrize("kind", ["empty", "corners", "duplicates", "dense"])
def test_closeness_is_the_top_less_the_squared_distance_in_cells_within_the_gate(gate_px, kind):
    # Painted from each edge cell: the whole numbers a distance transform gives.
    shape = (19, 23)
    if kind == "empty":
        rows, columns = np.empty(0, int), np.empty(0, int)
    elif kind == "corners":
        rows, columns = np.array([0, 18, 0, 18]), np.array([0, 0, 22, 22])
    else:
        rng = np.random.default_rng(81)
        rows, columns = rng.integers(0, shape[0], 900), rng.integers(0, shape[1], 900)
        if kind == "duplicates":
            rows, columns = rows[:20].repeat(4), columns[:20].repeat(4)
    edges = np.zeros(shape, bool)
    edges[rows, columns] = True
    squared = np.rint(ndimage.distance_transform_edt(~edges) ** 2) if edges.any() else np.full(shape, np.inf)
    expected = np.where(squared < gate_px ** 2, closeness_top(gate_px) - squared, 0)
    assert closeness_top(3.0) == 9 and closeness_top(2.5) == 7  # the cap itself where it is a whole number
    np.testing.assert_array_equal(closeness(rows, columns, shape, gate_px), expected)


@pytest.mark.parametrize("transpose", [False, True])
def test_run_correlation_counts_duplicates_and_separated_runs(transpose):
    rng = np.random.default_rng(82)
    image = np.zeros((9, 31), np.float32)
    image[0, :11], image[3, 7:26], image[8, 14:] = 2, 1, 4
    image[5, 4] = 1
    if transpose:
        image = image.T.copy()
    row, col = np.nonzero(image)
    row, col = np.repeat(row, image[row, col].astype(int)), np.repeat(col, image[row, col].astype(int))
    order = rng.permutation(len(row))
    row, col = row[order], col[order]
    size = 7
    cost = rng.uniform(0, 9, np.array(image.shape) + size - 1).astype(np.float32)
    runs, weights, transposed = compact_runs(row, col, image.shape)
    assert transposed == transpose and len(runs) == 4
    actual = correlate_runs(cost.T if transposed else cost, runs, weights, size)
    if transposed:
        actual = actual.T
    expected = signal.correlate(cost.astype(float), image, mode="valid", method="direct")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("size", [1, 4, 13])
@pytest.mark.parametrize("field", ["full", "partial", "empty"])
def test_sparse_coverage_rectangles_equal_point_image_correlation(size, field):
    rng = np.random.default_rng(83)
    shape = (9, 17)
    rows, columns = rng.integers(0, shape[0], 200), rng.integers(0, shape[1], 200)
    image = np.zeros(shape)
    np.add.at(image, (rows, columns), 1)
    cx, cy = np.ones(shape[1] + size - 1, bool), np.ones(shape[0] + size - 1, bool)
    if field == "partial":
        cx[:4], cy[-3:] = False, False
    elif field == "empty":
        cy[:] = False
    expected = signal.correlate(np.outer(cy, cx).astype(float), image, mode="valid", method="direct")
    np.testing.assert_array_equal(point_coverage(rows, columns, cx, cy, size), expected)


@pytest.mark.parametrize("transpose", [False, True])
def test_compact_edges_need_neither_fft_nor_distance_transform(monkeypatch, transpose):
    def forbidden(*args, **kwargs):
        raise AssertionError("Compact contour runs must bypass whole-image EDT and FFT")

    monkeypatch.setattr(fft, "rfftn", forbidden)
    monkeypatch.setattr(ndimage, "distance_transform_edt", forbidden)
    xy = np.array([(x, y) for y in (-15, 15) for x in range(-60, 61)], float)
    normals = np.tile([0.0, 1.0], (len(xy), 1))
    if transpose:
        xy, normals = xy[:, ::-1].copy(), normals[:, ::-1].copy()
    edges = EdgePoints(xy, normals, 1.0)
    box, log = tile_box([0, 0], [130, 130]), StepLog()
    total, count = mismatch(edges, box, edges, box, 8, 1.0, log=log)
    assert total[8, 8] == 0 and count[8, 8] == len(xy)
    assert sectors(log) == {"run_sum_sectors": 1}


def test_fragmented_sector_uses_fft_and_matches_direct_grid_distances():
    from test_contour_stitching import direct_mismatch

    rng = np.random.default_rng(84)
    normals = np.tile([0.0, 1.0], (160, 1))
    points = EdgePoints(rng.uniform(-14, 14, (160, 2)), normals, 1.0)
    box, log = tile_box([0, 0], [30, 30]), StepLog()
    total, count = mismatch(points, box, points, box, 12, 1.0, log=log)
    expected, expected_count = direct_mismatch(points, box, points, box, 12, 1.0)
    np.testing.assert_array_equal(count, expected_count)
    np.testing.assert_allclose(total, expected, atol=0, rtol=1e-12)  # whole numbers: no rounding of the FFT left
    assert sectors(log) == {"fft_sectors": 1}


def test_mixed_run_and_fft_sectors_add_to_the_same_complete_grid():
    from test_contour_stitching import direct_mismatch

    rng = np.random.default_rng(87)
    line = np.column_stack([np.arange(-12, 13), np.full(25, 11)])
    xy = np.vstack([line, rng.uniform(-14, 14, (120, 2))])
    normals = np.vstack([np.tile([0.0, 1.0], (25, 1)), np.tile([1.0, 0.0], (120, 1))])
    points = EdgePoints(xy, normals, 1.0)
    box, log = tile_box([0, 0], [30, 30]), StepLog()
    total, count = mismatch(points, box, points, box, 10, 1.0, log=log)
    expected, expected_count = direct_mismatch(points, box, points, box, 10, 1.0)
    np.testing.assert_array_equal(count, expected_count)
    np.testing.assert_allclose(total, expected, atol=0, rtol=1e-12)
    assert sectors(log) == {"fft_sectors": 1, "run_sum_sectors": 1}


def search_grids():
    """Grids of two images' edges for the sums of a window: round shapes (every facing sector, many runs), and their
    sides with straight lines facing up (that sector: three runs), both with several points in a cell, as upscaled
    contours have."""
    from affine_ransac.contour_stitching import search_grid

    rng = np.random.default_rng(88)
    angle = np.arange(0, 2 * np.pi, 0.05)
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    centres = rng.uniform(-60, 60, (30, 2))
    round_xy = np.concatenate([c + rng.uniform(5, 12) * unit for c in centres])
    round_normals = np.tile(unit, (len(centres), 1))
    x = np.arange(-70, 70, 0.25)
    line_xy = np.concatenate([np.column_stack([x, np.full(len(x), y)]) for y in (-40.0, 0.0, 35.0)])
    line_normals = np.tile([0.0, 1.0], (len(line_xy), 1))
    grids, sides = [], np.abs(round_normals[:, 1]) < 0.5  # the shapes' points that face neither up nor down
    for xy, normals in ((round_xy, round_normals), (np.vstack([round_xy[sides], line_xy]),
                                                    np.vstack([round_normals[sides], line_normals]))):
        theirs, mine = EdgePoints(xy, normals, 1.0), EdgePoints(xy + [3.2, -2.4], normals, 1.0)
        grids.append(search_grid(theirs, tile_box([0, 0], [150, 150]), mine, tile_box([0, 20], [150, 150]), 9, 1.0))
    return grids


def few_runs(monkeypatch):
    """In these small windows too, only sectors of few runs (straight lines) are summed by rows: the others take the
    FFT, or the GPU."""
    monkeypatch.setattr(contour_grid, "RUNS_WORTH", 1)
    monkeypatch.setattr(contour_grid, "RUNS_WORTH_BESIDE_GPU", 1)


@pytest.mark.parametrize("gate_px", [3.0, 2.5])
def test_the_sums_of_a_window_are_the_same_whole_numbers_however_they_are_made(gate_px, monkeypatch):
    # One thread, several threads, the GPU's steps (on NumPy arrays) for every sector or only for those that need
    # the FFT: the very same numbers, and those of adding up cell by cell. gate 2.5: the cells within the gate are
    # counted too (the cap is then not a whole number).
    want_near = gate_px ** 2 != closeness_top(gate_px)
    few_runs(monkeypatch)
    for k, grid in enumerate(search_grids()):
        size, (h, w) = 19, grid.shape
        close, near, ways = window_sums(grid, size, gate_px, want_near)
        assert np.array_equal(close, np.rint(close)) and close.max() > 0
        assert ways["fft_sectors"] > 1 and (k == 0 or ways["run_sum_sectors"] > 0)  # the lines: row sums
        expected, expected_near = np.zeros((size, size)), np.zeros((size, size))
        for sector in np.unique(grid.sectors):  # cell by cell
            facing = (grid.their_sectors == sector) | (grid.their_other == sector)
            values = closeness(grid.their_rows[facing], grid.their_columns[facing], grid.grown, gate_px)
            values *= np.outer(grid.covered_y, grid.covered_x)
            points = np.zeros((h, w))
            np.add.at(points, (grid.rows[grid.sectors == sector], grid.columns[grid.sectors == sector]), 1)
            expected += signal.correlate(values, points, mode="valid", method="direct")
            expected_near += signal.correlate((values > 0).astype(float), points, mode="valid", method="direct")
        np.testing.assert_array_equal(close, expected)
        assert (near is None) == (not want_near)
        if want_near:
            np.testing.assert_array_equal(near, expected_near)
        with ThreadPoolExecutor(4) as pool:
            threaded = window_sums(grid, size, gate_px, want_near, pool)
            mixed = window_sums(grid, size, gate_px, want_near, pool,
                                lambda only: contour_gpu.window_sums(np, grid, size, gate_px, want_near, only))
        dense = contour_gpu.window_sums(np, grid, size, gate_px, want_near)
        none = np.empty(0, dtype=grid.their_rows.dtype)  # a neighbour with no edge in the window: nothing is close
        bare = replace(grid, their_rows=none, their_columns=none, their_sectors=none, their_other=none)
        for sums in (window_sums(bare, size, gate_px, want_near), contour_gpu.window_sums(np, bare, size, gate_px,
                                                                                         want_near)):
            assert not sums[0].any() and sums[0].shape == (size, size) and (sums[1] is None or not sums[1].any())
        with monkeypatch.context() as patch:
            patch.setattr(contour_gpu, "CELLS_AT_ONCE", 3 * grid.grown[0] * grid.grown[1])  # three sectors a stack
            np.testing.assert_array_equal(contour_gpu.window_sums(np, grid, size, gate_px, want_near)[0], close)
        for other in (threaded, mixed, dense):
            np.testing.assert_array_equal(other[0], close)
            if want_near:
                np.testing.assert_array_equal(other[1], near)
        assert threaded[2] == ways and dense[2] == {"gpu_sectors": sum(ways.values())}
        assert mixed[2]["gpu_sectors"] == ways["fft_sectors"] and "fft_sectors" not in mixed[2]
        assert mixed[2].get("run_sum_sectors") == ways.get("run_sum_sectors")
