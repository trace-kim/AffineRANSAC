"""Exact grid costs and correlations without whole-image distance transforms (S5, D165, D214).

The distance is capped at a small gate. Paint only that neighbourhood of each edge point, keeping the nearest
where they meet. Correlate constant runs of occupied pixels using row sums where this requires less work than
a dense FFT. These are representations of the same raster calculation, not approximations to the contours.
Everything is counted in whole numbers (closeness: the squared distance in cells, taken off a whole number), so the
sums are exact however they are made: row sums, an FFT in float64 rounded to the nearest whole number, on the CPU
or on a GPU (contour_gpu), in any order (D214).
The compiled loops are serial and release the GIL: window_sums runs the facing sectors in the threads it is given.
Imported only by contour stitching; numba caches the loops for subsequent processes.
"""

import numba
import numpy as np
from scipy import fft


def point_coverage(rows, columns, covered_x, covered_y, size: int) -> np.ndarray:
    """Each point contributes one rectangle of allowed shifts; count them on the small search grid."""
    x, y = np.flatnonzero(covered_x), np.flatnonzero(covered_y)
    if not len(x) or not len(y):
        return np.zeros((size, size))
    x0, x1 = np.clip(x[0] - columns, 0, size), np.clip(x[-1] + 1 - columns, 0, size)
    y0, y1 = np.clip(y[0] - rows, 0, size), np.clip(y[-1] + 1 - rows, 0, size)
    def corners(y, x):  # how many points have this corner of their rectangle at each place
        return np.bincount(y * (size + 1) + x, minlength=(size + 1) ** 2).reshape(size + 1, size + 1)

    changes = corners(y0, x0) - corners(y1, x0) - corners(y0, x1) + corners(y1, x1)
    return changes.cumsum(axis=0).cumsum(axis=1)[:size, :size].astype(float)


# Row sums against FFTs, per facing sector: the row sums' work (runs x shifts) may be this many times the grid's
# cells before the two FFTs in float64 are faster (some 20 times, measured on this development PC on grids of one to
# three million cells, one thread). Beside a GPU half as many: its FFTs take a tenth of the time, but its searches
# come one after the other while the row sums of several images run on the CPU's threads (measured there on mosaics
# of 64 images: at 4 the narrow windows waited for the GPU, at 16 the wide ones were left to the CPU).
RUNS_WORTH = 16
RUNS_WORTH_BESIDE_GPU = 8


def closeness_top(gate_px: float) -> int:
    """The whole number at or above gate_px squared: the squared distances in cells below the gate are whole numbers
    below it, so closeness() is at least 1 wherever an edge lies within the gate."""
    return int(np.ceil(gate_px ** 2))


def closeness_offsets(gate_px: float) -> tuple[np.ndarray, np.ndarray]:
    """The cells within gate_px of a cell, as (row, column) steps from it, and the closeness of each to it."""
    radius = int(np.ceil(gate_px))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    squared = xx * xx + yy * yy
    within = squared < gate_px ** 2
    return np.column_stack([yy[within], xx[within]]), (closeness_top(gate_px) - squared[within]).astype(float)


@numba.njit(cache=True, nogil=True)
def _paint_closeness(rows, columns, offsets, values, height, width, top):
    image = np.zeros((height, width))
    for k in range(len(rows)):
        if image[rows[k], columns[k]] == top:  # painted from this cell before: upscaled contours visit a cell often
            continue
        for p in range(len(values)):
            row, col = rows[k] + offsets[p, 0], columns[k] + offsets[p, 1]
            if 0 <= row < height and 0 <= col < width and values[p] > image[row, col]:
                image[row, col] = values[p]
    return image


def closeness(rows, columns, shape, gate_px: float) -> np.ndarray:
    """How close every cell of a grid lies to the nearest of these edge cells (inside the grid), in whole numbers:
    closeness_top(gate_px) less the squared distance to it in cells, where that distance is below gate_px; 0
    elsewhere, also for no edge cell at all. The squared distance capped at the gate is therefore, in cells squared,
    closeness_top − closeness where the closeness is not 0, and gate_px squared where it is."""
    offsets, values = closeness_offsets(gate_px)
    return _paint_closeness(np.asarray(rows, np.int64), np.asarray(columns, np.int64), offsets, values,
                            shape[0], shape[1], float(closeness_top(gate_px)))


def pixel_runs(rows, columns, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(row, first column, stop column) and point count for each constant nonzero run; duplicates count."""
    flat, weights = np.unique(rows * width + columns, return_counts=True)
    if not len(flat):
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.float32)
    starts = np.r_[0, np.flatnonzero((np.diff(flat) != 1) | (np.diff(weights) != 0) |
                                    (np.diff(flat // width) != 0)) + 1]
    stops = np.r_[starts[1:], len(flat)] - 1
    runs = np.column_stack([flat[starts] // width, flat[starts] % width, flat[stops] % width + 1])
    return runs, weights[starts].astype(np.float32)


def compact_runs(rows, columns, shape) -> tuple[np.ndarray, np.ndarray, bool]:
    """Choose the raster orientation with fewer runs, with no restriction on the pattern's direction."""
    horizontal, weights = pixel_runs(rows, columns, shape[1])
    vertical, other_weights = pixel_runs(columns, rows, shape[0])
    if len(vertical) < len(horizontal):
        return vertical, other_weights, True
    return horizontal, weights, False


@numba.njit(cache=True, nogil=True)
def _correlate_runs(sums, runs, weights, size):
    result = np.zeros((size, size))
    for dy in range(size):
        for k in range(len(runs)):
            row, first, stop = runs[k]
            for dx in range(size):
                result[dy, dx] += (sums[row + dy, stop + dx] - sums[row + dy, first + dx]) * weights[k]
    return result


def correlate_runs(cost: np.ndarray, runs: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    """Every valid shift of the point runs against cost, from exact row sums (float64 accumulation; of whole
    numbers, as closeness(), the sums are whole numbers too)."""
    sums = np.zeros((cost.shape[0], cost.shape[1] + 1))
    np.cumsum(cost, axis=1, dtype=float, out=sums[:, 1:])
    return _correlate_runs(sums, runs, weights, size)


@numba.njit(cache=True, nogil=True)
def _sums_at(cost, rows, columns, weights, covered_y, covered_x, at_rows, at_columns):
    found = np.zeros(len(at_rows))
    for p in range(len(rows)):
        for s in range(len(at_rows)):
            row, column = rows[p] + at_rows[s], columns[p] + at_columns[s]
            if covered_y[row] and covered_x[column]:
                found[s] += cost[row, column] * weights[p]
    return found


def sums_at(cost, rows, columns, covered_y, covered_x, at_rows, at_columns) -> np.ndarray:
    """The correlation of the points with cost, counted only on the covered cells, at these shifts only (float64
    accumulation; duplicate points count): what the full correlation gives there, up to its rounding."""
    flat, weights = np.unique(rows * cost.shape[1] + columns, return_counts=True)
    return _sums_at(cost, flat // cost.shape[1], flat % cost.shape[1], weights.astype(float), covered_y, covered_x,
                    at_rows, at_columns)


def sector_sums(grid, sector: int, size: int, gate_px: float, want_near: bool, fft_shape: tuple[int, int],
                transform: bool = True) -> tuple[str, list[np.ndarray]]:
    """One facing sector's share of window_sums: ("run_sum_sectors", the sums of every shift) where its points make
    few enough runs for row sums, else ("fft_sectors", their transforms, still to be added up and inverted; nothing
    with transform False: a GPU does these sectors). The sums: of the closeness, and with want_near also of the cells
    within the gate."""
    (h, w), (high, wide) = grid.shape, grid.grown
    mine = grid.sectors == sector
    rows, columns = grid.rows[mine], grid.columns[mine]
    runs, weights, transposed = compact_runs(rows, columns, (h, w))
    # Row sums where they are less work than the FFTs (measured: RUNS_WORTH); fragmented contours in a wide window
    # take the dense FFT path. Both give the same whole numbers, so this only sets the time.
    direct = len(runs) * size * size <= (RUNS_WORTH if transform else RUNS_WORTH_BESIDE_GPU) * high * wide
    if not direct and not transform:
        return "fft_sectors", []
    facing = (grid.their_sectors == sector) | (grid.their_other == sector)
    close = closeness(grid.their_rows[facing], grid.their_columns[facing], (high, wide), gate_px)
    close[~grid.covered_y, :] = 0  # outside their image nothing is compared
    close[:, ~grid.covered_x] = 0
    maps = [close, (close > 0).astype(float)] if want_near else [close]
    if direct:
        parts = [correlate_runs(m.T if transposed else m, runs, weights, size) for m in maps]
        return "run_sum_sectors", [part.T if transposed else part for part in parts]
    points = np.bincount(rows * w + columns, minlength=h * w).reshape(h, w).astype(float)
    # Only valid shifts are needed: no point wraps at these shifts, so padding to the larger image is sufficient.
    spectrum = fft.rfftn(points, fft_shape).conj()
    return "fft_sectors", [fft.rfftn(m, fft_shape) * spectrum for m in maps]


def window_sums(grid, size: int, gate_px: float, want_near: bool, pool=None, on_gpu=None
                ) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """For every shift of the window (size x size, as contour_stitching.mismatch orders them), summed over my points
    that the shift brings into their image: the closeness of the cell each lands on to their nearest edge cell facing
    the same way (closeness; grid: contour_stitching.SearchGrid, its points sorted by facing sector), and with
    want_near how many land within the gate of one. Whole numbers, exact: row sums where a sector's points make few
    runs, else FFTs in float64 whose sum is rounded to the nearest whole number (the rounding error of the transforms
    is many orders below one half). Also how many sectors went each way. pool: the threads the sectors run in (an
    executor); None: one after the other. on_gpu(sectors): the sums of the sectors that need the FFT, from a GPU
    (contour_gpu.window_sums' return); None: the CPU transforms them. The same numbers either way."""
    sectors = [int(s) for s in np.unique(grid.sectors)]
    fft_shape = tuple(fft.next_fast_len(n, real=True) for n in grid.grown)

    def work(sector):
        return sector_sums(grid, sector, size, gate_px, want_near, fft_shape, transform=on_gpu is None)

    found = list(pool.map(work, sectors)) if pool is not None and len(sectors) > 1 else [work(s) for s in sectors]
    sums = [np.zeros((size, size)) for _ in range(2 if want_near else 1)]
    spectra, ways = [None] * len(sums), {}
    left = [sector for sector, (way, parts) in zip(sectors, found) if not parts]  # those for the GPU
    if left:
        close, near, _ = on_gpu(left)
        sums[0] += close
        if want_near:
            sums[1] += near
        ways["gpu_sectors"] = len(left)
    for way, parts in found:
        if not parts:
            continue
        ways[way] = ways.get(way, 0) + 1
        for k, part in enumerate(parts):
            if way == "run_sum_sectors":
                sums[k] += part
            else:  # correlation is linear: one inverse transform for all the sectors
                spectra[k] = part if spectra[k] is None else spectra[k] + part
    for k, spectrum in enumerate(spectra):
        if spectrum is not None:
            sums[k] += np.rint(fft.irfftn(spectrum, fft_shape)[:size, :size])
    return sums[0], (sums[1] if want_near else None), ways
