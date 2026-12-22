"""The sums of a whole search window on a GPU (docs/SPEC.md S5, D214): contour_grid.window_sums on CuPy arrays.

The same whole numbers as the CPU gives: the closeness of every cell from the edge cells around it (one kernel over
the grid), the facing sectors correlated by FFTs in float64 as one stack, and their sum rounded to the nearest whole
number. Written on an array module `xp`: CuPy on the current device, or NumPy, which runs the same steps without a
GPU (the tests compare it with contour_grid there; the closeness is then the CPU's own). CuPy itself is imported by
contour_compute, and only when a GPU is asked for.

- window_sums(): one image against one neighbour (the placement one image after the other).
- closeness_sums(): many overlaps in one go (all images at once, D220): the same numbers from FFTs in float32, half
  the memory and many times faster on a GPU made for graphics.
"""

import functools

import numpy as np
from scipy import fft

from affine_ransac import contour_grid

CELLS_AT_ONCE = 1 << 24  # grid cells summed in one go, over the sectors taken together (some 40 bytes each)

NEAREST_EDGE = """
    int cell = i % (high * wide), y = cell / wide, x = cell % wide, nearest = 1 << 20;
    if (covered_y[y] && covered_x[x]) {
        for (int dy = -radius; dy <= radius; dy++) {
            if (y + dy < 0 || y + dy >= high) continue;
            for (int dx = -radius; dx <= radius; dx++) {
                if (x + dx < 0 || x + dx >= wide || !edge[i + dy * wide + dx]) continue;
                if (dy * dy + dx * dx < nearest) nearest = dy * dy + dx * dx;
            }
        }
    }
    out = nearest < cap ? top - nearest : 0;
"""


@functools.cache
def nearest_edge_kernel(xp):
    return xp.ElementwiseKernel("raw bool edge, raw bool covered_y, raw bool covered_x, int32 high, int32 wide, "
                                "int32 radius, float64 cap, int32 top", "float64 out", NEAREST_EDGE, "nearest_edge")


def closeness(xp, edge, covered_y, covered_x, gate_px: float):
    """contour_grid.closeness for a stack of grids at once, 0 outside the covered rows and columns: edge
    (n, height, width), True at the edge cells; float64 back, of the same shape."""
    top, (_, high, wide) = contour_grid.closeness_top(gate_px), edge.shape
    if xp is np:
        covered = np.outer(covered_y, covered_x)
        return np.stack([contour_grid.closeness(*np.nonzero(one), (high, wide), gate_px) * covered for one in edge])
    return nearest_edge_kernel(xp)(edge, covered_y, covered_x, high, wide, int(np.ceil(gate_px)), gate_px ** 2, top,
                                   size=edge.size).reshape(edge.shape)


def window_sums(xp, grid, size: int, gate_px: float, want_near: bool, only=None
                ) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """contour_grid.window_sums computed on xp arrays (CuPy: on the current device), returned as NumPy arrays: the
    same whole numbers. only: the facing sectors to sum (None: all; the CPU sums those whose points make few runs
    itself). The sectors go through the closeness and the FFT as one stack, as many at a time as CELLS_AT_ONCE
    allows, so the memory in use does not grow with the grid beyond that."""
    (h, w), (high, wide) = grid.shape, grid.grown
    fft_shape = tuple(fft.next_fast_len(n, real=True) for n in (high, wide))
    sectors = np.unique(grid.sectors).tolist() if only is None else list(only)
    covered_y, covered_x = xp.asarray(grid.covered_y), xp.asarray(grid.covered_x)
    cell = xp.asarray(grid.rows * w + grid.columns)
    their_cell = xp.asarray(grid.their_rows * wide + grid.their_columns)
    mine, theirs, other = xp.asarray(grid.sectors), xp.asarray(grid.their_sectors), xp.asarray(grid.their_other)
    spectra = [None] * (2 if want_near else 1)
    at_once = max(1, CELLS_AT_ONCE // (high * wide))
    last = max((int(s.max()) for s in (grid.sectors, grid.their_sectors, grid.their_other) if len(s)), default=0)
    for start in range(0, len(sectors), at_once):
        part = sectors[start:start + at_once]
        place = xp.full(last + 1, -1)
        place[xp.asarray(part)] = xp.arange(len(part))  # where each sector lies in the stack; -1: not in it
        edge = xp.zeros(len(part) * high * wide, dtype=bool)
        for facing in (place[theirs], place[other]):  # their edges count for their sector and the one beside it
            edge[(facing * (high * wide) + their_cell)[facing >= 0]] = True
        close = closeness(xp, edge.reshape(len(part), high, wide), covered_y, covered_x, gate_px)
        slot = place[mine]
        points = xp.bincount((slot * (h * w) + cell)[slot >= 0], minlength=len(part) * h * w)
        spectrum = xp.fft.rfft2(points.reshape(len(part), h, w).astype(xp.float64), s=fft_shape).conj()
        for k in range(len(spectra)):  # the closeness, then the cells within the gate
            found = xp.fft.rfft2(close if k == 0 else (close > 0).astype(xp.float64), s=fft_shape)
            found *= spectrum
            spectra[k] = found.sum(axis=0) if spectra[k] is None else spectra[k] + found.sum(axis=0)
    sums = [np.zeros((size, size)) if s is None else to_numpy(xp.rint(xp.fft.irfft2(s, s=fft_shape)[:size, :size]))
            for s in spectra]
    return sums[0], (sums[1] if want_near else None), {"gpu_sectors": len(sectors)}


ROUNDING = 0.25  # closeness_sums: its float32 sums lie at most this far from a whole number, else float64 does them

PAINT_CLOSENESS = """
    int side = 2 * radius + 1, p = i / (side * side), step = i % (side * side);
    int dy = step / side - radius, dx = step % side - radius, squared = dy * dy + dx * dx;
    if (squared < cap) {
        int g = grid[p], y = rows[p] + dy, x = columns[p] + dx;
        if (covered[4 * g] <= y && y < covered[4 * g + 1] && covered[4 * g + 2] <= x && x < covered[4 * g + 3])
            atomicMax(&image[((ptrdiff_t)g * high + y) * wide + x], (float)(top - squared));
    }
"""


@functools.cache
def paint_kernel(xp):
    return xp.ElementwiseKernel("raw int32 grid, raw int32 rows, raw int32 columns, raw int32 covered, int32 high, "
                                "int32 wide, int32 radius, float64 cap, int32 top", "raw float32 image",
                                PAINT_CLOSENESS, "paint_closeness")


def painted(xp, grid, rows, columns, covered, shape, gate_px: float):
    """contour_grid.closeness of several grids at once, from their edge cells: a float32 stack of `shape` (n, height,
    width), 0 outside each grid's covered rows and columns (covered: (n, 4) first row, end, first column, end)."""
    top, radius = contour_grid.closeness_top(gate_px), int(np.ceil(gate_px))
    if xp is np:
        image = np.stack([contour_grid.closeness(rows[grid == g], columns[grid == g], shape[1:], gate_px)
                          for g in range(shape[0])])
        for one, (y0, y1, x0, x1) in zip(image, covered):
            one[:y0], one[y1:], one[:, :x0], one[:, x1:] = 0, 0, 0, 0
        return image.astype(np.float32)
    image = xp.zeros(shape, xp.float32)
    if len(grid):
        paint_kernel(xp)(grid, rows, columns, covered.ravel(), shape[1], shape[2], radius, gate_px ** 2, top, image,
                         size=len(grid) * (2 * radius + 1) ** 2)
    return image


@functools.cache
def product_kernel(xp):
    return xp.ElementwiseKernel("T a, T b", "T sums", "sums += a * conj(b)", "add_product")


def add_product(xp, sums, a, b):
    """sums += a * b.conj(), in place."""
    if xp is np:
        sums += a * b.conj()
    else:  # in one go over the memory: on a GPU that is what takes the time
        product_kernel(xp)(a, b, sums)


def closeness_sums(xp, grids: list, size: int, gate_px: float) -> np.ndarray:
    """contour_grid.window_sums' closeness sums of several overlaps at once: (len(grids), size, size) whole numbers.
    Per facing sector one stack of all the grids, padded to the largest, through an FFT in float32; the sums rounded to
    the whole numbers they are. A stack with so many edge points that a sum comes out further than ROUNDING from a
    whole number is done again in float64."""
    shape = (len(grids), *(fft.next_fast_len(max(g.grown[k] for g in grids), real=True) for k in (0, 1)))
    covered = [[*covered_range(g.covered_y), *covered_range(g.covered_x)] for g in grids]
    covered = xp.asarray(np.array(covered, np.int32))

    def joined(name: str):  # one field of every grid, end to end
        return xp.asarray(np.concatenate([getattr(g, name) for g in grids]).astype(np.int32))

    def owner(name: str):  # the grid each of those belongs to
        return xp.asarray(np.repeat(np.arange(len(grids), dtype=np.int32), [len(getattr(g, name)) for g in grids]))

    mine, cell = joined("sectors"), (owner("rows") * shape[1] + joined("rows")) * shape[2] + joined("columns")
    theirs, beside, their_grid = joined("their_sectors"), joined("their_other"), owner("their_rows")
    their_rows, their_columns = joined("their_rows"), joined("their_columns")
    for real, both in ((xp.float32, xp.complex64), (xp.float64, xp.complex128)):
        spectrum = xp.zeros((shape[0], shape[1], shape[2] // 2 + 1), both)
        for sector in np.unique(to_numpy(mine)).tolist():
            facing = xp.flatnonzero((theirs == sector) | (beside == sector))
            close = painted(xp, their_grid[facing], their_rows[facing], their_columns[facing], covered, shape, gate_px)
            points = xp.zeros(int(np.prod(shape)), real)
            xp.add.at(points, cell[mine == sector], 1)
            add_product(xp, spectrum, xp.fft.rfft2(close.astype(real, copy=False)), xp.fft.rfft2(points.reshape(shape)))
        sums = xp.fft.irfft2(spectrum, s=shape[1:])[:, :size, :size]
        whole = xp.rint(sums)
        if float(abs(sums - whole).max()) <= ROUNDING:
            break
    return to_numpy(whole).astype(float)


def covered_range(covered: np.ndarray) -> tuple[int, int]:
    """(first, end) of the covered rows or columns of a grid (SearchGrid.covered_y, covered_x: one run of True)."""
    at = np.flatnonzero(covered)
    return (int(at[0]), int(at[-1]) + 1) if len(at) else (0, 0)


def to_numpy(array) -> np.ndarray:
    """An xp array as a NumPy array (CuPy: copied from the device)."""
    return array.get() if hasattr(array, "get") else np.asarray(array)
