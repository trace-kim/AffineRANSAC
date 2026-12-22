"""The edge points of overlapping images paired and summed, on the CPU or on a GPU (docs/SPEC.md S5, *All at once, in
islands*, D220).

For many overlaps and many shifts at once: each edge point of the second image, moved by the shift, is paired with the
nearest edge point of the first that faces the same way, as contour_stitching.across_distances pairs them.
- pair_sums(): what a least-squares move needs of the pairs, added up.
- nearest_points(): the pairs themselves (for the images on their design, D223: the "first image" is then the design).

The CPU (numba) and a GPU (CuPy) must give the same bits (D214), so the loop is written twice, one below the other,
step for step the same:
- positions and distances in float32, in gates (the largest distance paired is 1), no multiplication fused with an
  addition (numba does not; a GPU is told not to: --fmad=false);
- the points looked at in the same order, so that of two at the same distance the same one is taken;
- the sums in whole numbers of 2^-30, so that the order they are added in does not matter.
"""

import functools
from dataclasses import dataclass, fields

import numba
import numpy as np

CHUNK = 64           # edge points one GPU thread goes through
AT_ONCE = 4096       # shifts summed in one go: bounds the memory of the sums
WHOLE, BLOCKS, DISTANCES = 0, 1, 2  # how pair_sums groups its sums
COLUMNS = 8          # the sums of a group: n n^T of the pairs (xx, xy, yy), n times their distance across the edge
                     # (x, y), that distance squared, the pairs, the points compared


@dataclass
class EdgePairs:
    """The edge points of several overlaps end to end, for pair_sums. Each overlap has a frame of its own, in gates,
    the first image's points in it sorted into cells 2 gates wide."""
    mine: np.ndarray         # (M, 4) float32: x, y and normal of the second images' points
    block: np.ndarray        # (M,) int32: the block of its overlap each lies in
    mine_start: np.ndarray   # (n + 1,) int32: overlap e's are rows mine_start[e]:mine_start[e + 1]
    theirs: np.ndarray       # (N, 4) float32: the first images' points, cell by cell
    cells: np.ndarray        # int32: where each cell's points start in theirs, row by row, the end after the last
    cells_start: np.ndarray  # (n,) int32: where overlap e's cells start in cells
    wide: np.ndarray         # (n,) int32: its cells per row
    inside: np.ndarray       # (n, 4) float32: x0, x1, y0, y1, a gate or more inside its cells: a point moved out of
                             # it is not compared

    def arrays(self) -> list:
        return [getattr(self, f.name) for f in fields(self)]

    def on(self, xp) -> "EdgePairs":
        """The same arrays, flat, on xp's current device (CuPy)."""
        return EdgePairs(*(xp.asarray(array).ravel() for array in self.arrays()))


def pair_sums(xp, pairs: EdgePairs, which, shift, other, groups: int = 1, by: int = WHOLE) -> np.ndarray:
    """Sums over the pairs of overlap which[q], its second image moved by shift[q] (gates), for every q: (len(which),
    groups, COLUMNS), lengths in gates. Only the points inside the first image at shift[q] and at other[q] are
    compared, so that two shifts can be compared on the same points (other = shift: all those inside).
    by: WHOLE, all of them in one group; BLOCKS, by the block of the overlap they lie in; DISTANCES, by the distance
    across the edge, -1 to 1 in `groups` equal bins (paired points only).
    xp: NumPy, or CuPy with pairs on the device (EdgePairs.on)."""
    which = np.asarray(which, np.int32)
    shift, other = (np.asarray(d, np.float32).reshape(-1, 2) for d in (shift, other))
    found = np.zeros((len(which), groups, COLUMNS))
    for first in range(0, len(which), AT_ONCE):
        part = slice(first, first + AT_ONCE)
        asked = which[part], shift[part], other[part], groups, by
        found[part] = _pair_sums(*pairs.arrays(), *asked) if xp is np else _pair_sums_on_gpu(xp, pairs, *asked)
    found[:, :, :6] /= 1 << 30
    return found


def nearest_points(xp, pairs: EdgePairs, which, shift) -> np.ndarray:
    """The pairs themselves: per edge point of overlap which[q]'s second image, moved by shift[q] (gates), the first
    image's point pair_sums pairs it with, as its row among that overlap's points in theirs; -1: none, or not compared.
    int32, the points of every q end to end. xp: as in pair_sums."""
    which, shift = np.asarray(which, np.int32), np.asarray(shift, np.float32).reshape(-1, 2)
    if xp is np:
        return _nearest_points(*pairs.arrays(), which, shift)
    return _nearest_points_on_gpu(xp, pairs, which, shift)


@numba.njit(cache=True, nogil=True, inline="always")  # a call would take a tenth longer
def _nearest(theirs, cells, corner, wide, x, y, nx, ny):
    """The row in theirs of the edge point nearest to (x, y) that faces the way (nx, ny) does, in the 2 x 2 cells that
    reach a gate around it (corner: the first of them); -1: none within a gate."""
    nearest, hit, four = np.float32(1), -1, np.float32(4)
    for row in (corner, corner + wide):
        for k in range(cells[row], cells[row + 2]):
            dx, dy = theirs[k, 0] - x, theirs[k, 1] - y
            d = dx * dx + dy * dy
            if d >= nearest:
                continue
            du, dv = theirs[k, 2] - nx, theirs[k, 3] - ny
            d = d + four * (du * du + dv * dv)  # one that faces 30 degrees away lies a gate further
            if d < nearest:
                nearest, hit = d, k
    return hit


@numba.njit(cache=True, nogil=True)
def _nearest_points(mine, block, mine_start, theirs, cells, cells_start, wide, inside, which, shift):
    half, at = np.float32(0.5), 0
    found = np.full((mine_start[which + 1] - mine_start[which]).sum(), -1, np.int32)
    for q in range(len(which)):
        e = which[q]
        x0, x1, y0, y1 = inside[e]
        for p in range(mine_start[e], mine_start[e + 1]):
            x, y = mine[p, 0] + shift[q, 0], mine[p, 1] + shift[q, 1]
            if x0 <= x <= x1 and y0 <= y <= y1:
                corner = cells_start[e] + int(half * y - half) * wide[e] + int(half * x - half)
                hit = _nearest(theirs, cells, corner, wide[e], x, y, mine[p, 2], mine[p, 3])
                if hit >= 0:
                    found[at] = hit - cells[cells_start[e]]
            at += 1
    return found


@numba.njit(cache=True, nogil=True)
def _pair_sums(mine, block, mine_start, theirs, cells, cells_start, wide, inside, which, shift, other, groups, by):
    one, half, fixed = np.float32(1), np.float32(0.5), np.float32(1 << 30)
    bins = np.float32(groups / 2)
    sums = np.zeros((len(which), groups, COLUMNS), np.int64)
    for q in range(len(which)):
        e = which[q]
        x0, x1, y0, y1 = inside[e]
        for p in range(mine_start[e], mine_start[e + 1]):
            x, y = mine[p, 0] + shift[q, 0], mine[p, 1] + shift[q, 1]
            u, v = mine[p, 0] + other[q, 0], mine[p, 1] + other[q, 1]
            if not (x0 <= x <= x1 and y0 <= y <= y1 and x0 <= u <= x1 and y0 <= v <= y1):
                continue
            corner = cells_start[e] + int(half * y - half) * wide[e] + int(half * x - half)
            hit = _nearest(theirs, cells, corner, wide[e], x, y, mine[p, 2], mine[p, 3])
            if hit < 0 and by == DISTANCES:
                continue
            mx = my = off = np.float32(0)
            if hit >= 0:
                mx, my = theirs[hit, 2], theirs[hit, 3]
                off = (theirs[hit, 0] - x) * mx + (theirs[hit, 1] - y) * my
            g = block[p] if by == BLOCKS else min(int((off + one) * bins), groups - 1) if by == DISTANCES else 0
            sums[q, g, 7] += 1
            if hit < 0:
                continue
            sums[q, g, 0] += int(mx * mx * fixed)
            sums[q, g, 1] += int(mx * my * fixed)
            sums[q, g, 2] += int(my * my * fixed)
            sums[q, g, 3] += int(mx * off * fixed)
            sums[q, g, 4] += int(my * off * fixed)
            sums[q, g, 5] += int(off * off * fixed)
            sums[q, g, 6] += 1
    return sums


NEAREST = """
template<typename Points, typename Cells>
__device__ int nearest(Points theirs, Cells cells, int corner, int wide, float x, float y, float nx, float ny) {
    float best = 1.0f;
    int hit = -1;
    for (int r = 0; r < 2; r++) {
        int row = corner + r * wide;
        for (int k = cells[row]; k < cells[row + 2]; k++) {
            float dx = theirs[4 * k] - x, dy = theirs[4 * k + 1] - y;
            float d = dx * dx + dy * dy;
            if (d >= best) continue;
            float du = theirs[4 * k + 2] - nx, dv = theirs[4 * k + 3] - ny;
            d = d + 4.0f * (du * du + dv * dv);
            if (d < best) { best = d; hit = k; }
        }
    }
    return hit;
}
"""

# One thread takes up to CHUNK points of one q, from first[i] on; q's points start at row at[q] of found.
NEAREST_POINTS = """
    int q = query[i], e = which[q], end = min(first[i] + CHUNK, mine_start[e + 1]);
    float x0 = inside[4 * e], x1 = inside[4 * e + 1], y0 = inside[4 * e + 2], y1 = inside[4 * e + 3];
    for (int p = first[i]; p < end; p++) {
        float x = mine[4 * p] + shift[2 * q], y = mine[4 * p + 1] + shift[2 * q + 1];
        int hit = -1;
        if (x0 <= x && x <= x1 && y0 <= y && y <= y1) {
            int corner = cells_start[e] + (int)(0.5f * y - 0.5f) * wide[e] + (int)(0.5f * x - 0.5f);
            hit = nearest(theirs, cells, corner, wide[e], x, y, mine[4 * p + 2], mine[4 * p + 3]);
        }
        found[at[q] + p - mine_start[e]] = hit < 0 ? -1 : hit - cells[cells_start[e]];
    }
""".replace("CHUNK", str(CHUNK))

# One thread takes up to CHUNK points of one q, from first[i] on, and adds its sums to its group's when that changes.
PAIR_SUMS = """
    int q = query[i], e = which[q], end = min(first[i] + CHUNK, mine_start[e + 1]), group = 0;
    float x0 = inside[4 * e], x1 = inside[4 * e + 1], y0 = inside[4 * e + 2], y1 = inside[4 * e + 3];
    float fixed = 1 << 30, bins = groups / 2.0f;
    long long s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = first[i]; p < end; p++) {
        float x = mine[4 * p] + shift[2 * q], y = mine[4 * p + 1] + shift[2 * q + 1];
        float u = mine[4 * p] + other[2 * q], v = mine[4 * p + 1] + other[2 * q + 1];
        if (!(x0 <= x && x <= x1 && y0 <= y && y <= y1 && x0 <= u && u <= x1 && y0 <= v && v <= y1)) continue;
        int corner = cells_start[e] + (int)(0.5f * y - 0.5f) * wide[e] + (int)(0.5f * x - 0.5f);
        int hit = nearest(theirs, cells, corner, wide[e], x, y, mine[4 * p + 2], mine[4 * p + 3]);
        if (hit < 0 && by == DISTANCES) continue;
        float mx = 0, my = 0, off = 0;
        if (hit >= 0) {
            mx = theirs[4 * hit + 2]; my = theirs[4 * hit + 3];
            off = (theirs[4 * hit] - x) * mx + (theirs[4 * hit + 1] - y) * my;
        }
        int g = by == BLOCKS ? block[p] : by == DISTANCES ? min((int)((off + 1.0f) * bins), groups - 1) : 0;
        if (g != group) { add_up(&sums[8 * ((ptrdiff_t)q * groups + group)], s); group = g; }
        s[7] += 1;
        if (hit < 0) continue;
        s[0] += (long long)(mx * mx * fixed);
        s[1] += (long long)(mx * my * fixed);
        s[2] += (long long)(my * my * fixed);
        s[3] += (long long)(mx * off * fixed);
        s[4] += (long long)(my * off * fixed);
        s[5] += (long long)(off * off * fixed);
        s[6] += 1;
    }
    add_up(&sums[8 * ((ptrdiff_t)q * groups + group)], s);
""".replace("CHUNK", str(CHUNK)).replace("BLOCKS", str(BLOCKS)).replace("DISTANCES", str(DISTANCES))

ADD_UP = """
__device__ void add_up(long long* sums, long long* s) {
    for (int c = 0; c < 8; c++) {
        if (s[c]) atomicAdd((unsigned long long*)(sums + c), (unsigned long long)s[c]);
        s[c] = 0;
    }
}
"""


@functools.cache
def _kernel(xp, name, body, more, out, helpers=""):
    """The kernel of this body: the arrays of EdgePairs, which and shift, more arguments, the chunks (_in_chunks)."""
    return xp.ElementwiseKernel(
        "raw float32 mine, raw int32 block, raw int32 mine_start, raw float32 theirs, raw int32 cells, "
        "raw int32 cells_start, raw int32 wide, raw float32 inside, raw int32 which, raw float32 shift, "
        f"{more}, raw int32 query, raw int32 first", out, body, name, preamble=NEAREST + helpers,
        options=("--fmad=false",))


def _in_chunks(xp, start, which) -> tuple:
    """The points of every q in chunks, each the work of one thread: per chunk its q and its first point (start: where
    each overlap's points start)."""
    chunks = -(-(start[which + 1] - start[which]) // CHUNK)
    query = np.repeat(np.arange(len(which)), chunks)
    number = np.arange(len(query)) - np.repeat(np.cumsum(chunks) - chunks, chunks)  # of the chunk within its q
    return xp.asarray(query, xp.int32), xp.asarray(start[which][query] + CHUNK * number, xp.int32)


def _nearest_points_on_gpu(xp, pairs, which, shift):
    """_nearest_points on the current device."""
    start = pairs.mine_start.get()
    query, first = _in_chunks(xp, start, which)
    at = np.r_[0, np.cumsum(start[which + 1] - start[which])]
    found = xp.empty(int(at[-1]), xp.int32)
    _kernel(xp, "nearest_points", NEAREST_POINTS, "raw int32 at", "raw int32 found")(
        *pairs.arrays(), xp.asarray(which), xp.asarray(shift).ravel(), xp.asarray(at, xp.int32), query, first, found,
        size=len(query))
    return found.get()


def _pair_sums_on_gpu(xp, pairs, which, shift, other, groups, by):
    """_pair_sums on the current device."""
    query, first = _in_chunks(xp, pairs.mine_start.get(), which)
    sums = xp.zeros(len(which) * groups * COLUMNS, xp.int64)
    _kernel(xp, "pair_sums", PAIR_SUMS, "raw float32 other, int32 groups, int32 by", "raw int64 sums", ADD_UP)(
        *pairs.arrays(), xp.asarray(which), xp.asarray(shift).ravel(), xp.asarray(other).ravel(), groups, by, query,
        first, sums, size=len(query))
    return sums.get().reshape(len(which), groups, COLUMNS)
