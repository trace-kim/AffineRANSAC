"""Stitch images by their contours (docs/SPEC.md S5, D156): for patterns without contact centres (pattern contours).

An edge point knows where it is across its edge only, so two images are compared by how far their edges lie from each
other across the edges, edges facing the same way only. Nothing is assumed about the pattern: straight lines fix the
position across them, any other shape both ways.

- edge_points(): the contours of one image (features.contours) as edge points in nm, each with the way it faces.
- mismatch(): for every shift of an image in the search window, how far its edges then lie from a placed
  neighbour's (exact sums by facing direction, on the CPU threads or a GPU: contour_compute, D214). mismatch_at():
  the same at some shifts only, for the search coarse to fine (near_passing: the shifts of the pixel grid near those
  a coarse grid picks).
- coarse_fit(), exact_fit(), as_good(): of those shifts, the ones that fit as well as the best one, up to the
  noise: picked on the pixel grid, then compared exactly.
- lined_up(): a shift made exact, moved only the ways the edges measure.
- placed_by_contours(): the images placed one at a time (as pipeline.placed_image_by_image places contacts), each at
  the fitting shift nearest its stage position.
- overlap_distances(): how far the edges of each overlap lie apart at a placement.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from affine_ransac.contour_compute import current
from affine_ransac.features.contours import Contours
from affine_ransac.geometry.frames import pixel_to_tile_nm
from affine_ransac.overlap import overlapping_pairs, points_in_box
from affine_ransac.step_log import StepLog, timed

SECTORS = 8            # the facing directions the edges are sorted into for the search (45 degrees each)
GATE_PX = 3.0          # edges farther apart than this many pixels are not the same edge; a distance counts up to it
SHARED_NOISE_PX = 4.0  # edge points closer than this along an edge share noise (the edge blur): they count as one
MIN_POINTS = 40        # an image is placed against at least this many edge points of its placed neighbours
MIN_SHARE = 0.25       # a shift is tried only if it keeps this share of the most edge points any shift compares
WELL_MEASURED = 0.1    # lined_up moves a direction only if the edges measure it this well, relative to the best one
FIT_BATCH = 64         # bound the memory of exact candidate queries (at most 600 points per shift)
# Coarse to fine: the fine level is used only where its sums at single shifts (mismatch_at) number at most this many
# per grid cell and facing sector of the whole window's search. Measured on the development PC at 2263 x 794 cells,
# one cell and sector costs as much as 5 to 11 such sums (10.6 to 17 ns against 1.6 to 2 ns); half the lowest is
# taken, so the fine level is used where it costs at most about half the whole window's search, and elsewhere the
# whole window gives the full search's result for little more time.
FINE_WORK = 2.5


@dataclass
class EdgePoints:
    """The edge points of one image's contours."""
    xy: np.ndarray       # (M, 2) nm (x right, y up)
    normals: np.ndarray  # (M, 2) unit: the way each point's edge faces, out of its region
    step_nm: float       # the typical distance between neighbouring points along a contour, nm

    def moved(self, shift) -> "EdgePoints":
        return EdgePoints(self.xy + shift, self.normals, self.step_nm)

    def inside(self, box, margin: float = 0.0) -> "EdgePoints":
        keep = points_in_box(self.xy, box, margin)
        return EdgePoints(self.xy[keep], self.normals[keep], self.step_nm)


def edge_points(contours: Contours, image_shape: tuple[int, int], pixel_size_nm: float) -> EdgePoints:
    """An image's contours (pixel frame) as edge points in tile-local nm; points the refinement found no edge for
    (NaN) are left out."""
    if not contours.points:
        return EdgePoints(np.empty((0, 2)), np.empty((0, 2)), pixel_size_nm)
    xy, normals = np.concatenate(contours.points), np.concatenate(contours.normals)
    steps = np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in contours.points])
    steps = steps[np.isfinite(steps)]
    found = np.isfinite(xy).all(axis=1)
    return EdgePoints(pixel_to_tile_nm(xy[found], image_shape, pixel_size_nm), normals[found] * [1.0, -1.0],
                      float(np.median(steps)) * pixel_size_nm if len(steps) else pixel_size_nm)


def tile_box(center, fov) -> tuple[float, float, float, float]:
    """(x_min, x_max, y_min, y_max) of a tile, nm."""
    return (center[0] - fov[0] / 2, center[0] + fov[0] / 2, center[1] - fov[1] / 2, center[1] + fov[1] / 2)


def facing_sectors(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per edge point, the sector its facing direction falls in and the next nearest one (0 .. SECTORS - 1)."""
    position = np.arctan2(normals[:, 1], normals[:, 0]) / (2 * np.pi / SECTORS)
    nearest = np.round(position)
    other = nearest + np.where(position >= nearest, 1, -1)
    return nearest.astype(int) % SECTORS, other.astype(int) % SECTORS


def covered_counts(image: np.ndarray, covered_x: np.ndarray, covered_y: np.ndarray, size: int) -> np.ndarray:
    """Count image points inside a rectangular field for each valid correlation shift, using rectangle sums."""
    x, y = np.flatnonzero(covered_x), np.flatnonzero(covered_y)
    if not len(x) or not len(y):
        return np.zeros((size, size))
    sums = np.pad(image.cumsum(axis=0, dtype=float).cumsum(axis=1), ((1, 0), (1, 0)))
    shifts = np.arange(size)
    x0, x1 = np.clip(x[0] - shifts, 0, image.shape[1]), np.clip(x[-1] + 1 - shifts, 0, image.shape[1])
    y0, y1 = np.clip(y[0] - shifts, 0, image.shape[0]), np.clip(y[-1] + 1 - shifts, 0, image.shape[0])
    return sums[np.ix_(y1, x1)] - sums[np.ix_(y0, x1)] - sums[np.ix_(y1, x0)] + sums[np.ix_(y0, x0)]


@dataclass
class SearchGrid:
    """mismatch()'s grid for my image against a placed one: my edge points on the part of my image that some shift
    brings into theirs (shape: h, w cells), theirs on that part grown by the reach each way (high, wide)."""
    shape: tuple[int, int]
    rows: np.ndarray            # my points inside that part, and the sector each faces
    columns: np.ndarray
    sectors: np.ndarray
    their_rows: np.ndarray      # their points on the grown grid, the sector each faces and the one beside it
    their_columns: np.ndarray
    their_sectors: np.ndarray
    their_other: np.ndarray
    covered_x: np.ndarray       # the columns and rows of the grown grid inside their image
    covered_y: np.ndarray

    @property
    def grown(self) -> tuple[int, int]:
        return len(self.covered_y), len(self.covered_x)

    def fft_work(self) -> int:
        """The grown grid's cells times my facing sectors: what mismatch() transforms, at most."""
        return self.grown[0] * self.grown[1] * len(np.unique(self.sectors))

    def lookups(self) -> int:
        """The distinct cells of my points, per facing sector: what mismatch_at() adds up for each shift."""
        h, w = self.shape
        return len(np.unique((self.sectors * h + self.rows) * w + self.columns))


def search_grid(theirs: EdgePoints, their_box, mine: EdgePoints, my_box, reach: int, bin_nm: float
                ) -> SearchGrid | None:
    """The grid mismatch() compares two images' edges on, shifts up to `reach` bins each way; None where no shift
    brings my image into theirs, or they have no edge point. The grid's origin depends on the reach, so the points
    fall into the same cells only for the same reach."""
    grown = reach * bin_nm
    # the part of my image that some shift brings into theirs
    x0, x1 = max(my_box[0], their_box[0] - grown), min(my_box[1], their_box[1] + grown)
    y0, y1 = max(my_box[2], their_box[2] - grown), min(my_box[3], their_box[3] + grown)
    if x1 <= x0 or y1 <= y0 or len(theirs.xy) == 0:
        return None
    w, h = int(np.ceil((x1 - x0) / bin_nm)) + 1, int(np.ceil((y1 - y0) / bin_nm)) + 1
    wide, high = w + 2 * reach, h + 2 * reach  # their grid: that part grown by the reach

    # The points that can fall into a cell first (a cell reaches 1.5 bins beyond the part at most), in their order
    mine = mine.inside((x0, x1, y0, y1), 2 * bin_nm)
    theirs = theirs.inside((x0 - grown, x1 + grown, y0 - grown, y1 + grown), 2 * bin_nm)
    ix, iy = np.round((mine.xy - [x0, y0]) / bin_nm).astype(int).T
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    jx, jy = np.round((theirs.xy - [x0, y0]) / bin_nm).astype(int).T + reach
    there = (jx >= 0) & (jx < wide) & (jy >= 0) & (jy < high)
    their_sector, their_other = facing_sectors(theirs.normals[there])
    cell_x, cell_y = x0 + (np.arange(wide) - reach) * bin_nm, y0 + (np.arange(high) - reach) * bin_nm
    return SearchGrid((h, w), iy[inside], ix[inside], facing_sectors(mine.normals[inside])[0],
                      jy[there], jx[there], their_sector, their_other,
                      (cell_x >= their_box[0]) & (cell_x <= their_box[1]),
                      (cell_y >= their_box[2]) & (cell_y <= their_box[3]))


def mismatch(theirs: EdgePoints, their_box, mine: EdgePoints, my_box, reach: int, bin_nm: float,
             *, log: StepLog | None = None, gate_px: float = GATE_PX
             ) -> tuple[np.ndarray, np.ndarray]:
    """How well my image's edges lie on those of a placed image, for every shift of mine up to `reach` bins each way.

    theirs, their_box: the placed image's edge points and box where it is placed; mine, my_box: mine at the stage
    position; bin_nm: the grid the shifts are tried on (the pixel size).
    Returns (total, count), each (2 reach + 1, 2 reach + 1): at [a, b], mine shifted by ((b - reach) bin_nm,
    (a - reach) bin_nm): count, my edge points that then lie inside their image; total, the sum over them of the
    squared distance (nm², at most the gate, gate_px bins: GATE_PX between two images) to their nearest edge facing
    the same way (the same SECTORS sector or the one beside it). total / count is small where the edges lie on each
    other.
    The total comes from correlations by facing direction: my points as an image, against the image of the distance
    to their edges (chamfer matching), counted in whole numbers of bins squared and so exact (capped_total;
    contour_grid.window_sums, on the CPU threads or a GPU as contour_compute.current() says: the same numbers).
    Every point contributes a rectangle to the small search grid for the coverage counts. No point or shift is
    dropped."""
    return correlated(search_grid(theirs, their_box, mine, my_box, reach, bin_nm), 2 * reach + 1, bin_nm, log=log,
                      gate_px=gate_px)


def capped_total(count: np.ndarray, close: np.ndarray, near: np.ndarray | None, bin_nm: float, gate_px: float
                 ) -> np.ndarray:
    """The sum of the squared distances capped at the gate, nm², from whole numbers: count, my points compared;
    close, the sum of their closeness (contour_grid.closeness: closeness_top less the squared distance in bins, where
    an edge lies within the gate); near, how many have an edge within the gate (needed only where gate_px squared is
    not a whole number: elsewhere closeness_top is the cap itself). A point with an edge at d bins counts d², any
    other gate_px²."""
    from affine_ransac.contour_grid import closeness_top
    cap, top = gate_px ** 2, closeness_top(gate_px)
    squared = cap * count - close
    if near is not None:
        squared = squared - (cap - top) * near
    return bin_nm ** 2 * squared


def correlated(grid: SearchGrid | None, size: int, bin_nm: float, *, log: StepLog | None = None,
               gate_px: float = GATE_PX) -> tuple[np.ndarray, np.ndarray]:
    """mismatch() on a grid already made (search_grid); size: 2 reach + 1."""
    total, count = np.zeros((size, size)), np.zeros((size, size))
    if grid is None:
        return total, count
    (high, wide) = grid.grown
    if log is not None:  # the grid's size sets the work of every sector's correlation
        log.count("grid_cells", high * wide)
    if not len(grid.rows):
        return total, count
    from affine_ransac.contour_grid import closeness_top, point_coverage
    count = point_coverage(grid.rows, grid.columns, grid.covered_x, grid.covered_y, size)
    close, near, ways = current().window_sums(grid, size, gate_px, gate_px ** 2 != closeness_top(gate_px))
    if log is not None:
        for way, sectors in ways.items():
            log.count(way, sectors)
    return capped_total(count, close, near, bin_nm, gate_px), count


def mismatch_at(grid: SearchGrid | None, at: np.ndarray, bin_nm: float, *, gate_px: float = GATE_PX
                ) -> tuple[np.ndarray, np.ndarray]:
    """mismatch() on its grid (search_grid at the same reach), its total computed at the shifts `at` only (bool,
    (2 reach + 1)²; 0 elsewhere): the same closeness maps summed directly at those shifts, so the very numbers
    mismatch() gives there (both sum whole numbers, D214). The count, cheap, over the whole window, as mismatch()
    gives it."""
    total, count = np.zeros(at.shape), np.zeros(at.shape)
    if grid is None or not len(grid.rows):
        return total, count
    from affine_ransac.contour_grid import closeness, closeness_top, point_coverage, sums_at
    count = point_coverage(grid.rows, grid.columns, grid.covered_x, grid.covered_y, len(at))
    at_rows, at_columns = np.nonzero(at)
    if not len(at_rows):
        return total, count
    want_near = gate_px ** 2 != closeness_top(gate_px)
    close, near = np.zeros(len(at_rows)), np.zeros(len(at_rows)) if want_near else None
    for sector in np.unique(grid.sectors):
        facing = (grid.their_sectors == sector) | (grid.their_other == sector)
        values = closeness(grid.their_rows[facing], grid.their_columns[facing], grid.grown, gate_px)
        mine = grid.sectors == sector
        close += sums_at(values, grid.rows[mine], grid.columns[mine], grid.covered_y, grid.covered_x, at_rows,
                         at_columns)
        if want_near:
            near += sums_at((values > 0).astype(float), grid.rows[mine], grid.columns[mine], grid.covered_y,
                            grid.covered_x, at_rows, at_columns)
    total[at_rows, at_columns] = capped_total(count[at_rows, at_columns], close, near, bin_nm, gate_px)
    return total, count


@dataclass
class FineSurface:
    """mismatch() of an image against a placed one on the pixel grid, for the search coarse to fine: its total at
    the shifts computed so far (NaN at the others), its count everywhere, and what computing it costs."""
    total: np.ndarray
    count: np.ndarray
    lookups: int   # SearchGrid.lookups(): the sums each further shift costs
    fft_work: int  # SearchGrid.fft_work(): what mismatch() over the whole window costs instead

    @classmethod
    def of(cls, grid: SearchGrid | None, size: int, bin_nm: float) -> "FineSurface":
        nothing = np.zeros((size, size), bool)
        return cls(np.full((size, size), np.nan), mismatch_at(grid, nothing, bin_nm)[1],
                   0 if grid is None else grid.lookups(), 0 if grid is None else grid.fft_work())


def near_passing(passing: np.ndarray, factor: int, reach: int) -> np.ndarray:
    """The shifts of the pixel grid, up to `reach` pixels each way, whose nearest shift on a coarse grid of bins
    `factor` pixels wide passes there (passing: a coarse_fit() on that grid) or lies beside one that passes (its 8
    neighbours): a bool array (2 reach + 1)²."""
    beside = ndimage.binary_dilation(passing, structure=np.ones((3, 3), bool))
    coarse_reach = (len(passing) - 1) // 2
    nearest = np.clip(np.rint(np.arange(-reach, reach + 1) / factor).astype(int) + coarse_reach, 0, 2 * coarse_reach)
    return beside[np.ix_(nearest, nearest)]


def coarse_fit(total: np.ndarray, count: np.ndarray, bin_nm: float, step_nm: float,
               within: np.ndarray | None = None) -> np.ndarray:
    """Of the shifts of mismatch() (total, count summed over the placed neighbours), those whose edges fit as well as
    the best one's on the search grid: a bool array of their shape.

    A shift is tried if it keeps MIN_POINTS edge points and MIN_SHARE of the most any shift keeps. It fits as well
    as the best if their mean squared distances differ by less than three times the spread of that difference
    (as_good; n: its edge points counted as independent, one per SHARED_NOISE_PX pixels of edge; the rounding of the
    points to bins, bin²/12, added to both). The grid rounds a shift too, by up to half a bin each way, which adds up to
    bin²/2 to its mean square and differs from one copy of a repeating pattern to the next: that much is allowed, so
    that no copy is left out for its rounding. So this test is blind to what is smaller than a bin: it only picks the
    shifts that exact_fit then compares.
    within: the only shifts whose total was computed (mismatch_at); the others are not tried. The most any shift
    keeps is still taken over the whole count."""
    valid = count >= max(MIN_POINTS, MIN_SHARE * count.max())
    if within is not None:
        valid &= within
    if not valid.any():
        return valid
    mean = np.where(valid, total / np.maximum(count, 1), np.inf) + bin_nm ** 2 / 12
    independent = np.maximum(count * step_nm / (SHARED_NOISE_PX * bin_nm), 1)
    return valid & as_good(mean, independent, bin_nm ** 2 / 2)


def as_good(mean_squared: np.ndarray, n: np.ndarray, allowance: float = 0.0) -> np.ndarray:
    """Which fits are as good as the best one, up to their noise: the log of the ratio of their mean squared
    distances within three times its spread (2 / n for each, n its independent points). allowance (nm²): taken off
    each fit's mean square before it is compared with the best's (what a grid's rounding of the shift may add)."""
    best = np.unravel_index(np.argmin(mean_squared), mean_squared.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log((mean_squared - allowance) / mean_squared[best])
    return np.nan_to_num(ratio, nan=0.0) < 3 * np.sqrt(2 / n[best] + 2 / n)


def grid_shifts(grid: np.ndarray, bin_nm: float) -> np.ndarray:
    """The shifts (N, 2) nm of the True cells of a mismatch() grid, row by row."""
    rows, columns = np.nonzero(grid)
    reach = (grid.shape[0] - 1) // 2
    return np.column_stack([columns - reach, rows - reach]) * bin_nm


def separate_groups(fitting: np.ndarray) -> int:
    """In how many groups the fitting shifts of a mismatch() grid lie, groups less than two gates apart counted as
    one: one position or one run of shifts along straight edges is one group, even where noise breaks the run."""
    reach = int(np.ceil(GATE_PX))
    joined = ndimage.binary_dilation(fitting, structure=np.ones((2 * reach + 1, 2 * reach + 1), bool))
    return int(ndimage.label(joined, structure=np.ones((3, 3)))[1])


def second_nearest(fitting: np.ndarray, bin_nm: float) -> float:
    """How far from the stage position (the grid's middle) the nearest fitting shift of another group than the nearest
    one lies, nm (the groups of separate_groups); NaN with one group. For the log only."""
    reach = int(np.ceil(GATE_PX))
    joined = ndimage.binary_dilation(fitting, structure=np.ones((2 * reach + 1, 2 * reach + 1), bool))
    label, groups = ndimage.label(joined, structure=np.ones((3, 3)))
    if groups < 2:
        return np.nan
    rows, columns = np.nonzero(fitting)
    middle = (fitting.shape[0] - 1) // 2
    nearest = np.full(groups, np.inf)
    np.minimum.at(nearest, label[rows, columns] - 1, np.hypot(columns - middle, rows - middle) * bin_nm)
    return float(np.sort(nearest)[1])


def thinned(points: "EdgePoints", bin_nm: float, most: int = 600) -> "EdgePoints":
    """Edge points far enough apart along their contours not to share noise (SHARED_NOISE_PX pixels), at most
    `most` of them, evenly."""
    every = max(1, int(round(SHARED_NOISE_PX * bin_nm / points.step_nm)))
    keep = np.arange(0, len(points.xy), every)
    if len(keep) > most:
        keep = keep[np.linspace(0, len(keep) - 1, most).astype(int)]
    return EdgePoints(points.xy[keep], points.normals[keep], points.step_nm * every)


def exact_fit(tree: cKDTree, theirs: "EdgePoints", mine: "EdgePoints", their_boxes: list, shift, gate: float
              ) -> tuple[float, int]:
    """How well my edges fit theirs at this shift, without the search grid: (mean squared distance across the
    edges in nm², my points compared).

    Compared are my points that the shift brings into one of their images (their_boxes), two gates or more from
    its border (an image's contours end short of its border). Each counts its distance
    to their edge facing the same way (across_distances) after the small move across the edges that fits them best
    (across_step: the shift is a whole number of bins, the edges are not), at most the gate; one without such an
    edge within the gate counts the gate."""
    moved = mine.xy + shift
    expected = np.zeros(len(moved), bool)
    for box in their_boxes:
        expected[points_in_box(moved, box, margin=-2 * gate)] = True
    if not expected.any():
        return np.inf, 0
    apart, normals = across_distances(tree, theirs, EdgePoints(mine.xy[expected], mine.normals[expected], 0), shift,
                                      gate)
    left = apart - normals @ across_step(apart, normals)[0] if len(apart) >= 3 else apart
    unpaired = expected.sum() - len(apart)
    return float((np.minimum(left ** 2, gate ** 2).sum() + unpaired * gate ** 2) / expected.sum()), int(expected.sum())


def exact_fits(tree: cKDTree, theirs: EdgePoints, mine: EdgePoints, their_boxes: list,
               shifts: np.ndarray, gate: float) -> np.ndarray:
    """exact_fit for all shifts, with bounded batches of tree queries and 2 x 2 least-squares solves.

    The sample, gate, border test and measured directions are unchanged. The scalar exact_fit remains the
    reference for callers checking one shift. Empty and unpaired samples still count as they do there.
    """
    fits = np.empty((len(shifts), 2))
    for start in range(0, len(shifts), FIT_BATCH):
        batch = shifts[start:start + FIT_BATCH]
        moved = mine.xy[None, :, :] + batch[:, None, :]
        expected = np.zeros(moved.shape[:2], bool)
        for x0, x1, y0, y1 in their_boxes:
            expected |= ((moved[..., 0] >= x0 + 2 * gate) & (moved[..., 0] <= x1 - 2 * gate) &
                         (moved[..., 1] >= y0 + 2 * gate) & (moved[..., 1] <= y1 - 2 * gate))
        rows, columns = np.nonzero(expected)
        query = np.column_stack([moved[rows, columns], 2 * gate * mine.normals[columns]])
        distance, index = tree.query(query, distance_upper_bound=gate, workers=current().workers(len(query)))
        found = np.isfinite(distance)
        rows, columns, index = rows[found], columns[found], index[found]
        normals = np.zeros(moved.shape)
        normals[rows, columns] = theirs.normals[index]
        apart = np.zeros(expected.shape)
        apart[rows, columns] = ((theirs.xy[index] - mine.xy[columns] - batch[rows]) * theirs.normals[index]).sum(axis=1)
        paired = np.bincount(rows, minlength=len(batch))
        values, vectors = np.linalg.eigh(normals.transpose(0, 2, 1) @ normals)
        well = (values >= WELL_MEASURED * values[:, -1:]) & (values > 0)
        rhs = normals.transpose(0, 2, 1) @ apart[..., None]
        component = (vectors.transpose(0, 2, 1) @ rhs)[..., 0] / np.where(well, values, 1)
        step = (vectors @ np.where(well, component, 0)[..., None])[..., 0]
        step[paired < 3] = 0
        left = apart - (normals @ step[..., None])[..., 0]
        count = expected.sum(axis=1)
        total = np.minimum(left ** 2, gate ** 2).sum(axis=1) + (count - paired) * gate ** 2
        fits[start:start + len(batch), 0] = np.where(count > 0, total / np.maximum(count, 1), np.inf)
        fits[start:start + len(batch), 1] = count
    return fits


def across_step(apart: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, int]:
    """The move (2,) that brings paired edges onto each other in the least squares sense (apart: their distances
    across the edges; normals: the way each faces), and how many directions it moves in. It moves only the ways the
    edges measure: a direction they measure less than WELL_MEASURED as well as the best measured one is left alone
    (straight lines: along them)."""
    values, vectors = np.linalg.eigh(normals.T @ normals)
    well = values >= WELL_MEASURED * values.max()
    return vectors[:, well] @ ((vectors[:, well].T @ (normals.T @ apart)) / values[well]), int(well.sum())


def across_distances(tree: cKDTree, theirs: EdgePoints, mine: EdgePoints, shift, gate: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """My edge points (shifted) paired with their nearest edge point within gate that faces the same way (within
    about 30 degrees): (distances from mine to theirs across their edge, nm; their normals)."""
    facing = 2 * gate  # points facing differently lie this far apart in the tree, so beyond the gate
    distance, index = tree.query(np.hstack([mine.xy + shift, facing * mine.normals]), distance_upper_bound=gate,
                                 workers=current().workers(len(mine.xy)))  # several threads: the same pairs
    found = np.isfinite(distance)
    normals = theirs.normals[index[found]]
    return ((theirs.xy[index[found]] - mine.xy[found] - shift) * normals).sum(axis=1), normals


def facing_tree(points: EdgePoints, gate: float) -> cKDTree:
    """The tree across_distances pairs in: position and, scaled, the facing direction."""
    return cKDTree(np.hstack([points.xy, 2 * gate * points.normals]))


def lined_up(theirs: EdgePoints, mine: EdgePoints, shift, gate: float, steps: int = 10, *, tree: cKDTree | None = None
             ) -> tuple[np.ndarray, int, float, int]:
    """`shift` of my edge points made exact: moved until my edges lie on theirs (least squares of across_distances,
    distances beyond three robust spreads left out; again until it moves less than 0.01 nm).

    It moves only the ways the edges measure (across_step; straight lines: not along them). Returns (shift, pairs, the rms distance
    left across the edges in nm with each pair counted at most at three spreads, directions measured: 2 or 1)."""
    shift = np.asarray(shift, dtype=float)
    tree = facing_tree(theirs, gate) if tree is None else tree
    measured = 0
    for _ in range(steps):
        apart, normals = across_distances(tree, theirs, mine, shift, gate)
        if len(apart) < 3:
            return shift, len(apart), np.nan, 0
        centred = np.abs(apart - np.median(apart))
        keep = centred <= 3 * 1.4826 * np.median(centred) + 1e-9
        step, measured = across_step(apart[keep], normals[keep])
        shift = shift + step
        if np.linalg.norm(step) < 0.01:
            break
    apart, _ = across_distances(tree, theirs, mine, shift, gate)
    return shift, len(apart), capped_rms(apart), measured


def capped_rms(apart: np.ndarray) -> float:
    """The rms of the distances, each counted at most at three robust spreads (an outlier counts, but cannot rule)."""
    if len(apart) == 0:
        return np.nan
    limit = 3 * 1.4826 * np.median(np.abs(apart - np.median(apart))) + 1e-9
    return float(np.sqrt(np.mean(np.minimum(np.abs(apart), limit) ** 2)))


@dataclass
class ContourChoice:
    """How one image was placed against its placed neighbours (placed_by_contours)."""
    tile: int
    correction: np.ndarray  # (2,) added to its stage position, nm
    pairs: int              # its edge points paired with theirs
    rms_nm: float           # the distance left between its edges and theirs, across the edges (capped_rms)
    positions: int          # separate groups of shifts that fit as well as the best (separate_groups); > 1: the edges cannot tell
                            # them apart (a repeating pattern), the one nearest the stage position was taken
    directions: int         # ways the edges fixed its position: 2, or 1 (across straight edges; along from the stage)
    next_nm: float = np.nan  # positions > 1, one image after the other: how far from the stage position the nearest
                             # shift of the next group lies (second_nearest), for the log


def placed_by_contours(edges: list[EdgePoints], centers: np.ndarray, fovs: np.ndarray, search_nm: float,
                       bin_nm: float, progress=lambda placed, total: None, *, log: StepLog | None = None,
                       coarse_px: int = 1) -> tuple[np.ndarray, list[ContourChoice]]:
    """(n_tiles, 2) corrections that place the images one at a time by their contours, and how each was placed.

    edges: per tile, its edge points in mask nm at the stage position; centers, fovs: (n_tiles, 2), nm; search_nm:
    how far an image may lie from its stage position, each way; bin_nm: the pixel size.
    The image with the most edge points in its overlaps stays (correction 0). Then, again and again, one image is
    placed against all its placed neighbours at once: of the shifts whose edges fit as well as the best, the one
    nearest its stage position, made exact by lined_up. The shifts are found on the pixel grid (mismatch,
    coarse_fit) and those then compared exactly, on edge points that do not share noise (thinned, exact_fit,
    as_good), so that edge roughness smaller than a pixel counts. So where the edges fix
    one position, it is taken; along straight lines the image stays at its stage position; and where positions apart
    fit equally (a repeating pattern), the nearest is taken and the choice says so (positions > 1). Images with one
    position are placed first, so that an undecided one does not decide for its neighbours (as
    pipeline.placed_image_by_image); either way the one sharing the most edge points with the placed ones goes
    first. An image never placed (no placed neighbour with MIN_POINTS edge points to compare) gets NaN.
    progress(placed, total) is called after every image placed. log optionally records the work and time of each
    stitching phase; it does not change placement.
    The images waiting for a choice after a placement (its neighbours) are searched at the same time, each on its own
    thread, their searches of every shift on the GPUs if the run has any (contour_compute.current(), D214): every
    choice comes from the same inputs as one after the other, so the placement is the same; the log's seconds then
    add up the threads'.
    coarse_px > 1: the search coarse to fine (D213). The window is searched first on a grid coarse_px pixels apart,
    then on the pixel grid only near the shifts that fit as well as the best there (near_passing, mismatch_at), the
    rest as above. The result is the full search's wherever every shift that search would pick lies near one the
    coarse grid picks. Where that would cost more than searching the whole window (FINE_WORK; a pattern repeating
    many times within it), the whole window is searched for that choice."""
    n = len(edges)
    corrections, choices = np.full((n, 2), np.nan), []
    if n == 0:
        return corrections, choices
    reach, gate = int(np.ceil(search_nm / bin_nm)), GATE_PX * bin_nm
    coarse_bin = coarse_px * bin_nm
    coarse_reach = int(np.ceil(search_nm / coarse_bin))
    boxes = [tile_box(c, f) for c, f in zip(centers, fovs)]
    neighbours, shared = [[] for _ in range(n)], {}
    with timed(log, "find overlaps and count shared edges"):
        for i, j, box in overlapping_pairs(centers, fovs):
            shared[i, j] = shared[j, i] = min(len(points_in_box(edges[i].xy, box, search_nm)),
                                              len(points_in_box(edges[j].xy, box, search_nm)))
            neighbours[i].append(j)
            neighbours[j].append(i)
    if log is not None:
        log.counts.update(images=n, overlaps=len(shared) // 2, edge_points=sum(len(e.xy) for e in edges),
                          search_shifts=(2 * reach + 1) ** 2, surfaces=0, choices=0, exact_shifts=0,
                          run_sum_sectors=0, fft_sectors=0, refinements=0)
        if coarse_px > 1:
            log.counts.update(coarse_search_shifts=(2 * coarse_reach + 1) ** 2, coarse_grid_cells=0, fine_shifts=0,
                              full_window_searches=0)
    surfaces = {}  # (k, o): mismatch of tile k against the placed tile o
    coarse_surfaces, fine_surfaces = {}, {}  # the same coarse to fine (coarse_px > 1): coarse grid; FineSurface
    options = {}   # tile -> (its placed neighbours when its choice was found, the choice or None)
    gain = np.zeros(n)  # edge points each tile shares with the placed tiles
    placed_edges, placed_boxes = {}, {}
    built = {}  # tile -> (its placed neighbours, their points, its points, their tree) of the last round's choices

    def place(k, correction):
        corrections[k] = correction
        placed_edges[k] = edges[k].moved(corrections[k])
        placed_boxes[k] = tuple(np.add(boxes[k], np.repeat(corrections[k], 2)))
        options.pop(k, None)
        for o in neighbours[k]:
            gain[o] += shared[k, o]
            surfaces.pop((k, o), None)  # a placed tile is never a candidate again
            coarse_surfaces.pop((k, o), None)
            fine_surfaces.pop((k, o), None)
        for o in [k] + neighbours[k]:
            if all(np.isfinite(corrections[j, 0]) for j in neighbours[o]):
                placed_edges.pop(o, None)
                placed_boxes.pop(o, None)

    def overlap_points(k, placed):
        with timed(log, "prepare overlap samples and facing tree"):
            near = [placed_edges[o].inside(boxes[k], search_nm + gate) for o in placed]
            theirs = EdgePoints(np.concatenate([e.xy for e in near]), np.concatenate([e.normals for e in near]), bin_nm)
            their_boxes = [placed_boxes[o] for o in placed]
            mine = [edges[k].inside(box, search_nm) for box in their_boxes]
            mine = EdgePoints(np.concatenate([e.xy for e in mine]), np.concatenate([e.normals for e in mine]),
                              edges[k].step_nm)
            return theirs, mine, their_boxes, facing_tree(theirs, gate)

    def whole_window(k, placed, grids=None):
        """The placed neighbours' mismatch() summed, every shift of the window (kept until k is placed); grids: those
        already made, by neighbour."""
        total, count = 0.0, 0.0
        for o in placed:
            if (k, o) not in surfaces:
                grid = grids[o] if grids and o in grids else search_grid(placed_edges[o], placed_boxes[o], edges[k],
                                                                         boxes[k], reach, bin_nm)
                surfaces[k, o] = correlated(grid, 2 * reach + 1, bin_nm, log=log)
                if log is not None:
                    log.count("surfaces")
            total, count = total + surfaces[k, o][0], count + surfaces[k, o][1]
        return total, count

    def near_best(k, placed) -> np.ndarray:
        """The coarse level: the shifts of the pixel grid near those that fit as well as the best on the coarse grid
        (its surfaces kept until k is placed)."""
        total, count = 0.0, 0.0
        for o in placed:
            if (k, o) not in coarse_surfaces:
                work = StepLog()
                coarse_surfaces[k, o] = mismatch(placed_edges[o], placed_boxes[o], edges[k], boxes[k], coarse_reach,
                                                 coarse_bin, log=work)
                if log is not None:
                    log.count("coarse_grid_cells", work.counts.get("grid_cells", 0))
            total, count = total + coarse_surfaces[k, o][0], count + coarse_surfaces[k, o][1]
        return near_passing(coarse_fit(total, count, coarse_bin, edges[k].step_nm), coarse_px, reach)

    def searched(k, placed):
        """The placed neighbours' (total, count) summed, and the shifts the total was computed at (None: all)."""
        if coarse_px == 1:
            return (*whole_window(k, placed), None)
        at = near_best(k, placed)
        grids = {}  # built now, used again below; not kept (their points take more memory than the surfaces)
        for o in placed:
            if (k, o) not in fine_surfaces:
                grids[o] = search_grid(placed_edges[o], placed_boxes[o], edges[k], boxes[k], reach, bin_nm)
                fine_surfaces[k, o] = FineSurface.of(grids[o], len(at), bin_nm)
        todo = {o: at & np.isnan(fine_surfaces[k, o].total) for o in placed}  # shifts not computed before
        fine = sum(int(todo[o].sum()) * fine_surfaces[k, o].lookups for o in placed)
        whole = sum(fine_surfaces[k, o].fft_work for o in placed if (k, o) not in surfaces)
        if fine > FINE_WORK * whole:  # cheaper to search the whole window, as with coarse_px 1
            if log is not None:
                log.count("full_window_searches")
            return (*whole_window(k, placed, grids), None)
        total, count = 0.0, 0.0
        for o in placed:
            surface = fine_surfaces[k, o]
            if todo[o].any():
                if o not in grids:
                    grids[o] = search_grid(placed_edges[o], placed_boxes[o], edges[k], boxes[k], reach, bin_nm)
                surface.total[todo[o]] = mismatch_at(grids[o], todo[o], bin_nm)[0][todo[o]]
                if log is not None:
                    log.count("fine_shifts", int(todo[o].sum()))
            total, count = total + np.where(at, surface.total, 0.0), count + surface.count
        return total, count, at

    def choice(k, placed) -> ContourChoice | None:
        with timed(log, "grid search against placed neighbours"):
            total, count, within = searched(k, placed)
            coarse = coarse_fit(total, count, bin_nm, edges[k].step_nm, within)
        if log is not None:
            log.count("choices")
        if not coarse.any():
            return None
        theirs, mine, their_boxes, tree = overlap_points(k, placed)
        built[k] = placed, theirs, mine, tree
        sample = thinned(mine, bin_nm)
        with timed(log, "compare candidate shifts exactly"):
            fits = exact_fits(tree, theirs, sample, their_boxes, grid_shifts(coarse, bin_nm), gate)
            if log is not None:
                log.count("exact_shifts", len(fits))
            exact = np.zeros_like(coarse)
            exact[coarse] = as_good(fits[:, 0], np.maximum(fits[:, 1], 1))
            shifts = grid_shifts(exact, bin_nm)
            nearest = shifts[np.argmin(np.linalg.norm(shifts, axis=1))]
            groups = separate_groups(exact)
        # A provisional choice: refine only when its priority puts it first. Its overlap points are kept for that
        # only until the next round's choices (built); for an earlier round's choice they are rebuilt then, rather
        # than retaining large trees/arrays for every waiting tile.
        next_nm = second_nearest(exact, bin_nm) if groups > 1 else np.nan
        return ContourChoice(k, nearest, 0, np.nan, groups, 0, next_nm)

    place(int(np.argmax([sum(shared[k, o] for o in neighbours[k]) for k in range(n)])), 0.0)
    while True:
        waiting = np.flatnonzero(np.isnan(corrections[:, 0]) & (gain >= MIN_POINTS))
        again = []  # found again only once more neighbours are placed
        for k in waiting:
            placed = [o for o in neighbours[k] if not np.isnan(corrections[o, 0])]
            if k not in options or options[k][0] != placed:
                again.append((k, placed))
        if again:
            built.clear()
        for (k, placed), found in zip(again, current().map(lambda job: choice(*job), again)):
            options[k] = placed, found
        found = [k for k in waiting if options[k][1] is not None]
        if not found:
            return corrections, choices
        k = max([k for k in found if options[k][1].positions == 1] or found, key=lambda t: gain[t])
        placed, candidate = options[k]
        if k in built and built[k][0] == placed:
            _, theirs, mine, tree = built[k]
        else:
            theirs, mine, _, tree = overlap_points(k, placed)
        with timed(log, "refine selected shifts"):
            shift, pairs, rms, directions = lined_up(theirs, mine, candidate.correction, gate, tree=tree)
            if log is not None:
                log.count("refinements")
        if pairs < MIN_POINTS:
            options[k] = placed, None  # retry only after another neighbour is placed, as before
            continue
        choices.append(ContourChoice(k, shift, pairs, rms, candidate.positions, directions, candidate.next_nm))
        place(k, shift)
        progress(len(choices) + 1, n)


@dataclass
class OverlapDistance:
    i: int
    j: int
    pairs: int     # edge points of tile j paired with tile i's
    rms_nm: float  # how far the paired edges lie apart, across the edges (capped_rms); NaN without pairs


def overlap_distances(edges: list[EdgePoints], centers: np.ndarray, fovs: np.ndarray, corrections: np.ndarray,
                      bin_nm: float) -> list[OverlapDistance]:
    """Per overlap of two placed images, how far their edges lie apart where the placement puts them: the check of
    placed_by_contours that needs no trust in it (small: the same edges on each other; near the gate, GATE_PX
    pixels: they are not)."""
    gate = GATE_PX * bin_nm

    def distance(pair) -> OverlapDistance:
        i, j, box = pair
        theirs = edges[i].moved(corrections[i]).inside(box, 2 * gate)
        mine = edges[j].moved(corrections[j]).inside(box, 2 * gate)
        if len(theirs.xy) == 0 or len(mine.xy) == 0:
            return OverlapDistance(i, j, 0, np.nan)
        apart, _ = across_distances(facing_tree(theirs, gate), theirs, mine, 0.0, gate)
        return OverlapDistance(i, j, len(apart), capped_rms(apart))

    placed = [pair for pair in overlapping_pairs(centers, fovs) if not np.isnan(corrections[[pair[0], pair[1]]]).any()]
    return current().map(distance, placed)  # the overlaps at the same time, in their order
