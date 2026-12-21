"""2-D affine transforms (docs/SPEC.md §8).

An affine is a 3×3 matrix [[a, b, tx], [c, d, ty], [0, 0, 1]] applied to column vectors,
p' = A @ [x, y, 1]. Fits are done about a reference point (e.g. the design centroid): points are
given relative to it, so the translation is the shift AT the reference point and is not coupled to
rotation or magnification about a distant origin.
"""

import numpy as np


def fit_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares affine mapping src (N, 2) onto dst (N, 2); exact for N = 3 (non-collinear)."""
    design = np.column_stack([src, np.ones(len(src))])     # (N, 3): x, y, 1
    params, *_ = np.linalg.lstsq(design, dst, rcond=None)  # (3, 2): columns for x', y'
    return np.vstack([params.T, [0.0, 0.0, 1.0]])


def across_rows(src: np.ndarray, across: np.ndarray, scale: float) -> np.ndarray:
    """The equations of fit_affine_across (D217): per two-way point (across NaN) two rows, then per one-way point one,
    along its across; columns the affine's difference from the identity, (a - 1, b, tx, c, d - 1, ty), its linear
    terms times scale (src / scale is about 1)."""
    one = np.isfinite(across[:, 0])
    basis = np.column_stack([src / scale, np.ones(len(src))])
    zero = np.zeros_like(basis)
    return np.vstack([np.hstack([basis[~one], zero[~one]]), np.hstack([zero[~one], basis[~one]]),
                      np.hstack([across[one, :1] * basis[one], across[one, 1:] * basis[one]])])


def fit_affine_across(src: np.ndarray, dst: np.ndarray, across: np.ndarray, rcond: float = 1e-9) -> np.ndarray:
    """Least-squares affine mapping src (N, 2) onto dst (N, 2) where some points are measured one way only (D217):
    across (N, 2) the unit vector a point is measured along (NaN rows: both ways). A two-way point gives two
    equations; a one-way point one, along its across (its place along the other way is not known). The unknowns are
    the affine's difference from the identity, the coordinates scaled (across_rows); of least norm, so a term the
    values cannot tell (an x-only set says nothing of y) stays the identity's. Not fit_affine to the last bit where
    every point is two-way: callers keep fit_affine then."""
    one = np.isfinite(across[:, 0])
    scale = max(float(np.abs(src).max()) if len(src) else 0.0, 1e-12)
    move = dst - src
    values = np.concatenate([move[~one, 0], move[~one, 1], (move[one] * across[one]).sum(axis=1)])
    model = np.eye(3)
    model[:2] += np.linalg.lstsq(across_rows(src, across, scale), values, rcond=rcond)[0].reshape(2, 3) / \
        [scale, scale, 1.0]
    return model


# The reported terms (decompose's keys) as combinations of across_rows' columns (a - 1, b, tx, c, d - 1, ty):
# rotation (c - b) / 2, orthogonality c + b (Rx = c, Ry = -b)
TERMS = {"Tx_nm": (0, 0, 1, 0, 0, 0), "Ty_nm": (0, 0, 0, 0, 0, 1), "Mx_ppm": (1, 0, 0, 0, 0, 0),
         "My_ppm": (0, 0, 0, 0, 1, 0), "rotation_urad": (0, -1, 0, 1, 0, 0), "orthogonality_urad": (0, 1, 0, 1, 0, 0)}


# A combination of the unknowns is told by a set of equations (across_rows) if it lies along their singular directions
# with a singular value at least TOLD times the largest (D218). The coordinates scaled to about 1, below that are values
# within 0.6° of one axis telling the other axis's terms (as moving_window.AXIS_TOLERANCE), or points within about a
# hundredth of the field telling a magnification: told only by amplifying their noise a hundredfold or more.
TOLD = 1e-2


def told_space(rows: np.ndarray) -> np.ndarray:
    """(k, 6) the combinations of the unknowns these equations tell (TOLD), as unit rows."""
    if len(rows) == 0:
        return np.zeros((0, 6))
    _, values, axes = np.linalg.svd(rows, full_matrices=False)
    return axes[(values > 0) & (values >= TOLD * values[0])]


def told_terms(points: np.ndarray, across: np.ndarray) -> dict[str, bool]:
    """Which reported terms (decompose's keys) the equations of these points tell (told_space, D218). x-only values
    tell Tx and Mx, none of Ty, My, rotation and orthogonality. points: (N, 2) about the reference point."""
    scale = max(float(np.abs(points).max()) if len(points) else 0.0, 1e-12)
    space = told_space(across_rows(points, across, scale))
    told = {}
    for name, combination in TERMS.items():
        w = np.asarray(combination, float)
        told[name] = bool(np.linalg.norm(w - space.T @ (space @ w)) <= TOLD * np.linalg.norm(w))  # within a hundredth
    return told


def apply_affine(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """matrix applied to points (N, 2)."""
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def recentre(matrix: np.ndarray, offset) -> np.ndarray:
    """The same transform written about a reference point moved by offset (2,): the linear part is
    unchanged, the translation becomes the shift at the new point."""
    moved = matrix.copy()
    moved[:2, 2] = matrix[:2, :2] @ offset + matrix[:2, 2] - offset
    return moved


def triangle_area(p0, p1, p2) -> float:
    """Area of the triangle p0, p1, p2 (0 for collinear points)."""
    (x1, y1), (x2, y2) = np.asarray(p1) - p0, np.asarray(p2) - p0
    return abs(x1 * y2 - x2 * y1) / 2


def decompose(matrix: np.ndarray) -> dict:
    """Small-angle mask-metrology terms (SPEC §8.2): translation (nm), magnification (ppm),
    rotation and orthogonality (µrad).

    Mx = a − 1, My = d − 1, Rx = c, Ry = −b, rotation θ = (Rx + Ry) / 2, orthogonality ω = Rx − Ry.
    A positive θ turns counter-clockwise (x toward y), in the y-up mask frame.
    """
    (a, b, tx), (c, d, ty) = matrix[0], matrix[1]
    rx, ry = c, -b
    return {
        "Tx_nm": tx, "Ty_nm": ty,
        "Mx_ppm": (a - 1) * 1e6, "My_ppm": (d - 1) * 1e6,
        "rotation_urad": (rx + ry) / 2 * 1e6, "orthogonality_urad": (rx - ry) * 1e6,
    }


def coefficients(matrix: np.ndarray) -> list[tuple[str, float]]:
    """The affine's own coefficients (SPEC §8.1): x' = a·x + b·y + tx, y' = c·x + d·y + ty."""
    (a, b, tx), (c, d, ty) = matrix[0], matrix[1]
    return [("a", a), ("b", b), ("c", c), ("d", d), ("tx (nm)", tx), ("ty (nm)", ty)]


def report_terms(matrix: np.ndarray, points: np.ndarray) -> list[tuple[str, float, float]]:
    """Rows (label, value, edge_nm) for display: translation in nm, magnification in ppm (= nm per
    mm), rotation and orthogonality in degrees. edge_nm = how far that term alone moves the
    furthest of `points` (relative to the reference point, nm).

    For a small rotation θ a point at distance r moves θ·r; a pure orthogonality ω moves it at
    most ω/2·r (each axis turns by ω/2, in opposite directions).
    """
    terms = decompose(matrix)
    x_max, y_max = np.abs(points).max(axis=0)
    r_max = np.linalg.norm(points, axis=1).max()
    rotation, orthogonality = terms["rotation_urad"] * 1e-6, terms["orthogonality_urad"] * 1e-6
    return [
        ("Tx (nm)", terms["Tx_nm"], abs(terms["Tx_nm"])),
        ("Ty (nm)", terms["Ty_nm"], abs(terms["Ty_nm"])),
        ("Mx (ppm)", terms["Mx_ppm"], abs(terms["Mx_ppm"]) * 1e-6 * x_max),
        ("My (ppm)", terms["My_ppm"], abs(terms["My_ppm"]) * 1e-6 * y_max),
        ("rotation (°)", np.degrees(rotation), abs(rotation) * r_max),
        ("orthogonality (°)", np.degrees(orthogonality), abs(orthogonality) / 2 * r_max),
    ]
