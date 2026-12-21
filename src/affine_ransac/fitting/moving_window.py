"""Moving-window affine, SEM -> design (docs/SPEC.md S8, D36), along y or a given direction (D192). No RANSAC, no UI
code.

An alternative to the single global RANSAC affine, mimicking a reference algorithm:
1. Windows of length window_nm slide along the design position projected on the direction (default y) in steps of
   step_nm, from the start of the field (first window's lower edge at the lowest contact) to its end (last window's
   upper edge at the highest contact).
2. Each window: plain least-squares affine on ALL contacts inside it (no outlier rejection),
   relative to the window's design centroid.
3. Each contact is corrected by the window whose centre is nearest to its position along the direction, so the
   windows overlap for the fits but every contact gets exactly one residual.

moving_window_per_stripe (D123): the same for each stripe on its own. The stripes are measured at very different
times and drift differently, so every image is corrected by the windows of its own stripe. moving_window_per_group
(D192): the same for each group of stripes lying side by side (a cell frame: each edge), along the group's direction.

A window holding fewer than 3 contacts raises, unless skip_sparse (MaskReg, D192): then it is skipped, its contacts
take the nearest window fitted, and with no window fitted they get no correction (NaN).
"""

from dataclasses import dataclass, field, replace

import numpy as np

from affine_ransac.fitting.ransac import residuals
from affine_ransac.geometry.affine import fit_affine

AXIS_TOLERANCE = 0.01  # a value measured one way lies along an axis if the sine of its angle to it is at most this


@dataclass
class MovingWindowResult:
    residuals: np.ndarray   # (N, 2) G_w(sem) − design for every contact (G_w = its window's affine), nm; NaN: none
    window: np.ndarray      # (N,) index of the window that corrected each contact (-1: none)
    centres_nm: np.ndarray  # (K,) position along the direction (design y by default) of each window's centre, nm
    models: np.ndarray      # (K, 3, 3) affine of each window, relative to its reference
    references: np.ndarray  # (K, 2) design centroid of the contacts inside each window, nm
    counts: np.ndarray      # (K,) contacts used in each window's fit
    # (K,) stripe of each window when fitted per stripe (moving_window_per_stripe); empty: every window spans all
    # stripes
    stripe: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # (K, 2) unit vector each window slides along (D192); empty: along y (every run saved before)
    direction: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    # (K,) group of stripes lying side by side of each window when the groups were fitted apart
    # (moving_window_per_group, D192); empty: not
    group: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # (S,) one per window skipped for holding fewer than 3 contacts (skip_sparse): its stripe or group, 0 if the
    # windows span every stripe
    skipped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # (N,) the contacts the affine was fitted on when the result is MaskReg's one RANSAC affine for the whole run, held
    # as a single window (D195); empty: moving windows, each fitted on every contact in it
    inliers: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


def window_centres(y: np.ndarray, window_nm: float, step_nm: float) -> np.ndarray:
    """Centres from the lowest full window to the highest, step_nm apart (the last step may be
    shorter so the top window ends at the highest contact). One centre if the field is shorter
    than a window."""
    low, high = y.min() + window_nm / 2, y.max() - window_nm / 2
    if high <= low:
        return np.array([(y.min() + y.max()) / 2])
    return np.append(np.arange(low, high, step_nm), high)


def _height_affine(src, dst, min_span_nm):
    """Fit dy only along directions sampled by the window. A single sampled row cannot measure y scale."""
    model = np.eye(3)
    x = src[:, 0]
    axes = [2]  # translation is always observable
    basis = np.column_stack((src, np.ones(len(src))))
    if np.ptp(x) > max(min_span_nm[0], 1e-9):
        axes.insert(0, 0)
    # Check for distinct heights AFTER removing any tilt along x. One sloping row still has only one height.
    y = np.column_stack((src[:, 1], dst[:, 1]))
    across = basis[:, axes]
    remaining = y - across @ np.linalg.lstsq(across, y, rcond=None)[0]
    if np.all(np.ptp(remaining, axis=0) > max(min_span_nm[1], 1e-9)):
        axes.insert(0, 1)
    model[1, axes] += np.linalg.lstsq(basis[:, axes], dst[:, 1] - src[:, 1], rcond=None)[0]
    return model


def position_along(points: np.ndarray, direction) -> np.ndarray:
    """(N,) the points' positions along a unit vector (x d_x + y d_y, nm); direction None: their y. Elementwise, so
    that along (0, 1) it is y to the last bit."""
    if direction is None:
        return points[:, 1]
    return points[:, 0] * direction[0] + points[:, 1] * direction[1]


def moving_window_affine(sem: np.ndarray, design: np.ndarray, window_nm: float, step_nm: float, *,
                         y_only: bool = False, min_span_nm=(0., 0.), direction=None,
                         skip_sparse: bool = False) -> MovingWindowResult:
    """Fit matched points in mask nm. For horizontal L/S only dy is observed, at each strip's stage x.
    direction: (2,) unit vector the windows slide along (D192), recorded per window in result.direction; None:
    along y, result.direction empty. skip_sparse: a window of fewer than 3 contacts is skipped (result.skipped) and
    its contacts take the nearest window fitted (none fitted: NaN, window -1); otherwise it raises."""
    if not 0 < step_nm <= window_nm:
        raise ValueError("need 0 < step_nm <= window_nm (else some contacts lie in no window)")
    along = position_along(design, direction)
    centres, models, references, counts, skipped = [], [], [], [], 0
    for k, centre in enumerate(window_centres(along, window_nm, step_nm)):
        inside = np.abs(along - centre) <= window_nm / 2
        if inside.sum() < 3:
            if skip_sparse:
                skipped += 1
                continue
            where = "y" if direction is None else f"({direction[0]:.3g}, {direction[1]:.3g})"
            raise ValueError(f"window {k} at {centre / 1000:.3f} um along {where} holds {inside.sum()} contacts "
                             f"(need 3)")
        reference = design[inside].mean(axis=0)
        src = sem[inside] - reference
        if y_only:
            model = _height_affine(src, design[inside] - reference, min_span_nm)
        else:
            model = fit_affine(src, design[inside] - reference)
        centres.append(centre)
        models.append(model)
        references.append(reference)
        counts.append(int(inside.sum()))

    centres = np.array(centres)
    nearest = np.searchsorted((centres[1:] + centres[:-1]) / 2, along) if len(centres) else \
        np.full(len(along), -1)  # index of the nearest centre
    result = np.full_like(design, np.nan, dtype=float)
    for k, (model, reference) in enumerate(zip(models, references)):
        mine = nearest == k
        result[mine] = residuals(model, sem[mine] - reference, design[mine] - reference)
    if y_only:
        result[:, 0] = np.nan  # x is a stage coordinate, not a registration measurement
    directions = np.zeros((0, 2)) if direction is None else np.tile(np.asarray(direction, float), (len(centres), 1))
    return MovingWindowResult(result, nearest, centres, np.array(models).reshape(-1, 3, 3),
                              np.array(references).reshape(-1, 2), np.array(counts, dtype=np.int64),
                              direction=directions, skipped=np.zeros(skipped, dtype=np.int64))


def moving_window_per_stripe(sem: np.ndarray, design: np.ndarray, stripe: np.ndarray, groups: list[np.ndarray],
                             window_nm: float, step_nm: float, *, y_only: bool = False,
                             min_span_nm=(0., 0.), directions=None, skip_sparse: bool = False) -> MovingWindowResult:
    """The moving-window affine of each stripe on its own. sem, design: (N, 2) observations in mask nm, one per
    contact per image; stripe: (N,) stripe of each observation's image; groups: the observations of each of M
    contacts (MergedErrors.members). Each stripe's observations get their own windows (moving_window_affine), along
    y or, with directions ((n_stripes, 2), D192), along the stripe's own direction, so every image is corrected by
    its own stripe's windows; a contact's residual is the mean of its observations' residuals (one in the overlap of
    two stripes: the mean of both stripes' corrections; observations without a correction, skip_sparse, left out).
    The windows are those of every stripe in turn (result.stripe), their counts are observations; a contact's window
    is that of its first observation. Raises if a window of a stripe holds fewer than 3 observations, unless
    skip_sparse (moving_window_affine)."""
    residuals, window = np.full(design.shape, np.nan), np.zeros(len(design), dtype=np.int64)
    fits = []
    for s in np.unique(stripe):
        mine = stripe == s
        try:
            fit = moving_window_affine(sem[mine], design[mine], window_nm, step_nm, y_only=y_only,
                                       min_span_nm=min_span_nm, direction=None if directions is None else directions[s],
                                       skip_sparse=skip_sparse)
        except ValueError as error:
            raise ValueError(f"Stripe {s + 1}: {error}") from None
        residuals[mine] = fit.residuals
        window[mine] = np.where(fit.window >= 0, fit.window + sum(len(f.centres_nm) for _, f in fits), -1)
        fits.append((s, fit))

    contact = np.repeat(np.arange(len(groups)), [len(g) for g in groups])  # contact of each member observation
    members = np.concatenate(groups) if groups else np.zeros(0, dtype=np.int64)
    corrected = np.isfinite(residuals[members, 1])  # y: horizontal L/S has no x
    total = np.zeros((len(groups), 2))
    np.add.at(total, contact[corrected], residuals[members[corrected]])
    with np.errstate(invalid="ignore"):  # a contact without a corrected observation: 0 / 0 = NaN
        mean = total / np.bincount(contact[corrected], minlength=len(groups))[:, None]
    first = np.array([g[0] for g in groups], dtype=np.int64)

    def joined(name):
        return np.concatenate([getattr(f, name) for _, f in fits])
    return MovingWindowResult(mean, window[first], joined("centres_nm"), joined("models"), joined("references"),
                              joined("counts"), np.concatenate([np.full(len(f.centres_nm), s) for s, f in fits]),
                              direction=joined("direction"),
                              skipped=np.concatenate([np.full(len(f.skipped), s) for s, f in fits]))


def moving_window_per_group(sem: np.ndarray, design: np.ndarray, group: np.ndarray, members: list[np.ndarray],
                            window_nm: float, step_nm: float, directions: np.ndarray, *,
                            skip_sparse: bool = False) -> MovingWindowResult:
    """Several groups of stripes lying side by side (D192; a cell frame: each edge), each fitted on its own along its
    own direction, as moving_window_per_stripe fits stripes: group (N,) of each observation's image, directions
    (n_groups, 2). result.group holds each window's group (and result.skipped the group of each window skipped);
    result.stripe is empty."""
    fit = moving_window_per_stripe(sem, design, group, members, window_nm, step_nm, directions=directions,
                                   skip_sparse=skip_sparse)
    return replace(fit, group=fit.stripe, stripe=np.zeros(0, dtype=np.int64))
