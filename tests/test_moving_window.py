import numpy as np
import pytest

from affine_ransac.fitting.moving_window import (moving_window_affine, moving_window_per_group, moving_window_per_stripe,
                                                 window_centres)
from affine_ransac.geometry.affine import apply_affine

# 200 nm pitch grid, 10 um wide, 100 um tall (nm).
DESIGN = np.array([(x, y) for x in np.arange(0, 10_000, 200.0) for y in np.arange(0, 100_000, 200.0)])


def test_window_centres_span_the_field():
    centres = window_centres(np.array([0.0, 100_000.0]), 40_000, 15_000)
    np.testing.assert_allclose(centres, [20_000, 35_000, 50_000, 65_000, 80_000])
    np.testing.assert_allclose(window_centres(np.array([0.0, 30_000.0]), 40_000, 5_000), [15_000])


def test_one_global_affine_is_removed_by_every_window():
    true = np.array([[1 + 20e-6, -5e-6, 30.0], [8e-6, 1 - 10e-6, -12.0], [0, 0, 1]])
    sem = apply_affine(np.linalg.inv(true), DESIGN)  # true maps SEM onto design

    result = moving_window_affine(sem, DESIGN, 40_000, 5_000)

    np.testing.assert_allclose(result.residuals, 0, atol=1e-6)
    np.testing.assert_allclose(result.models[:, :2, :2], np.tile(true[:2, :2], (len(result.models), 1, 1)), atol=1e-9)


def test_each_contact_uses_the_window_with_the_nearest_centre():
    result = moving_window_affine(DESIGN.copy(), DESIGN, 40_000, 5_000)
    distance = np.abs(DESIGN[:, 1, None] - result.centres_nm[None])
    np.testing.assert_array_equal(result.window, distance.argmin(axis=1))
    assert (distance[np.arange(len(DESIGN)), result.window] <= 20_000).all()  # inside its own window
    assert (result.counts > 0).all()


def test_slow_drift_along_y_is_absorbed_by_the_windows_but_not_by_one_affine():
    # A bow: x is displaced by up to 10 nm, quadratic in y. One affine for the field cannot follow it.
    y = DESIGN[:, 1]
    sem = DESIGN + np.column_stack([10.0 * ((y - 50_000) / 50_000) ** 2, np.zeros(len(y))])

    windowed = moving_window_affine(sem, DESIGN, 20_000, 2_000)
    single = moving_window_affine(sem, DESIGN, 100_000, 100_000)  # one window = the whole field

    assert len(single.centres_nm) == 1
    assert np.abs(windowed.residuals).max() < 0.2 * np.abs(single.residuals).max()


def test_bad_settings_and_empty_windows_raise():
    with pytest.raises(ValueError, match="step_nm"):
        moving_window_affine(DESIGN, DESIGN, 10_000, 20_000)
    sparse = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [0.0, 90_000.0]])
    with pytest.raises(ValueError, match="need 3"):
        moving_window_affine(sparse, sparse, 40_000, 10_000)


def two_stripes(rng=None):
    """Observations of a 200 nm grid in two stripes, x 0-10 um and 9.6-19.8 um (the 3 columns in both are observed
    twice), 50 um tall: (design, stripe, groups), groups = the observations of each contact."""
    design = np.array([(x, y) for x in np.arange(0, 20_000, 200.0) for y in np.arange(0, 50_000, 200.0)])
    observations, stripe, groups = [], [], []
    for point in design:
        mine = [s for s, (low, high) in enumerate([(0, 10_000), (9_600, 19_800)]) if low <= point[0] <= high]
        groups.append(np.arange(len(observations), len(observations) + len(mine)))
        observations += [point] * len(mine)
        stripe += mine
    return np.array(observations), np.array(stripe), groups


def test_each_stripe_drifts_on_its_own_and_its_windows_remove_it():
    # The stripes were measured at different times: each has its own scale and rotation. Windows per stripe remove
    # both; windows spanning both stripes cannot.
    design, stripe, groups = two_stripes()
    affines = [np.array([[1 + 30e-6, -10e-6, 4.0], [12e-6, 1 - 25e-6, -3.0], [0, 0, 1]]),
               np.array([[1 - 20e-6, 15e-6, -2.0], [-8e-6, 1 + 40e-6, 5.0], [0, 0, 1]])]
    sem = np.empty_like(design)
    for s, true in enumerate(affines):
        sem[stripe == s] = apply_affine(np.linalg.inv(true), design[stripe == s])  # true maps SEM onto design

    result = moving_window_per_stripe(sem, design, stripe, groups, 20_000, 5_000)

    np.testing.assert_allclose(result.residuals, 0, atol=1e-6)
    assert result.residuals.shape == (len(groups), 2)
    merged_sem = np.array([sem[g].mean(axis=0) for g in groups])
    merged_design = np.array([design[g].mean(axis=0) for g in groups])
    together = moving_window_affine(merged_sem, merged_design, 20_000, 5_000)
    assert np.abs(together.residuals).max() > 0.1  # nm


def test_a_contact_seen_by_two_stripes_gets_the_mean_of_both_corrections():
    design, stripe, groups = two_stripes()
    sem = design + np.random.default_rng(3).normal(0, 0.2, design.shape)

    result = moving_window_per_stripe(sem, design, stripe, groups, 20_000, 5_000)

    per_stripe = np.empty_like(design)
    for s in (0, 1):
        per_stripe[stripe == s] = moving_window_affine(sem[stripe == s], design[stripe == s], 20_000, 5_000).residuals
    twice = [k for k, g in enumerate(groups) if len(g) == 2]
    assert len(twice) == 3 * 250  # the 3 shared columns
    np.testing.assert_allclose(result.residuals[twice], [per_stripe[groups[k]].mean(axis=0) for k in twice])
    windows = len(window_centres(design[stripe == 0, 1], 20_000, 5_000))
    np.testing.assert_array_equal(result.stripe, [0] * windows + [1] * windows)  # the windows of each stripe in turn
    assert (result.stripe[result.window] == stripe[[g[0] for g in groups]]).all()  # its first observation's stripe


def test_one_stripe_gives_the_moving_window_of_every_contact():
    sem = DESIGN + np.random.default_rng(4).normal(0, 0.2, DESIGN.shape)
    groups = [np.array([k]) for k in range(len(DESIGN))]

    result = moving_window_per_stripe(sem, DESIGN, np.zeros(len(DESIGN), int), groups, 40_000, 5_000)

    every = moving_window_affine(sem, DESIGN, 40_000, 5_000)
    np.testing.assert_array_equal(result.residuals, every.residuals)
    np.testing.assert_array_equal(result.window, every.window)
    np.testing.assert_array_equal(result.stripe, np.zeros(len(every.centres_nm)))


def test_a_stripe_too_sparse_for_a_window_is_named():
    points = np.vstack([DESIGN, [[20_000.0, 0.0], [20_100.0, 0.0], [20_000.0, 90_000.0]]])
    stripe = np.r_[np.zeros(len(DESIGN), int), [1, 1, 1]]
    with pytest.raises(ValueError, match="Stripe 2: window"):
        moving_window_per_stripe(points, points, stripe, [np.array([k]) for k in range(len(points))], 40_000, 10_000)


def bowed(design, along=1, nm=10.0):
    """The design measured with a bow: x and y displaced by up to `nm`, quadratic in the position along axis `along`
    (a slow change along the direction of travel), plus 0.1 nm noise."""
    t = design[:, along]
    bow = nm * ((t - t.mean()) / np.ptp(t) * 2) ** 2
    return design + np.column_stack([bow, -0.5 * bow]) + np.random.default_rng(6).normal(0, 0.1, design.shape)


def test_windows_along_x_equal_windows_along_y_with_x_and_y_swapped():
    """D192: the windows slide along a given direction; along x on a field they are what along y is on the same field
    with x and y swapped. Each window records its direction (none given: empty, along y)."""
    sem = bowed(DESIGN)
    along_y = moving_window_affine(sem, DESIGN, 20_000, 5_000)
    along_x = moving_window_affine(sem[:, ::-1], DESIGN[:, ::-1], 20_000, 5_000, direction=(1.0, 0.0))

    np.testing.assert_allclose(along_x.residuals, along_y.residuals[:, ::-1], atol=1e-9)
    np.testing.assert_array_equal(along_x.centres_nm, along_y.centres_nm)
    np.testing.assert_array_equal(along_x.window, along_y.window)
    assert along_x.direction.tolist() == [[1.0, 0.0]] * len(along_x.centres_nm) and along_y.direction.shape == (0, 2)
    assert np.abs(along_y.residuals).max() < 1.0  # the bow along y followed (10 nm)
    across = moving_window_affine(sem, DESIGN, 20_000, 5_000, direction=(1.0, 0.0))  # one window: x is 10 um wide
    assert len(across.centres_nm) == 1 and np.abs(across.residuals).max() > 2.0


def test_windows_along_y_given_are_the_default_to_the_last_bit():
    sem = bowed(DESIGN)
    default = moving_window_affine(sem, DESIGN, 20_000, 5_000)
    given = moving_window_affine(sem, DESIGN, 20_000, 5_000, direction=np.array([0.0, 1.0]))
    np.testing.assert_array_equal(given.residuals, default.residuals)
    np.testing.assert_array_equal(given.models, default.models)
    assert given.direction.tolist() == [[0.0, 1.0]] * len(given.centres_nm)


def test_a_window_of_fewer_than_3_contacts_is_skipped_on_request():
    """D192 (MaskReg): a window of fewer than 3 contacts is skipped, its contacts corrected by the nearest window fitted;
    with no window fitted, no correction (NaN). Without skip_sparse it still raises (the research app)."""
    gap = (DESIGN[:, 1] < 30_000) | (DESIGN[:, 1] > 70_000)  # nothing between 30 and 70 um
    design = DESIGN[gap]
    sem = bowed(design)
    with pytest.raises(ValueError, match="need 3"):
        moving_window_affine(sem, design, 10_000, 5_000)

    result = moving_window_affine(sem, design, 10_000, 5_000, skip_sparse=True)
    every = window_centres(design[:, 1], 10_000, 5_000)
    empty = [c for c in every if (np.abs(design[:, 1] - c) <= 5_000).sum() < 3]
    assert len(empty) == len(result.skipped) == 7 and result.skipped.tolist() == [0] * 7
    np.testing.assert_array_equal(result.centres_nm, [c for c in every if c not in empty])
    distance = np.abs(design[:, 1, None] - result.centres_nm[None])
    np.testing.assert_array_equal(result.window, distance.argmin(axis=1))  # the nearest window fitted
    assert np.isfinite(result.residuals).all() and (result.counts >= 3).all()

    lone = moving_window_affine(sem[:2], design[:2], 10_000, 5_000, skip_sparse=True)
    assert np.isnan(lone.residuals).all() and lone.window.tolist() == [-1, -1] and len(lone.centres_nm) == 0
    assert lone.models.shape == (0, 3, 3) and lone.skipped.tolist() == [0]


def test_a_stripe_without_a_window_of_3_contacts_gets_no_correction():
    """Per stripe (D123) with skip_sparse: a stripe whose every window holds fewer than 3 observations has no window;
    a contact seen only by it is not corrected (NaN), one seen by another stripe too takes that stripe's correction."""
    points = np.vstack([DESIGN, [[20_000.0, 0.0], [20_100.0, 0.0], [9_800.0, 99_800.0]]])
    stripe = np.r_[np.zeros(len(DESIGN), int), [1, 1, 1]]  # stripe 1: two contacts of its own, one seen by 0 too
    shared = int(np.flatnonzero((DESIGN == [9_800.0, 99_800.0]).all(axis=1))[0])
    groups = [np.array([k]) for k in range(len(DESIGN))] + [np.array([len(DESIGN)]), np.array([len(DESIGN) + 1])]
    groups[shared] = np.array([shared, len(DESIGN) + 2])
    sem = points + np.random.default_rng(7).normal(0, 0.2, points.shape)

    result = moving_window_per_stripe(sem, points, stripe, groups, 40_000, 10_000, skip_sparse=True)

    alone = moving_window_affine(sem[:len(DESIGN)], DESIGN, 40_000, 10_000)
    assert np.isnan(result.residuals[-2:]).all() and result.window[-2:].tolist() == [-1, -1]
    np.testing.assert_array_equal(result.residuals[:-2], alone.residuals)  # the shared one: stripe 0's correction
    assert set(result.skipped.tolist()) == {1} and set(result.stripe.tolist()) == {0}  # stripe 1: every window


def test_groups_of_stripes_are_fitted_each_along_its_own_direction():
    """D192: a cell frame's edges are fitted apart, each along its own length (a band along x, one along y, each with
    its own bow along its length); a contact seen by both groups takes the mean of both corrections."""
    along_x = np.array([(x, y) for x in np.arange(0, 100_000, 200.0) for y in np.arange(0, 3_000, 200.0)])
    along_y = np.array([(x, y) for x in np.arange(97_200, 100_000, 200.0) for y in np.arange(2_800, 100_000, 200.0)])
    design = np.vstack([along_x, along_y])
    group = np.r_[np.zeros(len(along_x), int), np.ones(len(along_y), int)]
    sem = np.vstack([bowed(along_x, along=0), bowed(along_y, along=1)])
    first = {tuple(p): k for k, p in enumerate(along_x)}
    members, seen_twice = [np.array([k]) for k in range(len(along_x))], []
    for k, p in enumerate(along_y):  # the corner: seen by both bands
        if tuple(p) in first:
            members[first[tuple(p)]] = np.array([first[tuple(p)], len(along_x) + k])
            seen_twice.append(first[tuple(p)])
        else:
            members.append(np.array([len(along_x) + k]))
    directions = np.array([[1.0, 0.0], [0.0, 1.0]])

    result = moving_window_per_group(sem, design, group, members, 20_000, 5_000, directions, skip_sparse=True)

    assert np.abs(result.residuals).max() < 1.0  # both bows followed (10 nm)
    assert result.stripe.size == 0 and set(result.group.tolist()) == {0, 1}
    np.testing.assert_array_equal(result.direction, directions[result.group])
    own = [moving_window_affine(sem[group == g], design[group == g], 20_000, 5_000, direction=directions[g])
           for g in (0, 1)]
    assert len(seen_twice) == 14
    k = seen_twice[0]
    other = len(along_x) + int(np.flatnonzero((along_y == along_x[k]).all(axis=1))[0])
    expected = (own[0].residuals[k] + own[1].residuals[other - len(along_x)]) / 2
    np.testing.assert_allclose(result.residuals[k], expected)


def lines_and_holes():
    """DESIGN with every third column vertical lines (measured along x only) and every third row of the rest
    horizontal lines (along y only); the rest holes, both ways."""
    across = np.full(DESIGN.shape, np.nan)
    column, row = np.round(DESIGN / 200).astype(int).T
    across[column % 3 == 0] = (1.0, 0.0)
    across[(column % 3 != 0) & (row % 3 == 0)] = (0.0, 1.0)
    return across


def test_values_measured_one_way_are_fitted_and_each_gets_its_value_along_its_way():
    """D217: a window of lines and holes removes one affine; a line's residual is its value along its way, in dx or
    dy as it lies, the other NaN (never zero); an oblique one in across_nm alone. Its place along itself (here
    moved 40 nm) changes nothing."""
    from affine_ransac.fitting.moving_window import corrected, error_vectors
    true = np.array([[1 + 20e-6, -5e-6, 30.0], [8e-6, 1 - 10e-6, -12.0], [0, 0, 1]])
    across = lines_and_holes()
    across[7] = np.array([3.0, 4.0]) / 5  # one oblique piece
    sem = apply_affine(np.linalg.inv(true), DESIGN)
    one = np.isfinite(across[:, 0])
    sem[one] += 40.0 * across[one][:, ::-1] * [1, -1]  # moved along the line, not across it
    noise = np.random.default_rng(4).normal(0, 0.3, len(DESIGN))
    sem[one] += noise[one, None] * across[one]  # each line's value along its way off by its noise

    result = moving_window_affine(sem, DESIGN, 40_000, 5_000, across=across)

    on_x, on_y = across[:, 0] == 1, across[:, 1] == 1
    np.testing.assert_allclose(result.residuals[~one], 0, atol=0.05)
    np.testing.assert_allclose(result.residuals[on_x, 0], noise[on_x], atol=0.05)
    assert np.isnan(result.residuals[on_x, 1]).all() and np.isnan(result.residuals[on_y, 0]).all()
    assert np.isnan(result.residuals[7]).all() and abs(result.across_nm[7] - noise[7]) < 0.05
    assert np.isnan(result.across_nm[~one]).all() and corrected(result).all()
    vectors = error_vectors(result, across)
    np.testing.assert_allclose(vectors[7], result.across_nm[7] * across[7])
    np.testing.assert_allclose(vectors[~one], result.residuals[~one])


def test_without_one_way_values_nothing_changes_to_the_last_bit():
    sem = DESIGN + np.random.default_rng(6).normal(0, 0.3, DESIGN.shape)
    plain = moving_window_affine(sem, DESIGN, 40_000, 5_000)
    given = moving_window_affine(sem, DESIGN, 40_000, 5_000, across=np.full(DESIGN.shape, np.nan))
    assert np.array_equal(plain.residuals, given.residuals) and len(given.across_nm) == 0


def test_per_stripe_a_contact_takes_the_mean_of_each_component_its_observations_have():
    """D217: a line seen by two stripes: its value the mean of both stripes' values along its way."""
    design, stripe, groups = two_stripes()
    across = np.full(design.shape, np.nan)
    columns = np.round(design[:, 0] / 200).astype(int)
    across[columns % 2 == 0] = (1.0, 0.0)
    sem = design + np.random.default_rng(3).normal(0, 0.2, design.shape)

    result = moving_window_per_stripe(sem, design, stripe, groups, 20_000, 5_000, across=across)

    per_stripe = np.full(len(design), np.nan)
    for s in (0, 1):
        mine = stripe == s
        per_stripe[mine] = moving_window_affine(sem[mine], design[mine], 20_000, 5_000,
                                                across=across[mine]).across_nm
    lines = [k for k, g in enumerate(groups) if np.isfinite(across[g[0], 0])]
    twice = [k for k in lines if len(groups[k]) == 2]
    assert twice
    np.testing.assert_allclose(result.across_nm[lines], [per_stripe[groups[k]].mean() for k in lines])
    np.testing.assert_allclose(result.residuals[lines, 0], result.across_nm[lines])
    assert np.isnan(result.residuals[lines, 1]).all()
