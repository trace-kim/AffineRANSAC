import numpy as np
import pytest

from affine_ransac.fitting.ransac import needed_iterations, ransac_affine, ransac_affine_steps, ransac_result
from affine_ransac.geometry.affine import apply_affine, decompose
from test_affine import known_affine

REFERENCE = np.array([5_000_000.0, 2_000_000.0])  # mask-scale coordinates


def synthetic(n=400, noise_nm=0.1, defects=40, seed=0):
    """Design contacts over a 40 um field; SEM = affine(design) + noise, plus defects 5-20 nm off.
    Returns (sem, design, true affine about the design centroid, defect mask)."""
    rng = np.random.default_rng(seed)
    design = REFERENCE + rng.uniform(-20_000, 20_000, (n, 2))
    truth = known_affine(theta_urad=40, mx_ppm=-25, my_ppm=10, skew_urad=8, t=(3.0, -1.5))
    center = design.mean(axis=0)
    # truth maps SEM -> design about the centroid, so SEM = truth^-1(design).
    sem = apply_affine(np.linalg.inv(truth), design - center) + center + rng.normal(0, noise_nm, (n, 2))
    defect = np.zeros(n, bool)
    defect[rng.choice(n, defects, replace=False)] = True
    angle = rng.uniform(0, 2 * np.pi, defects)
    sem[defect] += rng.uniform(5, 20, (defects, 1)) * np.column_stack([np.cos(angle), np.sin(angle)])
    return sem, design, truth, defect


def test_recovers_the_affine_and_flags_the_defects():
    sem, design, truth, defect = synthetic()

    result = ransac_affine(sem, design, threshold_nm=0.5, seed=1)

    np.testing.assert_allclose(result.reference, design.mean(axis=0))
    fitted, expected = decompose(result.model), decompose(truth)
    for term in ("Tx_nm", "Ty_nm"):
        assert fitted[term] == pytest.approx(expected[term], abs=0.05)
    for term in ("Mx_ppm", "My_ppm", "rotation_urad", "orthogonality_urad"):
        assert fitted[term] == pytest.approx(expected[term], abs=1.0)
    np.testing.assert_array_equal(result.inliers, ~defect)
    # Residuals are reported for every point, defects included (large).
    assert len(result.residuals) == len(sem)
    assert np.linalg.norm(result.residuals[defect], axis=1).min() > 4


def test_same_seed_same_result():
    sem, design, *_ = synthetic()
    a = ransac_affine(sem, design, threshold_nm=0.5, seed=7)
    b = ransac_affine(sem, design, threshold_nm=0.5, seed=7)
    np.testing.assert_array_equal(a.best_sample, b.best_sample)
    np.testing.assert_array_equal(a.model, b.model)


def test_steps_search_then_refit_and_best_never_gets_worse():
    sem, design, *_ = synthetic()
    steps = list(ransac_affine_steps(sem, design, threshold_nm=0.5, seed=1))
    search = [s for s in steps if s.stage == "search"]
    refit = [s for s in steps if s.stage == "refit"]
    assert search and refit and steps.index(refit[0]) == len(search)  # refits come after the search
    best_counts = [s.best_inliers.sum() for s in search]
    assert best_counts == sorted(best_counts)
    assert len(search) >= search[-1].needed_iterations  # stopped because N was reached
    assert len(search) - 1 < search[-2].needed_iterations  # ... and not earlier
    assert all(s.sample is not None and len(s.sample) == 3 for s in search)


def test_degenerate_samples_are_rejected():
    # Collinear points: every sample is degenerate, so no model can be found.
    line = np.column_stack([np.linspace(0, 1e4, 20), np.zeros(20)])
    steps = list(ransac_affine_steps(line, line, threshold_nm=0.5, max_iters=50, seed=0))
    assert all(s.degenerate for s in steps)
    with pytest.raises(ValueError, match="no model"):
        ransac_affine(line, line, threshold_nm=0.5, max_iters=50)


def test_low_inlier_ratio_warns():
    sem, design, *_ = synthetic(noise_nm=1.0)  # noise far above the threshold
    with pytest.warns(UserWarning, match="inlier ratio"):
        ransac_affine(sem, design, threshold_nm=0.5, max_iters=300, seed=0)


def test_needed_iterations():
    assert needed_iterations(1.0, 0.999, 10_000) == 1
    assert needed_iterations(0.0, 0.999, 10_000) == 10_000
    assert needed_iterations(0.5, 0.999, 10_000) == 52  # log(0.001) / log(1 - 0.125)


def test_one_way_values_are_sampled_until_they_tell_the_model_and_outliers_of_both_kinds_are_found():
    """D218: holes (two-way), pieces of vertical and horizontal lines and oblique ones (one-way, moved along themselves
    by any amount), outliers among both: the affine recovered, the outliers left out, every inlier within τ along
    the way it is measured."""
    from affine_ransac.fitting.ransac import distances
    rng = np.random.default_rng(7)
    true = np.array([[1 + 30e-6, -8e-6, 2.0], [12e-6, 1 - 20e-6, -1.5], [0, 0, 1]])
    design = rng.uniform(-20_000, 20_000, (400, 2))
    sem = apply_affine(np.linalg.inv(true), design)
    across = np.full((400, 2), np.nan)
    across[100:200], across[200:300], across[300:340] = (1.0, 0.0), (0.0, 1.0), np.array([0.8, 0.6])
    one = np.isfinite(across[:, 0])
    sem[one] += rng.normal(0, 30, (one.sum(), 1)) * across[one][:, ::-1] * [1, -1]  # along themselves
    sem += np.where(one[:, None], across, rng.normal(0, 1, (400, 2)) / np.sqrt(2)) * \
        rng.normal(0, 0.05, (400, 1))  # noise along the way measured
    bad = rng.choice(400, 60, replace=False)
    sem[bad] += rng.uniform(2, 5, (60, 1)) * np.where(one[bad, None], across[bad], [[0.6, 0.8]])

    result = ransac_result(ransac_affine_steps(sem, design, 0.5, seed=1, across=across), sem, design)

    assert not result.inliers[bad].any() and result.inliers.sum() >= 400 - 60 - 5
    assert np.allclose(result.model[:2, :2], true[:2, :2], atol=1e-6)  # 1 ppm: 0.02 nm at the field's edge
    reference = design.mean(axis=0)
    assert (distances(result.model, sem - reference, design - reference, across)[result.inliers] < 0.5).all()


def test_without_one_way_values_the_search_is_the_same_to_the_last_bit():
    rng = np.random.default_rng(8)
    design = rng.uniform(-10_000, 10_000, (200, 2))
    sem = design + rng.normal(0, 0.2, design.shape)
    plain = ransac_result(ransac_affine_steps(sem, design, 0.5, seed=2), sem, design)
    given = ransac_result(ransac_affine_steps(sem, design, 0.5, seed=2, across=np.full((200, 2), np.nan)), sem, design)
    assert np.array_equal(plain.model, given.model) and np.array_equal(plain.inliers, given.inliers)


def test_values_along_x_alone_tell_tx_and_mx_and_nothing_of_y_rotation_or_orthogonality():
    from affine_ransac.geometry.affine import told_terms
    points = np.random.default_rng(9).uniform(-1000, 1000, (50, 2))
    along_x = told_terms(points, np.tile([1.0, 0.0], (50, 1)))
    assert along_x == {"Tx_nm": True, "Ty_nm": False, "Mx_ppm": True, "My_ppm": False, "rotation_urad": False,
                       "orthogonality_urad": False}
    assert all(told_terms(points, np.full((50, 2), np.nan)).values())
    both_lines = np.tile([1.0, 0.0], (50, 1))
    both_lines[25:] = (0.0, 1.0)
    assert all(told_terms(points, both_lines).values())  # vertical and horizontal lines tell every term
    tilted = np.tile([1.0, 0.003], (50, 1)) / np.hypot(1.0, 0.003)  # 0.2° off the axis: y told only by its noise
    assert told_terms(points, tilted) == along_x
