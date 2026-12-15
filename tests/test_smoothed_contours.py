"""Smoothed contours (features.contours.smoothed_contours; pattern contours' smooth_window, D204), on synthetic contours
and images: they show that the code smooths as it should, nothing about the real images."""

from dataclasses import replace

import numpy as np

from affine_ransac.analysis import Settings, any_shape_options
from affine_ransac.features.contours import Contours, smoothed_contours
from affine_ransac.pipeline import find_contours
from test_noisy_edges import OPTIONS, circle, shapes_image
from test_release_design_side import RUN, run, write_folder


def contours_of(*runs: tuple[np.ndarray, bool]) -> Contours:
    points = [p for p, _ in runs]
    return Contours(points, [np.zeros_like(p) for p in points], np.array([whole for _, whole in runs]),
                    np.arange(1, len(runs) + 1), 128.0)


def test_a_scattered_circle_keeps_its_radius_and_loses_most_of_its_scatter():
    """A cubic over 9 points: the scatter falls to well under half, the radius stays (a moving average would shrink
    it); the normals are not changed."""
    points, normals = circle(radius=20.0, noise=0.3, seed=2)
    smooth = smoothed_contours(replace(contours_of((points, True)), normals=[normals]), 9)
    radius = lambda p: np.hypot(*(p - 100.0).T)  # noqa: E731
    assert radius(smooth.points[0]).std() < 0.5 * radius(points).std()
    assert abs(radius(smooth.points[0]).mean() - radius(points).mean()) < 0.01
    assert smooth.normals[0] is normals and len(smooth.points[0]) == len(points)


def test_an_open_contour_keeps_its_ends_where_its_line_goes_and_a_short_one_stays():
    """A straight open contour stays where it is, ends too (the cubic at an end is fitted to the points there); a
    contour of fewer points than the window is not changed; an even window is taken one more."""
    x = np.arange(30.0)
    line = np.column_stack([x, 2.0 + 0.5 * x])
    short = line[:6] + [0.0, 0.3]
    smooth = smoothed_contours(contours_of((line, False), (short, True)), 8)
    np.testing.assert_allclose(smooth.points[0], line, atol=1e-9)
    assert smooth.points[1] is short  # 6 points, window 9
    np.testing.assert_array_equal(smoothed_contours(contours_of((line, False)), 2).points[0],
                                  smoothed_contours(contours_of((line, False)), 5).points[0])  # at least 5


def test_the_refined_contours_are_smoothed_last_and_the_detected_ones_not():
    image = shapes_image()
    detected, refined = find_contours(image, **OPTIONS)
    smooth_detected, smooth = find_contours(image, **OPTIONS, smooth_window=9)
    for a, b in zip(smooth_detected.points, detected.points):
        np.testing.assert_array_equal(a, b)
    expected = smoothed_contours(refined, 9)
    for a, b in zip(smooth.points, expected.points):
        np.testing.assert_array_equal(a, b)
    assert not all(np.array_equal(a, b) for a, b in zip(smooth.points, refined.points))

    # With noisy edges left out (D202), measured before the smoothing: the same regions go.
    noisy = find_contours(image, **OPTIONS, max_edge_noise_px=0.15)[1]
    both = find_contours(image, **OPTIONS, max_edge_noise_px=0.15, smooth_window=9)[1]
    assert both.left_out == noisy.left_out and len(both.points) == len(noisy.points) == 1

    # Upscaled, the window counts the points of the upscaled image (as many after the conversion back).
    big = find_contours(image, **OPTIONS, upscale=2)[1]
    big_smooth = find_contours(image, **OPTIONS, upscale=2, smooth_window=9)[1]
    np.testing.assert_array_equal(big_smooth.points[0], smoothed_contours(big, 18).points[0])


def test_the_window_reaches_the_extraction_only_when_on_and_the_run_says_so(tmp_path):
    """Off (0), the options are those of before, so that the store's keys stay the same (D193)."""
    s = Settings(pattern="contours", detection="otsu")
    assert "smooth_window" not in any_shape_options(s)
    assert any_shape_options(replace(s, smooth_window=9))["smooth_window"] == 9
    assert "smooth_window" not in any_shape_options(replace(s, smooth_window=9, pattern="contacts"))

    records = write_folder(tmp_path)
    _, text = run(tmp_path, records, replace(RUN, inner_from_design=False, smooth_window=9))
    assert "Smoothed contours: each refined point put on a cubic fitted to the 9 points around it" in text
