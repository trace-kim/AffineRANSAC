"""Pattern contours by detection canny (features.canny, D206; DRAC_Delta's Canny edges and Trace edges), on synthetic
images: they show that the code finds and places the edges as intended, nothing about the real images."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from affine_ransac.analysis import Settings, any_shape_options, check_settings
from affine_ransac.features.canny import canny_edges, edge_contours
from affine_ransac.pipeline import find_contours
from affine_ransac.release.contour_dialog import diagnose, summary
from test_noisy_edges import shapes_image

CANNY = dict(detection="canny", detection_blur_px=2.0, refinement="none")


def blurred_radius(radius=20.3, blur=2.0, rendered=0.8) -> float:
    """Where the gradient of a disc blurred by a Gaussian (sigma² the sum of the blurs') peaks: sigma² / 2R inside
    its edge, for any locator of the steepest change."""
    return radius - (blur ** 2 + rendered ** 2) / (2 * radius)


def disc_image(radius=20.3, centre=(64.4, 60.7), size=(128, 140), noise=0.0) -> np.ndarray:
    """A dark disc (60) on a bright background (160), rendered at 8 x 8 points per pixel, blurred a little."""
    fine = 8
    y = ((np.arange(size[0] * fine) + 0.5) / fine - 0.5)[:, None]
    x = ((np.arange(size[1] * fine) + 0.5) / fine - 0.5)[None, :]
    grey = np.where(np.hypot(x - centre[0], y - centre[1]) < radius, 60.0, 160.0).astype(np.float32)
    image = cv2.GaussianBlur(cv2.resize(grey, size[::-1], interpolation=cv2.INTER_AREA), (0, 0), 0.8)
    image = image + np.random.default_rng(0).normal(0, noise, size)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def test_a_disc_gives_one_closed_contour_on_its_edge_facing_out():
    """Devernay's points within 0.05 px of where the blurred disc's gradient peaks, scattered by under 0.1 px; the
    normals face the brighter side, out of the dark disc; the line is a region of its own; no threshold."""
    image = disc_image()
    edges, high = canny_edges(image, 2.0)
    assert high > 0 and edges.any()
    contours = edge_contours(edges, image, 10, 3, 2.0)
    assert len(contours.points) == 1 and contours.closed.all() and contours.region.tolist() == [1]
    radius = np.hypot(*(contours.points[0] - [64.4, 60.7]).T)
    assert abs(radius.mean() - blurred_radius()) < 0.05 and radius.std() < 0.1
    outward = (contours.points[0] - [64.4, 60.7]) / radius[:, None]
    assert ((contours.normals[0] * outward).sum(axis=1) > 0.9).all()
    assert np.isnan(contours.threshold) and contours.left_out == {"short": 0}


def test_find_contours_with_canny_needs_no_refinement_and_scales_with_upscale():
    """Refinement none: the detected contours are the result; upscaled twice, the same edge in the image's pixels;
    refinement mid-level or threshold, or inner contours only, refused (no regions, no grey level)."""
    image = disc_image()
    detected, refined = find_contours(image, **CANNY)
    assert refined is detected and len(refined.points) == 1
    big = find_contours(image, **CANNY, upscale=2)[1]
    radius = np.hypot(*(big.points[0] - [64.4, 60.7]).T)
    assert abs(radius.mean() - blurred_radius()) < 0.05
    steepest = find_contours(image, **dict(CANNY, refinement="steepest gradient"))[1]  # its own blur, 1 px
    assert abs(np.hypot(*(steepest.points[0] - [64.4, 60.7]).T).mean() - blurred_radius(blur=1.0)) < 0.05
    for wrong in (dict(refinement="mid-level"), dict(refinement="threshold"), dict(inner_only=True)):
        with pytest.raises(ValueError, match="canny"):
            find_contours(image, **dict(CANNY, **wrong))


def test_short_lines_are_left_out_and_each_line_has_its_own_edge_noise():
    """On the shapes of the noisy-edge tests: a line per edge, the short ones counted; the edge-noise limit leaves
    out lines one by one (each a region of its own)."""
    image = shapes_image()
    lines = find_contours(image, **CANNY, min_length_px=10)[1]
    assert len(lines.points) >= 3 and sorted(lines.region.tolist()) == list(range(1, len(lines.points) + 1))
    fewer = find_contours(image, **CANNY, min_length_px=200)[1]
    assert len(fewer.points) < len(lines.points) and fewer.left_out["short"] > lines.left_out["short"]
    quiet = find_contours(image, **CANNY, max_edge_noise_px=0.15)[1]
    assert 0 < len(quiet.points) < len(lines.points)
    assert quiet.left_out["noisy edge"] == len(lines.points) - len(quiet.points)


def test_canny_goes_with_pattern_contours_only_and_its_options_reach_the_extraction_only_with_it():
    s = Settings(pattern="contours", **CANNY)
    check_settings(s, "images")
    for wrong, name in ((dict(pattern="contacts"), "pattern"), (dict(refinement="mid-level"), "refinement"),
                        (dict(canny_low_ratio=0.0), "canny_low_ratio"), (dict(min_length_px=1), "min_length_px")):
        with pytest.raises(ValueError, match=name):
            check_settings(replace(s, **wrong), "images")
    assert any_shape_options(s)["canny_high"] == 0.0 and any_shape_options(s)["min_length_px"] == 10
    otsu = replace(s, detection="otsu", refinement="mid-level")
    assert not {"canny_high", "canny_low_ratio", "min_length_px"} & set(any_shape_options(otsu))
    assert "inner_only" not in any_shape_options(replace(s, inner_contours=True))  # no regions


def test_the_diagnosis_window_shows_the_edge_pixels_and_the_gradient_threshold():
    s = Settings(pattern="contours", **CANNY)
    image = disc_image()
    d = diagnose(image, s)
    edges, high = canny_edges(image, 2.0)
    np.testing.assert_array_equal(d.mask, edges)
    assert summary(d, s).startswith(f"<b>1 contours found</b>: 1 closed, 0 open, ending at the image border "
                                    f"(canny, edges steeper than {high:.1f} grey levels per pixel)")
