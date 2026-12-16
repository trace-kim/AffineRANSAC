"""Regions left out for their noisy edges (features.contours.edge_noise, without_noisy_edges; pattern contours'
max_edge_noise_px, D202), on synthetic contours and images: they show that the code measures and leaves out what it
should, nothing about the real images."""

from dataclasses import replace

import cv2
import numpy as np

from affine_ransac.analysis import Settings, any_shape_options, saved_settings
from affine_ransac.features.contours import across_edge, edge_noise
from affine_ransac.pipeline import find_contours
from test_release_design_side import RUN, run, write_folder

SHAPE = (120, 260)  # rows, columns
OPTIONS = dict(detection="otsu", dark_contacts=True, min_area_px=5)


def circle(radius=40.0, spacing=1.0, noise=0.0, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """Points about `spacing` apart on a circle, each moved `noise` (sigma) along its outward normal; the normals."""
    angle = np.linspace(0, 2 * np.pi, int(round(2 * np.pi * radius / spacing)), endpoint=False)
    normals = np.column_stack([np.cos(angle), np.sin(angle)])
    across = np.random.default_rng(seed).normal(0, noise, len(angle))
    return (radius + across)[:, None] * normals + 100.0, normals


def test_a_smooth_edge_has_almost_no_noise_and_a_rough_one_its_scatter():
    """Each point against the mean of its 2 × 3 neighbours and itself: independent scatter sigma reads as
    sigma √(6/7); the bend of the circle is taken out with the contour's median."""
    span = 3
    smooth, normals = circle()
    rough = circle(noise=0.5)[0]
    contours = type("C", (), {})()  # only what edge_noise reads
    contours.points, contours.normals = [smooth, rough], [normals, normals]
    contours.closed, contours.region = np.array([True, True]), np.array([1, 2])
    noise = edge_noise(contours, span)
    assert noise[0] < 0.01
    assert abs(noise[1] - 0.5 * np.sqrt(6 / 7)) < 0.06


def test_an_open_contour_counts_only_points_with_neighbours_on_both_sides():
    x = np.arange(20.0)
    points, normals = np.column_stack([x, np.zeros(20)]), np.tile([0.0, 1.0], (20, 1))
    assert len(across_edge(points, normals, closed=False, span=3)) == 14
    assert len(across_edge(points, normals, closed=True, span=3)) == 20
    assert len(across_edge(points[:6], normals[:6], closed=True, span=3)) == 0  # fewer than 7 points: none


def shapes_image(seed=0) -> np.ndarray:
    """Dark regions (60) on a bright background (160): a disc with a smooth edge, a blob and a bar cut by the right
    image edge whose edges jump up to a few pixels from one pixel to the next; blurred, with noise."""
    fine = 4
    y = ((np.arange(SHAPE[0] * fine) + 0.5) / fine - 0.5)[:, None]
    x = ((np.arange(SHAPE[1] * fine) + 0.5) / fine - 0.5)[None, :]
    bumps = np.random.default_rng(seed).normal(0, 1.5, 400)  # px, one per pixel along the edges
    angle = np.arctan2(y - 60, x - 130)
    blob = np.hypot(x - 130, y - 60) < 22 + bumps[((angle + np.pi) / (2 * np.pi) * 138).astype(int) % 138]
    bar = (x > 200) & (np.abs(y - 60) < 15 + bumps[200 + x.astype(int) % 200])
    disc = np.hypot(x - 50, y - 60) < 22
    grey = np.where(disc | blob | bar, 60.0, 160.0).astype(np.float32)
    image = cv2.resize(grey, (SHAPE[1], SHAPE[0]), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (0, 0), 0.7) + np.random.default_rng(seed + 1).normal(0, 3.0, SHAPE)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


LIMIT = 0.15  # px: on shapes_image the disc's edge noise is about 0.03 px, the blob's and the bar's above 0.3


def test_the_regions_with_noisy_edges_are_left_out_with_all_their_contours():
    """The blob (closed) and the bar (an open contour, ending at the image border) go, the disc stays, in both the
    detected and the refined contours; the contours left out come with them, with their noise."""
    image = shapes_image()
    refined_all = find_contours(image, **OPTIONS)[1]
    assert len(refined_all.points) == 3 and "noisy edge" not in refined_all.left_out  # the disc, the blob, the bar
    assert refined_all.edge_noise is None and refined_all.noisy is None
    detected, refined = find_contours(image, **OPTIONS, max_edge_noise_px=LIMIT)
    assert refined.left_out["noisy edge"] == 2 and detected.left_out == refined.left_out
    for kept in (detected, refined):
        assert len(kept.points) == 1 and kept.closed.all()
        np.testing.assert_allclose(kept.points[0].mean(axis=0), [50, 60], atol=0.5)  # the disc
    assert refined.edge_noise[0] < LIMIT and (refined.noisy.edge_noise > LIMIT).all()
    assert len(refined.noisy.points) == 2 and (~refined.noisy.closed).sum() == 1
    np.testing.assert_array_equal(refined.points[0], refined_all.points[0])  # kept as they were


def test_upscaled_the_noise_is_in_the_image_pixels_and_the_same_regions_go():
    native = find_contours(shapes_image(), **OPTIONS, max_edge_noise_px=LIMIT)[1]
    upscaled = find_contours(shapes_image(), **OPTIONS, upscale=2, max_edge_noise_px=LIMIT)[1]
    assert upscaled.left_out == native.left_out and len(upscaled.points) == 1
    np.testing.assert_allclose(upscaled.noisy.edge_noise, native.noisy.edge_noise, rtol=0.2)


def test_the_limit_reaches_the_extraction_only_when_on():
    """Off (0), the options are those of before, so that the store's keys stay the same (D193)."""
    s = Settings(pattern="contours", detection="otsu", max_edge_noise_px=0.0)
    assert "max_edge_noise_px" not in any_shape_options(s)
    assert any_shape_options(replace(s, max_edge_noise_px=0.4))["max_edge_noise_px"] == 0.4
    assert "max_edge_noise_px" not in any_shape_options(replace(s, max_edge_noise_px=0.4, pattern="contacts"))


def test_the_limit_is_on_at_0_35_by_default_and_runs_saved_without_it_read_as_off():
    """D212: the user's default; a run saved before the setting existed did not leave any region out."""
    assert Settings().max_edge_noise_px == 0.35
    assert saved_settings({}).max_edge_noise_px == 0.0
    assert saved_settings({"max_edge_noise_px": 0.5}).max_edge_noise_px == 0.5


def test_the_run_says_how_many_regions_it_left_out_and_which_images_it_emptied(tmp_path):
    records = write_folder(tmp_path)
    s = replace(RUN, inner_from_design=False)
    _, text = run(tmp_path, records, replace(s, max_edge_noise_px=100.0))
    assert "Noisy edges: a region whose refined edge points scatter across the edge by more than 100 px" in text
    assert "Noisy edges: 0 region(s) left out, in 0 of 4 images" in text
    assert not [line for line in text.splitlines() if "!!" in line and "noisy" in line]  # (both sides of every band
    # kept: the design comparison names the images whose outer contours lie on no design edge, D207)
    _, text = run(tmp_path, records, replace(s, max_edge_noise_px=0.001))  # every region
    assert "!! 4 image(s) left without a contour by the noisy-edge limit: ['T0', 'T1', 'T2', 'T3']" in text
