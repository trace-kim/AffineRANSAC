"""Inner contours only, from the image alone (detect_contours(inner_only), D200), on synthetic band images: they show
that the code keeps the regions it should, nothing about the real images."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from affine_ransac.analysis import Settings, any_shape_options
from affine_ransac.pipeline import find_contours
from test_design_side import CLOSED, OPTIONS, band_image, pattern, pixels_in


def inside_share(contours) -> np.ndarray:
    """Per contour, the share of its points whose pixel lies in a pattern of band_image."""
    return np.array([pixels_in(points, pattern).mean() for points in contours.points])


def test_every_pattern_keeps_its_inner_contour_and_the_background_none():
    """The background, around the holes and the L, gives no contour: neither the outer contours round the patterns
    nor its pieces along the bars cut by the image edge. Each pattern keeps its inner contour, the cut bars their open
    one. The background fenced in on all sides by the touching bands of four holes surrounds no pattern: it is kept
    like a pattern (the known limit)."""
    both = find_contours(band_image(), **OPTIONS)[0]
    inner = find_contours(band_image(), **OPTIONS, inner_only=True)[0]
    assert inner.left_out == {"small": 0, "large": 0, "around others": 1} and "around others" not in both.left_out
    share = inside_share(inner)
    assert (~inner.closed).sum() == 2 and (share[~inner.closed] > 0.9).all()  # the bars' insides only
    assert (share[inner.closed] > 0.9).sum() == CLOSED                        # every hole and the L
    fenced = inner.points[0][:0]
    for points, closed, part in zip(inner.points, inner.closed, share):
        if closed and part < 0.1:  # between the holes (centres 40-100, 40-80 px), nowhere else
            fenced = np.vstack([fenced, points])
    assert len(fenced) and fenced[:, 0].min() > 40 and fenced[:, 0].max() < 100 and fenced[:, 1].max() < 80
    assert inner.closed.sum() == both.closed.sum() - 2  # the two outer contours round the patterns gone
    assert (~both.closed).sum() == 4                    # without the rule: the bars' outer sides too


def speck_image() -> np.ndarray:
    """A square pattern (darker, 40 px) with a bright speck in it, and a hole: a band 4 px wide on every edge."""
    y, x = np.mgrid[0:120, 0:160].astype(float)
    square = (np.abs(x - 50) < 20) & (np.abs(y - 60) < 20)
    hole = (x - 120) ** 2 + (y - 60) ** 2 < 10 ** 2
    shapes = square | hole
    near = np.where(shapes, cv2.distanceTransform(shapes.astype(np.uint8), cv2.DIST_L2, 5),
                    cv2.distanceTransform((~shapes).astype(np.uint8), cv2.DIST_L2, 5))  # to the shapes' edge
    grey = np.where(shapes, 60.0, 100.0)
    grey[near <= 2] = 220.0
    grey[57:64, 47:54] = 220.0  # the speck: a band in the square, around no region
    grey = cv2.GaussianBlur(grey, (0, 0), 1.0) + np.random.default_rng(1).normal(0, 3.0, grey.shape)
    return np.clip(np.round(grey), 0, 255).astype(np.uint8)


def test_a_speck_in_a_pattern_neither_drops_it_nor_gets_a_contour():
    both = find_contours(speck_image(), **OPTIONS)[0]
    inner = find_contours(speck_image(), **OPTIONS, inner_only=True)[0]
    assert both.closed.sum() == 5  # the two insides, the background's two holes, the speck's hole in the square
    assert inner.closed.all() and len(inner.points) == 2
    centres = sorted(np.round(points.mean(axis=0)).tolist() for points in inner.points)
    np.testing.assert_allclose(centres, [[50, 60], [120, 60]], atol=1.0)


def test_upscaled_and_refined_the_same_contours_are_kept():
    options = dict(OPTIONS, refinement="mid-level")
    native = find_contours(band_image(), **options, inner_only=True)[1]
    upscaled = find_contours(band_image(), **options, upscale=2, inner_only=True)[1]
    assert native.closed.tolist() == upscaled.closed.tolist() and native.left_out == upscaled.left_out


def test_with_detection_otsu_the_same_regions_are_kept():
    """D201: the rule needs no band detection. On this image Otsu's dark side is the band detection's mask, so the
    same contours are kept, the background left out."""
    band = find_contours(band_image(), **OPTIONS, inner_only=True)[0]
    otsu = find_contours(band_image(), **dict(OPTIONS, detection="otsu"), inner_only=True)[0]
    assert otsu.left_out == band.left_out == {"small": 0, "large": 0, "around others": 1}
    assert otsu.closed.tolist() == band.closed.tolist()
    assert (inside_share(otsu)[~otsu.closed] > 0.9).all() and (inside_share(otsu) > 0.9).sum() == CLOSED + 2


def test_the_option_reaches_the_extraction_only_when_on():
    """Off, the options are those of before, so that the store's keys stay the same (D193); on, with any detection
    (D201)."""
    s = Settings(pattern="contours", detection="band")
    assert "inner_only" not in any_shape_options(s)
    assert any_shape_options(replace(s, inner_contours=True))["inner_only"] is True
    assert any_shape_options(replace(s, inner_contours=True, detection="otsu"))["inner_only"] is True
    assert "inner_only" not in any_shape_options(replace(s, inner_contours=True, pattern="contacts"))
