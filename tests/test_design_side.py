"""The inner side of every white band, from the image's own design clip (features/design_side.py, D199), on synthetic
band images: they show that the code keeps the regions it should, nothing about the real images."""

import cv2
import klayout.db as kdb
import numpy as np
import pytest

from affine_ransac.features.design_side import design_shift, drawn_mask
from affine_ransac.io.design import drawn_shapes, load_layout
from affine_ransac.pipeline import find_contours

SHAPE = (200, 300)  # rows, columns
HOLES = [(40.0 + 20 * i, 40.0 + 20 * j) for i in range(4) for j in range(3)]  # centres, px
RADIUS = 8.0        # 20 px apart: bands 4 px wide touch between neighbours, leave background between four
BARS = [(180.0, 30.0, 330.0, 60.0), (200.0, 120.0, 230.0, 230.0)]  # x0, y0, x1, y1: cut by the right, bottom edge
ELL = [(130.0, 130.0), (170.0, 130.0), (170.0, 140.0), (140.0, 140.0), (140.0, 100.0), (130.0, 100.0)]  # an L
CLOSED = len(HOLES) + 1  # the holes and the L lie inside the image
OPTIONS = dict(detection="band", dark_contacts=True, min_area_px=5, refinement="none")


def in_holes(x, y):
    return np.any([(x - cx) ** 2 + (y - cy) ** 2 < RADIUS ** 2 for cx, cy in HOLES], axis=0)


def in_shapes(x, y):
    """The core/peri-like shapes: two bars cut by the image edge and an L inside it."""
    bars = np.any([(x > x0) & (x < x1) & (y > y0) & (y < y1) for x0, y0, x1, y1 in BARS], axis=0)
    ell = ((x > 130) & (x < 170) & (y > 130) & (y < 140)) | ((x > 130) & (x < 140) & (y > 100) & (y < 140))
    return bars | ell


def band_image(noise=3.0, seed=0) -> np.ndarray:
    """An SEM-like image (uint8): background grey 100, the holes darker (60), the other shapes the background's grey,
    a bright band (220) 4 px wide centred on every edge, none along the image's edges (the shapes go on there)."""
    fine = 4
    y = ((np.arange(SHAPE[0] * fine) + 0.5) / fine - 0.5)[:, None]
    x = ((np.arange(SHAPE[1] * fine) + 0.5) / fine - 0.5)[None, :]
    holes, shapes = in_holes(x, y), in_shapes(x, y)
    pattern = holes | shapes
    inside = cv2.distanceTransform(pattern.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((~pattern).astype(np.uint8), cv2.DIST_L2, 5)
    grey = np.where(holes, 60.0, 100.0)
    grey[np.where(pattern, inside, outside) < 2.0 * fine] = 220.0
    image = cv2.resize(grey.astype(np.float32), (SHAPE[1], SHAPE[0]), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (0, 0), 1.0) + np.random.default_rng(seed).normal(0, noise, SHAPE)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def disc(cx, cy, r=RADIUS, n=48) -> np.ndarray:
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(angle), cy + r * np.sin(angle)])


def box(x0, y0, x1, y1) -> np.ndarray:
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def clip_shapes(offset=(0.0, 0.0)) -> list:
    """The design as drawn shapes (rings, px), placed `offset` off the image."""
    rings = [disc(cx, cy) for cx, cy in HOLES] + [box(*b) for b in BARS] + [np.array(ELL)]
    return [[ring + offset] for ring in rings]


def reversed_clip(offset=(0.0, 0.0)) -> list:
    """The same design drawn the other way: the clip's field, with every shape a hole in it."""
    frame = box(-0.5, -0.5, SHAPE[1] - 0.5, SHAPE[0] - 0.5)
    holes = [disc(cx, cy) for cx, cy in HOLES] + [box(x0, y0, min(x1, SHAPE[1] - 0.5), min(y1, SHAPE[0] - 0.5))
                                                  for x0, y0, x1, y1 in BARS] + [np.array(ELL)]
    return [[frame + offset] + [hole + offset for hole in holes]]


def pixels_in(points: np.ndarray, inside) -> np.ndarray:
    """Whether each contour point's pixel lies in the pattern (inside(x, y) at the pixel centre)."""
    x, y = np.round(points).T
    return inside(x, y)


def pattern(x, y):
    return in_holes(x, y) | in_shapes(x, y)


def test_without_the_design_every_band_gives_two_contours_and_the_background_is_cut():
    """The problem: the background between four holes whose bands touch is a closed region of its own."""
    detected, _ = find_contours(band_image(), **OPTIONS)
    background = [c for c, whole in zip(detected.points, detected.closed) if whole and not pixels_in(c, pattern).any()]
    assert len(background) >= 6  # the pieces fenced in between the holes (3 x 2)
    assert detected.side is None


@pytest.mark.parametrize("clip", [clip_shapes, reversed_clip])
def test_the_clip_keeps_the_inside_of_every_pattern_also_cut_by_the_image_edge(clip):
    detected, refined = find_contours(band_image(), **OPTIONS, design_shapes=clip((-3.0, 2.0)), design_search_px=10)
    side = detected.side
    assert np.array_equal(side.shift_px, [3.0, -2.0])  # the clip moved back onto the bands
    assert side.reversed == (clip is reversed_clip) and side.on_band > 0.9
    assert int(detected.closed.sum()) == CLOSED  # the holes and the L; the background pieces left out
    assert int((~detected.closed).sum()) == len(BARS)  # each bar's inside: one open contour, ending at the edge
    for points in detected.points:
        assert pixels_in(points, pattern).all()
    assert detected.left_out["background"] == side.dropped >= 7  # the pieces and the background around
    for points in side.left_out.points:
        assert not pixels_in(points, pattern).any()
    assert side.votes == ((CLOSED, side.votes[1]) if clip is clip_shapes else (side.votes[0], CLOSED))
    assert refined.side is side and len(refined.points) == len(detected.points)


def test_refined_contours_keep_the_side_and_lie_inside_the_band():
    """With mid-level refinement each kept contour moves to its own edge, still on the pattern's side of the band."""
    _, refined = find_contours(band_image(), **{**OPTIONS, "refinement": "mid-level"}, design_shapes=clip_shapes(),
                               design_search_px=5)
    assert int(refined.closed.sum()) == CLOSED and int((~refined.closed).sum()) == len(BARS)
    holes = [p for p in refined.points if in_holes(*np.round(p.mean(axis=0)))]
    distance = [np.hypot(*(p - p.mean(axis=0)).T).mean() for p in holes]
    assert len(holes) == len(HOLES) and np.allclose(distance, RADIUS - 2.0, atol=0.5)  # the band's inner side


def test_upscaled_the_same_regions_are_kept_in_the_pixels_of_the_image():
    one, _ = find_contours(band_image(), **OPTIONS, design_shapes=clip_shapes((-3.0, 2.0)), design_search_px=10)
    two, _ = find_contours(band_image(), **OPTIONS, upscale=2, design_shapes=clip_shapes((-3.0, 2.0)),
                           design_search_px=10)
    assert np.array_equal(two.side.shift_px, one.side.shift_px)
    assert int(two.closed.sum()) == CLOSED and int((~two.closed).sum()) == len(BARS)
    for points in two.points:
        assert pixels_in(points, pattern).all()
    for points in two.side.left_out.points:  # in the image's pixels too
        assert not pixels_in(points, pattern).any()


def test_without_a_closed_region_the_drawn_shapes_are_taken_as_the_patterns():
    """An image whose shapes are all cut by its edge has no vote: the drawn shapes are the insides."""
    image = band_image()[:, 170:]  # only the two bars, both cut
    shapes = [[ring - (170.0, 0.0) for ring in rings] for rings in clip_shapes()[len(HOLES):len(HOLES) + 2]]
    detected, _ = find_contours(image, **OPTIONS, design_shapes=shapes, design_search_px=5)
    assert detected.side.votes == (0, 0) and not detected.side.reversed
    assert len(detected.points) >= len(BARS)
    for points in detected.points:
        assert pixels_in(points + (170.0, 0.0), pattern).all()


def test_a_clip_without_an_outline_cannot_be_placed_and_keeps_both_sides():
    both, _ = find_contours(band_image(), **OPTIONS)
    for shapes in ([], [[box(-10.0, -10.0, 400.0, 400.0)]]):  # nothing drawn; the whole field drawn
        detected, _ = find_contours(band_image(), **OPTIONS, design_shapes=shapes, design_search_px=5)
        assert len(detected.points) == len(both.points) and np.isnan(detected.side.on_band)
        assert detected.side.dropped == 0 and len(detected.side.left_out.points) == 0


def test_the_shift_is_the_smallest_of_those_fitting_equally():
    """A repeating pattern fits at every pitch: the shift nearest the stage position is taken."""
    rows, cols = 100, 100
    band = np.zeros((rows, cols), np.float32)
    drawn = np.zeros((rows, cols), np.uint8)
    for x in range(10, 90, 20):
        band[:, x] = 1  # a vertical edge every 20 px
        drawn[:, x:x + 10] = 1
    shift, on_band = design_shift(band, drawn, 30)
    assert np.array_equal(shift, [0.0, 0.0]) and on_band > 0.4  # one edge of each stripe on a band


def test_the_design_needs_detection_band():
    with pytest.raises(ValueError, match="band"):
        find_contours(band_image(), **{**OPTIONS, "detection": "otsu"}, design_shapes=clip_shapes())


def test_drawn_shapes_keep_the_holes_of_the_merged_shapes(tmp_path):
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    ring = kdb.Region(kdb.Box(0, 0, 100, 100)) - kdb.Region(kdb.Box(30, 30, 70, 70))
    top.shapes(layout.layer(1, 0)).insert(ring)
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(100, 0, 150, 50))  # touches the ring: merged with it
    layout.write(str(tmp_path / "clip.oas"))
    shapes = drawn_shapes(load_layout(tmp_path / "clip.oas"), 1, 0)
    assert len(shapes) == 1 and len(shapes[0]) == 2  # one shape: its outline and its hole
    mask = drawn_mask([[ring / 2 for ring in shapes[0]]], (60, 80))  # 2 nm per pixel
    assert mask[25, 25] == 0 and mask[5, 5] == 1 and mask[10, 60] == 1  # the hole empty, the merged box drawn
    assert drawn_shapes(load_layout(tmp_path / "clip.oas"), 2, 0) == []  # a blank clip
