"""Patterns measured wherever the image frames fall (contour_units; docs/notes/2026-12-17-patterns-across-images-plan.md)
on synthetic edge points: what the code does, nothing about the real images."""

import klayout.db as kdb
import numpy as np

from affine_ransac.contour_design import FRAME_PX, design_edges, placed_clips
from affine_ransac.contour_units import joined_outlines
from affine_ransac.io.design import drawn_shapes
from affine_ransac.pipeline import tile_neighbours
from test_contour_design import circle

PIXEL, FOV = 1.0, np.array([400.0, 400.0])
CENTRES = np.array([[0.0, 0.0], [300.0, 0.0]])  # two images, 100 nm overlap (x 100 to 200)
FOVS = np.tile(FOV, (2, 1))


def rectangle(x0, y0, x1, y1) -> np.ndarray:
    """An anticlockwise ring."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


HOLE = [circle(150.0, -100.0)]                 # whole in both clips, in the overlap
BLOB = [rectangle(70.0, -20.0, 230.0, 20.0)]   # on the seam, cut by both clips' frames
BAR = [rectangle(-250.0, 100.0, 550.0, 140.0)]  # leaves the area on both sides
SHAPES = [HOLE, BLOB, BAR]


def clips_of(shapes, centres=CENTRES) -> list:
    return [design_edges([[ring - c for ring in rings] for rings in shapes], FOV, PIXEL) for c in centres]


def joined(clips, corrections=np.zeros((2, 2)), radius=5.0):
    return joined_outlines(placed_clips(clips, corrections, CENTRES, FOVS), tile_neighbours(CENTRES, FOVS), radius,
                           FRAME_PX * PIXEL)


def test_a_whole_outline_is_one_stretch_and_one_the_frame_cuts_one_per_run_through_its_first_point():
    """In the left clip: the hole whole (one stretch, no end); the blob cut on its right (its kept points run through
    its first point: one stretch, two ends); the bar cut on both sides (its top and its bottom, two stretches)."""
    clip = clips_of(SHAPES)[0]
    hole, blob, bar = (clip.outline == r for r in range(3))
    assert len(np.unique(clip.stretch[hole])) == 1 and not clip.end[hole].any()
    assert len(np.unique(clip.stretch[blob])) == 1 and clip.end[blob].sum() == 2
    assert len(np.unique(clip.stretch[bar])) == 2 and clip.end[bar].sum() == 4
    top = clip.points.xy[bar, 1] > 0 + 120 - 0.1
    assert len(np.unique(clip.stretch[bar][top])) == 1 and len(np.unique(clip.stretch[bar][~top])) == 1
    assert len(np.unique(clip.stretch)) == 4 and clip.stretch.max() == 3


def test_a_clip_that_draws_the_area_around_the_patterns_gives_the_same_stretches():
    """The field less the shapes: one outline round all of them (along the frame, left out) with notches where the
    frame cuts a pattern, the whole ones its holes. The same stretches and points as the drawn shapes give."""
    layout = kdb.Layout()
    layout.dbu = 0.0001  # 0.1 nm
    top = layout.create_cell("TOP")
    shapes = kdb.Region()
    for ring in (BLOB[0], BAR[0], rectangle(-50.0, -150.0, -20.0, -120.0)):
        shapes.insert(kdb.Polygon([kdb.Point(round(x * 10), round(y * 10)) for x, y in ring]))
    field = kdb.Region(kdb.Box(-2000, -2000, 2000, 2000))
    for name, region in (("drawn", shapes & field), ("around", field - shapes)):
        top.shapes(layout.layer(1 if name == "drawn" else 2, 0)).insert(region)
    drawn, around = (design_edges(drawn_shapes(layout, layer, 0), FOV, PIXEL) for layer in (1, 2))
    assert len(np.unique(drawn.stretch)) == len(np.unique(around.stretch)) == 4
    assert drawn.end.sum() == around.end.sum() == 6
    order = [np.lexsort(edges.points.xy.T) for edges in (drawn, around)]
    assert np.allclose(drawn.points.xy[order[0]], around.points.xy[order[1]], atol=1e-6)
    assert np.allclose(drawn.points.normals[order[0]], -around.points.normals[order[1]], atol=1e-9)


def test_the_outlines_are_joined_across_the_clips_every_edge_drawn_twice_held_by_two():
    found = joined(clips_of(SHAPES))
    xy = found.clips.points.xy
    hole = np.hypot(xy[:, 0] - 150, xy[:, 1] + 100) < 11
    blob = (np.abs(xy[:, 1]) <= 20.5) & (xy[:, 0] > 60) & (xy[:, 0] < 240)
    bar_top, bar_bottom = np.abs(xy[:, 1] - 140) < 0.5, np.abs(xy[:, 1] - 100) < 0.5
    for part in (hole, blob, bar_top, bar_bottom):  # each one outline, from both clips
        assert len(np.unique(found.outline[part])) == 1
    assert len(np.unique(found.outline)) == 4  # the bar's two sides stay two outlines
    assert len(np.unique(found.outline[hole | blob | bar_top | bar_bottom])) == 4
    assert (found.held[hole] == 2).all()  # in the overlap: two clips draw every edge of the hole
    # both clips draw x 103 to 197 (each stops FRAME_PX inside its field); a point finds a partner up to 5 nm away
    in_overlap, outside = (xy[:, 0] > 103) & (xy[:, 0] < 197), (xy[:, 0] < 98) | (xy[:, 0] > 202)
    assert (found.held[blob & in_overlap] == 2).all() and (found.held[blob & outside] == 1).all()
    assert found.stretches == 2 + 2 + 4 and found.cut == 6 and found.going_on == 6 and found.unjoined == 0
    assert np.abs(found.apart).max() < 0.5  # the same edge, sampled apart along it


def test_clips_that_do_not_agree_are_not_joined_and_a_missing_clip_ends_the_patterns_at_its_neighbours_frame():
    """The right clip stitched 6 nm off in y with group_radius_nm 5: nothing joins; every cut stretch ends inside the
    other's field. Without the right clip, the left one's cut stretches end where no other clip reaches."""
    off = joined(clips_of(SHAPES), np.array([[0.0, 0.0], [0.0, 6.0]]))
    assert off.going_on == 0 and off.unjoined == off.cut == 6
    assert len(np.unique(off.outline)) == 7  # the hole's two outlines still join: along a curve, a point 6 nm off
                                             # faces the same way within the tree's reach (about 30 degrees)
    clips = clips_of(SHAPES)
    alone = joined([clips[0], None])
    assert alone.stretches == 4 and alone.cut == 3 and alone.going_on == 0 and alone.unjoined == 0
    assert (alone.held == 1).all() and len(alone.apart) == 0
    not_stitched = joined(clips, np.array([[0.0, 0.0], [np.nan, np.nan]]))
    assert not_stitched.stretches == 4 and not_stitched.unjoined == 0
