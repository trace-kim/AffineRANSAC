"""Patterns measured wherever the image frames fall (contour_units; docs/notes/2026-12-17-patterns-across-images-plan.md)
on synthetic edge points: what the code does, nothing about the real images."""

import klayout.db as kdb
import numpy as np

from dataclasses import fields, replace

from affine_ransac import contour_units
from affine_ransac.contour_design import FRAME_PX, design_edges, design_offsets, placed_clips
from affine_ransac.contour_units import (PIECE, TOGETHER, WHOLE, design_units, joined_outlines, measured_units,
                                         unit_observations)
from affine_ransac.io.design import drawn_shapes
from affine_ransac.pipeline import tile_neighbours
from test_contour_design import circle, sem_points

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
    xy = clip.points.xy
    hole, blob = np.hypot(xy[:, 0] - 150, xy[:, 1] + 100) < 11, np.abs(xy[:, 1]) <= 20.5
    top, bottom = np.abs(xy[:, 1] - 140) < 0.5, np.abs(xy[:, 1] - 100) < 0.5
    assert len(np.unique(clip.stretch[hole])) == 1 and not clip.end[hole].any()
    assert len(np.unique(clip.stretch[blob])) == 1 and clip.end[blob].sum() == 2
    assert len(np.unique(clip.stretch[top])) == 1 and len(np.unique(clip.stretch[bottom])) == 1
    assert clip.stretch[top][0] != clip.stretch[bottom][0] and clip.end[top | bottom].sum() == 4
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


LINE = [rectangle(-150.0, -180.0, -130.0, 60.0)]  # inside the left image, short ends: across only
PIECE_NM = 40.0


def units_of(shapes, corrections=np.zeros((2, 2))):
    found = joined(clips_of(shapes), corrections)
    return found, design_units(found, FOV, PIECE_NM)


def unit_at(units, x, y) -> int:
    return int(np.argmin(np.hypot(units.place[:, 0] - x, units.place[:, 1] - y)))


def test_whole_patterns_are_one_unit_long_ones_pieces_and_the_sides_of_a_line_leaving_the_area_go_together():
    found, units = units_of([HOLE, BLOB, LINE, BAR])
    xy = found.clips.points.xy
    hole, blob = unit_at(units, 150, -100), unit_at(units, 150, 0)
    assert units.kind[hole] == units.kind[blob] == WHOLE  # the blob on the seam too, whole once joined
    on_blob = (np.abs(xy[:, 1]) <= 20.5) & (xy[:, 0] > 60)
    assert np.allclose(units.place[blob], (150, 0), atol=0.6) and (units.of_point[on_blob] == blob).all()
    assert (units.kind == WHOLE).sum() == 2
    on_line = (xy[:, 0] > -151) & (xy[:, 0] < -129) & (xy[:, 1] < 61)
    line = np.unique(units.of_point[on_line])
    assert len(line) >= 240 / PIECE_NM and (units.kind[line] == PIECE).all()
    for u in line:  # each piece holds both sides of the line, and is at most piece_nm long
        mine = xy[units.of_point == u]
        assert np.ptp(mine[:, 0]) > 19 and np.ptp(mine[:, 1]) <= PIECE_NM + 1e-9
    on_bar = (xy[:, 1] > 99) & (xy[:, 1] < 141)
    bar = np.unique(units.of_point[on_bar])
    assert (units.kind[bar] == TOGETHER).all() and (bar >= 0).all()  # its two sides, two outlines, put together
    for u in bar:
        mine = xy[units.of_point == u]
        assert np.ptp(mine[:, 1]) > 39 and np.ptp(mine[:, 0]) <= PIECE_NM + 1e-9
    assert units.long == 3 and units.one_way == 0  # the line, and the bar's two sides


def test_every_edge_counts_once_or_the_seam_blob_would_not_face_both_ways():
    """Counted twice where both clips draw it, the blob's sides outweigh its ends (40 nm against 508 nm of sides,
    under WELL_MEASURED): it would not be measured along its length."""
    found, units = units_of([BLOB])
    assert units.kind.tolist() == [WHOLE]
    twice = design_units(replace(found, held=np.ones_like(found.held)), FOV, PIECE_NM)
    assert WHOLE not in twice.kind.tolist()


def test_a_lone_straight_edge_is_not_measured_and_a_pad_wider_than_one_image_not_across_its_width():
    """A pad that only its right side shows (the rest beyond both clips) is one straight edge: not measured. A pad
    660 nm wide, wider than one image: its left and right sides are never measured together, so no unit of it
    measures x."""
    _, units = units_of([[rectangle(-260.0, -260.0, -170.0, 260.0)]])
    assert len(units.kind) == 0 and units.one_way >= 1
    found, units = units_of([[rectangle(-180.0, -150.0, 480.0, 150.0)]])
    assert len(units.kind) and WHOLE not in units.kind.tolist()
    xy = found.clips.points.xy
    for u in range(len(units.kind)):
        assert np.ptp(xy[units.of_point == u, 0]) <= 400  # no unit spans more than one image


def measured(shapes, moves, offsets=np.zeros((2, 2)), bias=1.5):
    """Every pattern moved its own way (moves, nm), each image's contours its edges bias nm out, both images at their
    stage positions: the units and their fits."""
    found, units = units_of(shapes)
    moved = [[ring + d for ring in rings] for rings, d in zip(shapes, moves)]
    sem = [sem_points(moved, c, c, bias=bias, seed=k) for k, c in enumerate(CENTRES)]
    return units, measured_units(sem, found, units, np.zeros((2, 2)), offsets, tile_neighbours(CENTRES, FOVS), 10.0,
                                 FRAME_PX * PIXEL)


def test_every_pattern_is_measured_its_own_way_the_lines_across_only_never_zero_along():
    moves = np.array([[1.0, -0.5], [-0.8, 0.6], [0.7, 0.3], [0.4, -0.9]])  # hole, blob, line, bar
    units, fits = measured([HOLE, BLOB, LINE, BAR], moves)
    hole, blob = unit_at(units, 150, -100), unit_at(units, 150, 0)
    assert fits.directions[hole] == fits.directions[blob] == 2
    assert np.allclose(fits.shift[[hole, blob]], moves[:2], atol=0.05)
    assert fits.images[hole] == fits.images[blob] == 2  # each from both images
    line = units.kind == PIECE
    assert (fits.directions[line] == 1).all() and np.isnan(fits.shift[line]).all()
    assert np.allclose(fits.across[line], (1, 0), atol=1e-9) and np.allclose(fits.shift_across[line], 0.7, atol=0.08)
    bar = units.kind == TOGETHER
    assert (fits.directions[bar] == 1).all() and np.allclose(fits.across[bar], (0, 1), atol=1e-9)
    assert np.allclose(fits.shift_across[bar], -0.9, atol=0.08)  # pieces of ~150 points, noise 0.2 nm
    measured_ = fits.directions > 0
    assert np.allclose(fits.growth[measured_], 1.5, atol=0.08) and (fits.rms_nm[measured_] < 0.3).all()
    assert (fits.missing == 0).all() and (fits.on_design == fits.edge_points).all()
    # the calibration's points: every unit measured, one observation per image that saw it; one measured one way only
    # moved along that way alone (D217)
    points = unit_observations(fits, np.zeros((2, 2)), np.zeros((2, 2)), {})
    both = np.isnan(points.unit_across[:, 0])
    assert both.sum() == 2 and np.allclose(points.sem_nm[both] - points.design_nm[both], moves[:2], atol=0.05)
    assert [len(points.members[k]) for k in np.flatnonzero(both)] == [2, 2]
    assert len(points.sem_nm) == (fits.directions > 0).sum() == len(points.members)
    move = points.sem_nm[~both] - points.design_nm[~both]
    assert np.allclose(move, points.unit_across[~both] * fits.shift_across[fits.directions == 1, None])
    assert len(points.across) == len(points.observations.tile) == sum(len(p) for p in points.sem_points)


def test_the_units_measure_the_same_however_many_are_done_at_the_same_time(monkeypatch):
    moves = np.array([[1.0, -0.5], [-0.8, 0.6], [0.7, 0.3], [0.4, -0.9]])
    _, together = measured([HOLE, BLOB, LINE, BAR], moves)
    monkeypatch.setattr(contour_units, "FIT_CHUNK", 1)       # every unit fitted on its own
    monkeypatch.setattr(contour_units, "IMAGES_AT_ONCE", 1)  # and every image paired on its own
    _, alone = measured([HOLE, BLOB, LINE, BAR], moves)
    for field in fields(together):
        assert np.array_equal(getattr(alone, field.name), getattr(together, field.name), equal_nan=True), field.name


def test_the_pairs_found_when_the_images_were_placed_all_at_once_are_taken_for_the_measurement():
    """D223: not looked for again, let go of once used; the units measure what they do with the pairs of a tree."""
    shapes, zero, neighbours = [HOLE, BLOB, LINE, BAR], np.zeros((2, 2)), tile_neighbours(CENTRES, FOVS)
    found, units = units_of(shapes)
    sem = [sem_points(shapes, c, c, seed=k) for k, c in enumerate(CENTRES)]
    placed = design_offsets(sem, clips_of(shapes), zero, zero, CENTRES, FOVS, neighbours, 30.0, 10.0, PIXEL,
                            at_once=True)
    given = (sem, found, units, zero, placed.offsets, neighbours, 10.0, FRAME_PX * PIXEL)
    by_tree = measured_units(*given)
    assert sorted(placed.partners) == [0, 1]
    fits = measured_units(*given, partners=placed.partners)
    assert placed.partners == {} and np.array_equal(fits.directions, by_tree.directions)
    assert np.abs(fits.pairs - by_tree.pairs).max() <= 2 and np.array_equal(fits.edge_points, by_tree.edge_points)
    for name in ("shift", "shift_across", "growth", "rms_nm"):
        assert np.allclose(getattr(fits, name), getattr(by_tree, name), atol=0.005, equal_nan=True), name


def test_an_image_not_placed_gives_no_pair_and_a_pattern_without_a_contour_is_missing():
    moves = np.zeros((2, 2))
    units, fits = measured([HOLE, BLOB], moves, offsets=np.array([[0.0, 0.0], [np.nan, np.nan]]))
    assert fits.edge_points[1] == 0 and (fits.images == 1).all()
    # the blob seen by the left image alone: its right end beyond that image, so measured up and down only
    assert fits.directions[unit_at(units, 150, -100)] == 2 and fits.directions[unit_at(units, 150, 0)] == 1
    hole = [circle(-100.0, 100.0)]  # drawn, not in the image
    found, units = units_of([HOLE, hole])
    sem = [sem_points([HOLE], c, c, seed=k) for k, c in enumerate(CENTRES)]
    fits = measured_units(sem, found, units, np.zeros((2, 2)), np.zeros((2, 2)), tile_neighbours(CENTRES, FOVS),
                          10.0, FRAME_PX * PIXEL)
    assert fits.missing.tolist() == [1, 0] and fits.pairs[unit_at(units, -100, 100)] == 0


def test_rounded_corners_can_be_left_out():
    """A square whose contour is rounded at its corners (radius 14 nm, its edges 1.5 nm out elsewhere): its growth is
    pulled in by the corners unless corner_margin_nm leaves them out."""
    square = [rectangle(-80.0, -30.0, -20.0, 30.0)]
    angle = np.linspace(0, np.pi / 2, 16)
    arc = 14 * np.column_stack([np.cos(angle), np.sin(angle)])
    rounded = np.concatenate([np.array(corner) + arc @ np.array([[c, 0], [0, s]]).T
                              for corner, c, s in (((-32.5, 17.5), 1, 1), ((-67.5, 17.5), -1, 1),
                                                   ((-67.5, -17.5), -1, -1), ((-32.5, -17.5), 1, -1))])
    rounded = rounded[np.argsort(np.arctan2(rounded[:, 1], rounded[:, 0] + 50))]  # anticlockwise round the centre
    found, units = units_of([square])
    sem = [sem_points([[rounded]], c, c, bias=0.0, seed=k) for k, c in enumerate(CENTRES)]
    grown = [measured_units(sem, found, units, np.zeros((2, 2)), np.zeros((2, 2)), tile_neighbours(CENTRES, FOVS),
                            10.0, FRAME_PX * PIXEL, corner_margin_nm=margin) for margin in (0.0, 16.0)]
    assert grown[0].growth[0] < 1.46 and abs(grown[1].growth[0] - 1.5) < 0.02 and grown[1].near_corner[0] > 0
