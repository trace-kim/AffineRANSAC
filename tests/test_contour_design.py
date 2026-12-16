"""Contours compared with the design (contour_design, D207) on synthetic edge points: what the code does, nothing
about the real images."""

import numpy as np

from affine_ransac.contour_design import best_offset, clip_tone, design_edges, design_offsets, outline_fits
from affine_ransac.contour_stitching import EdgePoints
from affine_ransac.pipeline import tile_neighbours

PIXEL, FOV = 1.0, np.array([400.0, 400.0])
PITCH, RADIUS = 40.0, 10.0


def circle(cx, cy, radius=RADIUS, clockwise=False):
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False) * (-1 if clockwise else 1)
    return np.column_stack([cx + radius * np.cos(angle), cy + radius * np.sin(angle)])


def lattice(x0, x1, y0, y1, missing=()):
    """Holes on a square lattice in mask nm, as drawn shapes (one ring each); some left out so that not every
    whole-pitch offset fits as well."""
    return [[circle(x, y)] for x in np.arange(x0, x1, PITCH) for y in np.arange(y0, y1, PITCH)
            if (round(x), round(y)) not in missing]


def sem_points(shapes, true_centre, stage_centre, bias=1.5, noise=0.2, seed=0) -> EdgePoints:
    """An image's contours: the shapes' outlines seen by an image whose content is centred at true_centre, each edge
    bias nm outward (the side of the band the contour takes), with noise, in mask nm at its stage position."""
    local = [[ring - true_centre for ring in rings] for rings in shapes]
    edges = design_edges(local, FOV, 0.3).points
    rng = np.random.default_rng(seed)
    xy = edges.xy + (bias + rng.normal(0, noise, len(edges.xy)))[:, None] * edges.normals + stage_centre
    return EdgePoints(xy, edges.normals, 0.3)


def test_the_outline_is_sampled_inside_each_side_facing_out_of_the_shape_the_clips_frame_left_out():
    square = np.array([[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]])
    hole = np.array([[-10.0, -10.0], [-10.0, 10.0], [10.0, 10.0], [10.0, -10.0]])  # clockwise
    cut = np.array([[150.0, -20.0], [250.0, -20.0], [250.0, 20.0], [150.0, 20.0]])  # runs out of the 400 nm field
    edges = design_edges([[square, hole], [cut]], FOV, PIXEL)
    xy, n = edges.points.xy, edges.points.normals
    on_square, in_hole = edges.outline == 0, edges.outline == 1  # every closed outline on its own
    assert np.allclose(np.abs((xy[on_square] * n[on_square]).sum(axis=1)), 50)  # each faces straight out of its side
    assert ((xy[on_square] * n[on_square]).sum(axis=1) > 0).all()
    assert ((xy[in_hole] * n[in_hole]).sum(axis=1) < 0).all()  # into the hole
    assert on_square.sum() == 400 and in_hole.sum() == 80      # one point per pixel of side, none on a corner
    assert np.allclose(edges.centroids[:2], 0) and np.allclose(edges.centroids[2], (200, 0))
    assert edges.whole.tolist() == [True, True, False]          # the bar runs out of the clip
    assert xy[edges.outline == 2, 0].max() < 200 - 3 * PIXEL    # the clip's frame at 200 nm: no edge there
    assert np.isclose(edges.to_corner[on_square].min(), 0.5) and np.isclose(edges.to_corner[on_square].max(), 49.5)
    assert edges.to_corner[edges.outline == 2].max() < 47       # from its corners at x = 150 (those at 250 are further)


def test_an_images_offset_from_its_clip_and_which_way_the_clip_draws():
    shapes = lattice(-180, 181, -180, 181, missing={(20, 20), (-60, 100)})
    clip = design_edges(shapes, FOV, PIXEL)
    moved = [[ring + (3.3, -2.1) for ring in rings] for rings in shapes]  # the pattern 3.3, -2.1 nm from its design
    sem = sem_points(moved, np.zeros(2), np.zeros(2))
    fit = best_offset(clip.points, sem, FOV, 30.0, PIXEL, 10.0)
    assert np.allclose(fit.offset, (3.3, -2.1), atol=0.1) and fit.directions == 2 and fit.positions == 1
    tone, fit = clip_tone(clip, sem, FOV, 30.0, PIXEL, 10.0)
    assert tone == 1 and np.allclose(fit.offset, (3.3, -2.1), atol=0.1)
    tone, fit = clip_tone(clip.reversed(), sem, FOV, 30.0, PIXEL, 10.0)  # a clip that draws the area around them
    assert tone == -1 and np.allclose(fit.offset, (3.3, -2.1), atol=0.1)


def test_equal_lines_and_spaces_do_not_tell_which_way_the_clip_draws():
    """Lines as wide as the spaces: the clip's edges facing either way fit as well (half a pitch apart)."""
    bars = [[np.array([[x, -250.0], [x + 20, -250.0], [x + 20, 250.0], [x, 250.0]])] for x in np.arange(-260, 260, 40)]
    clip = design_edges(bars, FOV, PIXEL)
    tone, fit = clip_tone(clip, sem_points(bars, np.zeros(2), np.zeros(2), bias=0.0), FOV, 30.0, PIXEL, 10.0)
    assert tone == 0 and fit.directions == 1 and abs(fit.offset[0]) < 0.1  # across the lines only


def test_every_image_follows_its_neighbours_onto_one_copy_of_a_repeating_pattern():
    """Three images in a row on a lattice that repeats: the first image's stage error is above half a pitch, so on its
    own it lies a pitch off; the others follow it (the same offset), whatever their own stage errors."""
    centres = np.array([[0.0, 0.0], [300.0, 0.0], [600.0, 0.0]])
    errors = np.array([[25.0, 0.0], [5.0, 3.0], [-12.0, 1.0]])   # where each image really is, from its stage position
    shapes = lattice(-200, 801, -200, 201)
    sem = [sem_points(shapes, c + e, c, seed=k) for k, (c, e) in enumerate(zip(centres, errors))]
    clips = [design_edges([[ring - c for ring in rings] for rings in shapes], FOV, PIXEL) for c in centres]
    sem_corrections = errors - errors[0]  # the stitching: the first image stays
    placed = design_offsets(sem, clips, sem_corrections, np.zeros((3, 2)), centres, np.tile(FOV, (3, 1)),
                            tile_neighbours(centres, np.tile(FOV, (3, 1))), 30.0, 10.0, PIXEL)
    assert placed.skipped == {}
    # one copy for all (-25 nm from the design: the copy at +15 nm); within 0.2 nm, as the offset is a shift alone:
    # the edges' bias on the holes cut by each image's border moves it a little (it only chooses the pairs)
    assert np.allclose(placed.offsets, (15.0, 0.0), atol=0.2)
    assert placed.own.tolist() == [True, False, False] and (placed.directions == 2).all()
    assert (placed.paired == placed.compared).all() and (placed.pairs >= placed.paired).all()


def test_an_image_without_a_clip_or_not_stitched_is_not_placed_and_says_why():
    centres = np.array([[0.0, 0.0], [300.0, 0.0], [600.0, 0.0]])
    shapes = lattice(-200, 801, -200, 201)
    sem = [sem_points(shapes, c, c, seed=k) for k, c in enumerate(centres)]
    clips = [design_edges([[ring - c for ring in rings] for rings in shapes], FOV, PIXEL) for c in centres]
    corrections = np.zeros((3, 2))
    corrections[2] = np.nan
    placed = design_offsets(sem, [clips[0], None, clips[2]], corrections, np.zeros((3, 2)), centres,
                            np.tile(FOV, (3, 1)), tile_neighbours(centres, np.tile(FOV, (3, 1))), 30.0, 10.0, PIXEL)
    assert placed.skipped == {1: "no design clip", 2: "its image not stitched"}
    assert np.allclose(placed.offsets[0], 0, atol=0.1) and np.isnan(placed.offsets[1:]).all()
    empty = design_edges([], FOV, PIXEL)
    placed = design_offsets(sem[:1], [empty], np.zeros((1, 2)), np.zeros((1, 2)), centres[:1], FOV[None], [], 30.0,
                            10.0, PIXEL)
    assert placed.skipped == {0: "no edge in its design clip"}


def one_image(shapes, sem: EdgePoints, corner_margin_nm=0.0):
    """One image at the origin, not moved by either stitching: its design placed (design_offsets) and its outlines
    measured (outline_fits)."""
    clip = design_edges(shapes, FOV, PIXEL)
    zero = np.zeros((1, 2))
    placed = design_offsets([sem], [clip], zero, zero, zero, FOV[None], [], 30.0, 10.0, PIXEL)
    return placed, outline_fits([sem], [clip], zero, zero, zero, FOV[None], placed, 10.0, corner_margin_nm)


def test_every_outline_is_measured_on_its_own_a_shift_and_a_growth():
    """Holes each moved its own way from the design, every edge 1.5 nm out: each whole outline's shift and growth."""
    shapes = lattice(-160, 161, -160, 161)
    rng = np.random.default_rng(1)
    shifts = rng.uniform(-2, 2, (len(shapes), 2))
    sem = sem_points([[ring + d for ring in rings] for rings, d in zip(shapes, shifts)], np.zeros(2), np.zeros(2))
    placed, fits = one_image(shapes, sem)
    whole = fits.whole
    assert whole.sum() > 50 and (fits.directions[whole] == 2).all() and fits.seen.all()
    assert np.allclose(fits.shift[whole], shifts[fits.outline[whole]], atol=0.05)
    assert np.allclose(fits.growth[whole], 1.5, atol=0.05) and (fits.rms_nm[whole] < 0.3).all()
    assert np.allclose(fits.centroid, [shapes[r][0].mean(axis=0) for r in fits.outline], atol=1e-6)
    assert fits.on_design[0] == fits.edge_points[0] and fits.near_corner[0] == 0


def test_a_line_is_measured_across_only_and_an_outline_cut_to_one_side_not_across_its_cut():
    """A line (its ends too short to tell along it) and a square cut by the clip's frame so that only its left side
    and parts of its top and bottom are in the field: the line across only, the square up and down only."""
    line = np.array([[-100.0, -150.0], [-80.0, -150.0], [-80.0, 150.0], [-100.0, 150.0]])
    square = np.array([[100.0, -60.0], [300.0, -60.0], [300.0, 60.0], [100.0, 60.0]])
    shapes = [[line], [square]]
    shift = np.array([1.2, -0.7])
    sem = sem_points([[ring + shift for ring in rings] for rings in shapes], np.zeros(2), np.zeros(2))
    _, fits = one_image(shapes, sem)
    assert fits.whole.tolist() == [True, False] and fits.directions.tolist() == [1, 1]
    assert np.isnan(fits.shift).all()  # never a shift both ways
    assert np.allclose(np.abs(fits.across), [[1, 0], [0, 1]], atol=1e-9)
    assert np.allclose(fits.shift_across[:, None] * fits.across, [[shift[0], 0], [0, shift[1]]], atol=0.05)
    assert np.allclose(fits.growth, 1.5, atol=0.05)


def test_an_outline_without_a_contour_is_missing_and_rounded_corners_can_be_left_out():
    """A square whose contour is rounded at its corners (radius 14 nm, its edges 1.5 nm out elsewhere), and a hole
    the image does not have: the square's growth is pulled in by the corners (here to 1.43 nm) unless
    corner_margin_nm leaves them out (1.50 nm); the hole is missing (whole, no contour edge on it)."""
    square = np.array([[-30.0, -30.0], [30.0, -30.0], [30.0, 30.0], [-30.0, 30.0]])
    angle = np.linspace(0, np.pi / 2, 16)
    arc = 14 * np.column_stack([np.cos(angle), np.sin(angle)])
    rounded = np.concatenate([corner + arc @ np.array([[c, 0], [0, s]]).T  # each corner's quarter circle
                              for corner, c, s in (((17.5, 17.5), 1, 1), ((-17.5, 17.5), -1, 1),
                                                   ((-17.5, -17.5), -1, -1), ((17.5, -17.5), 1, -1))])
    rounded = rounded[np.argsort(np.arctan2(rounded[:, 1], rounded[:, 0]))]  # anticlockwise round the centre
    sem = sem_points([[rounded]], np.zeros(2), np.zeros(2), bias=0.0)  # rounded already lies 1.5 nm out
    shapes = [[square], [circle(120, 120)]]
    _, fits = one_image(shapes, sem)
    assert fits.seen.tolist() == [True, False] and fits.whole.all() and fits.pairs[1] == 0
    assert fits.growth[0] < 1.46  # the corners lie inside the square's edges
    _, fits = one_image(shapes, sem, corner_margin_nm=16.0)
    assert abs(fits.growth[0] - 1.5) < 0.02 and fits.near_corner[0] > 0 and fits.seen.tolist() == [True, False]
