"""Contours compared with the design (contour_design, D207) on synthetic edge points: what the code does, nothing
about the real images."""

import numpy as np
import pytest

from affine_ransac import contour_design
from affine_ransac.contour_compute import computing, working_gpus
from affine_ransac.contour_design import (DesignEdges, best_offset, clip_tone, design_edges, design_offsets,
                                          signed_area)
from affine_ransac.contour_stitching import EdgePoints, tile_box
from affine_ransac.overlap import points_in_box
from affine_ransac.pipeline import tile_neighbours
from affine_ransac.step_log import StepLog

PIXEL, FOV = 1.0, np.array([400.0, 400.0])
PITCH, RADIUS = 40.0, 10.0
needs_gpu = pytest.mark.skipif(not working_gpus(1)[0], reason="no CUDA GPU that CuPy can use on this PC")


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
    on_square, in_hole, on_bar = (edges.stretch == k for k in range(3))  # every closed outline on its own
    assert np.allclose(np.abs((xy[on_square] * n[on_square]).sum(axis=1)), 50)  # each faces straight out of its side
    assert ((xy[on_square] * n[on_square]).sum(axis=1) > 0).all()
    assert ((xy[in_hole] * n[in_hole]).sum(axis=1) < 0).all()  # into the hole
    assert on_square.sum() == 400 and in_hole.sum() == 80      # one point per pixel of side, none on a corner
    assert not edges.end[on_square | in_hole].any() and edges.end[on_bar].sum() == 2  # the bar runs out of the clip
    assert xy[on_bar, 0].max() < 200 - 3 * PIXEL                # the clip's frame at 200 nm: no edge there
    assert np.isclose(edges.to_corner[on_square].min(), 0.5) and np.isclose(edges.to_corner[on_square].max(), 49.5)
    assert edges.to_corner[on_bar].max() < 47                   # from its corners at x = 150 (those at 250 are further)


def edges_one_outline_at_a_time(shapes, fov_nm, pixel_nm) -> DesignEdges:
    """design_edges as it was before D225: every point of every side made, one outline at a time, and those outside
    the field dropped afterwards. What it gives is what design_edges must give, to the last bit."""
    def corner_distances(side, length, which, along):
        before = np.roll(side, 1, axis=0)
        turn = np.arctan2(before[:, 0] * side[:, 1] - before[:, 1] * side[:, 0], (before * side).sum(axis=1))
        corner = np.abs(turn) >= np.radians(contour_design.CORNER_DEG) - 1e-9
        to_start = np.where(corner[which], along * length[which], np.inf)
        to_end = np.where(np.roll(corner, -1)[which], (1 - along) * length[which], np.inf)
        return np.minimum(to_start, to_end)

    xy, normals, owner, corners = [], [], [], []
    for rings in shapes:
        for r, ring in enumerate(rings):
            ring = np.asarray(ring, dtype=float)
            if len(ring) < 3 or signed_area(ring) == 0:
                continue
            side = np.roll(ring, -1, axis=0) - ring
            length = np.hypot(side[:, 0], side[:, 1])
            ring, side, length = ring[length > 0], side[length > 0], length[length > 0]
            out = np.column_stack([side[:, 1], -side[:, 0]]) / length[:, None] * np.sign(signed_area(ring))
            if r > 0:
                out = -out
            count = np.ceil(length / pixel_nm).astype(int)
            which = np.repeat(np.arange(len(side)), count)
            along = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[which]
            xy.append(ring[which] + along[:, None] * side[which])
            normals.append(out[which])
            owner.append(np.full(len(which), len(owner)))
            corners.append(corner_distances(side, length, which, along))
    if not xy:
        return DesignEdges(EdgePoints(np.empty((0, 2)), np.empty((0, 2)), pixel_nm), np.empty(0), np.empty(0, int),
                           np.empty(0, bool))
    xy, normals, owner, corners = (np.concatenate(part) for part in (xy, normals, owner, corners))
    keep = np.zeros(len(xy), bool)
    keep[points_in_box(xy, tile_box((0.0, 0.0), fov_nm), -contour_design.FRAME_PX * pixel_nm)] = True
    stretch, end = contour_design.stretches(owner, keep)
    return DesignEdges(EdgePoints(xy[keep], normals[keep], pixel_nm), corners[keep], stretch[keep], end[keep])


def same_bits(a: DesignEdges, b: DesignEdges) -> bool:
    """The two give the same edge points to the last bit, the signs of zeros too."""
    pairs = [(a.points.xy, b.points.xy), (a.points.normals, b.points.normals), (a.to_corner, b.to_corner),
             (a.stretch, b.stretch), (a.end, b.end)]
    return (a.points.step_nm == b.points.step_nm
            and all(p.dtype == q.dtype and p.shape == q.shape and p.tobytes() == q.tobytes() for p, q in pairs))


def random_ring(rng, fov, pixel) -> np.ndarray:
    """An outline of some kind, at any angle, inside the field, across its frame or far outside it."""
    kind, centre = rng.integers(0, 8), rng.uniform(-1.5, 1.5, 2) * fov
    limit = fov / 2 - contour_design.FRAME_PX * pixel  # where the kept area ends
    if kind == 0:  # 3 to 40 corners around a centre
        angles = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 41)))
        ring = centre + rng.uniform(5, 800) * np.column_stack([np.cos(angles), np.sin(angles)])
    elif kind == 1:  # a long thin bar at any angle, often through the field
        length, width, angle = rng.uniform(100, 20_000), rng.uniform(5, 80), rng.uniform(0, np.pi)
        bar = np.array([[-length, -width], [length, -width], [length, width], [-length, width]]) / 2
        ring = rng.uniform(-0.6, 0.6, 2) * fov + bar @ np.array([[np.cos(angle), np.sin(angle)],
                                                               [-np.sin(angle), np.cos(angle)]])
    elif kind == 2:  # a box on whole nm, some of its sides exactly on the limit of the kept area
        x, y = (rng.choice([-limit[c], limit[c], np.round(rng.uniform(-fov[c], fov[c]))]) for c in (0, 1))
        w, h = np.round(rng.uniform(1, 900, 2))
        ring = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    elif kind == 3:  # a box with corners given twice (sides of no length)
        w, h = rng.uniform(10, 500, 2)
        ring = np.repeat(centre * 0.4 + np.array([[0, 0], [w, 0], [w, h], [0, h]]), rng.integers(1, 3, 4), axis=0)
    elif kind == 4:  # no area: three corners in a line, or one corner three times
        ring = centre * 0.3 + np.outer([0.0, 1.0, 2.0], rng.uniform(-50, 50, 2)) * rng.integers(0, 2)
    elif kind == 5:  # far outside the field
        ring = centre * 20 + rng.uniform(-300, 300, (rng.integers(3, 12), 2))
    elif kind == 6:  # a staircase of short sides
        steps = rng.integers(4, 60)
        x = np.repeat(np.arange(steps + 1) * rng.uniform(0.3, 30), 2)[1:]
        y = np.repeat(np.arange(steps + 1) * rng.uniform(0.3, 30), 2)[:-1]
        ring = centre * 0.5 + np.vstack([np.column_stack([x, y]), [[x[-1], y[0] - 10], [x[0], y[0] - 10]]])
    else:  # a long side a hair off the limit of the kept area, level or all but level
        off, tilt = rng.choice([0.0, 1e-13, 1e-9, 1e-6, pixel / 1000, 0.3]) * rng.choice([-1, 1], 2)
        ring = np.array([[-limit[0] * 3, limit[1] + off], [limit[0] * 3, limit[1] + off + tilt],
                         [limit[0] * 3, limit[1] + 50], [-limit[0] * 3, limit[1] + 50]])
        ring = ring[:, ::-1] if rng.random() < 0.5 else ring
    return ring[::-1] if rng.random() < 0.5 else ring


def test_the_edge_points_made_together_are_those_made_one_outline_at_a_time_to_the_last_bit():
    """D225: all outlines of a clip in the same arrays, and no point made where the field does not reach."""
    seen = 0
    for seed in range(250):
        rng = np.random.default_rng(seed)
        fov = rng.choice([1440.0, 2880.0, 300.0]) * np.array([1.0, rng.choice([1.0, 0.5, 2.0])])
        pixel = float(rng.choice([2880 / 2048, 2880 / 1024, 0.35, 1.5]))
        shapes = []
        for _ in range(rng.integers(0, 30)):
            rings = [random_ring(rng, fov, pixel)]
            if rng.random() < 0.3:  # holes: any rings, facing the other way
                rings += [random_ring(rng, fov, pixel) for _ in range(rng.integers(1, 3))]
            shapes.append(rings)
        if rng.random() < 0.2:  # corners on a 0.1 nm grid, as a clip's are
            shapes = [[np.round(ring * 10) * 0.1 for ring in rings] for rings in shapes]
        before, now = edges_one_outline_at_a_time(shapes, fov, pixel), design_edges(shapes, fov, pixel)
        assert same_bits(before, now), f"seed {seed}"
        seen += len(now.points.xy)
    assert seen > 1_000_000  # the clips did hold edges inside their fields


def test_no_edge_point_is_made_where_the_field_does_not_reach():
    """A line 100 µm long through the 400 nm field: the points made are those of its stretch inside the field."""
    line = np.array([[-10.0, -50_000.0], [10.0, -50_000.0], [10.0, 50_000.0], [-10.0, 50_000.0]])
    log = StepLog()
    edges = design_edges([[line]], FOV, PIXEL, log)
    assert log.counts["edge points along the outlines"] == 200_040
    assert len(edges.points.xy) == log.counts["edge points kept"] == 2 * 394  # 400 px less the frame's 3 at each end
    assert log.counts["edge points kept"] <= log.counts["edge points made"] <= 2 * 394 + 8
    assert same_bits(edges, edges_one_outline_at_a_time([[line]], FOV, PIXEL))
    assert edges.end.sum() == 4 and len(np.unique(edges.stretch)) == 2  # its two sides, each cut at both ends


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


def offset_of_equal_holes(hole, pitch, off, gate):
    """best_offset of an image whose equal holes (hole(x, y): the outline of one), pitch apart both ways, lie `off`
    from the design's."""
    places = np.arange(-6, 7) * pitch
    clip = design_edges([[hole(x, y)] for x in places for y in places], FOV, PIXEL)
    sem = sem_points([[hole(x, y) + off] for x in places for y in places], np.zeros(2), np.zeros(2), bias=0.0)
    return best_offset(clip.points, sem, FOV, 60.0, PIXEL, gate).offset


def test_of_equal_copies_of_a_repeating_pattern_the_nearest_is_taken_though_it_lies_between_two_pixels():
    """D221: the pixel grid puts one copy's edges up to half a pixel off and another's on a pixel."""
    rng = np.random.default_rng(3)
    for _ in range(12):
        pitch, off = rng.uniform(40, 60), rng.uniform(-18, 18, 2)
        assert np.allclose(offset_of_equal_holes(circle, pitch, off, gate=10.0), off, atol=0.1)


def test_edges_landing_where_the_clip_ends_do_not_choose_the_offset():
    """D221: by the clip's border an edge's partner is cut off. With a wide gate a few such edges outweigh all others:
    an offset 3 nm beyond a copy, where they land outside the clip, would look better than every copy."""
    def square(x, y, half=11.625):
        return np.array([[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]])

    assert np.allclose(offset_of_equal_holes(square, 46.5, np.array([17.0, -16.0]), gate=20.0), (17, -16), atol=0.1)


def test_equal_lines_and_spaces_do_not_tell_which_way_the_clip_draws():
    """Lines as wide as the spaces: the clip's edges facing either way fit as well (half a pitch apart)."""
    bars = [[np.array([[x, -250.0], [x + 20, -250.0], [x + 20, 250.0], [x, 250.0]])] for x in np.arange(-260, 260, 40)]
    clip = design_edges(bars, FOV, PIXEL)
    tone, fit = clip_tone(clip, sem_points(bars, np.zeros(2), np.zeros(2), bias=0.0), FOV, 30.0, PIXEL, 10.0)
    assert tone == 0 and fit.directions == 1 and abs(fit.offset[0]) < 0.1  # across the lines only


def test_every_image_follows_its_neighbours_onto_one_copy_of_a_repeating_pattern(monkeypatch):
    """Three images in a row on a lattice that repeats: the first image's stage error is above half a pitch, so on its
    own it lies a pitch off; the others follow it (the same offset), whatever their own stage errors. The same numbers
    whether an image is lined up with the design near it, with all of it from the start (a reach without end), or with
    all of it because it moved out of its reach (none)."""
    centres = np.array([[0.0, 0.0], [300.0, 0.0], [600.0, 0.0]])
    errors = np.array([[25.0, 0.0], [5.0, 3.0], [-12.0, 1.0]])   # where each image really is, from its stage position
    shapes = lattice(-200, 801, -200, 201)
    sem = [sem_points(shapes, c + e, c, seed=k) for k, (c, e) in enumerate(zip(centres, errors))]
    clips = [design_edges([[ring - c for ring in rings] for rings in shapes], FOV, PIXEL) for c in centres]
    sem_corrections = errors - errors[0]  # the stitching: the first image stays
    fovs = np.tile(FOV, (3, 1))
    given = (sem, clips, sem_corrections, np.zeros((3, 2)), centres, fovs, tile_neighbours(centres, fovs), 30.0, 10.0,
             PIXEL)
    placed = design_offsets(*given)
    for reach in (np.inf, 0.0):
        monkeypatch.setattr(contour_design, "REACH_GATES", reach)
        again = design_offsets(*given)
        assert all(np.array_equal(getattr(again, name), getattr(placed, name)) for name in PLACED)
    assert placed.skipped == {}
    # one copy for all (-25 nm from the design: the copy at +15 nm); within 0.2 nm, as the offset is a shift alone:
    # the edges' bias on the holes cut by each image's border moves it a little (it only chooses the pairs)
    assert np.allclose(placed.offsets, (15.0, 0.0), atol=0.2)
    assert placed.own.tolist() == [True, False, False] and (placed.directions == 2).all()
    assert (placed.paired == placed.compared).all() and (placed.pairs >= placed.paired).all()


PLACED = ("offsets", "pairs", "compared", "paired", "rms_nm", "directions", "own", "positions")  # fields to compare


def nine_images():
    """design_offsets' input: nine images (3 x 3) of a lattice with one hole in six missing, their stage errors known to
    the stitching but for the last image, stitched (17, -13) nm off: its contours miss the design where its neighbours'
    offset puts it."""
    rng = np.random.default_rng(223)
    centres = np.array([[300.0 * column, 300.0 * row] for row in range(3) for column in range(3)])
    errors = rng.uniform(-12, 12, (9, 2))
    shapes = [shape for shape in lattice(-180, 801, -180, 801) if rng.random() < 5 / 6]
    sem = [sem_points(shapes, c + e, c, seed=k) for k, (c, e) in enumerate(zip(centres, errors))]
    clips = [design_edges([[ring - c for ring in rings] for rings in shapes], FOV, PIXEL) for c in centres]
    sem_corrections = errors - errors[0]
    sem_corrections[8] += (17.0, -13.0)
    fovs = np.tile(FOV, (9, 1))
    return (sem, clips, sem_corrections, np.zeros((9, 2)), centres, fovs, tile_neighbours(centres, fovs), 40.0, 10.0,
            PIXEL)


def test_all_images_at_once_are_placed_as_one_after_the_other(monkeypatch):
    """D223: the same images placed the same way, an image stitched off its neighbours on its own in the end; offsets
    within a few thousandths of a nm. An image that moves out of its reach is lined up as one by one (reach none)."""
    given = nine_images()
    one, log = design_offsets(*given), StepLog()
    together = design_offsets(*given, log=log, at_once=True)
    assert log.counts["rounds"] < 9 < log.counts["lined_up"]  # the image stitched off was tried again
    monkeypatch.setattr(contour_design, "REACH_GATES", 0.0)
    for placed in (together, design_offsets(*given, at_once=True)):
        assert placed.skipped == one.skipped == {} and placed.own.sum() == 2 and placed.own[8]
        for name in ("own", "directions", "positions"):
            assert np.array_equal(getattr(placed, name), getattr(one, name))
        for name in ("pairs", "compared", "paired"):
            assert np.abs(getattr(placed, name) - getattr(one, name)).max() <= 5
        assert np.allclose(placed.offsets, one.offsets, atol=0.005)
        assert np.allclose(placed.rms_nm, one.rms_nm, atol=0.001)
    assert one.partners == {} and sorted(together.partners) == list(range(9))
    assert all((together.partners[k] >= 0).sum() == together.pairs[k] for k in range(9))


@pytest.mark.parametrize("how", [dict(threads=6), pytest.param(dict(threads=6, gpus=1), marks=needs_gpu)])
def test_all_images_at_once_give_the_same_bits_whatever_computes_them(how):
    given = nine_images()
    with computing(threads=1):
        expected = design_offsets(*given, at_once=True)
    said = []
    with computing(**how, log=said.append):
        placed = design_offsets(*given, at_once=True)
    assert said == []  # no batch failed on the GPU
    assert all(np.array_equal(getattr(placed, name), getattr(expected, name)) for name in PLACED)
    assert all(np.array_equal(placed.partners[k], expected.partners[k]) for k in range(9))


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
