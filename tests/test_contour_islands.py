"""All images placed at once by their contours (contour_islands, D220): an overlap that disagrees neither decides nor is
shared out, what the images cannot tell is named, and the placement is the same bit for bit on one CPU thread, on many
and on a GPU. The images are synthetic, with known stage errors."""

import numpy as np
import pytest

from affine_ransac import contour_stitching as stitching
from affine_ransac.contour_compute import computing
from affine_ransac.contour_islands import (Springs, asked_again, confirmed, groups_of, islands_of, lined_up, lists_of,
                                           own_places, placed_all_at_once, solved, stage_error, still_weak,
                                           weighted_median)
from affine_ransac.contour_places import Places
from affine_ransac.contour_stitching import GATE_PX, EdgePoints, placed_by_contours
from affine_ransac.overlap import overlapping_pairs
from affine_ransac.step_log import StepLog
from test_contour_compute import HAS_GPU
from test_contour_places import boxes_of
from test_contour_stitching import PIXEL, WINDOW, circles, column, holes, vertical_lines, wide_mosaic

BOTH_WAYS, ACROSS = [500.0, 0.0, 500.0], [1000.0, 0.0, 0.0]  # what an overlap's edges measure: n n^T summed


def fits_at(*shifts, against=None, measures=BOTH_WAYS):
    """An overlap that fits at these shifts (nm), equally well or `against` spreads worse than its best."""
    against = np.zeros(len(shifts)) if against is None else np.array(against, float)
    return Places(np.array(shifts, float).reshape(-1, 2), against, np.tile(measures, (len(shifts), 1)), 6.0, 7.0)


def grid_pairs(rows, columns):
    """The overlaps of rows x columns images, each with its up to 8 neighbours."""
    at = [(r, c) for r in range(rows) for c in range(columns)]
    return [(a, b, None) for a in range(len(at)) for b in range(a + 1, len(at))
            if max(abs(at[a][0] - at[b][0]), abs(at[a][1] - at[b][1])) == 1]


def apart(corrections, errors, judged=slice(None)):
    """How far each image lies from its true place, up to one common shift (of those judged), nm."""
    off = corrections - errors
    return np.linalg.norm(off - np.median(off[judged], axis=0), axis=1)


def springs_of(lists, t):
    """The overlaps as springs from where t puts the images, each at its own place."""
    own = own_places(lists, t)
    return Springs(len(t), lists.first, lists.second, own - (t[lists.second] - t[lists.first]),
                   np.tile(BOTH_WAYS, (len(own), 1)))


def test_an_overlap_that_reads_a_wrong_repeat_neither_decides_nor_is_shared_out():
    # Nine images; the overlap of the middle one with its right neighbour fits only 100 nm off, and says so as surely
    # as the others: all images go where the others put them, and it stays off by all of the 100 nm.
    rng = np.random.default_rng(1)
    true, pairs = rng.uniform(-20, 20, (9, 2)), grid_pairs(3, 3)
    places = [fits_at(true[j] - true[i] + ([100, 0] if (i, j) == (4, 5) else [0, 0])) for i, j, _ in pairs]
    lists = lists_of(pairs, places, PIXEL)
    used, t, island, weak = islands_of(lists, 9)
    t, words = asked_again(used, t, island)
    assert (island == island[0]).all() and weak == []
    assert np.ptp(t - true, axis=0).max() < 1e-9
    assert all(word.stays and word.sure > 3 for word in words.values())
    moves, off = solved(springs_of(lists, t))
    assert np.ptp(t + moves - true, axis=0).max() < 0.01
    assert [pairs[e][:2] for e in np.flatnonzero(off > 1)] == [(4, 5)] and abs(off.max() - 100) < 0.01


def test_a_place_has_a_say_in_the_joining_when_a_triangle_of_images_confirms_it():
    # Images 0, 1, 2 all overlap, and the overlap of 0 and 2 lists a repeat that closes no triangle beside the place
    # that does. Image 3 overlaps only image 2: nothing can confirm that overlap, and nothing speaks against it.
    pairs = [(0, 1, None), (1, 2, None), (0, 2, None), (2, 3, None)]
    fits = [fits_at([10, 5]), fits_at([-4, 2]), fits_at([6, 107], [6, 7]), fits_at([50, 0], [0, 0])]
    lists = lists_of(pairs, fits, PIXEL)
    kept = lists.xy[confirmed(lists)].tolist()
    assert kept == [[10, 5], [-4, 2], [6, 7], [50, 0], [0, 0]] and len(lists.xy) == 6
    wrong = lists_of(pairs, [fits_at([40, 5]), *fits[1:]], PIXEL)  # one of the three wrong: none of them is confirmed
    assert wrong.overlap[confirmed(wrong)].tolist() == [3, 3]


def test_overlaps_that_surely_read_a_wrong_place_shift_no_region():
    # 144 images, 5 of 100 overlaps wrong by up to 25 nm each way and as sure as the others: joined around such an
    # overlap, a whole region would lie off, all its other overlaps agreeing. An image all of whose triangles are
    # spoiled is still placed.
    pairs, wrong = grid_pairs(12, 12), 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        true = rng.uniform(-20, 20, (144, 2))
        places = [fits_at(true[j] - true[i] + (rng.uniform(-25, 25, 2) if rng.random() < 0.05 else 0))
                  for i, j, _ in pairs]
        lists = lists_of(pairs, places, PIXEL)
        used, t, island, _ = islands_of(lists, 144)
        t = asked_again(used, t, island)[0]
        t = t + solved(springs_of(lists, t))[0]
        assert (island == island[0]).all()
        wrong += (apart(t, true) > 1).sum()
    assert wrong <= 2  # single images at the border, two of whose three overlaps are wrong


def test_an_overlap_takes_part_in_the_solve_with_the_place_the_islands_mean():
    # Its right repeat fits 3.5 spreads worse than the next one, by a distortion: the place is still the one near the
    # images; and one that fits nowhere near is taken as it is, for the solve to weigh.
    pairs = [(0, 1, None), (1, 2, None), (2, 3, None)]
    lists = lists_of(pairs, [fits_at([0, 0], [120, 0], against=[3.5, 0]), fits_at([30, 0]), fits_at()], PIXEL)
    own = own_places(lists, np.zeros((4, 2)))
    assert own[:2].tolist() == [[0, 0], [30, 0]] and np.isnan(own[2]).all()


def test_shifts_near_one_another_are_one_place():
    at = np.array([[0, 0], [50, 3], [10, 8], [60, -2], [0, 30], [19, 0.0]])
    assert groups_of(at, 10.0).tolist() == [0, 1, 0, 1, 2, 0]


def test_an_image_its_surest_neighbour_misplaced_moves_when_all_are_asked():
    # A pattern repeating every 100 nm: image 3 was placed by its overlap with image 2, which reads the next repeat;
    # its other two overlaps know better, and all of them together put it back.
    pairs = [(0, 3, None), (1, 3, None), (2, 3, None), (0, 1, None), (1, 2, None), (0, 2, None)]
    right, wrong = fits_at([0, 0], [100, 0], against=[0, 6.0]), fits_at([100, 0], [0, 0], against=[0, 4.0])
    lists = lists_of(pairs, [right, right, wrong, *[fits_at([0, 0])] * 3], PIXEL)
    t, words = asked_again(lists, np.array([[0, 0], [0, 0], [0, 0], [100.0, 0]]), np.zeros(4, int))
    assert np.abs(t).max() < 1e-9
    assert words[3].stays and words[3].places == 1 and words[3].sure > 3


def test_a_repeat_the_edges_leave_open_is_the_stages_to_decide_and_named_when_it_cannot():
    # Two images on a pattern repeating every 100 nm, beside others that show how far the stage is off (about 10 nm):
    # near the stage the repeat is taken without a doubt; half-way between two repeats it is named.
    rng = np.random.default_rng(2)
    for at, sure in ((8.0, True), (47.0, False)):
        pairs = [(2 * k, 2 * k + 1, None) for k in range(12)]
        clear = [fits_at(rng.normal(0, 10, 2)) for _ in range(11)]
        lists = lists_of(pairs, [fits_at([at - 100, 0], [at, 0], [at + 100, 0]), *clear], PIXEL)
        assert 5 < lists.stage_nm < 20 and lists.stage_nm == stage_error(lists)
        used, t, island, weak = islands_of(lists, 24)
        assert np.allclose(t[1] - t[0], [at, 0]) and len(np.unique(island)) == 12
        words = asked_again(used, t, island)[1]
        assert words[0].places == 3 and (words[0].sure > 3) == sure
        assert np.flatnonzero(still_weak(used, t, island, weak)).tolist() == ([] if sure else [1])


def test_the_stages_error_is_the_same_whether_the_edges_show_it_both_ways_or_one():
    rng = np.random.default_rng(12)
    pairs = [(2 * k, 2 * k + 1, None) for k in range(2000)]
    both = lists_of(pairs, [fits_at(rng.normal(0, 25, 2)) for _ in pairs], PIXEL)
    across = lists_of(pairs, [fits_at([rng.normal(0, 25), 0], measures=ACROSS) for _ in pairs], PIXEL)
    assert abs(both.stage_nm - 25) < 2.5 and abs(across.stage_nm - 25) < 2.5


def test_a_group_joined_on_little_evidence_is_no_longer_named_once_its_other_neighbours_confirm_it():
    # Images 0 and 1, and 2 and 3, hold each other; 1 and 2 leave two repeats open. With the overlap of 0 and 3, which
    # knows, the pairs are sure of each other; without it one of them is named.
    pairs, knows = [(0, 1, None), (2, 3, None), (1, 2, None), (0, 3, None)], fits_at([0, 0], [100, 0], against=[0, 6.5])
    group = np.array([False, False, True, True])
    for last, named in ((knows, []), (fits_at([0, 0], [100, 0]), [2, 3])):
        lists = lists_of(pairs, [fits_at([0, 0]), fits_at([0, 0]), fits_at([0, 0], [100, 0]), last], PIXEL)
        lists = lists._replace(stage_nm=60.0)  # a stage that cannot tell them apart either
        weak = still_weak(lists, np.zeros((4, 2)), np.zeros(4, int), [group])
        assert np.flatnonzero(weak).tolist() == named


def test_three_overlaps_that_agree_are_not_shifted_by_a_fourth_that_does_not():
    # An image between four that hold each other: three overlaps put it at 0, the fourth 4 nm off. Least squares alone
    # would meet it a quarter of the way.
    first, second = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]), np.array([4, 4, 4, 4, 1, 2, 3, 0, 2, 3])
    pull = np.random.default_rng(3).normal(0, 0.02, (10, 2))
    pull[3] += [4.0, 0.0]
    springs = Springs(5, first, second, pull, np.tile(BOTH_WAYS, (10, 1)))
    least_squares = springs.rest(np.ones(10))[0]
    assert (least_squares[4] - least_squares[:4].mean(axis=0))[0] > 0.9
    moves, off = solved(springs)
    assert np.abs(moves - moves[0]).max() < 0.05
    assert abs(off[3] - 4) < 0.1 and np.delete(off, 3).max() < 0.1
    assert (solved(Springs(3, first[:0], second[:0], pull[:0], np.zeros((0, 3))))[0] == 0).all()  # nothing to go by


def test_springs_move_images_only_the_ways_their_edges_measure():
    first, second = np.array([0, 1]), np.array([1, 2])
    pull = np.array([[3.0, 50.0], [-1.0, 70.0]])
    moves, off = solved(Springs(3, first, second, pull, np.tile(ACROSS, (2, 1))))
    np.testing.assert_allclose(moves[1:] - moves[0], [[3, 0], [2, 0]], atol=0.01)
    assert off.max() < 0.01  # how far off it is along the lines no one can say


def test_the_weighted_median():
    assert weighted_median(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 5.0])) == 2
    assert weighted_median(np.array([4.0, 9.0]), np.array([1.0, 3.0])) == 9
    assert weighted_median(np.zeros(0), np.zeros(0)) == 0


@pytest.mark.parametrize("pattern", ["shapes", "lines"])
def test_overlaps_are_lined_up_as_the_placement_one_by_one_lines_them_up(pattern):
    rng = np.random.default_rng(4)
    outline = circles(rng) if pattern == "shapes" else vertical_lines(rng, 1.0)
    errors = np.array([[0.0, 0.0], [1.3, -0.6], [-1.2, 1.1]])
    edges, centers, fovs = column(outline, errors, rng)
    boxes, pairs = boxes_of(centers, fovs), overlapping_pairs(centers, fovs)
    shift, measured = lined_up(edges, boxes, pairs, np.zeros((2, 2)), PIXEL)
    from_there, again = lined_up(edges, boxes, pairs, shift + [1.5, 0.0], PIXEL)  # from another shift the same place
    assert np.abs(from_there - shift).max() < 0.03 and np.allclose(again[:, 3], measured[:, 3], rtol=0.02)
    for (i, j, _), found, (xx, xy, yy, count, square) in zip(pairs, shift, measured):
        x0, x1, y0, y1 = boxes[i]
        inside = edges[j].inside((x0 + 12, x1 - 12, y0 + 12, y1 - 12))  # as compared: two gates from its border
        expected, paired, rms, directions = stitching.lined_up(edges[i], inside, [0.0, 0.0], GATE_PX * PIXEL)
        assert np.abs(found - expected).max() < 0.03
        assert abs(count - paired) < 0.05 * paired and abs(np.sqrt(square) - rms) < 0.05 * rms
        assert directions == (2 if pattern == "shapes" else 1)
        assert (yy > 0.3 * xx) == (pattern == "shapes")


def placed(images, **how):
    edges, centers, fovs = images
    with computing(**how):
        return placed_all_at_once(edges, centers, fovs, WINDOW, PIXEL)


def test_shapes_are_placed_where_they_are_and_as_one_by_one():
    rng = np.random.default_rng(5)
    errors = rng.uniform(-50, 50, (9, 2))
    edges, centers, fovs = images = wide_mosaic(holes(rng, 80.0, 15.0), errors, rng, 3)
    log, told = StepLog(), []
    found = placed_all_at_once(edges, centers, fovs, WINDOW, PIXEL, lambda done, total: told.append((done, total)),
                               log=log)
    assert apart(found.corrections, errors).max() < 0.1
    one_by_one = placed_by_contours(edges, centers, fovs, WINDOW, PIXEL)[0]
    assert apart(found.corrections, one_by_one).max() < 0.1
    assert found.doubtful == found.astray == []
    assert [c.tile for c in found.choices] == list(range(9)) and np.count_nonzero(found.corrections == 0) == 2
    assert all(c.positions == 1 and c.directions == 2 for c in found.choices)
    assert all(c.pairs > 1000 and 0.4 < c.rms_nm < 0.8 for c in found.choices)
    assert told[-1] == (20, 20) and told == sorted(told)
    assert log.counts["overlaps"] == 20 and log.counts["places"] >= 20 and "solve all positions together" in log.seconds


@pytest.mark.parametrize("jitter,stage", [(0.0, 20.0), (0.5, 45.0)])
def test_the_right_repeat_is_found_for_every_image_of_a_repeating_pattern(jitter, stage):
    # Holes every 120 nm. All alike, only the stage tells the repeats apart: up to 40 nm off between neighbours. Off
    # their places by half a nanometre, the edges do, where the stage points at the next repeat (up to 90 nm off).
    rng = np.random.default_rng(6)
    errors = rng.uniform(-stage, stage, (12, 2))
    found = placed(wide_mosaic(holes(rng, 120.0, jitter), errors, rng, 4, noise=0.2))
    assert apart(found.corrections, errors).max() < 0.1 and found.doubtful == []
    assert jitter > 0 or all(c.positions > 1 for c in found.choices)  # the edges alone could not tell


def test_images_no_one_can_place_are_named():
    # All alike and the stage up to 90 nm off between neighbours: another repeat fits as well and lies as near.
    rng = np.random.default_rng(6)
    errors = rng.uniform(-45, 45, (12, 2))
    found = placed(wide_mosaic(holes(rng, 120.0, 0.0), errors, rng, 4, noise=0.2))
    wrong = np.flatnonzero(apart(found.corrections, errors) > 3)
    assert len(wrong) and set(wrong.tolist()) <= set(found.doubtful)


def test_a_foreign_image_is_left_out_or_named_and_moves_no_other():
    rng = np.random.default_rng(7)
    errors = rng.uniform(-20, 20, (9, 2))
    images = wide_mosaic(holes(rng, 80.0, 15.0), errors, rng, 3)
    images[0][4] = wide_mosaic(holes(rng, 80.0, 40.0), errors, rng, 3)[0][4]  # in the middle, of another pattern
    found, others = placed(images), np.arange(9) != 4
    assert np.isnan(found.corrections[4, 0]) or 4 in found.doubtful
    assert apart(found.corrections, errors, others)[others].max() < 0.1 and not set(found.doubtful) - {4}


def test_a_stretched_image_does_not_pull_its_neighbours_along():
    rng = np.random.default_rng(8)
    errors = rng.uniform(-20, 20, (9, 2))
    images = wide_mosaic(holes(rng, 80.0, 15.0), errors, rng, 3)
    middle, others = images[0][4], np.arange(9) != 4
    images[0][4] = EdgePoints(images[1][4] + 1.008 * (middle.xy - images[1][4]), middle.normals, middle.step_nm)
    found = placed(images)  # up to 4 nm at its edges
    assert apart(found.corrections, errors, others)[others].max() < 0.1


def test_overlaps_that_do_not_fit_in_the_end_are_named_and_shared_out_over_no_one():
    # The middle image's right half was measured 25 nm off its left half: it cannot lie right on both sides. It goes to
    # one of them, the overlaps of the other side are named, and no other image moves.
    rng = np.random.default_rng(13)
    errors = rng.uniform(-20, 20, (9, 2))
    images = wide_mosaic(holes(rng, 80.0, 15.0), errors, rng, 3)
    middle, others = images[0][4], np.arange(9) != 4
    slipped = middle.xy + np.where(middle.xy[:, :1] > images[1][4, 0], 25.0, 0.0) * [1, 0]
    images[0][4] = EdgePoints(slipped, middle.normals, middle.step_nm)
    found = placed(images)
    assert apart(found.corrections, errors, others)[others].max() < 0.1
    sides = {(3, 4): 0.0, (4, 5): 25.0}  # an overlap of the middle image -> where its own half puts it
    at = (found.corrections - errors)[4, 0] - np.median((found.corrections - errors)[others, 0])
    fitting = [pair for pair, half in sides.items() if abs(at + half) < 1]
    assert len(fitting) == 1 and set(sides) - set(fitting) <= set(found.astray)
    assert all(4 in pair for pair in found.astray)


def test_straight_lines_fix_the_images_across_them_and_the_stage_along_them():
    rng = np.random.default_rng(9)
    errors = rng.uniform(-10, 10, (6, 2))
    images = wide_mosaic(vertical_lines(rng, extent=1800.0), errors, rng, 3)
    found = placed(images)
    off = found.corrections - errors
    assert np.ptp(off[:, 0]) < 0.1
    assert np.abs(found.corrections[:, 1]).max() < 20 and all(c.directions == 1 for c in found.choices)


def test_an_image_without_edges_is_not_placed_and_a_lone_image_stays():
    rng = np.random.default_rng(10)
    errors = rng.uniform(-20, 20, (6, 2))
    images = wide_mosaic(holes(rng, 80.0, 15.0), errors, rng, 3)
    images[0][2] = EdgePoints(np.empty((0, 2)), np.empty((0, 2)), PIXEL)
    found, others = placed(images), np.arange(6) != 2
    assert np.isnan(found.corrections[2]).all() and [c.tile for c in found.choices] == [0, 1, 3, 4, 5]
    assert apart(found.corrections, errors, others)[others].max() < 0.1

    one = placed_all_at_once(images[0][:1], images[1][:1], images[2][:1], WINDOW, PIXEL)
    assert one.corrections.tolist() == [[0, 0]] and one.choices == one.doubtful == one.astray == []
    nothing = placed_all_at_once([images[0][2]] * 6, *images[1:], WINDOW, PIXEL)  # no edge anywhere: the first alone
    assert nothing.corrections[0].tolist() == [0, 0] and np.isnan(nothing.corrections[1:]).all()
    assert placed_all_at_once([], np.zeros((0, 2)), np.zeros((0, 2)), WINDOW, PIXEL).corrections.shape == (0, 2)


@pytest.mark.parametrize("pattern", ["shapes", "holes", "lines"])
def test_the_placement_is_the_same_bit_for_bit_whatever_computes_it(pattern):
    rng = np.random.default_rng(11)
    outline = {"shapes": lambda: holes(rng, 80.0, 15.0), "holes": lambda: holes(rng, 120.0, 0.0),
               "lines": lambda: vertical_lines(rng, 1.0, 1800.0)}[pattern]()
    images = wide_mosaic(outline, rng.uniform(-40, 40, (6, 2)), rng, 3)

    def report(found):
        return found.corrections.tolist(), found.doubtful, found.astray, [
            (c.tile, c.pairs, c.rms_nm, c.positions, c.directions) for c in found.choices]

    ways = [dict(threads=1), dict(threads=6)] + [dict(gpus=1)] * HAS_GPU
    first, *others = [report(placed(images, **how)) for how in ways]
    assert all(other == first for other in others) and np.isfinite(first[0]).all()
