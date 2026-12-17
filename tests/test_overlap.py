import numpy as np

from affine_ransac.overlap import match_overlap, overlap_box, overlapping_pairs, points_in_box


def test_overlap_box_vertical_neighbours():
    # Tile A spans y -500..500; tile B, 900 nm lower, spans y -1400..-400.
    # Overlap: the full width in x, and a 100 nm strip y -500..-400.
    box = overlap_box((0, 0), (1000, 1000), (0, -900), (1000, 1000))
    assert box == (-500, 500, -500, -400)


def test_overlap_box_corner_and_none():
    assert overlap_box((0, 0), (1000, 1000), (900, 900), (1000, 1000)) == (400, 500, 400, 500)
    assert overlap_box((0, 0), (1000, 1000), (1000, 0), (1000, 1000)) is None  # edges just touch
    assert overlap_box((0, 0), (1000, 1000), (0, 5000), (1000, 1000)) is None


def test_points_in_box_with_margin():
    points = np.array([[0, 0], [10, 0], [12, 0]], dtype=float)
    assert list(points_in_box(points, (-1, 10, -1, 1))) == [0, 1]
    assert list(points_in_box(points, (-1, 10, -1, 1), margin=3)) == [0, 1, 2]


def test_match_overlap_pairs_only_the_shared_contacts():
    # One contact array (pitch 100 nm). Tile A covers y >= -450, tile B covers y <= -350,
    # so the overlap strip holds the row at y = -400. Tile B measures everything 3 nm off.
    grid = np.array([(x, y) for x in range(-400, 401, 100) for y in range(-1200, 401, 100)], dtype=float)
    a = grid[grid[:, 1] >= -450]
    b = grid[grid[:, 1] <= -350] + [3, -2]
    box = overlap_box((0, 0), (1000, 900), (0, -800), (1000, 900))  # y strip -350..-450

    ia, ib = match_overlap(a, b, box, max_distance=20)

    assert len(ia) == 9  # the 9 contacts of the row y = -400
    np.testing.assert_allclose(a[ia][:, 1], -400)
    np.testing.assert_allclose(b[ib] - a[ia], [[3, -2]] * 9)


def test_overlapping_pairs():
    # 2 x 2 grid of 1000 nm tiles, 900 nm apart, plus one far-away tile.
    centers = np.array([[0, 0], [900, 0], [0, -900], [900, -900], [5000, 5000]], dtype=float)
    fovs = np.full((5, 2), 1000.0)

    pairs = overlapping_pairs(centers, fovs)

    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert pairs[0][2] == (400, 500, -500, 500)    # side neighbours: a 100 x 1000 strip
    assert pairs[2][2] == (400, 500, -500, -400)   # diagonal neighbours: a 100 x 100 corner


def test_overlapping_pairs_of_many_tiles_are_those_of_overlap_box_in_its_order():
    # Tiles of several sizes at random places, some just touching: the pairs, their order and their boxes must be
    # those of overlap_box taken pair by pair, whatever the size of the blocks compared at once.
    rng = np.random.default_rng(0)
    centers = np.round(rng.uniform(0, 6000, (90, 2)), -2)  # multiples of 100 nm, so that edges often just touch
    fovs = rng.choice([800.0, 1000.0, 1200.0], (90, 2))
    expected = [(i, j, overlap_box(centers[i], fovs[i], centers[j], fovs[j]))
                for i in range(90) for j in range(i + 1, 90)]
    expected = [pair for pair in expected if pair[2] is not None]

    assert overlapping_pairs(centers, fovs) == expected
    assert overlapping_pairs(np.empty((0, 2)), np.empty((0, 2))) == []
