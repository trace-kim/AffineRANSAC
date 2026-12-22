"""All images placed at once by their contours (docs/SPEC.md S5, *All at once, in islands*, D220): the stitching by
contours without placing one image after the other.

Every overlap has handed in the list of all places where it fits, and how much worse each is than its best one
(contour_places). Which of them is right is settled in islands:
- confirmed(): the shifts between three images that all overlap must add up. A place that fits no such triangle has no
  say when the islands are joined.
- joined(): every image starts as an island; the surest borders between islands are joined first, all over the mosaic
  at the same time. Along a border the overlaps add up what they say, and the stage has a word too (border_word).
- asked_again(): then every image against all its neighbours together; one that fits better elsewhere moves there.
- lined_up(), solved(): every overlap lined up exactly at the place of its own that the islands mean (own_places), and
  all positions solved together: first the smallest sum of distances, where one big misfit costs no more than several
  small ones and so stays where it is, then least squares in which an overlap that disagrees has little say.
So an overlap that reads a wrong repeat neither decides nor is shared out over its neighbours, and what the images
cannot tell is named (AllAtOnce.doubtful).

placed_all_at_once() is the whole. Everything decided here is computed on the CPU in float64, from numbers that are the
same on the CPU and on any number of GPUs (contour_places, contour_pairs): so the placement is the same bit for bit.
"""

import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import numba
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from affine_ransac.contour_compute import current
from affine_ransac.contour_pairs import DISTANCES, pair_sums
from affine_ransac.contour_places import (Places, across_step, around_overlap, batches_of, edge_pairs, overlap_edges,
                                          overlap_places)
from affine_ransac.contour_stitching import GATE_PX, MIN_POINTS, WELL_MEASURED, ContourChoice, EdgePoints, tile_box
from affine_ransac.overlap import overlapping_pairs
from affine_ransac.step_log import StepLog, timed

APART_PX = 2 * GATE_PX  # places closer than this are one place; and an overlap's own freedom in a border or a triangle
STAGE_MOST = 12.5       # the stage's word counts for five spreads (z² / 2) at most: clear edges beat a stage's jump
SURE = 8.0              # borders at least this sure need not wait for surer ones, spreads
DOUBT = 3.0             # an image placed with less than this many spreads to the next best place is named
MOVES = 3               # how often an image asked again may move
BINS = 256              # lined_up: the distances of -1 to 1 gate are counted in so many bins
SAME_NM = 0.01          # positions this close are the same: lined_up moves on until then, solved tells no closer apart


class Lists(NamedTuple):
    """The places of all overlaps end to end (contour_places.Places), each overlap's by rising y: for compiled loops."""
    first: np.ndarray     # (m,) the images of each overlap
    second: np.ndarray
    start: np.ndarray     # (m + 1,) overlap e's places are rows start[e]:start[e + 1]
    overlap: np.ndarray   # (P,) the overlap of each place
    xy: np.ndarray        # (P, 2) nm
    against: np.ndarray   # (P,) spreads
    good: np.ndarray      # (P,) whether it fits as well as its overlap's best one
    measures: np.ndarray  # (P, 3)
    weight: np.ndarray    # (m,)
    veto: np.ndarray      # (m,)
    apart_nm: float       # APART_PX
    stage_nm: float       # stage_error()


class Word(NamedTuple):
    """What a border says of the shift of the images on its one side (border_word)."""
    x: float       # nm, from where they are now
    y: float
    sure: float    # the lead over the next best place, in spreads
    places: int    # separate places the edges leave open, the stage aside
    stays: bool    # the place is the present one


@dataclass
class AllAtOnce:
    """All images placed at once (placed_all_at_once)."""
    corrections: np.ndarray        # (n, 2) added to the stage positions, nm; NaN: left out
    choices: list[ContourChoice]   # per image placed, over the overlaps that fit, as placed_by_contours reports them
    doubtful: list[int]            # the images placed without being sure of it (DOUBT): another place fits nearly as
                                   # well, or their overlaps hold too few edges to tell; or no overlap fits in the end
    astray: list[tuple[int, int]]  # the overlaps whose edges do not lie on each other in the end (overlaps_astray)


def lists_of(pairs: list, places: list[Places], bin_nm: float) -> Lists:
    """Good: within three spreads of the best, somewhat more where an overlap has many places, as one of many looks
    better by luck."""
    count = np.array([len(p.xy) for p in places])
    overlap, xy = np.repeat(np.arange(len(places)), count), np.concatenate([p.xy for p in places])
    against, measures = np.concatenate([p.against for p in places]), np.concatenate([p.measures for p in places])
    good = against < np.sqrt(9 + 2 * np.log(np.maximum(count, 1)))[overlap]
    rising = np.lexsort((xy[:, 1], overlap))
    lists = Lists(np.array([i for i, _, _ in pairs], int), np.array([j for _, j, _ in pairs], int),
                  np.cumsum(np.r_[0, count]), overlap, xy[rising], against[rising], good[rising], measures[rising],
                  np.array([p.weight for p in places]), np.array([p.veto for p in places]), APART_PX * bin_nm, np.inf)
    return lists._replace(stage_nm=stage_error(lists))


def only(lists: Lists, keep: np.ndarray) -> Lists:
    """The lists with these places alone (a bool array)."""
    overlap = lists.overlap[keep]
    return lists._replace(start=np.searchsorted(overlap, np.arange(len(lists.start))), overlap=overlap,
                          xy=lists.xy[keep], against=lists.against[keep], good=lists.good[keep],
                          measures=lists.measures[keep])


def one_way(measures: np.ndarray) -> np.ndarray:
    """Whether edges with these sums of n n^T ((K, 3) xx, xy, yy) fix a position in one direction only."""
    xx, xy, yy = measures.T
    middle, half = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
    return middle - half < WELL_MEASURED * (middle + half)


def stage_error(lists: Lists) -> float:
    """The stage's typical error between neighbours (nm, each way): how far from the stage the overlaps fit whose edges
    leave one place only; where these are few, every overlap's place nearest the stage. Half of all normal errors in
    two directions are longer than 1.18 of it, across straight lines, where one direction shows, 0.67."""
    away = np.hypot(lists.xy[:, 0], lists.xy[:, 1]) / np.where(one_way(lists.measures), 0.6745, 1.1774)
    nearest, farthest = np.full(len(lists.weight), np.inf), np.zeros(len(lists.weight))
    np.minimum.at(nearest, lists.overlap[lists.good], away[lists.good])
    np.maximum.at(farthest, lists.overlap[lists.good], away[lists.good])
    has = np.isfinite(nearest)
    alone = has & (farthest - nearest < lists.apart_nm)
    used = alone if alone.sum() >= max(8, 0.2 * has.sum()) else has
    return max(float(np.median(nearest[used])), lists.apart_nm / 3) if used.any() else np.inf


@numba.njit(cache=True, nogil=True)
def word_of(lists, e, x, y):
    """What overlap e says against its shift being (x, y): the least of its places within apart_nm of that each way,
    and that place's row; its veto and -1 where none is."""
    a, b = lists.start[e], lists.start[e + 1]
    against, row = lists.veto[e], -1
    for k in range(a + np.searchsorted(lists.xy[a:b, 1], y - lists.apart_nm), b):
        if lists.xy[k, 1] > y + lists.apart_nm:
            break
        if lists.against[k] < against and abs(lists.xy[k, 0] - x) <= lists.apart_nm:
            against, row = lists.against[k], k
    return against, row


@numba.njit(cache=True, nogil=True)
def closing(lists, triangles):
    """Which places close a triangle with a good place of each of its two other overlaps: a bool array. triangles:
    (T, 3) the overlaps of three images a < b < c: a-b, b-c, a-c, the shift of the last the sum of the others'."""
    closes = np.zeros(len(lists.xy), np.bool_)
    for ab, bc, ac in triangles:
        for e, other, last, way in ((ab, bc, ac, 1), (bc, ab, ac, 1), (ac, ab, bc, -1)):
            for k in range(lists.start[e], lists.start[e + 1]):
                for o in range(lists.start[other], lists.start[other + 1]):
                    if closes[k]:
                        break
                    if lists.good[o]:
                        row = word_of(lists, last, lists.xy[k, 0] + way * lists.xy[o, 0],
                                      lists.xy[k, 1] + way * lists.xy[o, 1])[1]
                        closes[k] = row >= 0 and lists.good[row]
    return closes


def confirmed(lists: Lists) -> np.ndarray:
    """Which places have a say when the islands are joined: those that close a triangle, and all places of an overlap
    that is part of none. An overlap that surely reads a wrong place would else start an island of its own around it,
    and a whole region would lie off."""
    of, later = {}, {}
    for e in np.flatnonzero(np.diff(lists.start)).tolist():
        i, j = int(lists.first[e]), int(lists.second[e])
        of[i, j] = e
        later.setdefault(i, set()).add(j)
    triangles = [(e, of[j, k], of[i, k]) for (i, j), e in of.items() for k in later[i] & later.get(j, set())]
    triangles = np.array(triangles, int).reshape(-1, 3)
    return closing(lists, triangles) | ~np.isin(lists.overlap, triangles)


@numba.njit(cache=True, nogil=True)
def groups_of(at, apart_nm):
    """Shifts within apart_nm of one another (in x and in y), directly or over others, are one place: its number for
    each."""
    rising = np.argsort(at[:, 1])
    y = at[rising, 1]
    group, waiting, found = np.full(len(at), -1), np.empty(len(at), np.int64), 0
    for k in range(len(at)):
        if group[k] >= 0:
            continue
        group[k], waiting[0], left = found, k, 1
        while left:
            left -= 1
            a = waiting[left]
            for s in range(np.searchsorted(y, at[a, 1] - apart_nm), len(at)):
                if y[s] > at[a, 1] + apart_nm:
                    break
                b = rising[s]
                if group[b] < 0 and abs(at[a, 0] - at[b, 0]) <= apart_nm:
                    group[b], waiting[left] = found, b
                    left += 1
        found += 1
    return group


@numba.njit(cache=True, nogil=True)
def tried(lists, member, sign, now):
    """The shifts of a border (border_word's arguments) that are on any of its overlaps' lists, one for each pixel that
    has some: along straight lines all overlaps list the same ones. (K, 2) nm."""
    total, k = 0, 0
    for e in member:
        total += lists.start[e + 1] - lists.start[e]
    at = np.empty((total, 2))
    for m in range(len(member)):
        for row in range(lists.start[member[m]], lists.start[member[m] + 1]):
            at[k, 0], at[k, 1] = sign[m] * (lists.xy[row, 0] - now[m, 0]), sign[m] * (lists.xy[row, 1] - now[m, 1])
            k += 1
    pixel = np.floor(at * APART_PX / lists.apart_nm)
    pixel = pixel[:, 1] * 2.0 ** 24 + pixel[:, 0]
    order = np.argsort(pixel, kind="mergesort")  # the first of each pixel stays first
    first = np.ones(total, np.bool_)
    first[1:] = pixel[order[1:]] != pixel[order[:-1]]
    return at[order[first]]


@numba.njit(cache=True, nogil=True)
def border_word(lists, member, sign, now):
    """What the overlaps along a border (member) say together of the shift of the images on its one side: a Word's
    fields. sign: 1 where that side has the overlap's second image, -1 where it has the first; now: (len(member), 2)
    the overlap's shift as the images lie now. A place d of an overlap is then the shift sign (d - now).

    Every place on any of their lists is tried. Each overlap says how many spreads worse it fits there (word_of: with a
    few nm of its own freedom, its veto where it has no place near); these are added up with their weights as
    independent tests are (Stouffer), so that what chance adds in one overlap another takes away. To that comes the
    stage's word: how far the shift lies from where the stage puts the border, by its typical error. The place with the
    lowest sum is taken, made exact by the places the overlaps have there, each by what it measures."""
    at = tried(lists, member, sign, now)
    total = len(at)
    cost, nowhere, blocks, stage_x, stage_y = np.zeros(total), 0.0, 0.0, 0.0, 0.0
    for m in range(len(member)):
        e, weight = member[m], lists.weight[member[m]]
        for k in range(total):
            cost[k] += weight * word_of(lists, e, now[m, 0] + sign[m] * at[k, 0], now[m, 1] + sign[m] * at[k, 1])[0]
        nowhere += weight * lists.veto[e]
        blocks += weight ** 2
        stage_x -= weight ** 2 * sign[m] * now[m, 0]
        stage_y -= weight ** 2 * sign[m] * now[m, 1]
    blocks = max(blocks, 1.0)
    worse = (cost - cost.min()) / math.sqrt(blocks)
    away = (at[:, 0] - stage_x / blocks) ** 2 + (at[:, 1] - stage_y / blocks) ** 2
    against = worse ** 2 / 2 + np.minimum(away / (2 * lists.stage_nm ** 2), STAGE_MOST)
    taken, group = np.argmin(against), groups_of(at, lists.apart_nm)

    second = (nowhere - cost.min()) ** 2 / blocks / 2  # a shift that none of them lists
    is_open, stays = np.zeros(group.max() + 1, np.bool_), False
    limit = math.sqrt(9 + 2 * math.log(len(is_open)))
    for k in range(total):
        is_open[group[k]] |= worse[k] < limit
        if group[k] != group[taken]:
            second = min(second, against[k])
        elif abs(at[k, 0]) <= lists.apart_nm and abs(at[k, 1]) <= lists.apart_nm:
            stays = True

    x, y = at[taken, 0], at[taken, 1]
    sums = np.zeros(5)  # contour_places.across_step's
    for m in range(len(member)):
        row = word_of(lists, member[m], now[m, 0] + sign[m] * x, now[m, 1] + sign[m] * y)[1]
        if row >= 0:
            xx, xy, yy = lists.measures[row]
            dx, dy = sign[m] * (lists.xy[row, 0] - now[m, 0]) - x, sign[m] * (lists.xy[row, 1] - now[m, 1]) - y
            sums += np.array([xx, xy, yy, xx * dx + xy * dy, xy * dx + yy * dy])
    dx, dy = across_step(sums[0], sums[1], sums[2], sums[3], sums[4])
    return x + dx, y + dy, math.sqrt(2 * max(second - against[taken], 0.0)), is_open.sum(), stays


@numba.njit(cache=True, nogil=True)
def border_words(lists, member, sign, now, start, borders):
    """border_word of some borders, border b's overlaps being the rows start[b]:start[b + 1] of member, sign and now:
    (len(borders), 5)."""
    words = np.empty((len(borders), 5))
    for k in range(len(borders)):
        part = slice(start[borders[k]], start[borders[k] + 1])
        x, y, sure, places, stays = border_word(lists, member[part], sign[part], now[part])
        words[k] = np.array([x, y, sure, places, stays])
    return words


def asked(lists: Lists, t: np.ndarray, borders: list[tuple[list[int], list[int]]]) -> list[Word]:
    """border_word of every border (its overlaps, and which side has each one's second image) with the images where t
    (n, 2) puts them, on the CPU threads."""
    if not borders:
        return []
    start = np.cumsum([0] + [len(member) for member, _ in borders])
    member = np.concatenate([member for member, _ in borders])
    sign = np.concatenate([sign for _, sign in borders]).astype(float)
    now = t[lists.second[member]] - t[lists.first[member]]
    parts = np.array_split(np.arange(len(borders)), min(len(borders), 4 * current().threads))
    words = np.concatenate(current().map(lambda part: border_words(lists, member, sign, now, start, part), parts))
    return [Word(x, y, sure, int(places), bool(stays)) for x, y, sure, places, stays in words.tolist()]


def joined(lists: Lists, t: np.ndarray, island: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """The islands joined to larger ones as far as overlaps with a place reach. t: (n, 2) nm where the images lie, from
    their stage positions; island: the number of each one's. Returns both as they are then, and for every join less
    sure than DOUBT the images on its smaller side (a bool array). In every round the borders that are the surest of
    both their islands are joined, except the weak ones (less than half as sure as the surest, and than SURE): they
    wait, as they may still grow."""
    t, island, weak = t.copy(), island.copy(), []
    says, words = np.flatnonzero(np.diff(lists.start)), {}
    while True:
        says = says[island[lists.first[says]] != island[lists.second[says]]]  # those inside an island stay there
        borders = {}  # two islands -> the overlaps between them, and which of the two has each one's second image
        for e, a, b in zip(says.tolist(), island[lists.first[says]].tolist(), island[lists.second[says]].tolist()):
            member, sign = borders.setdefault((min(a, b), max(a, b)), ([], []))
            member.append(e)
            sign.append(1 if a < b else -1)
        if not borders:
            return t, island, weak
        new = list(borders.keys() - words.keys())  # those that did not change are not asked again
        words.update(zip(new, asked(lists, t, [borders[border] for border in new])))
        in_order = sorted(borders, key=lambda border: (words[border].sure, border))
        surest = {}  # of each island: the surest comes last, so it stays
        for a, b in in_order:
            surest[a] = surest[b] = a, b
        enough, changed = min(SURE, words[in_order[-1]].sure / 2), set()
        for a, b in in_order:
            word = words[a, b]
            if surest[a] == surest[b] == (a, b) and word.sure >= enough:
                moving, staying = island == b, island == a
                if word.sure < DOUBT:
                    weak.append(moving if moving.sum() <= staying.sum() else staying)
                t[moving] += word.x, word.y
                island[moving] = a
                changed |= {a, b}
        words = {border: word for border, word in words.items() if not changed & set(border)}


def islands_of(lists: Lists, n: int) -> tuple[Lists, np.ndarray, np.ndarray, list[np.ndarray]]:
    """All images joined by the places a triangle confirms; the images these do not hold then by all places of the
    overlaps that lead to them. Returns the lists of the places that had a say so far, and what joined() returns."""
    keep = confirmed(lists)
    t, island, weak = joined(only(lists, keep), np.zeros((n, 2)), np.arange(n))
    lists = only(lists, keep | (island[lists.first] != island[lists.second])[lists.overlap])
    t, island, more = joined(lists, t, island)
    return lists, t, island, weak + more


def asked_again(lists: Lists, t: np.ndarray, island: np.ndarray) -> tuple[np.ndarray, dict[int, Word]]:
    """Every image asked against all its neighbours in its island together: one whose place is another one moves there,
    the surest first, no two neighbours in one round, each at most MOVES times; until none wants to. Returns the
    positions and every image's last word (none: an image alone)."""
    t, member, sign, near = t.copy(), {}, {}, {}
    for e in np.flatnonzero((island[lists.first] == island[lists.second]) & (np.diff(lists.start) > 0)).tolist():
        i, j = int(lists.first[e]), int(lists.second[e])
        for k, other, way in ((i, j, -1), (j, i, 1)):
            member.setdefault(k, []).append(e)
            sign.setdefault(k, []).append(way)
            near.setdefault(k, {k}).add(other)
    words, moved = {}, Counter()
    while True:
        new = list(member.keys() - words.keys())
        words.update(zip(new, asked(lists, t, [(member[k], sign[k]) for k in new])))
        wants = [k for k, word in words.items() if not word.stays and moved[k] < MOVES]
        if not wants:
            return t, words
        busy = set()
        for k in sorted(wants, key=lambda k: (-words[k].sure, k)):
            if not busy & near[k]:
                t[k] += words[k].x, words[k].y
                moved[k] += 1
                busy |= near[k]
        for k in busy:
            words.pop(k, None)


def still_weak(lists: Lists, t: np.ndarray, island: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """The images of those groups (bool arrays) that are not sure (DOUBT) of their place in the end either, each group
    asked as one against all images around it: a bool array."""
    weak, borders = np.zeros(len(t), bool), []
    says = (np.diff(lists.start) > 0) & (island[lists.first] == island[lists.second])
    for group in groups:
        second = group[lists.second]
        border = np.flatnonzero(says & (group[lists.first] != second))
        borders.append((border, np.where(second[border], 1, -1)))
    for group, word in zip(groups, asked(lists, t, borders)):
        if word.sure < DOUBT or not word.stays:
            weak |= group
    return weak


def own_places(lists: Lists, t: np.ndarray) -> np.ndarray:
    """Per overlap the place of its own that t means: the one with the least sum of squares of the spreads it fits worse
    than the overlap's best and of its distance from where t puts the images, in apart_nm. (m, 2) nm, NaN of an overlap
    without a place."""
    off = lists.xy - (t[lists.second] - t[lists.first])[lists.overlap]
    cost = np.maximum(lists.against, 0) ** 2 + (off ** 2).sum(axis=1) / lists.apart_nm ** 2
    falling = np.argsort(-cost, kind="stable")  # the least comes last, so it stays
    own = np.full((len(lists.weight), 2), np.nan)
    own[lists.overlap[falling]] = lists.xy[falling]
    return own


@numba.njit(cache=True, nogil=True)
def trimmed(sums):
    """Of overlaps whose pairs are summed by their distance across the edge (sums: (n, BINS, COLUMNS), pair_sums), per
    overlap: the move x, y that brings the edges onto each other, the pairs further than three robust spreads from the
    median left out; the sums of n n^T (xx, xy, yy) of those kept; the pairs; and the mean square distance before the
    move, each counted at most at three spreads. As contour_stitching.lined_up and capped_rms, medians to a bin."""
    found, half = np.zeros((len(sums), 7)), BINS / 2
    for e in range(len(sums)):
        count = sums[e, :, 6]
        pairs, middle, spread = count.sum(), 0, 0
        if pairs < 3:
            continue
        while count[:middle + 1].sum() < pairs / 2:
            middle += 1
        while count[max(middle - spread, 0):middle + spread + 1].sum() < pairs / 2:
            spread += 1
        limit = 3 * 1.4826 * (spread + 0.5)  # bins
        kept, square = np.zeros(sums.shape[2]), 0.0
        for b in range(BINS):
            if abs(b - middle) <= limit:
                kept += sums[e, b]
            square += sums[e, b, 5] if abs(b + 0.5 - half) <= limit else count[b] * (limit / half) ** 2
        found[e, 0], found[e, 1] = across_step(kept[0], kept[1], kept[2], kept[3], kept[4])
        found[e, 2:5], found[e, 5], found[e, 6] = kept[:3], pairs, square / pairs
    return found


def lined_up(edges: list[EdgePoints], boxes: list, pairs: list, shift_nm: np.ndarray, bin_nm: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """contour_stitching.lined_up of these overlaps (pairs; edges, boxes: overlap_places') from their shifts ((m, 2)
    nm), in batches on the GPUs, or on the CPU threads: (the shifts made exact; per overlap the sums of n n^T of the
    pairs kept, xx, xy, yy, the pairs and their mean square distance, nm²). A batch gathers its edge points itself:
    kept since the search, those of all overlaps would take nearly as much memory again as the images' own."""
    gate = GATE_PX * bin_nm

    def points_of(e):
        i, j, _ = pairs[e]
        return overlap_edges(around_overlap(edges[i], boxes[i], edges[j], boxes[j], APART_PX, bin_nm, shift_nm[e]),
                             bin_nm)

    def work(batch, xp):
        points = edge_pairs(current().map(points_of, batch))
        points = points if xp is np else points.on(xp)
        move, found, active = np.zeros((len(batch), 2)), np.zeros((len(batch), 7)), np.arange(len(batch))  # in gates
        for _ in range(10):
            found[active] = trimmed(pair_sums(xp, points, active, move[active], move[active], BINS, DISTANCES))
            move[active] += found[active, :2]
            active = active[np.hypot(found[active, 0], found[active, 1]) * gate >= SAME_NM]
            if not len(active):
                break
        return shift_nm[batch] + move * gate, found[:, 2:] * [1, 1, 1, 1, gate ** 2]

    shift, measured = shift_nm.copy(), np.zeros((len(pairs), 5))
    batches = batches_of(boxes, pairs, APART_PX, bin_nm, 8 * current().cells_at_once())  # few cells hold an edge point
    for batch, (exact, sums) in zip(batches, current().batches(work, batches)):
        shift[batch], measured[batch] = exact, sums
    return shift, measured


class Springs:
    """The overlaps as springs between their images, each as stiff as its edges measure, only the ways they do: the
    positions where all of them pull least, as moves from where the images are."""

    def __init__(self, n: int, first, second, pull, measures):
        """pull: (m, 2) nm how far each overlap would move its second image against its first; measures: (m, 3)."""
        self.n, self.first, self.second, self.pull = n, first, second, pull
        xx, xy, yy = measures.T
        middle, half = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
        self.stiff, self.both = middle + half, ~one_way(measures)
        small = np.where(self.both, middle - half, 0.0)
        angle = 0.5 * np.arctan2(xy, (xx - yy) / 2)
        ux, uy = np.cos(angle), np.sin(angle)
        self.across = np.column_stack([ux, uy])
        self.xx, self.yy = self.stiff * ux ** 2 + small * uy ** 2, self.stiff * uy ** 2 + small * ux ** 2
        self.xy = (self.stiff - small) * ux * uy
        blocks = [(first, first, 1), (second, second, 1), (first, second, -1), (second, first, -1)]
        self.rows = np.concatenate([2 * a + p for a, _, _ in blocks for p in (0, 0, 1, 1)])
        self.columns = np.concatenate([2 * b + q for _, b, _ in blocks for q in (0, 1, 0, 1)])
        self.values = np.concatenate([s * v for _, _, s in blocks for v in (self.xx, self.xy, self.xy, self.yy)])

    def rest(self, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Least squares, each overlap's stiffness times its weight: (the images' moves (n, 2); how far each overlap
        still is from its own shift, nm, the ways it measures). A way nothing measures (along straight lines) is held
        where it is by a ten-millionth of the usual stiffness."""
        stiffness = sparse.csc_matrix((self.values * np.tile(weight, 16), (self.rows, self.columns)), (2 * self.n,) * 2)
        stiffness = stiffness + 1e-7 * self.stiff.mean() * weight.mean() * sparse.identity(2 * self.n, format="csc")
        force, (px, py) = np.zeros((self.n, 2)), self.pull.T
        each = weight[:, None] * np.column_stack([self.xx * px + self.xy * py, self.xy * px + self.yy * py])
        np.add.at(force, self.second, each)
        np.add.at(force, self.first, -each)
        solver = splu(stiffness, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        moves = solver.solve(force.ravel()).reshape(-1, 2)
        left = self.pull - (moves[self.second] - moves[self.first])
        return moves, np.where(self.both, np.hypot(left[:, 0], left[:, 1]), np.abs((left * self.across).sum(axis=1)))


def solved(springs: Springs) -> tuple[np.ndarray, np.ndarray]:
    """All positions together: Springs.rest's moves and distances left. First the smallest sum of distances (least
    squares again and again, each overlap weighted by one over its distance), where an overlap that does not fit stays
    off by all of it instead of pulling its neighbours along; an image most of whose overlaps disagree is trusted less,
    so that its neighbours do not follow it. From there least squares, an overlap off by more than three times the
    usual weighted down by the square of that."""
    first, second = springs.first, springs.second
    if not len(first):
        return np.zeros((springs.n, 2)), np.zeros(0)
    of_image = [np.flatnonzero((first == k) | (second == k)) for k in range(springs.n)]
    trust, off = np.ones(springs.n), springs.rest(np.ones(len(first)))[1]

    def usual() -> float:
        return max(1.4826 * float(np.median(off)), SAME_NM)

    for _ in range(4):
        for _ in range(60):
            before = off
            off = springs.rest(trust[first] * trust[second] / np.maximum(off, 0.3 * SAME_NM))[1]
            if np.abs(off - before).max() < 0.2 * SAME_NM:
                break
        typical = np.array([weighted_median(off[e], springs.stiff[e]) for e in of_image])
        before, trust = trust, np.minimum(1.0, 3 * usual() / np.maximum(typical, 1e-12))
        if np.abs(trust - before).max() < 0.05:
            break
    moves, weight = np.zeros((springs.n, 2)), np.zeros(len(first))
    for _ in range(60):
        before = weight
        weight = trust[first] * trust[second] * np.minimum(1.0, (3 * usual() / np.maximum(off, 1e-12)) ** 2)
        if np.abs(weight - before).max() < 0.005:
            break
        moves, off = springs.rest(weight)
    return moves, off


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value half of the weight lies at or below; 0 of none."""
    if not len(values):
        return 0.0
    order = np.argsort(values, kind="stable")
    total = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(total, total[-1] / 2)]])


def overlaps_astray(lists: Lists, t: np.ndarray, placed: np.ndarray) -> list[tuple[int, int]]:
    """The overlaps of two placed images (a bool array) without a place of their own where t (n, 2) puts these, though
    they hold enough edges to tell (a veto of DOUBT or more; the corner of two images may hold next to none)."""
    off = np.abs(lists.xy - (t[lists.second] - t[lists.first])[lists.overlap]).max(axis=1)
    fits = np.zeros(len(lists.weight), bool)
    fits[lists.overlap[off <= lists.apart_nm]] = True
    astray = placed[lists.first] & placed[lists.second] & ~fits & (lists.veto >= DOUBT)
    return list(zip(lists.first[astray].tolist(), lists.second[astray].tolist()))


def placed_all_at_once(edges: list[EdgePoints], centers: np.ndarray, fovs: np.ndarray, search_nm: float, bin_nm: float,
                       progress=lambda done, total: None, *, log: StepLog | None = None) -> AllAtOnce:
    """All images placed by their contours at the same time. The arguments are placed_by_contours'; progress(overlaps
    looked at, all). The images of the largest island are placed, those no edge joins to it left out (NaN); the image
    with the most edge points paired stays at its stage position (correction 0)."""
    n, pairs = len(edges), overlapping_pairs(centers, fovs)
    if log is not None:
        log.counts.update(images=n, overlaps=len(pairs), edge_points=sum(len(e.xy) for e in edges), grid_cells=0,
                          places=0)
    if not pairs:  # one image, or images that do not overlap: the first alone
        return AllAtOnce(np.where(np.arange(n)[:, None] == 0, [0.0, 0.0], np.nan), [], [], [])
    boxes = [tile_box(center, fov) for center, fov in zip(centers, fovs)]
    lists = lists_of(pairs, overlap_places(edges, boxes, pairs, int(np.ceil(search_nm / bin_nm)), bin_nm, progress,
                                           log=log), bin_nm)
    with timed(log, "join the images into islands"):
        with_a_say, t, island, weak = islands_of(lists, n)
    with timed(log, "ask every image again"):
        t, words = asked_again(with_a_say, t, island)
        weak = still_weak(with_a_say, t, island, weak)

    largest = island == np.bincount(island).argmax()
    between = np.flatnonzero(largest[lists.first] & largest[lists.second] & (np.diff(lists.start) > 0))
    with timed(log, "line every overlap up exactly"):
        shift, measured = lined_up(edges, boxes, [pairs[e] for e in between], own_places(lists, t)[between], bin_nm)
    enough = measured[:, 3] >= MIN_POINTS
    between, shift, measured = between[enough], shift[enough], measured[enough]
    first, second = lists.first[between], lists.second[between]
    with timed(log, "solve all positions together"):
        moves, off = solved(Springs(n, first, second, shift - (t[second] - t[first]), measured[:, :3]))
    t, fits = t + moves, off <= lists.apart_nm

    of_image = np.zeros((n, 5))  # measured of its overlaps that fit added up, the last column as a sum of squares
    for image in (first, second):
        np.add.at(of_image, image[fits], (measured * np.column_stack([np.ones((len(off), 4)), measured[:, 3]]))[fits])
    stays = np.argmax(np.where(largest, of_image[:, 3], -1))
    corrections = np.where(largest[:, None], t - t[stays], np.nan)
    choices, doubtful = [], []
    for k in np.flatnonzero(largest).tolist():
        word = words.get(k, Word(0.0, 0.0, np.inf, 1, True))  # an image alone: nothing asked
        choices.append(choice_of(k, corrections[k], of_image[k], word.places))
        if weak[k] or word.sure < DOUBT or not word.stays or (of_image[k, 3] == 0 and k != stays):
            doubtful.append(k)
    return AllAtOnce(corrections, choices, doubtful, overlaps_astray(lists, t, largest))


def choice_of(k: int, correction: np.ndarray, measured: np.ndarray, places: int) -> ContourChoice:
    """How image k was placed (measured: the sums over its overlaps of n n^T (xx, xy, yy), of the pairs and of their
    squared distances)."""
    pairs, squares = measured[3:]
    if not pairs:
        return ContourChoice(k, correction, 0, np.nan, places, 0)
    directions = 1 if one_way(measured[None, :3])[0] else 2
    return ContourChoice(k, correction, int(pairs), math.sqrt(squares / pairs), places, directions)
