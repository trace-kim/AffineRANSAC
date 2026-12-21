"""Pattern contours against the design, patterns measured wherever the image frames fall (docs/SPEC.md S6, *Contours
against the design*; docs/notes/2026-12-17-patterns-across-images-plan.md).

- joined_outlines(): the clips' outlines joined across the clips: where two neighbouring clips draw the same edge, the
  stretches of outline it lies on are one outline of the stitched design, so a pattern the frame of one clip cuts goes
  on in the next. Per edge point, how many clips draw its edge, so that every edge of the design counts once.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from affine_ransac.contour_design import PlacedClips
from affine_ransac.contour_stitching import EdgePoints, facing_tree
from affine_ransac.overlap import points_in_box


@dataclass
class JoinedOutlines:
    """The clips' outlines joined across the clips (joined_outlines): the outlines of the stitched design."""
    clips: PlacedClips    # the clips' edge points end to end, where the design stitching put them
    outline: np.ndarray   # (P,) the outline of the stitched design each point is on
    held: np.ndarray      # (P,) the clips that draw its edge: 1, plus the neighbours where it found a partner
    stretches: int        # stretches of outline in the clips (DesignEdges.stretch)
    cut: int              # of those, the ones that end at their clip's frame
    going_on: int         # of the cut ones, those that go on in a neighbour's clip
    unjoined: int         # of the cut ones, those that end inside a neighbour's field though its clip has no such edge
    apart: np.ndarray     # where two clips draw the same edge: how far apart, across the edge, nm (one per pair)


def joined_outlines(clips: PlacedClips, neighbours: list[tuple[int, int]], radius_nm: float,
                    margin_nm: float) -> JoinedOutlines:
    """The outlines of the stitched design. For every pair of neighbouring clips, both ways, each point of one inside
    the other's field is paired with the other's nearest point within radius_nm that faces the same way (the tree and
    query of contour_stitching.across_distances); a pair joins the two points' stretches, and the outlines are the
    connected groups of stretches. Stretches, not whole outlines: a clip that draws the area around the patterns has
    one outline round every pattern its frame cuts, and joining whole outlines would join all those patterns.
    margin_nm: how far inside its field a clip's edges stop (contour_design.FRAME_PX)."""
    xy, normals = clips.points.xy, clips.points.normals
    held = np.ones(len(xy), dtype=np.int64)
    links, apart, trees = [], [], {}
    for i, j in neighbours:
        if i not in clips.boxes or j not in clips.boxes:
            continue
        for a, b in ((i, j), (j, i)):
            if clips.start[b + 1] == clips.start[b]:
                continue
            mine = clips.rows(a)[points_in_box(xy[clips.rows(a)], clips.boxes[b], radius_nm - margin_nm)]
            if b not in trees:  # one tree per clip
                theirs = clips.rows(b)
                trees[b] = facing_tree(EdgePoints(xy[theirs], normals[theirs], clips.points.step_nm), radius_nm)
            distance, index = trees[b].query(np.hstack([xy[mine], 2 * radius_nm * normals[mine]]),
                                             distance_upper_bound=radius_nm)
            found = np.isfinite(distance)
            mine, partner = mine[found], clips.start[b] + index[found]
            held[mine] += 1
            links.append(np.column_stack([clips.stretch[mine], clips.stretch[partner]]))
            if a == i:
                apart.append(((xy[partner] - xy[mine]) * normals[partner]).sum(axis=1))
    n_stretches = int(clips.stretch.max()) + 1 if len(clips.stretch) else 0
    pairs = np.concatenate(links) if links else np.empty((0, 2), dtype=np.int64)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_stretches, n_stretches))
    _, of_stretch = connected_components(graph, directed=False)
    cut = np.zeros(n_stretches, bool)
    cut[clips.stretch[clips.end]] = True
    going_on = np.zeros(n_stretches, bool)
    going_on[pairs.ravel()] = True
    return JoinedOutlines(clips, of_stretch[clips.stretch], held, n_stretches, int(cut.sum()),
                          int((cut & going_on).sum()),
                          int(unjoined_ends(clips, cut & ~going_on, neighbours, radius_nm + margin_nm).sum()),
                          np.concatenate(apart) if apart else np.empty(0))


def unjoined_ends(clips: PlacedClips, alone: np.ndarray, neighbours: list[tuple[int, int]],
                  inset_nm: float) -> np.ndarray:
    """(stretches,) bool: of the stretches `alone` (cut, joined to none), those with an end inside a neighbour's
    field by more than inset_nm, where the neighbour's clip should draw the edge on."""
    ends = np.flatnonzero(clips.end & alone[clips.stretch])
    found = np.zeros(len(alone), bool)
    for i, j in neighbours:
        for a, b in ((i, j), (j, i)):
            if a in clips.boxes and b in clips.boxes:
                mine = ends[(ends >= clips.start[a]) & (ends < clips.start[a + 1])]
                inside = points_in_box(clips.points.xy[mine], clips.boxes[b], -inset_nm)
                found[clips.stretch[mine[inside]]] = True
    return found
