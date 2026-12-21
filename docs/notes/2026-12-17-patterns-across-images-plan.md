# Patterns measured wherever the image frames fall: brief for the session that builds it

**Status:** approved by the user on 2026-12-16; building since 2026-12-21: step 1 built (D215), step 2 built (D216, `ANALYSIS` 13, not
12: D214 took 12), step 3 built (D217, `ANALYSIS` 14), step 4 built (D218,
`ANALYSIS` 15): steps 1 to 4, all approved, built; step 5 only if the user asks. Written on
2026-12-17 by the session that found why
the patterns reaching past one image get no value. The session that builds it follows `CLAUDE.md` as always: it
reads the spec parts it touches (S6 *Contours against the design*; S8 *Moving-window affine*, *Per stripe*, *Along
the direction of travel*; S7 and §7 for the RANSAC affine; *Versions and run files*; the rows D30, D123, D171, D192,
D193, D195, D207 to D210), builds every step as one commit, pushes, and tells the user what to check.

## The user's decision

- **The report (2026-12-16):** "The current release app contours method doesn't properly obtain contours for
  core/peri patterns. I found that it can only find a contour when a pattern lies 'fully' within a single image FOV.
  Any pattern that extends beyond a single image doesn't get a position value, and I cannot get any registration data
  from this. Come up with a robust solution that will properly obtain the registration data for any type of contours.
  Propose the method first before implementing."
- **The proposal sent the same day,** its four points in its own words:
  1. "Join the design clips. Where two clips overlap, an outline of one lying on an outline of the other is the same
     outline, so a cut pattern continues in the next clip."
  2. "One measurement per pattern, from every image that sees it. Edge points are paired with the design as now; the
     fit of a shift and a size change is made once per pattern, not once per image."
  3. "Long patterns in pieces. A compact pattern (no longer than one image, edges facing both ways along both its
     axes) keeps one value at its centre, as a hole does. Any other is cut along itself into short pieces, each with
     its own value."
  4. "A straight piece gives a value in one direction. Its two sides say where it is across itself; nothing says
     where it is along. It enters the calibration and maps as that, the other direction 'not measured', never zero.
     Horizontal L/S already works this way for y."
- **Its steps:** "1. Clips joined, one fit per pattern, pieces. Compact patterns get their point wherever the frames
  fall. Saved runs will show as outdated. 2. One-direction values in the moving window and the Registration tab: dx
  map if it measures x, dy map if y, an arrow across the line. 3. The same in the RANSAC affine, judged along its
  direction against the same 0.5 nm. 4. Off by default: the same measurement by place (squares on the stitched
  design) instead of by pattern, to compare." And: "Say go and I build steps 1 to 3, then 4 if you want the
  comparison."
- **The user:** "I will implement it in a new session. Prepare what needs to be done."
- **Scope:** the proposal's steps 1 to 3, which are steps 1 to 4 below (its step 1 is split in two commits). The
  measurement by place (step 5 below) only if the user asks for the comparison.
- **Replaces:** D208's fit per image and per outline, and D209's rule that an outline cut by its clip's frame is
  never a point. D207 (the clips read, their tone, their stitching, every image's offset) stays as it is.

## Why: what the code makes certain

Read in the code, not measured. Not a failed detection: the contours of cut patterns are extracted (open at the image
edge, `features/contours.detect_contours`) and used by the stitching and by the design placement.

- `contour_design.outline_observations` takes only `rows = (fits.directions == 2) & fits.whole`: an outline its clip's
  frame cuts is never a point (D209, to keep one pattern from giving two points at two places).
- The part of a cut outline inside one image mostly has edges facing one way across the cut, so
  `facing_both_ways` does not call it measured both ways either (D208).
- `outline_fits` compares only two gates inside the clip's field (`compared`, `inside`), so a whole outline near the
  frame is measured from part of its edges.
- Outlines measured across only (line-like) are counted in the log line *Patterns against their design* and go no
  further.

## Checked while preparing

Scratch scripts, not in the repo, synthetic edge points: they show that the logic below does what is meant, nothing
about the real images. The code blocks in this brief are the lines that were run.

- **Two images, 100 nm overlap, every pattern moved its own way** (edges 1.5 nm out, noise 0.2 nm; the helpers of
  `tests/test_contour_design.py`): 7 holes, 3 blobs 160 × 40 nm lying on the seam (cut in both clips), a bar ending
  inside the area, a bar leaving it on both sides, a bar inside one image.
  - Today's rule: 8 observations, all on the holes; the blobs and the bars give no point.
  - The method below: the 7 holes and the 3 seam blobs measured both ways, shift and growth within 0.04 nm of what
    was put in; 56 pieces measured across only, within 0.07 nm, the bar that leaves the area among them (its two
    sides are two outlines, measured together).
  - With clips that draw the area around the patterns: the same units, the values within the same 0.07 nm.
- **The four-image folder of `tests/test_release_contour_design.py`** (`write_folder`, on the helpers of
  `tests/test_release_design_side.py`), either clip tone: 376 stretches of outline in the clips become 343 outlines
  of the stitched design (398 outlines in the clips drawn as patterns, 320 drawn as the area around them).
- **Every design edge must count once.** In an overlap two clips draw the same edge. Counted twice, a seam blob
  fails the test for "faces both ways along both axes" (its ends 40 nm against 520 nm of sides), and its fit is
  reported across only. Counted once it is whole and measured both ways. See *Pitfalls*.
- **The affine with one-way values** (`fit_affine_across`, step 3): with every point two-way it equals `fit_affine`
  to 3e-13 (not bit for bit); with x-only values the y row stays the identity's; a mix recovers all six terms.
- **Cost on the development PC,** which depends on the counts only: 25 clips of 1.44 µm at 1.5 nm, 192 outlines and
  72,500 design edge points each: joining 0.16 s, units 0.02 s per clip; one image of 290,000 contour edge points (a
  point every 0.4 nm, a guess): its pairs 0.24 s, its units' fits 0.07 s. About half a second per image in all. The
  user's counts (2026-12-16): 100 to 200 patterns per image, about 1.5 nm per pixel, 78 images in the test run, about
  3000 in a folder. How many contour edge points their images give is not known.

## Step 1. The clips' outlines joined across the clips (log only, no result changes)

Small, and its log line tells on the real clips whether the method's main assumption holds.

- **`DesignEdges.stretch`** (M,): the stretch of outline each point is on. A stretch is the kept points of one ring
  that follow each other with no point left out between them. A whole ring is one stretch; a ring the frame cuts gives
  one per run. From what `design_edges` keeps, per ring (`keep` below: a mask over one ring's points in their
  order); `reversed()` carries it.

  ```python
  start = keep & ~np.roll(keep, 1)         # per ring: a kept point after one left out starts a stretch
  label = np.cumsum(start)
  label[label == 0] = max(label.max(), 1)  # before the first start: on the last stretch (the ring is closed)
  ```

- **`joined_outlines`** (new; a new module such as `contour_units.py` keeps `contour_design.py` readable). Input: the
  clips facing as the contours' (after `clip_tone`), where the design stitching put them (`centers +
  design_corrections`; a clip that is missing, None, or not stitched, its correction NaN, takes no part), and
  `tile_neighbours`. Called in `placed_on_design` after the clips' stitching.
  - For every pair of neighbouring clips, both ways: each point of one is paired with the nearest point of the other
    within `group_radius_nm` that faces the same way. Same tree and query as `across_distances`:
    `facing_tree(theirs, radius).query(np.hstack([xy, 2 * radius * normals]), distance_upper_bound=radius)`.
  - A pair links the two points' stretches. The outlines of the stitched design are the connected groups of
    stretches (`scipy.sparse.csgraph.connected_components`).
  - `held` (M,) per point: the clips that draw its edge, 1 plus the neighbours where it found a partner. Its inverse
    is the weight that counts every edge once.
  - Stretches, not rings: a clip that draws the area around the patterns has one ring round every pattern its frame
    cuts, and joining rings would make one pattern of them all.
- **Log,** one line, and its time as a *Design comparison time* line:
  "Design outlines across the clips: {stretches} stretches of outline in {n} clips -> {outlines} outlines of the
  stitched design. {cut} stretches end at a clip's frame: {on} go on in a neighbour's clip, {border} end where no
  other clip reaches. Where two clips draw the same edge, the two lie {median} nm apart (median), {p95} nm for 1 in
  20." And with `!!`: "{n} stretches end inside a neighbour's field, yet its clip draws no such edge within
  group_radius_nm {r} nm: those patterns stay cut there (clips that do not agree; raise group_radius_nm?)".
- `ANALYSIS` unchanged: nothing reads the outlines yet.

## Step 2. Units, and one fit per unit from every image that sees it

**Units,** from the design alone, so the same folder gives the same units in every run. A unit is a set of design
edge points. `image_nm = sizes.min(axis=0)`; `piece_nm` a new setting, 0 = a tenth of the image's shorter side (the
ten slices of D171). In every test below an edge counts once (`weight = 1 / held`).

1. **A whole pattern:** an outline of the stitched design no longer than one image along x and y, whose own edges
   face both ways along both their axes (`facing_both_ways(...)[1].all()`). One unit, as a hole.
2. **Any other outline is cut in two across its longer way, again and again** (`pieces` below): always while it is
   longer than one image, so nothing farther apart than one image is measured together; while longer than `piece_nm`
   only if both halves keep edges facing both ways along some way. So a line is cut along itself and never between
   its two sides; a comb or a frame is cut where its shape allows.
3. **Pieces that face one way only on their own** (a line that never ends inside the measured area has its two sides
   as two outlines) are put together, whatever outline they are from, and cut the same way: by place.
4. What then still faces one way only is not measured (counted).

```python
def measurable(normals, weight) -> bool:
    """Edges facing both ways along some way, every edge counted once (weight: 1 / the clips that draw it)."""
    return weight.sum() >= MIN_OUTLINE_PAIRS and bool(facing_both_ways(normals * np.sqrt(weight)[:, None])[1].any())


def pieces(xy, normals, weight, rows, piece_nm, image_nm) -> list[np.ndarray]:
    low, high = xy[rows].min(axis=0), xy[rows].max(axis=0)
    for axis in np.argsort(low - high):  # the longer way first
        if high[axis] - low[axis] <= piece_nm:
            break
        left = xy[rows, axis] < (low[axis] + high[axis]) / 2
        a, b = rows[left], rows[~left]
        if high[axis] - low[axis] > image_nm[axis] or (measurable(normals[a], weight[a])
                                                       and measurable(normals[b], weight[b])):
            return (pieces(xy, normals, weight, a, piece_nm, image_nm)
                    + pieces(xy, normals, weight, b, piece_nm, image_nm))
    return [rows]
```

A unit's place on the mask (its design position) is the middle of its points' box: it does not move with how many
clips draw an edge.

**Pairs.** Per image placed on its design (`DesignPlacement.offsets`), as `outline_fits` pairs now, with two changes:

- against **its own clip and, beyond its field, its neighbours' clips**: the selection `around(k)` of
  `design_offsets` (its own clip's points; a neighbour's only outside `boxes[k]` shrunk by `FRAME_PX` pixels). Make
  that selection one helper both use. All the image's contour edge points are paired, not only those two gates
  inside the field.
- a pair keeps its design point (its row in the clips' points put end to end) and one distance:

  ```python
  mine = sem[k].moved(sem_corrections[k] - offsets[k])     # onto the design, only to find each point's design edge
  # ... nearest design point within design_tolerance_nm facing the same way, as now ...
  beyond = ((mine.xy[found] + offsets[k] - design_xy[point]) * design_normals[point]).sum(axis=1)
  ```

  `beyond` is how far the contour edge lies beyond its design edge where the two stitchings put them: the image's
  offset is taken off to pair and put back to measure, so that pairs of several images can be fitted together.
- `corner_margin_nm` leaves pairs out by the design point's `to_corner`, as now.

**The fit,** once per unit, on its pairs from every image (`outline_shift`'s fit, signs turned):

```python
rows = np.column_stack([normals, np.ones(len(beyond))])
solution = np.linalg.lstsq(rows, beyond, rcond=None)[0]
left = beyond - rows @ solution
keep = np.abs(left - np.median(left)) <= 3 * 1.4826 * np.median(np.abs(left - np.median(left))) + 1e-9
solution = np.linalg.lstsq(rows[keep], beyond[keep], rcond=None)[0]
shift, growth = solution[:2], solution[2]  # SEM - design; the contour edges outside their design edges
axes, ways = facing_both_ways(normals[keep] * np.sqrt(weight[keep])[:, None])  # every edge once
```

At least `MIN_OUTLINE_PAIRS` pairs. `ways.all()`: `shift` both ways. One way: `across = axes[:, ways][:, 0]` and
`across @ shift`; along the line NaN, never zero. No way: not measured. Per unit also: the pairs, those kept, the rms
left (`capped_rms`), the images its kept pairs came from.

**The calibration's points** (this step: the units measured both ways; the others are counted, as now).

- Per unit: design = its place, SEM = that plus its shift.
- `Observations` and `members`: one row per unit and image that gave it kept pairs, all rows of a unit alike. So the
  moving window per stripe or per group still corrects a unit by the windows of each stripe that saw it (D123).
  `merge_observations` is no longer called for a contour run: a unit is one pattern already.
- `sem_points`, `design_points` per image from those rows, as now.
- Then `calibrated`, unchanged.

**Log** (the user types counts from these; keep each number named):

- "Patterns to measure: {units} units = {whole} whole patterns (no longer than one image, their outline facing both
  ways along both axes), {piece} pieces of {long} longer patterns, {together} pieces measured together (outlines
  that face one way on their own); {one_way} left facing one way only. Pieces up to {piece_nm} nm (piece_nm)".
- "Patterns against their design: {both} measured both ways, {across} across only (x {..}, y {..}, oblique {..}),
  {none} not measured (their edges face one way only), {few} with under 6 contour edge points; {several} of those
  measured took their edges from several images".
- The two statistics lines as now (shift less the images' offsets, growth, rms left), per unit.
- "Measured from several images: on the same unit, two images' contours lie {median} nm apart (the difference of
  their mean distance left by the fit; median over the units), {max} nm at most". This is the evidence for the
  assumption that the contour sits at the same place on the white band in neighbouring images.
- As now: the share of an image's contour edge points on a design edge, the corners left out, `!!` the images with
  whole outlines that have no contour.
- "{both} patterns measured both ways: the calibration's points" (the line about outlines cut by the frame goes).
- *Design comparison time* lines for the units and for measuring them; "Pairs retained: … GiB".

**Removed:** `outline_fits`, `outline_row`, `OutlineFits`, `outline_observations`, and whatever of
`DesignEdges` nothing reads any more.

`ANALYSIS` 12. `EXTRACTION`, `FORMAT` and the store keys unchanged (`piece_nm` is no extraction setting, so a change
of it reads the images from the store).

## Step 3. Values measured one way: the moving window, the run file, the Registration tab

**Data.** One array of contacts, as now, with one flag; empty or missing means every contact both ways, so every
other kind of run and every saved run reads as before.

- `ReleaseResult.across` (M, 2): per contact the one way it is measured (unit vector); NaN rows: both ways. Saved as
  an optional array. `Observations.across` the same per observation (a field with a default: `_get_fields` reads
  files without it). The fit's axis has no sign of its own: turn it so that its larger component is positive, and a
  value along it reads as dx or dy as it is.
- A one-way contact's `sem_nm` is its design position plus its shift along `across`. Its place along the line is
  not known: nothing may read it as measured zero.
- `MovingWindowResult.across_nm` (N,): a one-way contact's residual along its `across` (NaN: both ways); optional.
  Its `residuals[:, c]` is that value where `across` lies along axis c within `AXIS_TOLERANCE` (|sine| ≤ 0.01, about
  0.6°: the unknown shift along the line, some nm, then adds under a hundredth of itself), else NaN. An oblique line
  has NaN in both and its value in `across_nm` alone.

**The fit.** `geometry/affine.fit_affine_across` (new, below): a two-way point gives two equations, a one-way one
gives one, along its `across`. Unknowns are the affine's difference from the identity, coordinates scaled, least
norm: a term the values cannot tell stays the identity's.

```python
def fit_affine_across(src, dst, across, rcond=1e-9) -> np.ndarray:
    one = np.isfinite(across[:, 0])
    scale = max(np.abs(src).max(), 1e-12)
    basis = np.column_stack([src / scale, np.ones(len(src))])
    zero = np.zeros_like(basis)
    rows = np.vstack([np.hstack([basis[~one], zero[~one]]), np.hstack([zero[~one], basis[~one]]),
                      np.hstack([across[one, :1] * basis[one], across[one, 1:] * basis[one]])])
    move = dst - src
    values = np.concatenate([move[~one, 0], move[~one, 1], (move[one] * across[one]).sum(axis=1)])
    model = np.eye(3)
    model[:2] += np.linalg.lstsq(rows, values, rcond=rcond)[0].reshape(2, 3) / [scale, scale, 1.0]
    return model
```

**The moving window.** `moving_window_affine(..., across=None)` and the per-stripe and per-group forms:

- `across` None: today's code path, untouched, so every other run gives its numbers bit for bit.
- Given: each window fitted by `fit_affine_across`; a window still needs 3 values, of either kind.
- Per stripe and per group, a contact's residual is the mean over its observations per component, over the finite
  ones (today the test is on y alone, for horizontal L/S).
- Horizontal L/S keeps its own `y_only` path.

**`stitch_by_contours`:** the units measured across only join the calibration's points. Fewer than 3 values of
either kind: a failed run, as now.

**Registration tab** (`RegistrationView`; nothing regrouped, no new control):

- A contact is shown if any of dx, dy or its across value is finite (`corrected` reads y alone today).
- dx map and its profiles: the contacts that measure x; dy likewise. The means per row and per column and the grid
  average are taken per component over the finite values. `row_means`, `band_means` and `grid_means` can skip NaN
  for everyone: without NaN the numbers must stay the same, check it bit for bit.
- Arrows: a two-way contact its residual; a one-way contact `across_nm` along `across`. An arrow's colour takes the
  length of the arrow drawn.
- The arrow panel's Δr profiles and the Δr statistics: the two-way contacts only. A one-way value is one component
  of the error, and would pull a mean of lengths down. (Horizontal L/S keeps its |Δy|.)
- Summary: how many are measured both ways and how many across only; the statistics per component over the finite
  values.
- *Map data*: blank where not measured (it already writes NaN as blank). An oblique line's value is in neither
  column: say so in the reply, and ask if such patterns matter.
- Check it offscreen on a realistic mosaic (several stripes, an inner image with 8 neighbours).

**Until step 4** the RANSAC affine must not take one-way contacts as points: fit it on the two-way ones, give the
others no residual, and log it.

`ANALYSIS` 13; `FORMAT` stays 3 (every new array is optional).

## Step 4. The RANSAC affine with one-way values

`fitting/ransac.ransac_affine_steps(..., across=None)`; None: today's path, untouched (the research pipeline, the
live monitor `view_ransac.py`, every contact run). Of this step only the fit and the test of the terms told were
run while preparing; the sampling below was not.

- **Sample:** values drawn one at a time, none twice, until their equations tell as many terms as all the values'
  equations do (the rank of the sample's `rows` against the rank of all the rows: three two-way values, six one-way
  ones, or a mix). That is the smallest sample that fixes the model, as three points are today. A sample that has
  not got there after a dozen values is skipped, as three points on a line are today (`triangle_area`). Model:
  `fit_affine_across`.
- **Inliers:** two-way |G(SEM) − design| < τ; one-way |across · (G(SEM) − design)| < τ. τ stays
  `RANSAC_THRESHOLD_NM`, 0.5 nm: never change or tune it.
- **Samples needed:** today's formula (`needed_iterations`), the inlier ratio to the power of a sample's size: the
  mean size of the samples drawn so far, rounded up, which errs towards more samples. `max_iters` caps it as now.
- **Refit** on the inliers by `fit_affine_across`, as now up to `refine_iters`.
- **Residuals** for every contact, as in step 3 (NaN where not measured, `across_nm`).
- **Terms the values cannot tell are reported "not measured", never as a number** (`ransac_text`, the tab's
  summary). A reported term is a combination w of the six unknowns (Tx: tx; Mx: a − 1; rotation: c − b; ...). It is
  told if w lies in the row space of the inliers' equations (the `rows` of `fit_affine_across`; singular values
  above `rcond` times the largest). Checked: x-only values tell Tx and Mx and none of Ty, My, rotation,
  orthogonality.
- An older plan has the same as its step 3 (`docs/notes/2026-11-08-line-space-plan.md`: "the RANSAC fit with
  one-direction observations and the unobservable terms reported as not measured"); what is reported is settled
  there and not to be asked again (`docs/OPEN.md`, *Contours, stage 3*). None of it is in the code: horizontal L/S
  never takes the RANSAC affine (`calibrated`), and stays so.

`ANALYSIS` 14.

## Step 5, only if the user asks: the same measurement by place

A setting, off by default: no outline is a unit of its own; every design edge point goes through rule 3 above
(together, by place). The user compares the two on the real images.

## Pitfalls

Seen in the scratch checks:

- **Every design edge once.** Without `weight = 1 / held`, the edges in an overlap count twice in every test of
  "faces both ways", in the units and in the fit. A pattern on a seam is then cut into pieces, or reported across
  only though both its ends were seen.
- **The fit itself stays unweighted:** two images' points on one edge are two measurements.
- **A ring is closed:** the run of kept points through its first point is one stretch.
- **`fit_affine_across` is not `fit_affine` bit for bit** (3e-13 apart). Keep today's path wherever no value is
  one-way.

Read in the code:

- **Signs.** `outline_shift` returns the move that brings the contour onto the design and the design's growth beyond
  the contour; the fit above gives SEM − design and the contour's growth directly. Do not mix the two.
- **Readers of contacts.** Grep `moving.residuals`, `sem_nm` and `design_nm` in `release/` before step 3 ends. Five
  places take a contact for corrected by its y residual alone, and a run of vertical lines has none: `calibrated`
  (its "No moving window holds 3 contacts" stop) and `fitted_moving_window`'s count of the uncorrected in
  `release/analysis.py`, `moving_window_per_stripe`, `views.RegistrationView.corrected`, `release/agent.py` (its
  review). `ransac_calibration` takes `sem_nm` as points.
- **A clip missing or not stitched** takes no part in the joining; its neighbours' patterns stay cut at that frame
  and are measured in parts (counted by step 1's line).
- **Memory.** A pair is a design point's row and one distance (8 bytes with `int32` and `float32`; the unit, the
  normal, the weight and `to_corner` are looked up). The contour edge arrays of every image are already kept
  (32 bytes a point). If the pairs of a whole folder are too many, fit in passes over groups of neighbouring images;
  not before the log says so.
- **Joining cost.** One tree per clip, and only the neighbour's points inside this clip's field asked of it. The
  scratch version asked every point and built a tree per pair and direction: 0.16 s per clip.
- **Other sessions work in this repo** (the stitching's speed: `contour_stitching.py`, `release/analysis.py`). Pull
  before starting and before each push; stage only your own files, never `notebooks/csv_stitch.ipynb`.

## Plumbing, versions, docs

- **`piece_nm`** as `corner_margin_nm` was added (D208): the `Settings` field beside it in `analysis.py` (help:
  "Pattern contours against the design: a pattern too long to measure whole is measured in pieces at most this
  long, nm. 0: a tenth of the image's shorter side"), `RELEASE_ONLY`, `IMAGES_ONLY`, `check_settings` (≥ 0);
  `PARAMETERS["images"]` in `release/analysis.py`; *Advanced* in `parameters_dialog.SECTIONS` after
  `corner_margin_nm`, and the Advanced count in `tests/test_parameters_dialog.py`.
- **`ANALYSIS`** 12, 13, 14 with steps 2, 3, 4: its comment in `release/analysis.py`, the numbers under each in
  `tests/test_release_versions.py` (its folders are contacts, so the numbers of 11), a `CHANGELOG.md` line under
  *Unreleased* marked **Analysis N**. The run file's new optional entries are recorded under the current `LAYOUT`
  there (those every run saves in its list, the others in its comment).
- **Per step, in the same commit:** spec S6 *Contours against the design* (steps 2 and 3 there rewritten; its last
  paragraph *Not yet built*), S8's moving-window paragraphs for step 3, S7 and §7 for step 4, the run file's optional
  arrays in *Versions and run files*; a `docs/DECISIONS.md` row with the next free number, quoting the user's words
  above (other sessions take numbers the same day: check which is next); D208 and D209 marked as replaced in part;
  `docs/OPEN.md` (the item *Patterns measured wherever the image frames fall* under *Asked for, not built* moves to
  the built table, with what to check); this file's **Status** line.
- **In the DECISIONS row, as chosen while preparing and not in the proposal** (tell the user too): every design edge
  counted once in the overlaps; outlines that face one way on their own measured together by place; nothing farther
  apart than one image measured together; a unit's place the middle of its box; an oblique line's value as an arrow
  only; Δr profiles from the two-way contacts only; the pairs of a unit fitted together with one growth.

## Tests (synthetic: they check the code, not the method)

`tests/test_contour_design.py` builds edge points with known shifts (`sem_points`, `design_edges`); the scene of
*Checked while preparing* is a ready case. Its three `outline_fits` tests become tests of the units.

1. **Stretches:** a whole ring is one; a ring cut twice gives two; the run through the ring's first point is one;
   the same stretches from a clip that draws the area around the patterns.
2. **Joined outlines:** a blob on a seam cut in both clips is one outline; a hole in the overlap is one outline of
   two stretches, its points held by 2; a bar that leaves the area keeps its two sides as two outlines; clips 6 nm
   apart with `group_radius_nm` 5 are not joined and the `!!` line counts them; a clip missing.
3. **Units:** a hole whole; the seam blob whole (and not, if every edge counted twice: pin the weight); a line with
   short ends in pieces no longer than `piece_nm`, never cut between its sides; a pattern longer than one image; the
   two sides of a bar leaving the area together; a lone straight edge not measured; a pad wider than one image not
   measured across.
4. **Fits:** every pattern moved its own way: whole patterns both ways, pieces across only with NaN along (never
   zero), growth as put in; a seam pattern's value from both images; an image not placed gives no pair.
5. **A run** (`tests/test_release_contour_design.py`, the four-image folder with a blob wider than the overlap added
   on a seam): that blob is a point; the bars' pieces are counted; the log lines; saved and opened again.
6. **Step 3:** `fit_affine_across` (all two-way equals `fit_affine`; x-only leaves the y row; a mix); a window of
   lines and holes; per stripe; a run file with and without the new arrays; contact and CSV runs bit for bit as
   before; the Registration tab with one-way values (maps, profiles, arrows, summary, *Map data*).
7. **Step 4:** RANSAC with `across` None bit for bit as before; a mix recovered with outliers of both kinds; x-only
   values report Ty, My, rotation and orthogonality as not measured.

Run the related test files separately (contour design, contour stitching, release contour design, release, release
versions, moving window, ransac, parameters dialog, cache): several Qt files in one pytest process can crash at exit
on the development PC.

## The check on the real data (for the reply to the user)

One run of a region that holds core/peri patterns reaching past one image. They type:

1. **"Design outlines across the clips: …"**: the stretches that end at a clip's frame, how many go on in a
   neighbour's clip, and how far apart the same edge lies in two clips. Few going on, or a `!!` line: the clips do
   not agree within `group_radius_nm`, and the patterns stay cut.
2. **"Patterns to measure: …"** and **"Patterns against their design: …"**: whole patterns, pieces, measured both
   ways, across only (x, y, oblique), not measured, from several images.
3. **"Measured from several images: … nm apart"**: well under a nanometre means neighbouring images put the contour
   at the same place on the band.
4. **Registration tab:** points on the core/peri patterns, also where they cross image borders; values in the dx map
   on the pieces of vertical lines and in the dy map on those of horizontal ones.
5. The **Design comparison time** lines of the new steps.

## Asked on 2026-12-16, not answered

None blocks a step. Ask again, in one message, with the first reply.

1. **With *Load contours* on the Stitching tab, are the cut patterns' contours drawn up to the image edges?** Yes:
   the rule above is the only cause. No would mean the extraction loses them too: another cause, to find before
   these steps can help those patterns.
2. **The counts of the old log line *Patterns against their design*** (measured both ways, across only, not
   measured) and of "cut by their clip's frame left out". Mostly across only: their patterns are straight, and
   nothing shows before step 3. Mostly not measured: they are the cut halves, and step 2 recovers most.
3. **The piece length:** a tenth of the image side by default, as the ten slices they chose for horizontal L/S.

## Assumed, not known

- Neighbouring clips overlap as their images do and, once stitched (D30), draw the same edge within
  `group_radius_nm` (5 nm). Step 1's line says whether they do.
- The images' stitching is right at the seams: an error between two images goes into a unit measured from both.
- The contour sits at the same place on the white band in neighbouring images (one growth per unit).
- One growth for all edges of a unit: a line end pulls back differently from a side, so an unsymmetric pattern
  carries an offset of its own, the same wherever that shape repeats.
- The registration error does not change across one unit (at most one image wide).
- The dataset is taken to be the one the user described on 2026-12-04: holes and "arbitrary line-like blobs, not
  endless lines: one may extend past one FOV and end in the next" (the memory note `user-stated-facts`). How long,
  how wide and how dense they are is not known.
- How many pairs a whole folder gives, and so the memory and the time there, is not known.

## Not in these steps

- **A long line's place along itself from its two ends** (one value per line). Ask the user if they want it.
- **Each never-ending line on its own** rather than together with its neighbours by place.
- **The growth shown** (step 5 of the older plan in `docs/OPEN.md`, *Contours, stage 3*).
- **Joined and split patterns counted** (needs contour ids in the store: `EXTRACTION`).
- **The in-image correction** on pattern contours.
- **The design comparison's speed** (`docs/OPEN.md`, *Slow*): another session's item.

## Sources (what others do, from abstracts and patent summaries)

- Images stitched first, the contours of the combined image compared with the design:
  [Sallee et al., SPIE 7638 (2010)](https://medicalimaging.spiedigitallibrary.org/conference-proceedings-of-spie/7638/76382N/From-pin-point-design-based-critical-dimension-metrology-toward-comprehensive/10.1117/12.848619.full),
  [SEM panorama patent US 8767038](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8767038).
- The distance from each contour point to the design edge along its normal, a shift taken from both sides:
  [contour alignment patent US 8954899](https://patents.google.com/patent/US8954899),
  [Hitachi, SPIE 6152 (2006)](https://spiedigitallibrary.org/conference-proceedings-of-spie/6152/61521F/Evaluation-of-OPC-quality-using-automated-edge-placement-error-measurement/10.1117/12.663017.full).
- Registration by place, a small region correlated with its design clip:
  [PROVE, SPIE 8082 (2011)](https://electronicimaging.spiedigitallibrary.org/conference-proceedings-of-spie/8082/80820J/Pattern-placement-metrology-using-PROVE-high-precision-optics-combined-with/10.1117/12.889348.full).
- An edge tells its place across itself only:
  [optic flow notes, University of Amsterdam](https://staff.fnwi.uva.nl/r.vandenboomgaard/IPCV20172018/LectureNotes/CV/Motion/OpticFlow.html).
