# Coarse-to-fine search for the stitching by contours: brief for the session that builds it

**Status:** approved by the user on 2026-12-16; **built (D213)**, with four changes from this brief, each found by a
synthetic check and listed in D213: the coarse level allows for its own rounding of the shift (without it a repeating
array was placed two pitches off), the fine totals are kept per pair, `FINE_WORK` is 2.5, and the setting is checked
in the release (`check_settings` skips release-only settings). This brief was written by the session that diagnosed the
slow run. The session that builds it follows `CLAUDE.md` as always: it reads the spec parts it touches
(S5 *Stitching by contours*; the rows D156, D157, D164), commits and pushes, and tells the user what to check.

## The user's decision

- The proposal (2026-12-16): "A coarse-to-fine search for the wide window, as an option, off by default. It would
  search ±160 nm on a grid of 4-pixel steps, then pixel by pixel only near the best positions. This is the standard
  way to make wide searches affordable. On your numbers it would cut the scanned grid by roughly 16 times. It
  could, rarely, place an image differently, so you would compare it with the current search on your data."
- The user: "Do the course to fine but I'm going to run that on a separate session. Prepare whats needed."
- **Scope:** only the images' stitching by contours, which is the `max_match_nm` window. These stay as they are,
  because the user did not ask about them:
  - the design clips' stitching, which uses the same function with `design_max_match_nm`;
  - the search of an image against its own clip (`contour_design.best_offset`, `design_search_nm`).

## Why: the evidence

The user's test run of 2026-12-16 had 78 images with pattern contours. The user stitches with `max_match_nm` 160 nm
because an offset of about 100 nm happened once in the past.

- *Pattern contours run time*: contour extraction 6.5 s, stitching 289.4 s, design comparison 288.5 s, merging the
  patterns 0.2 s, calibration 0.1 s.
- *Contour stitching slowest step*: grid search against placed neighbours.
- *Contour stitching work*:
  - `search_shifts=46225`, which is 215², so the reach is 107 px and the pixel about 1.5 nm;
  - `surfaces=213`;
  - `grid_cells=382178776`, about 1.8 M cells per comparison;
  - `fft_sectors=1704`: all 8 facing sectors went through the FFT in every comparison.
- **Measured on the development PC.** The work is set by the grid size and the sectors, not by the image content.
  - One `mismatch()` over 1.7 M cells and 8 sectors takes about 0.13 s after a warm-up call. About two thirds of
    that is the forward FFTs.
  - `scipy.fft` with all cores gives no gain: 5.8 ms against 5.5 ms per transform.
  - So 213 comparisons take about 30 s there. The user's placement took most of 289 s. Either their PC does this
    work several times slower, or other phases took part of the time: they did not give the grid search's seconds.
- **Synthetic mosaics on the development PC:** going from 25 nm to 160 nm multiplied `grid_cells` by about 4 and the
  time by 1.7 to 3.2, depending on the pixel size.
- **The GPU was considered and not chosen.** It would need a new library on each PC, and MaskReg must run without a
  GPU (D77).

## What to build

A setting, release-only and images-only, off by default. Suggested name and help:

```python
coarse_search_px: int = setting(1, "Stitching by contours: search the max_match_nm window first on a grid this many "
                                   "pixels apart, then pixel by pixel only near the positions that fit as well as the "
                                   "best there. 1 = every pixel (off). Faster on a wide window; it could, rarely, place "
                                   "an image differently")
```

**The method,** in `placed_by_contours` → `choice(k, placed)` (`contour_stitching.py`), when `coarse_search_px` = f > 1:

1. **Coarse level.**
   - For each placed neighbour, call `mismatch()` with the bin f · `bin_nm` and the reach ⌈`search_nm` / (f · `bin_nm`)⌉.
     The gate stays `GATE_PX` coarse bins.
   - Cache the result per (k, o), as the surfaces are cached now.
   - Sum over the placed neighbours, then `coarse_fit` at the coarse bin. The result is the coarse shifts that fit as
     well as the best.
2. **Candidates.** The pixel shifts whose nearest coarse shift is a passing one or one of its 8 neighbours. Clip them
   to |shift| ≤ reach, so the window is never wider than now.
3. **Fine level,** on the pixel grid, computed as the full search would compute it:
   - **`count` (the point coverage) over the whole fine window.** It is cheap: rectangle sums over (2 reach + 1)²
     cells. `coarse_fit` tests `count` against `MIN_SHARE · count.max()`, and that maximum must stay the full window's.
   - **`total` only at the candidate shifts.** Use the same cost maps (`capped_cost`) and the same rasterization:
     the grid origin `x0, y0` and the `jx, jy` offsets exactly as `mismatch()` computes them for the full reach.
     Sum over the placed neighbours. Everywhere else the cells are invalid.
   - **Fallback.** Where the candidates are so many that this would cost more than the full search, search the full
     window as now for that choice: `mismatch()` at `bin_nm`. That happens when a pattern repeats many times within
     the window, with one cluster of candidates per copy. Set the threshold by measuring both costs on the
     development PC (they depend on counts only), and count the fallbacks.
4. Then `coarse_fit` on the fine grid, with the cells outside the candidates invalid. After that, everything is
   exactly as now: `exact_fits` / `as_good` / the nearest shift / `separate_groups`. `ContourChoice` is unchanged.

**The invariant.** The result equals the full search's whenever every pixel shift that the full search's
`coarse_fit` would pass lies among the candidates. The totals at those shifts equal the full search's up to float
rounding (the full search's FFT is float32). Then `exact_fits`, the pick of the nearest shift and `lined_up` are the
same, so the corrections are the same bit for bit.

**Pitfalls found while reading the code:**
- **The rasterization depends on the origin and the reach.** `mismatch()` takes
  `x0 = max(my_box[0], their_box[0] − reach · bin)` and adds `reach` to `jx, jy`. A fine level made by calling
  `mismatch()` with a smaller reach around each candidate moves the origin, and points round into other cells. Its
  totals then differ from the full search's by more than rounding. Use the full reach's origin.
- **`count.max()` must come from the full window.** `coarse_fit`'s validity test uses it, so restricting `count` to
  the candidates changes which cells are valid. Keep `count` over the whole window.
- **A pattern repeating within the window** gives many candidates, and the fine evaluation can then cost more than
  the full FFT search. That is the reason for the fallback in step 3.
- **The coarse surfaces follow the fine ones' life cycle.** `surfaces[k, o]` are dropped when k is placed, which
  D164 relies on for memory. The coarse surfaces must be dropped at the same point.
- **Other callers keep f = 1.** `placed_by_contours` is also called for the design clips, at
  `release/analysis.py`, in `placed_on_design`. The research code and the tests call it too.
- **Log counts.** Keep `grid_cells` for the fine grids. Add `coarse_grid_cells`, `coarse_search_shifts`,
  `fine_shifts` (the totals computed at the fine level) and `full_window_searches` (the fallbacks).

## The log (`release/analysis.stitch_by_contours`)

- Every existing line stays. The *Contour stitching work* line shows the new counts on its own.
- **When f > 1, one line:** "Stitching by contours searched the ±{max_match_nm} nm window on a {f}-pixel grid first,
  then pixel by pixel near the best positions: {fine_shifts} positions on the pixel grid compared,
  {full_window_searches} searches over the full window (a pattern repeating within it)".
- **On every run, f = 1 too:** "Placement fingerprint: {8 hex digits}". It is the images' corrections rounded to
  0.01 nm (NaN for an image not placed), hashed: the first 8 hex digits of `hashlib.sha1` over the rounded array's
  bytes. Two runs with the same fingerprint placed every image the same to 0.01 nm. A false difference is possible
  but rare: a correction sitting on a rounding boundary.

## Plumbing (as `corner_margin_nm` was added in D208)

- `analysis.py`:
  - the `Settings` field, beside the stitching settings;
  - `RELEASE_ONLY` and `IMAGES_ONLY`;
  - `check_settings`: an integer ≥ 1, as `min_matched` is checked.
- `release/analysis.py`: add it to `PARAMETERS["images"]`. `COMMON` is shared with contour CSV, so it does not go
  there. Pass the setting only to the images' `placed_by_contours` call in `stitch_by_contours`.
- `release/parameters_dialog.py`: put it in the Advanced section of `SECTIONS`, right after `"max_match_nm"`. Update
  the Advanced count in `tests/test_parameters_dialog.py`.
- **Versions.** The option is off by default, so `ANALYSIS` and `FORMAT` stay: the results are unchanged, and older
  run files read it as 1, which is what they did. Check that `tests/test_release_versions.py` still passes.
- **Docs, in the same commit:**
  - SPEC S5 *Stitching by contours*: the option, the invariant, the fallback and the log lines;
  - a DECISIONS row with the next free number, quoting the user's words above. D211 and D212 were taken on
    2026-12-16 by other sessions: check which number is next;
  - a `CHANGELOG.md` line under *Unreleased*;
  - in `docs/OPEN.md`, a row in the "built, not yet confirmed" table, and an update to the *Slow (user, 2026-12-16)*
    entry under contours against the design.
- **Another session works in this repo too.** Stage only your own files, and never `notebooks/csv_stitch.ipynb`.

## Tests (synthetic: they check the code, not the method)

Put them in `tests/test_contour_stitching.py`, whose helpers build edge points with known stage errors.

1. **f = 4 against f = 1** on a layout that does not repeat (jittered holes), with stage errors up to ±100 nm, a
   160 nm window and noise of 0.3 to 0.5 nm:
   - identical corrections (`np.array_equal`);
   - identical choices (tile, positions, directions, pairs);
   - coarse plus fine grid cells under a quarter of the full search's.
2. **The worst quantization:** stage errors half a coarse cell off a multiple of f pixels. Identical results.
3. **Near the window's edge:** an error of 150 nm in a 160 nm window. Identical results.
4. **A pattern repeating within the window** (a regular array with a pitch below the window):
   - the same copy is chosen, with the same positions count;
   - the fallback is counted where it is used.
5. **Straight lines,** measured across only: the same directions and corrections.
6. **An image with too few shared edges:** NaN in both.
7. **f = 1:** the existing tests pass unchanged, because the default path is not touched.

Run the related test files separately: contour stitching, release contour design, release, release versions,
parameters dialog. On the development PC, several Qt test files in one pytest process can crash at exit.

## The check on the real data (for the reply to the user)

The user runs the same region twice, with the same settings, once with `coarse_search_px` 1 and once with 4. From
each run they type:

1. **"Contour stitching time: grid search against placed neighbours: … s"**. It should be much lower with 4.
2. **"Placement fingerprint: …"**. The same in both runs means every image was placed the same.
3. **"Stitching by contours: … placed … moved by up to … nm"**. It should be the same in both runs.
4. **With 4 only:** the number of full-window searches in the new line. If there are many, the pattern repeats within
   the window, and the option saves little on this data.

If the fingerprints differ, the `!!` lines (several positions) and the overlap check line show where. Ask for those.

## Not in this step

- **The design clips' stitching** (61 s on the user's run, of which 38 s grid search) and **the image-on-its-own-clip
  searches.** The same option could apply to them. Ask the user.
- **The design comparison's lining up** (130 s) and **reading the clips twice.** See `docs/OPEN.md`: the user's
  numbers for those are pending.
- **The GPU.**
