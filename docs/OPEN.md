# Open items

What waits for a decision of the user, what is built but not yet confirmed on the real data, known problems that
are not fixed, and what is queued. Only the user's run on the real data confirms anything.

- Each item has the date of the last word on it. An old date means "ask before acting on it", not "still true".
- Change an item in the same commit that changes its state. Delete it once the user confirms or drops it: the
  history is in git and in `docs/DECISIONS.md`.
- No values or file names from the real data here.

Started 2026-11-16 from the working notes kept until then. Where it says "code checked", the code was read that
day; nothing here was confirmed again by the user that day.

## Waiting for the user's decision

| Item | Last word | The decision |
|---|---|---|
| Contour extraction checked against the design, several methods | 2026-11-27 | User: their images do not get proper contours; they suspect the recent changes (parameters, denoising) and want several methods, with the design's number of contours as the check. Measured here (synthetic, five setting sets including total variation with upscale 4): today's extraction gives the 2026-11-12 contours and the 2026-10-26 contacts to the last digit; the diagnosis window's reuse key holds every preparation setting (code checked). Proposed, nothing built: (1) per image, the SEM regions matched one to one with the design shapes shifted onto the image (matched, missing, extra, joined, split, at the border), results unchanged; (2) several threshold methods on one prepared image, per design shape the first in the user's order that matches one to one, refined as now, never chosen by nearness to the design (off by default); (3) seeds from the shrunk design grown over an edge image (watershed), as one more method (off by default). Added cost measured here (2026-11-27, synthetic 2048² image upscaled 4 times, one core, the added steps only): per extra threshold method about 1 s (blur and Otsu 0.23 s, three-class Otsu 0.41 s, CLAHE 0.27 s, regions 0.15 s, region × shape overlap 0.50 s), design shapes into labels 0.10 s once, OpenCV watershed 3.9 s (scikit-image's 37 s); the design shift search for contours not timed (depends on the edge points). Asked: what is wrong and for which pattern; whether an older dataset with its old parameters still gives good contours; whether every drawn shape shows in the image (assist features). Waiting for the answers and the go. |
| Cell measured along its edges and centre: what follows the areas (D190) | 2026-12-04 | User: the cell is holes; no division of the extraction or calibration by area for the two-pattern dataset (one universal contour extraction; an image may hold both holes and line-like blobs, which may end in the next image). Code checked: the stitchings over all overlaps and image by image pair images by position only, so a frame stitches like any mosaic; what assumes vertical stripes is the stripe grouping by x, the measurement-order pairs (serpentine) with the slipped-pair check, the scan-direction check, the per-stripe window, the Stripes chooser, and the moving window, which slides along y only. Seen on a synthetic frame (offscreen): ticking a wide edge area, *View All fits the height* (D117) shows only the middle of the edge, its mean per column too, until zoomed out. Proposed, not built: measured-one-after-the-other pairs from consecutive overlapping file numbers where the scan is not a serpentine; off by default, a calibration per cell section with windows along its long side (not asked whether the user's "no different calibration" covers the cell too); a line per ticked area in the means. Asked: a calibration per section or one for the cell; whether a wide area should be fitted to its length. |
| Load contours: the "same centres" check is too loose | 2026-10-30 | `release/analysis.read_contours` compares with `np.allclose(..., atol=0.01)` and the default relative tolerance, which allows about 10 nm per mm of coordinate; the spec says within 0.01 nm (D141). Code checked: still so. The fix is `rtol=0` and a test at mask-scale coordinates; it may flag runs that pass today. Waiting for the go. |
| Stripe drift: one unmatched tile breaks the chain (research app) | 2026-10-09 | A tile whose overlaps do not match breaks the stitching in measurement order: only the largest piece is placed, the rest stays nominal, and the drift-corrected sets lose most tiles. Code checked: a tile not stitched in measurement order still stays nominal. Options told to the user: bridge the breaks through the all-overlap placement, or flag tiles with large offsets. Waiting for the choice. |
| Single tiles paired one row off on a repeating array | 2026-10-28 | `docs/notes/2026-10-28-single-tile-row-off.md`: two flaws in `matching.consistent_choice`, found on synthetic staggered mosaics, not confirmed on the real data; the note ends with four questions to the user. Spec S5 *Known problem* 1 and 2 are earlier synthetic diagnoses that the user did not accept. D143 and D144 (below) were built the same day. |

## Built, waiting for the user's run on the real data

| What | Built | State and what to check |
|---|---|---|
| Areas in the Registration tab (D190) | 2026-12-04 | On a contact run of the cell: *Areas...*, draw the sections (each edge, the centre bands), name them, OK; tick one at a time beside *Stripes*: the maps show only its contacts, the summary names it, the errors are those without areas; a corner image's contacts in both edges. Reopen the folder (areas still there), restart the analysis (kept), *Save areas...* and *Load areas...* on the next dataset of the cell. Checked here on synthetic folders only (tests, and the look on a frame of 120 images, offscreen). |
| Frequency analysis of a profile (D173–D181) | 2026-11-23 | All three steps built: the window, its spectrum (Lomb–Scargle or FFT), markers, peak picking, removal of the slow part (running median or straight line per ramp) and of picked sines. 2026-11-24, after the user's first use: a click on the legend no longer picks (D176), the period on the bottom axis (D177), no false spike at the limit (D178), *Show periods down to* past the limit, shaded as folded copies (D179): open two datasets of different pitch and see which copy stays at the same period; a click marks a peak, a double click removes it, its dashed circle staying where it stood (D180); the peak labels keep apart and can be dragged (D181): mark several close peaks and check that every label is readable and joined to its circle, and that a dragged label stays beside its peak when zoomed. On a dataset that showed the short signal, open the Δy mean per row, tick the limit, click the peak: its period, amplitude and folded-from periods; compare two datasets of different pitch. Tick *Remove slow part* and check that *After removal* holds the short signal; in a beat-like dataset, double-click a peak and see whether a second one remains. Spectrum time on this PC (does not depend on the data): 1.1 s for 4000 rows, 5.4 s for 8000, growing with the square. |
| L/S CD (D182–D184) | 2026-11-24 | Both steps built: every horizontal L/S centre's CD, line or space (drawn design shapes = spaces, user), with the edge at each region's own outline, the white band's middle or the space side; the *L/S CD* tab (View → Contact size tab) with Show Lines and spaces / Lines / Spaces, Edge, and SEM or SEM − design; the mean per row on the map's right, lines and spaces each a line (D184, asked for the same day): check that it follows the map's zoom and that its lines change with Show, Edge and Value. On a horizontal L/S folder, restart the analysis: the run log's `L/S CD of … line and … space centres` line, any `!!` line of centres known as neither; in the tab whether the lines and the spaces fall where the pattern has them, and per edge the summary's line and space means (band middle and space side: line + space should come to the pitch) and how many centres are without a value (a dark speck in a white band drops the middle and space side there). Synthetic checks only. |
| Registration tab: Show lines or spaces (D186) | 2026-11-25 | *Show* beside *Stripes* in the Registration tab of a horizontal L/S run (a run saved before D182: greyed out, restart). Check: with *Lines* and with *Spaces*, the summary's count and that the maps show only that tone; the Δy mean per row and its frequency analysis (subtitle *every line centre* / *every space centre*): whether the short signal stays, and where it falls with rows a pitch apart (limit at two pitches). Synthetic checks only. |
| Copy / Save image as on the screen (D187) | 2026-11-25 | Paste a copied Stitching (with the legend's layers on), Registration and L/S CD figure into a slide beside a screenshot of the same figure, both the same size: the lines as thick, the legend's labels and the points as large as on the screen. Checked here on synthetic figures at 100 % display scaling (and Qt's scale factor 1.5 and 2 for the screen's own lines). |
| Contact size: means per row and per column (D188, D189) | 2026-11-26 | Each Area / xCD / yCD map has its mean per row on its right and, with *Mean per column* ticked (off at start, as in the Registration tab), its mean per column below it; the tick boxes unchanged. On a contact image run (View → Contact size tab, Run measurement, or a run with sizes saved): at start no mean per column; ticked, one below each map and the maps keep their y range; that the means follow the map's zoom and pan, that they change with SEM / SEM − design (the dashed zero line only with SEM − design), and with Area + xCD + yCD ticked whether the figure fits the window and goes back to its width when maps are unticked. Synthetic checks only. |
| Registration map data (D172) | 2026-11-18 | Copy or export a four-column CSV or TSV from the Registration tab. Synthetic checks cover all points with a stripe filter, grid averaging and zoom active, and blank `dx` for horizontal L/S. |
| Temporary horizontal L/S centre stitching (D170, D171) | 2026-11-18 | The user saw inconsistent line and space detection and apparent rotation after the affine in the full-width method. D171 measures each band in ten x slices and constrains poorly sampled affine terms. On a previously affected tile, check the ten centre positions along a complete band in *Contour diagnosis* and the same rows in *Stitched + affine*. Confirmation on the real images is pending. |
| Reuse contour preprocessing and shared region statistics (D163) | 2026-11-16 | Diagnosis reuses the native-resolution flattened/denoised image while only downstream settings change; new images or active preprocessing changes invalidate it. Numba warm-up runs once per process; contours sharing a region reuse its band level. Exact-output and invalidation tests pass; real-data timing is not measured. Check the log's reuse entry while adjusting area or refinement settings. The first denoising of a new image still uses the D159 solver. |
| Memory allocation during contour refinement (D166) | 2026-11-18 | User reported an allocation failure during refinement. Code review found redundant full-image float buffers, whole-contour sampling maps, CPU-only worker sizing and consumed futures retaining original coordinates alongside translated copies. D166 removes that waste and limits active contour work using actual image sizes and RAM/commit headroom, including kept pools. Denoising/upscaling and output calculations remain. Synthetic full-size extraction and the normal eight-image run path match prior outputs exactly; process memory results and limits are in `docs/notes/2026-11-18-contour-memory.md`. Check the normal run after restarting MaskReg: the `Contour memory` line names the selected worker limit. No claim yet that this resolves the user's remote allocation failure. |
| Equalization before the threshold (D167, off by default) | 2026-11-18 | The preview shows the actual threshold input, including Gaussian detection blur (D169) and any equalization (D168), before **Get contours** is clicked. On the real images, the effect of each equalizer on the threshold mask and on contour quality is still to be checked. |
| Stitching by contours (D156), pattern `contours` | 2026-11-17 | The user's runs took hours and left many images not placed. Why they were not placed is not known. D165 extends D164 with bounded distance painting, run sums where cheaper than FFTs, coverage on the shift grid, refinement only for the next selected candidate, and grouped interior medians. After cancelling the earlier benchmark, the user asked for the new speed and output comparison. On 32 synthetic 2048² images, TV denoising and 4× upscaling, two workers: D164 → D165 extraction plus stitching 199.10 → 46.52 s (4.28×); stitching alone 37.69 → 19.39 s (1.94×). From the original stitcher before either optimization: 62.30 → 19.39 s (3.21×). Extracted edges and placements/diagnostics were identical in the comparisons. Details and limits: `docs/notes/2026-11-17-contour-tv4-comparison.md`. The earlier estimate omitting preprocessing remains withdrawn. No remote timing/quality claim: the speedup there, TV's remaining cost and the unplaced-image problem are still unconfirmed. |
| SEM–design pairs after the stitching (D143); stitching method `fingerprint` (D144, off by default) | 2026-10-28 | Not run on the real data as of 2026-10-28. Order: the defaults first (D143 alone), then `stitch_method = fingerprint`. If D143 alone removes the staircase, the fingerprint can be reverted. Parts added only for problems seen on synthetic mosaics, to trim if the run is good: in D143 `_design_around` with the −1 rows of `merge_values`, and `MIN_FOLLOWED` / `_followed`; in D144 `clearly_better` / `by_fit` in `overlap_checks`, and `capped_rms` (code checked: the contour stitching uses `capped_rms` too now). The log lines (`offset_steps`, `fingerprint_text`) stay: the user judges by them. Gap: D143 has no setting to go back to the old pairing, though the user asked for fixes to be optional. |
| Parameters window in sections (D147) | 2026-10-30 | Layout only; waiting for the user's look. |
| High-performance mode (D151, off by default) | 2026-11-04 | On the workstation, a second run should load without the long start-up wait. |
| MaskReg from the command line for an agent, step 1: `run`, `review` (D154) | 2026-11-11 | A run on real images. |

Settled, kept so it is not asked again: pattern `contours` (D155) outlines the user's lines with a large enough
`min_area_px` (user, 2026-11-16). Pattern `lines` (D153) found none on the real images, whose lines are vertical;
it stays as built at the user's wish (2026-11-12) and is not to be extended.

## Asked for, not built

- **A faster proper denoising for contours, and a reliable contour extraction** (user, 2026-11-16). The method was
  left open, so a proposal comes first. D161 (regions found in a binned image) was built for it without one and
  reverted the same day: averaging blocks of pixels does not denoise, and total variation is needed for a proper
  threshold mask on their images. Noted with D159, not built: a total variation solver that needs fewer
  rounds (it changes the results, so the user judges it). What was built and left out among the denoisers, and
  why: D132. D163 removes repeated preparation during diagnosis and repeated per-region work without changing the
  method. It does not settle this request for a faster first denoising pass. Before further kernel or solver changes,
  use the D159 rounds/time log on the real images. D165 removes the interior-median sort over the whole upscaled
  image and carries extraction timings into the run log, while preserving the denoiser. Duplicate
  upscale/threshold work for the diagnosis display remains. The reliable extraction: proposal of 2026-11-27, first
  row of *Waiting for the user's decision*.
- **Contours, stage 3:** pair the contours with the design, fit, report, as step 3 of
  `docs/notes/2026-11-08-line-space-plan.md`. What is reported is settled there and is not to be asked again. It
  needs a stitching that works on the real images first, and how the `.oas` clips hold the lines: look at what the
  reader finds, ask only if it cannot be built without. 2026-12-04: the user wants one universal method for holes and
  line-like blobs alike (an image may hold both; a blob may end in the next image), so the two-pattern dataset needs
  this stage for its maps. Proposed that day, waiting for the go: per image, each SEM contour paired with the design
  shape it overlaps after the stitching; the signed distance of its edge points from the design outline, along the
  outline's normal, fitted by a shift and a uniform growth; a direction the normals do not span (a straight piece)
  reported as not measured, never zero; edge points on the image border left out.
- **Parameters tidy-up**, agreed 2026-10-30, one at a time: (a) `min_matched` default 2 (code checked: still 5;
  check whether `ANALYSIS` must rise); (b) a "Default" set that can be restored (not settled whether an entry in the
  saved-parameters list or a restore button: ask); (c) options that do nothing with the current choices greyed out;
  (d) plain labels, the setting's name in the tooltip; (e) whether the contour settings stay folded there or live
  only in the contour diagnosis window (the user has not answered).
- **MaskReg for an agent, later steps** (D154): listing the parameters, comparing runs, pictures for the agent, the
  skill file.

## Known problems, not fixed

- The user's requested synthetic horizontal-line benchmark (2026-11-16) placed all 128 images with at most
  0.0714 nm vertical error, but moved them along the unmeasured horizontal direction by up to 86 pixels despite
  zero true horizontal error. All choices reported one measured direction. The 16-image example gave identical
  42-pixel sideways shifts before and after D164, so it predates the optimization. No real-data claim or fix;
  settings and reproduction are in `docs/notes/2026-11-16-contour-cpu-benchmark.md`.
- A moving-window position holding fewer than 3 contacts stops the whole run (`fitting/moving_window.py`, code
  checked). The user met it on 2026-10-27.

## Parked: not asked for, here so they are not invented twice

- In-image formula (D145, D146; the user found it better on the real data, 2026-10-30): if a pattern stays along
  the line-start edge of every image, one scan-start term; elsewhere order 4 or 5. The user decides.
- Contacts lost at low contrast with noise (D122): finding them again by correlation with the image's own mean
  contact was tried on synthetic images only and needs robust seeds first. To propose only if the user reports
  missing contacts.
- The sawtooth left by translation stitching: the user asked to leave it alone (2026-10-07).
- The slow start-up of the tile-loading workers on the workstation has a cause outside MaskReg that was never
  confirmed (2026-11-04); D151 works around it.
