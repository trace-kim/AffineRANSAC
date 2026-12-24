# MaskReg changelog

What changed in MaskReg, the release app, per version. The rules for the version number and for the run-file
numbers `FORMAT` and `ANALYSIS` are in [`docs/SPEC.md`](docs/SPEC.md), "Versions and run files" (D99); how to
release a version is in [`README.md`](README.md), "Releasing MaskReg".

Every change goes under **Unreleased** in the commit that makes it. Say when saved runs are affected:
- **Format N:** `FORMAT` went up; runs saved by older versions are analysed again when opened (kept as backups).
- **Analysis N:** `ANALYSIS` went up; runs saved by older versions are shown flagged as outdated, with an offer to
  analyse them again.

## Unreleased (will be 1.0.0)

- **L/S CD**: a horizontal L/S run measures the CD of every line and space. With *View → Contact size tab* on, the
  tab, titled *L/S CD* for such a run, maps them: lines and spaces, lines only or spaces only, SEM or SEM − design.
  The drawn design shapes are taken as the spaces. Runs saved before have none: restart the analysis (D182).
- L/S CD, **Edge**: the CD between each region's own outline, between the middles of its white bands, or on the
  space side (the CD-SEM threshold at 50 % on the slope facing the space), chosen in the tab without a new run (D183).
- L/S CD: the **mean per row** on the map's right, as in the Registration tab, the lines and the spaces each a line
  of its own (D184).
- Registration tab, **Show** (horizontal L/S): lines and spaces, lines only or spaces only on the maps, the means per
  row and per column and their frequency analysis. The errors are the run's own, not fitted again (D186).
- **Copy image / Save image** look as on the screen: lines as thick, and the legend's labels and the points as
  large, for the figure's size; before, they came out half as large in the image (D187).
- Contact size tab: every map (Area, xCD, yCD) has its **mean per row** on its right and, with *Mean per column*
  ticked (off at start, as in the Registration tab), its **mean per column** below it; the tick boxes still show any
  of the maps side by side (D188, D189).
- Registration tab, **Areas**: draw named rectangles over the run's images (*Areas...*), then tick areas beside
  *Stripes* to show only their contacts on the maps, the means and the summary (their affine: D228, below). The
  areas are saved with the run and can be saved to a file for the next dataset of the same layout (D190). Runs saved
  before open with none.
- **Analysis 11.** The **stripes come from the measurement order** (the file numbers), whichever way they run: rows
  measured along x, each from the left, are now one stripe per row, not one per column. The log names them
  (*Scan (file numbers): 4 stripes along x, each measured left to right*). The **moving window slides along the
  direction the stripes were measured in**, over the stripes lying side by side together; the edges of a cell frame
  each get windows of their own. A window of fewer than 3 contacts no longer stops the run: it is skipped with a `!!`
  line, its contacts corrected by the nearest window. A serpentine measured from its left stripe keeps its stripes and
  its results; one measured from its right now numbers its stripes as measured, the rightmost first. Horizontal L/S
  is unchanged. Runs saved before open flagged as outdated (D192).
- **No need to extract the contours again when a parameter is changed:** every image's extraction, outlines
  included, is stored in `MaskReg_store` beside the run file as each image finishes. *Restart analysis* reads the
  stored images and extracts only those whose extraction parameters or files changed; when only the moving window
  changed, only the calibration is redone. A cancelled run keeps what it finished. *Analysis → Restart from the
  images* extracts every image again. The log says how many images were read and extracted, and where the store is
  and how large. Horizontal L/S does not use the store yet. The numbers are the same as without it (D193).
- **Test run on a small area** to check the parameters before running every image: *Analysis → Test run on part of
  the folder...*, drag a rectangle over the image outlines, OK: only the images whose centre lies in it are analysed.
  The title, the status bar and the log say *Test run: 84 of 2000 images*. A test run is never saved: the folder's
  saved run stays as it was. Change a parameter and restart: the same images again, read from the store. *Analysis →
  Analyse the whole folder* then runs every image and saves; the images of the test run are not extracted again (D194).
- **Switch the stitching method and the calibration from the tabs:** *Method* on the Stitching tab restarts the
  analysis with another stitching method at once, the images read from the store (also on a run that stopped after
  the stitching). *Calibration* on the Registration tab chooses the **moving window** or the **RANSAC affine**: one
  affine for the whole run, fitted on the stitched contacts with the 0.5 nm threshold; only the calibration is redone.
  The contacts outside 0.5 nm are left out of the fit only and keep their errors in the maps and exports; the log
  and the tab say how many are inliers and give the affine's terms. Both choices are kept as the current parameters
  (*Calibration* also in the Parameters window). The moving window stays the default, with the same numbers;
  horizontal L/S always uses it (D195).
- **Align an image by hand when the stitching put it a pitch off:** on the Stitching tab, select the image, *Align by
  hand...*, and move it onto its neighbours by dragging, with the arrow keys, or by clicking one of the listed
  positions where its holes pair with theirs; each neighbour's line says how many pair up there, but every whole-pitch
  position pairs fully on a repeating pattern, so judge by the holes and the pattern's edges. *This image* or *this
  image and the rest of its stripe*. OK restarts the analysis from the stitching (images from the store), which starts
  the image where you put it and still fits its fine position. *Pins...* lists the images aligned by hand and removes
  them. The pins are saved with the run, kept by every restart and carried from a test run to *Analyse the whole
  folder*. Image folders of contacts only. Runs without pins give the same numbers; runs saved before open with none
  (D196).
- **Maps one above the other** for a wide, short field: *View → Maps one above the other* puts the Registration
  maps and the Contact size maps one above the other, each across the window, with its means and colour bar as
  before; at start and with *View All* each map shows the whole field, and ticking another map or the means per
  column keeps it whole. Switching rearranges the tabs at once and keeps everything ticked and selected; MaskReg
  remembers your choice and never makes it for you. Off (as at the first start), the maps are side by side exactly
  as before (D197).
- **SEM images behind the maps** of the Registration, Contact size and L/S CD tabs: *Load SEM images* in any of
  these tabs or in the Stitching tab reads them once for all; tick *SEM images* to see them behind the maps, each
  image where the run's affine puts its contacts, so every contact's image lies under its dot. *Map opacity* lets
  the image show through the colours. Off at start; the maps are as before while it is off (D198).
- **Pattern contours, inner contours only** (`inner_contours` in *Analysis → Parameters*, *Contour detection*, and in
  *Contour diagnosis*; off by default): each band gives only its inner contour, from the image
  alone, no design needed. The background between the patterns, whose outline runs round several of them where bands
  touch, gives no contour; shapes cut by the image edge keep their inner side. Background fenced in on all sides by
  touching bands is still outlined (D200). It works with every detection, otsu too, not only band (D201).
- **Pattern contours, regions with noisy edges left out** (`max_edge_noise_px` in *Analysis → Parameters*, *Contour
  detection*, and in *Contour diagnosis*, *Edge refinement*; 0 = off; 0.35 by default, D212): a region whose refined edge
  points scatter across the edge by more than this many pixels gives no contour, such as the background pinched off
  between touching bands. The diagnosis window gives the noise of the regions kept and left out, and draws those
  left out on request; a run logs how many it left out and, with `!!`, the images it left without a contour (D202).
- **DRAC's examples in *Saved parameters*** (*Analysis → Parameters*): after your own sets, `DRAC: Contact holes`,
  `DRAC: Any pattern` and the other examples of DRAC_Delta that MaskReg can run. *Load* sets the contour detection
  parameters as the example has them and keeps the others; hover one to see what it is for. Change it and *Save as...*
  under your own name to keep it (D203).
- **Pattern contours, smoothed contours** (`smooth_window` in *Analysis → Parameters*, *Contour detection*, and in
  *Contour diagnosis*, *Edge refinement*; 0 = off, the default): the refined contours are smoothed last, each point
  put on a cubic fitted to this many points around it, which takes out the point-to-point scatter without shrinking
  closed contours (DRAC's *Smooth contours*, D204).
- **Denoise median + non-local means**, the two in turn; and for pattern contours **edges before the denoising**
  (`edges_before_denoise`, off by default): the regions are found in the denoised image, their edges refined on the
  image before it, so that a strong denoising cannot move them. With them, *Saved parameters* gains `DRAC: Noisy
  image` (D205).
- **Detection canny** for pattern contours (with `canny_high`, `canny_low_ratio`, `min_length_px`): no threshold, the
  edges themselves, each line of Canny's edge pixels a contour placed between the pixels where the gradient peaks; a
  bright band gives two contours. With it, *Saved parameters* gains `DRAC: Edges without a threshold (Canny)`, so all
  eight of DRAC's examples are there (D206).
- **Pattern contours, inner side from the design** (`inner_from_design` in *Analysis → Parameters*, *Contour
  detection*; off by default, detection band only): each image keeps only the inside of every pattern, the side of
  each white band its `.oas` clip says, also for shapes cut by the image edge and for insides of the background's
  grey; the background between the patterns, outlined round several of them where bands touch, is left out. The clip
  is placed where its outline lies on the white band, up to `design_search_nm` away; it may draw the patterns or the
  area around them. The log says how many images were placed and names, with `!!`, those without a clip (both sides
  kept there), those that kept nothing and those whose clip may be placed wrong. *Load contours* shows the contours
  the run kept. *Contour diagnosis* finds the image's clip in its folder and says where it placed it; the layers *Left
  out by the design* and *Design clip* (off at start) show what was dropped and where the clip lies (D199).
- **Pattern contours placed on the design** (step 1 of comparing contours with the design): after the stitching by
  contours, every image's `.oas` clip is read as an outline; the run tells once whether the clips draw the patterns or
  the area around them, stitches the clips by their outlines (up to `design_max_match_nm`), and places every image's
  design on its stitched contours, each image following its neighbours (the first of each group searched up to
  `design_search_nm`; edges within `design_tolerance_nm`). The log says how, and names with `!!` the images not
  placed, those whose edges lie on their design for less than half, and neighbours whose offsets step. *Load
  contours* adds the layer *Design outlines* (off at start). The run still stops there (D207).
- **Every pattern measured against its design** (step 2): each closed outline of the clips gets a shift and a size
  change (how far its contour edges lie outside the design's) from the distances across its edges, the shift only
  along the ways its edges face both ways (a contact both ways, a line across only, a straight edge alone not at
  all). The log says how many were measured each way, their shifts within their images and their size change, and
  names with `!!` the images with design patterns that have no contour. *corner_margin_nm* (*Parameters*, Advanced;
  0, off, by default) leaves out the edges near the design's corners, which the mask rounds. The run still stops
  there, nothing saved (D208).
- **Pattern contours calibrated** (step 3): the patterns measured both ways, whole in their clip, are the run's
  points, those seen by several images merged as contacts are; the moving window or the RANSAC affine calibrates
  them, the Registration tab shows them, and the run is saved. Patterns cut by their clip's frame are left out (the
  log counts them). A folder without `.oas` clips still stops after the stitching. The Contact size tab is not added
  to a contour run. Saved runs of contacts are not affected (D209).
- **Pattern contours against the design, faster and timed**: measuring every pattern no longer slows down with the
  square of the patterns per image (same results). Every step of the comparison logs its time as it finishes, the
  status bar counts the images while the design is placed and the patterns measured, and the run's last line gives
  each stage's time and the slowest. The searches also log where their time went and how much they compared (D210).
- *Contour diagnosis*: the settings **scroll** when the window is shorter than they are, so that the window fits the
  screen and the last ones (*Edge refinement*, with `max_edge_noise_px` and `smooth_window`) can be reached (D211).
- Pattern contours: `max_edge_noise_px` is **0.35 px by default** (was 0, off). Parameters you used before keep their
  value; type 0.35 once if yours shows 0. Runs saved before the setting existed still read as off, and the `DRAC: …`
  examples set 0 (D212).
- Pattern contours, **coarse-to-fine stitching** (`coarse_search_px` in *Analysis → Parameters*, *Advanced*; 1, off,
  by default): the images' `max_match_nm` window is searched first on a grid that many pixels apart, then pixel by
  pixel only near the positions that fit best there. Faster on a wide window; it could, rarely, place an image
  differently. Where a pattern repeats within the window it searches the whole window instead and is then slower
  than off; the log says how often. Every pattern-contours run now logs a *Placement fingerprint*: the same in two
  runs means every image was placed the same to 0.01 nm. Saved runs are not affected (D213).
- **Analysis 12.** Pattern contours, **faster stitching on any data**: the images waiting for a place are searched
  at the same time on the CPU's threads, and the searches can run on NVIDIA GPUs: *Analysis → Contour stitching on*
  (*CPU only* at first; 1 GPU, 2 GPUs, ... up to all this PC has; remembered per PC). The method, its order and its
  parameters are unchanged, and the placement is the same on one thread, many, one GPU or several: the searches now
  count in whole numbers, exact on any of them. Because of that last step a pattern-contours run could, rarely,
  place an image differently from a run made before (compare the *Placement fingerprint*); contact and L/S runs are
  not changed. The design clips' stitching and the placing of the design use the same speed-up. GPUs need CuPy,
  once per PC: `pip install -e ".[dev,gpu]"`; without it, or without a usable GPU, the run computes on the CPU and
  the log says so. The log's *Stitching by contours computes on ...* line names what was used (D214).
- Pattern contours against the design: the log's new line *Design outlines across the clips* says how the design
  clips' outlines join across the clips (where two clips draw the same edge, a pattern one clip's frame cuts goes on
  in the next), and how far apart two clips draw the same edge; `!!` where they do not agree. The results are not
  changed (D215).
- Pattern contours against the design: **every pattern is measured, also one that runs past an image**. A pattern no
  longer than one image is measured whole, once, from every image that sees part of it; a longer one (a line, a long
  bar) in pieces along itself, at most *piece_nm* long (new, *Parameters*, Advanced; 0, the default, is a tenth of
  the image's shorter side). The patterns measured both ways are the calibration's points; those measured across only
  (the pieces of lines) are counted and summed up in the log, not yet calibrated. New log lines: *Patterns to
  measure*, *Patterns against their design* (both ways, across only along x, y or oblique), *Measured from several
  images* (how far apart two images put the same pattern), *Pairs retained* (D216). **Analysis 13**.
- Pattern contours: **the pieces of lines measured across only are calibrated too**, one value each, by the moving
  window. In the Registration tab a piece of a vertical line has a dx and no dy, a horizontal one a dy and no dx: each
  map, its means per row and per column and the grid average take only the patterns that measure it; Δr only those
  measured both ways; a piece's arrow points across its line. A piece of an oblique line is an arrow only. The
  summary counts both kinds; *Map data* leaves blank what is not measured. The RANSAC affine does not take the pieces
  yet: with it they have no error (the log says so) (D217). **Analysis 14**.
- Pattern contours: **the RANSAC affine takes the pieces measured across only too**, one value each: a piece is an
  inlier if its value across its line is within 0.5 nm (τ unchanged). A term its inliers cannot tell (pieces of
  vertical lines alone say nothing of Ty, My, rotation or orthogonality) is written *not measured* in the log, the
  Registration tab and the agent's review, never as a number (D218). **Analysis 15**.
- Registration tab, **Mean per row over at least**: a point of a mean per row averaged over fewer contacts than the
  number set (e.g. one pattern alone on its row, a spike) is left out of the line, its ranges, its frequency analysis
  and *Copy profiles*; beside it, how many rows lost a point. *1 contact* at start: every row, as before. The maps and
  the means per column keep every contact (D219).
- Pattern contours: **the images are stitched all at once** instead of one after the other. Every overlap is searched at
  the same time and hands in all the places where it fits; which one is right is settled together with its neighbours,
  so an overlap that does not fit stays off by itself instead of pulling its neighbours along. The log names the images
  whose position is not sure and the overlaps that do not fit in the end (`!!`). *Method* on the Stitching tab (parameter
  `contour_stitching`) goes back to *one image after the other*, the stitching as before; `coarse_search_px` works with
  that one only (D220). **Analysis 16**. The design clips are stitched the same way, by the same choice.
  **Analysis 17**.
- Pattern contours, a fault corrected: on a repeating pattern an image could be placed a whole repeat off although the
  right place fits as well, because the first comparison, at whole pixels, dropped the right one. It concerned *one image
  after the other* (every run before Analysis 16) and the place of an image on its design clip, where another repeat
  gives the same errors as long as the repeats are alike (D221). **Analysis 18**.
- Pattern contours: placing every image's design on its contours and measuring the patterns against it take less time
  (the log's *Design comparison time* lines). The numbers are the same (D222).
- Pattern contours, with a GPU chosen under *Analysis → Contour stitching on*: all images are placed on their design at
  once, not one after the other, many times faster; the log says so. The patterns' errors differ a little from those of
  a run without a GPU: nearly all in the last digits only; on synthetic images 4 of 38,851 patterns by more than
  0.01 nm, the largest by 0.34 nm (D223). **Analysis 19**.
- Pattern contours: the log says where reading the design clips takes its time (finding the layer, opening, merging,
  corners, edge points; what the clips hold, the slowest clip, the machine's memory meanwhile), and, one image after
  the other, how clearly the stage position chose for the images where repeats fit equally well. Results unchanged
  (D224).
- Pattern contours: **reading the design clips takes less time.** A clip's edge points are made for all its outlines at
  once and only inside the image's field; before, they were made along everything the clip draws, and those outside
  the field dropped. The numbers are the same. The log's *Design clips hold* line says how many edge points lie along
  the outlines and how many of them inside the fields (D225).
- Pattern contours: **the design clips are read several at a time.** Each clip is opened once (before, twice: once
  for its layer). Where the clips take longer than a few seconds, worker processes like those that extract the images
  read them, as many at a time as the PC's cores and free memory allow; a folder of light clips is read as before.
  If the worker processes cannot start or one fails, the run reads the clips left itself. The numbers are the same.
  The log's first *Design clips read* line says how many clips the worker processes read and how long they took to
  be ready, or why none read any (D226).
- ***File → Open run file (.npz)...*** shows one saved run by itself, wherever its file lies, such as a run an agent made
  with the command line, or a backup from `MaskReg_backups`. The title names the file. The folder's own saved run stays
  as it is: areas you draw are saved into the opened file, and a restart analyses the file's images again as a test run,
  not saved (D227).
- Registration tab, **Areas**: a ticked area now has the affine chosen in *Calibration* (moving window or RANSAC) fitted
  on its own contacts alone; before, ticking an area only hid the other contacts and kept the run's errors. Several
  areas ticked are each fitted on their own. The run itself and its saved file do not change; *Map data* gives the
  points of the ticked areas after their own affine (D228).
- The **Areas window** and the **Test run window** show the **SEM images** under the outlines, so that a rectangle can be
  placed on the pattern itself. They fill in one by one while you work; untick *SEM images* for the outlines alone. The
  rectangles are magenta, to be seen on the images. *Load SEM images* reads four images at a time (D229).

- **Frequency analysis** of every mean per row and per column of the Registration tab: the button over its top-right
  corner (or *Frequency analysis...* in its right-click menu) opens the profile and its amplitude spectrum in a
  window of its own. Click a peak to see its period, its amplitude and the shorter periods it may have folded from.
  Needs scipy 1.15 or newer: run `pip install -e ".[dev]"` again (D173).
- Frequency analysis, **removal**: tick *Remove slow part* to take out a running median (the sawtooth), and every
  picked peak's sine is taken out too. *After removal* shows what is left, and its spectrum is drawn beside the
  profile's (D174).
- Frequency analysis, **options**: the spectrum by FFT of the profile resampled evenly, beside Lomb–Scargle; the slow
  part as a straight line per ramp (split where the profile turns by more than a wiggle height), beside the running
  median (D175).
- Frequency analysis: a click on the legend no longer picks a peak (D176).
- Frequency analysis: a **click marks** a peak (circled, with its period and amplitude) without removing it, a click
  on it drops the mark; a **double click removes** its sine, its circle (dashed) staying where the peak stood, and
  another double click puts it back (D180).
- Frequency analysis: the **labels of peaks** close together no longer overlap each other, the other circles or the
  legend; a label set apart from its peak is joined to it by a thin line. **Drag a label** to move it, for example
  off a peak it hides (D181).
- Frequency analysis: the spectrum's **period** axis is at the bottom, its frequency axis at the top (D177).
- Frequency analysis: the least-squares spectrum can no longer show a **false spike at its right end** (the limit)
  on evenly spaced rows (D178).
- Frequency analysis: **Show periods down to** (off at start, 100 nm) continues the spectrum past the limit, shaded
  as *folded copies*: each peak shows again at every shorter period it may have folded from. Compare two datasets of
  different pitch: the period that stays in the same place in both is not from the sampling (D179).
- The Registration tab's **Map data** menu copies or exports all measured points as CSV or TSV with columns
  `x`, `y`, `dx`, `dy` (mask µm and residual nm). Horizontal L/S leaves `dx` blank (D172).
- **Analysis 10.** Horizontal L/S measures each complete line and space in ten x slices in the SEM and design.
  A local break can leave the other slices measurable. Moving-window calibration uses their positions across
  the image and fits tilt and vertical scale only where the measurements support them. Rerun an older L/S
  analysis with **F5** to see the sliced contours (D171).
- MaskReg image folders can use the temporary **horizontal L/S** pattern. It closes contours between white
  bands, stitches SEM and design centre heights independently, and reports vertical registration error after the
  usual moving-window calibration. Choose it under **Analysis → Parameters → Contour detection → Pattern** (D170).
- Contour diagnosis previews the Gaussian smoothing applied by `DETECTION_BLUR_PX`, including when equalization is off (D169).
- Contour diagnosis retrieves contours on **Get contours**. Tick **Auto retrieve** to retrieve them on image load
  and after settings changes. Global and adaptive histogram equalization update the preview as you edit (D168).
- Detection setting `equalize` (none by default; global, adaptive with `clahe_clip` and `clahe_tiles`): the
  threshold is chosen on histogram-equalized grey levels, over the whole image or tile by tile (CLAHE). Edge
  refinement uses the prepared image's grey levels. In the contour diagnosis window's
  *Detection* group. Results and saved runs unchanged with the default (D167).
- Reduce contour-refinement memory: reuse one float image for smoothing/sign reversal, fill profiles with bounded
  coordinate maps, and release consumed worker results. Contour extraction and *Load contours* now limit active
  workers using image dimensions and available RAM/commit capacity, including on kept pools. Denoising,
  upscaling and measured values are preserved; memory errors name the refinement step and working image size.
  Synthetic 8192×8192-working-image and full-run equality checks: [memory check](docs/notes/2026-11-18-contour-memory.md).
  No new dependency or saved-run version change (D166).
- Further contour CPU work reductions: bounded edge neighbourhoods replace full distance transforms; compact
  point runs use interval sums instead of FFTs; overlap counts use the small shift grid; only the next selected
  candidate is refined. Region medians use grouped selection instead of sorting all upscaled pixels.
  Denoising, upscaling, search range and fitting rules are preserved. Extraction logs its elapsed time and summed
  worker-step times, with the configured denoiser/upscaling and TV rounds. Correctness checked; a subsequent
  [CPU comparison including TV and 4× upscaling](docs/notes/2026-11-17-contour-tv4-comparison.md) records speed
  and output equality on synthetic images. No remote speedup claim. The earlier estimate omitting
  denoising/upscaling is withdrawn (D165).
- Contour stitching does less CPU work: smaller FFTs, one inverse transform for all facing directions, rectangle
  sums for overlap counts, batched exact shift comparisons, reused neighbours/trees and released search caches.
  The search and fitting rules are unchanged. The log now gives stitching times and work counts and names the
  slowest step. Real-data speedup remains to be measured on the remote PC; no GPU dependency (D164).
- Contour diagnosis reuses the flattened and denoised image when only detection, refinement or upscaling settings
  change. Total-variation warm-up runs once per process; contours sharing a region reuse its band level.
  The denoising solver, contours and saved-run versions are unchanged (D163).

First numbered version. Saved runs: format 3, analysis 9. Runs saved by earlier copies of MaskReg carry no version:
they open, flagged as outdated.

- *File → Folders...*: choose the folder of `maskreg.ini` and the folder where FTP downloads are kept (D96).
- *File → Open recent*: the last 10 folders (D97).
- Analysing a folder again keeps the run it replaces in `MaskReg_backups/` (the last 5); an interrupted save no
  longer leaves a damaged file (D98).
- Every run records the MaskReg version and analysis that made it, and opening a folder checks them (D99). A run
  saved by a newer MaskReg is never replaced by an older one without the user's restart.
- MaskReg comes as an installer, `MaskReg-setup-X.Y.Z.exe`: a program of its own, Python included, installed per
  user without admin rights, with a Start menu entry and an uninstall entry (D100). `MaskReg <folder>` opens that
  folder at start.
- Automatic updates: at every start MaskReg looks for a newer version on the update server and offers it; Yes installs
  it and restarts MaskReg, No asks again next time. *Help → Check for updates...* (D101).
- A run that fails for too few measured contacts now shows what it found on the Stitching tab: the tiles, their
  centres, the SEM images and design on request, and the tiles not measured with the reason (layer *Tiles not
  measured*; hover a tile). Nothing is saved (D102).
- **Analysis 3.** Fix: realignment (`realign`) no longer limits the offset to half the field. Across a single stripe
  that was half an image, so offsets of several µm could not be found, and a run could move every image to the limit
  (e.g. −166 µm). It now searches offsets of any size. On a repeating pattern, where many offsets fit equally and give
  the same errors (the design is ideal), it takes the one that pairs the most contacts and logs that the others fit as
  well. It stops only when no offset fits (D104, D105). Runs saved with an earlier analysis open flagged as outdated;
  analysed again, only those made with `realign` on give other numbers.
- The contrast check (`min_contrast`, 5 by default since D93) is now off by default (0): on noisy images it can drop
  every real contact (seen on noisy synthetic images). When turned on, the log warns (`!!`) if it removes every
  contact of a tile. Parameters saved before keep their value (D103).
- Fix: *Load design* showed a solid block of colour for `.oas` files drawn tone reversed (the area around the
  holes). It now shows their contacts, in the tone the analysis read each file. Runs saved before show it too (D106).
- Stitching tab: the failure markers can be told apart, also when drawn with the GPU, where dashed lines came out
  solid. Overlaps not matched are filled boxes, orange for the measured stitching and blue for the design; tiles not
  stitched have a thick red outline. Each has its own check box (D107).
- Stitching tab: tile names are dark text on white labels, readable over the SEM images (D108).
- Stitching tab: the status line says how serious a stitching problem is, worst first. *Error*: overlaps that
  look paired one contact row off, so the errors around them can be wrong by up to a pitch. *Warning*: tiles not
  stitched, whose contacts are missing from the Registration tab. Otherwise *Stitching OK*, with a note when
  overlaps were not matched (every tile is still stitched and measured), saying how many are at corners. The log
  says "STITCHING INCOMPLETE" only when tiles are not stitched. Each run keeps its check for overlaps paired one row
  off (D109).
- Stitching tab: click a tile to see which image it is: it alone is outlined and named, its SEM image comes to the
  front, and a panel beside the plot says in words what is wrong with it, with a *show why* link for each overlap
  not matched. With *Overlaps not matched* shown, click a box (or *show why*) to see only its two images and each
  one's contacts in it, filled and hollow, named in the legend, with the verdict in words. The legend lists only
  the layers shown (D112).
- Stitching tab: *Load contours* finds every contact's contour again, from the detection and after edge
  refinement, as the analysis did, and shows them as layers like the others: *Detected contours*, *Refined
  contours*, *Detected centres* and *Refined centres*, to compare the two methods that *stitch_refined* switches
  between. Contours are drawn for the contacts in view; zoom in if there are too many (D113).
- Registration tab: at start and on *View all* in any map, the maps show the full height of their contacts, centred,
  at the width the window gives them; also after a change of stripes or values and when the window is resized
  (unless you zoomed or panned: then the area is kept). *View all* in the dx or dy map no longer zooms out a little
  more each time, and the figure no longer runs past the right edge of a narrow window. The maps' titles are now
  *Δx (nm)* etc.; the colour bars say *measured − design* (D114, D117).
- Registration tab: each mean per row (dr, dx, dy) has its own range, in boxes just below it: type *from* and *to*
  (Enter applies) for a fixed range, kept when you change stripes, or tick *Auto*. A zoom with the mouse there shows
  its range in the boxes; *View all* there goes back to *Auto* (D115, D119).
- Registration tab: *Copy image* and *Save image* → *dx and dy: maps, profiles, colour bar*: the dx and dy maps
  with their means per row and per column and their colour bar, as on screen, without the dr graphs (D116).
- Registration tab: the means per column are hidden, and the maps take their height; tick *Mean per column* to
  show them (D118).
- Registration tab: a copy button (the two-sheets icon) over the top-left corner of every map and graph copies it
  to the clipboard, a map with its colour bar (D120).
- Registration tab: *Symbol size* sets the size of the contacts on the dx and dy maps in screen pixels (*Auto*: as
  before, a disk of 0.8 × the pitch that grows as you zoom in); *Line width* sets the width of the profiles' lines
  (D121).
- **Analysis 4.** Edge refinement now puts each contour point where the image rises half-way between the contact's
  interior and its bright band (*mid-level*), each contact with its own levels, instead of at the steepest rise. On
  noisy, low-contrast or low-resolution images the steepest rise jumped to noise point by point, so some refined
  contours did not follow the hole; on synthetic images the centres scatter 1.4–3.2× less. *Analysis → Parameters*,
  `refinement` *steepest gradient*, gives the previous results. Runs saved with an earlier analysis open flagged as
  outdated; analysed again, image folders give other numbers (contour CSV folders do not change). The *Refined
  contours* and *Refined centres* layers name the rule (D122).
- *Analysis → Parameters*, `moving_window_per_stripe`: the moving-window affine fitted per stripe, every image
  corrected by the windows of its own stripe (stripes are measured at different times and drift differently); a
  contact seen by two stripes gets the mean of both. The Registration tab's summary says how it was fitted. Off
  by default: runs give the same numbers as before (D123).
- **Analysis 5.** *Analysis → Parameters*: the check box `stitch_refined` is gone; `refinement` has a third choice,
  *none* (no refinement: the detected centres, as the unticked check box gave). Parameters and runs saved with it
  unticked read as *none*. With *none* the design tone is now chosen with the detected centres too (before: the
  refined ones), so such runs can give other numbers; refined runs do not change. The help texts of `detection`
  and `refinement` say what each choice does (D124).
- Registration tab: with *Values* → *Grid average* the means per row and per column follow the grid too: one point
  per row (column) of cells, the mean of the contacts in it, so the larger the cell, the smoother the lines. *Copy
  profiles* and *Export profiles CSV* give these values, headed *grid row* / *grid column* (D125).
- Registration tab: under each mean per row (dr, dx, dy), its range (max − min) three ways: *all* rows, its largest *ramp* (where the profile turns, wiggles smaller than *Ramp wiggles up to* ignored; *Auto* = 8 × the profile's noise) and *manual*, between two lines you drag on the graph. Tick one to draw its min and max as lines on the graph, with the rows they come from circled and the ramp's rows shaded. View only: saved runs are unaffected (D126, D127).
- *Analysis → Parameters* lists every option of the contact detection and the edge refinement: besides
  `detection`, `min_contrast`, `refinement` and `search_px`, now `dark_contacts`, `detection_blur_px`, `min_area_px`,
  `max_area_px`, `min_solidity` (band only), `edge_step_px`, `edge_blur_px` and `normal_span`. Their defaults are the
  values used so far, so runs give the same numbers (D128).
- *Analysis → Contour diagnosis...* (Ctrl+D): open one SEM image and try the contour settings on it. The contours
  and centres they find, from the detection and after refinement, are drawn on the image and found again as you
  change a setting; a line says how many contacts were found and why the other regions were left out; the
  threshold mask on request. *Apply to parameters* keeps the settings for the next run, *Cancel* leaves them (D129).
- For images without a bright band (e.g. wafer ADI), two new contour settings, both off by default so runs give the
  same numbers: `background_px` flattens the background before the contacts are found, so that one threshold fits an
  image whose brightness varies across it (charging, shading); `refinement` *threshold* places each contour where the
  smoothed image crosses the detection's threshold, sub-pixel. *Contour diagnosis* shows the flattened image (D130).
- Contour setting `upscale` (1 = off, the default, so runs give the same numbers): the image is interpolated to that
  many times as many pixels per side before the contacts are found in it, for contacts only a few pixels across; the
  contacts come back in the image's own pixels, and the other settings stay in pixels of the image as loaded. *Contour
  diagnosis* shows the upscaled image (D131).
- Contour setting `denoise` (none by default, so runs give the same numbers): removes pixel noise before the
  contacts are found, after the flattening and before the upscaling: *median* (window `median_px`), *non-local means*
  (strength `nlm_h`) or *total variation* (`tv_weight`). *Contour diagnosis* shows the denoised image and greys the
  options of the methods not chosen (D132).
- New stitching method *image by image* (`stitch_method`, with the new setting `overlap_tolerance_nm`, 2 nm): the
  images are placed one at a time, each where its contacts line up with those of all its placed neighbours at once
  (offsets up to `max_match_nm`; on a repeating pattern the whole-pitch shift nearest its stage position), then every
  overlap is paired there. For contact grids whose pitch is small against the offsets between neighbouring images
  (e.g. 50 nm): pairing every overlap at the stage position there gives each overlap its own whole-pitch error, which
  put images off by part of a pitch while the stitching said OK. The default method is unchanged, so runs give the
  same numbers (D133).
- Stitching *image by image*: on a repeating pattern each tile is now matched to its design the way it was placed, so
  a tile placed a whole pitch from its stage position no longer gets errors of about one pitch (D134).
- *Analysis → Parameters*: save the parameters under a name of your choice (*Save as...*) and load them again
  (*Load*, then OK), e.g. one set per dataset; *Delete* removes one. The dialog opens on the set in use. Each set
  holds the parameters of both image and contour CSV folders (D136).
- Stitching *image by image*: a check that can fail. After the stitching, every overlap is checked where its two
  images were placed: an overlap where fewer than half the contacts pair up, or whose images lie more than
  `overlap_tolerance_nm` apart, is an *Error* on the Stitching tab and listed in the log, which also gives the median
  and worst of both numbers. The check it replaces could never report anything, so badly stitched images showed as
  "Stitching OK". Numbers unchanged (D137).
- **Analysis 6.** Stitching *image by image* places each image where the most of its overlap contacts pair up, no
  longer where a smaller shift pairs only most of them: where the pattern does not fully repeat (e.g. missing
  contacts) images could be placed a whole pitch off at any `overlap_tolerance_nm`. Images whose overlaps cannot tell
  the shifts apart are placed last. The placement no longer uses `overlap_tolerance_nm`, so contact noise above it
  no longer leaves images unplaced. Runs stitched image by image open flagged as outdated; other runs give the same
  numbers (D138).
- **Analysis 7.** Stitching *image by image* pairs each overlap where the placement puts its images, within a quarter
  of the contact spacing, uses it only if at least half its contacts pair up there, and fits its shift robustly.
  `overlap_tolerance_nm` no longer pairs anything (only the check after the stitching uses it), so contact noise above
  it no longer leaves overlaps not matched or tiles not stitched. An overlap left out says on the Stitching tab how
  many of its contacts paired (D139).
- Stitching *image by image*: the check after the stitching also flags an overlap where another shift of one image
  pairs clearly more of its contacts than where it is, e.g. an image a whole pitch off where the pattern does not fully
  repeat (most contacts still pair there). Numbers unchanged (D140).
- New parameter `in_image_correction` (off by default, so runs give the same numbers), with `intrafield_nodes`: removes
  the distortion shared by all SEM images (the same at the same place in every image, e.g. of the scan) from the
  measured centres before the stitching, measured against the design (D53). For datasets whose images are distorted:
  the moving window cannot remove what repeats in every tile. The log gives the map's largest shift, and the
  Registration tab's summary says the distortion was removed. A run file of a corrected run keeps the map (optional
  arrays; files saved before open as before) (D141).
- Stitching tab: placement *Stitched + affine* shows the measured side (SEM images, centres, contours) also corrected
  by the moving-window affine, as the registration errors are, over the design at its stitched placement. Layer
  *SEM–design pairs* (off at start): an arrow from each contact's design centre to its measured centre, in this
  placement its registration error at true length; red where longer than half the contact spacing, so the measured
  contact was paired with a neighbouring design contact. Numbers unchanged (D142).
- **Analysis 8.** Image folders: the SEM–design pairs are chosen where the stitching put the images, each image
  following the pairs of its neighbours, against its own `.oas` contacts and its neighbours'. Before, each image was
  paired with its own design at its stage position; where the stitching moved images whole pitches from there (a
  repeating pattern), their errors stepped by whole pitches from image to image, and the moving-window map showed
  rainbow-like bands. An image the stitching put more than `design_tolerance_nm` off its neighbours is paired on its
  own as before, and the log names it (`!!`). Folders whose images sit where their own design pairs them give the same
  numbers (D143).
- New stitching method *fingerprint* (`stitch_method`; the default is unchanged, so runs give the same numbers): image
  by image, with each image's whole-pitch shift chosen by how well its contacts fit those of its neighbours. At the
  true shift each pair is one contact seen twice, so they differ only by the SEM noise; a pitch off, each pair is two
  neighbouring contacts, which differ also by the mask's own placement errors. For repeating arrays where image by
  image places images or whole regions whole pitches off: it works where the mask's placement errors are clearly
  larger than the noise; where they are not, it places as image by image. The log says how many images their fit
  decided and how clearly; the check after the stitching judges the overlaps the same way (D144).
- New parameters `in_image_model` and `in_image_order` (the default is unchanged, so runs give the same numbers): with
  `in_image_correction`, *formula* measures the distortion shared by all images as one smooth formula over the whole
  image (every power of x and y from 2 to `in_image_order`, 3 by default: the barrel, pincushion and spiral
  distortion of the SEM's deflection and lenses, and an S-shaped scan), fitted to all images at once, each with its
  own affine, instead of a value per node (*nodes*). Unlike a node, it is not thrown off by the few contacts near one
  corner (red tile corners with *nodes* on some datasets). When the paired contacts cannot determine it, the
  correction is left out and the log says so (`!!`). The log
  gives its order, the images used and its largest shift; run files are unchanged (D145).
- The in-image correction is always the formula: the node map and its parameters `intrafield_nodes` and
  `in_image_model` are removed. **Analysis 9:** a run made with `in_image_correction` on and the node map now gives
  the formula's numbers; runs without it give the same numbers. Saved runs and saved parameters that still name the
  removed parameters open as before (D146).
- *Analysis → Parameters* shows the parameters in sections, in the order the analysis runs: *Stitching*,
  *In-image correction* and *Registration* open; *Contour detection* and *Advanced* folded (click a heading to open
  it), unless one of their parameters differs from its default. The parameters and the results are unchanged (D147).
- *View → Log* is easier to read: each step's heading is bold on a grey band, problems (`!!`) and errors are red on a
  pale red band, warnings amber, and the numbers are bold. The text and the results are unchanged (D148).
- *View → Detailed tile-loading log* (off by default): an image run logs how its tiles were loaded, to find out why
  loading is slow on a PC: when each worker process started and was ready, when each tile started, finished and came
  back, with the time of each step, and every 10 s of waiting the PC's CPU and memory in use. The results are
  unchanged (D149).
- *Analysis → High-performance mode* (off by default, with a warning when turned on): the worker processes that load
  the tiles are kept after the first run, so the next runs and *Load contours* start at once, instead of starting
  new workers, which takes over a minute on some PCs. They stay in memory until MaskReg closes or the mode is turned
  off, and end themselves if MaskReg crashes. The results are unchanged (D151).
- A *Cancel* button beside the progress bar stops the analysis, download or loading in progress, once the tiles or
  file in hand are done. Nothing of it is shown or saved; what was shown stays. The results are unchanged (D152).
- Contour diagnosis: *Pattern* lines finds the horizontal lines of a line & space image and draws their edges, with
  the edge roughness and the noise per column; runs still measure contacts only. The results are unchanged (D153).
- Contour diagnosis: *Pattern* contours finds the outline of every region of any pattern, of any shape and
  direction: closed where the region lies inside the image, open where it runs out of it. Runs still measure
  contacts only. The results are unchanged (D155).
- *Pattern* contours can be run: the images are stitched by their contours, whatever the pattern (lines in any
  direction too), and the Stitching tab shows the placement, with the contours on *Load contours*. Straight lines
  fix an image across them; along them it stays at its stage position. Images where positions apart fit equally
  well (a repeating pattern) are named in the log. The run stops after the stitching and is not saved: comparing
  contours with the design is not built yet. Contact runs are unchanged (D156).
- Contour diagnosis: a log under the figure. Every search adds the time of each of its steps, with the longest
  marked, the time to draw the result, and the counts the times depend on (regions, holes, contours, edge points).
  The results are unchanged (D157).
- Denoising by total variation takes about half the time on large images. The results are unchanged (D158).
- Denoising by total variation is compiled and uses every processor thread: about 7 times as fast as before D158
  on a 2048 × 2048 image. The contour diagnosis log shows its rounds and the time of one; the first search after
  a start takes about a second more, to load it. The results are unchanged (D159).
- *Contour diagnosis*: a check box *Original image* shows the image as loaded instead of the one the contours
  are found in (flattened, denoised, upscaled), under the same contours. The results are unchanged (D160).
- For AI agents: `python -m affine_ransac.release.agent run <folder>` analyses a folder without the window
  (`--set name=value` for parameters) and prints a review of the run as JSON; `review <file.npz>` prints it again.
  Its runs are saved under `maskreg_runs/`, never over the folder's own saved run. The results are unchanged (D154).
- Everything before (SPEC D77–D95): Stitching and Registration tabs, FTP browser and download, autosave, contact
  size tab.
